#!/bin/bash
# 固定 decode baseline（在 board1 的 22.04 chroot 内运行）
#   run_baseline.sh [runs]
#
# 固定：Qwen2.5-3B、head[0,4)/stage[4,24)/tail[24,36)、greedy、16 new tokens、同一 .so。
#
# 三个性能优化开关默认全关，用环境变量分别打开（可任意组合）：
#   ATTN=1    -> RKLLM_ATTN_NPU=1              decode attention 走 NPU
#   ATTNMC=1  -> RKLLM_ATTN_NPU_MULTICORE=1    attention NPU 2核：按 KV head 分 core0/1（需 ATTN=1）
#   ATTNMC=3  -> RKLLM_ATTN_NPU_MULTICORE=3    attention NPU 3核：q-head 拆 3/3/2 分 core0/1/2（实验，测得更慢）
#   ROPE=1    -> RKLLM_ROPE_NPU=1              decode RoPE 走 NPU（实验，预期更慢）
#   SHARD=1   -> RKLLM_NPU_SHARD_QKV_OPROJ=1   qkv/o_proj 走三核分片（阈值 2048）
#   QKVROPE=1 -> RKLLM_QKV_ROPE_RKNN=1         decode QKV+bias+RoPE 走 RKNN 编译子图
#   W8=1      -> RKLLM_NPU_WEIGHT_DTYPE=int8   A8W8 量化线性层；W8_SCOPE 选范围
#                (gate_up/mlp/attn+mlp? 实际值: gate_up|qkv|o_proj|attn|down|mlp|lm_head|all|off，默认 gate_up)
#   W8_LAYERS -> RKLLM_NPU_INT8_LAYERS         按层筛选量化，如 4-23 / all
#   A8W8_NEON=1 / A8W8_HADAMARD=1              可选量化加速/精度技巧
# 兼容旧写法：第一个位置参数为 cpu|npu 时等价于 ROPE=0|1。
set -eu

ATTN=${ATTN:-0}
ATTNMC=${ATTNMC:-0}
ROPE=${ROPE:-0}
SHARD=${SHARD:-0}
QKVROPE=${QKVROPE:-0}
W8=${W8:-0}
W8_SCOPE=${W8_SCOPE:-gate_up}
W8_LAYERS=${W8_LAYERS:-}
A8W8_NEON=${A8W8_NEON:-0}
A8W8_HADAMARD=${A8W8_HADAMARD:-0}

# 采样参数：默认贪心（TEMP=0）。TEMP>0 开启随机采样；TOPK=0/TOPP=1.0 表示不限制；
# SEED>=0 时同 seed + 同 prompt 可复现。
TEMP=${TEMP:-0}
TOPK=${TOPK:-0}
TOPP=${TOPP:-1.0}
SEED=${SEED:--1}

if [ "${1:-}" = "cpu" ] || [ "${1:-}" = "rope-cpu" ]; then
  ROPE=0
  RUNS=${RUNS:-${2:-3}}
elif [ "${1:-}" = "npu" ] || [ "${1:-}" = "rope-npu" ]; then
  ROPE=1
  RUNS=${RUNS:-${2:-3}}
else
  RUNS=${RUNS:-${1:-3}}
fi

MIN_LEN=${MIN_LEN:-256}   # 生产建议 768；baseline 对比默认 256 以覆盖 498 长度
REPS=${REPS:-30}          # 30 -> ~498 token；60 -> ~978 token
SKIP_RESTART=${SKIP_RESTART:-0}  # 1 = 不重启，假设当前服务已经是目标模式
MAX_NEW=${MAX_NEW:-0}     # 0 = 不限制输出长度，只靠 stop token 停止；>0 = 直接截断上限
MODEL_DIR=/root/matmul/worker_test/Qwen2.5-3B
LOG=/tmp/serve_worker.log

OUT=/dev/shm/baseline_a${ATTN}_r${ROPE}_s${SHARD}_$(date +%Y%m%d-%H%M%S).log
# SHARD=0 -> 4096（qkv/o_proj 单核），SHARD=1 -> 2048（三核）。
# 同时传显式阈值，兼容不带 RKLLM_NPU_SHARD_QKV_OPROJ 开关的旧 .so。
SHARD_DIM=$([ "$SHARD" = "1" ] && echo 2048 || echo 4096)

# 固定 prompt：REPS=30 -> ~498 token；REPS=60 -> ~978 token
SYS=$(yes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." \
      | head -"$REPS" | tr '\n' ' ')

{
  echo "attn_npu=$ATTN attn_multicore=$ATTNMC attn_min_len=$MIN_LEN rope_npu=$ROPE shard_qkv_oproj=$SHARD qkv_rope_rknn=$QKVROPE w8=$W8 w8_scope=$W8_SCOPE w8_layers=${W8_LAYERS:-none} runs=$RUNS"
  echo "sampling: temperature=$TEMP top_k=$TOPK top_p=$TOPP seed=$SEED max_new_tokens=$MAX_NEW"
  echo "so_md5=$(md5sum /opt/rk3588-ray/python/runtime/rk3588_engine.so | awk '{print $1}')"
  echo "model=$MODEL_DIR"
  echo "prompt_reps=$REPS"
} | tee "$OUT"

if [ "$SKIP_RESTART" = "1" ]; then
  # 不重启：只适用于“当前服务已经是目标模式”，只改 prompt/REPS 的场景
  if ! pgrep -f "serve_worker.py $MODEL_DIR" >/dev/null 2>&1; then
    echo "SKIP_RESTART=1 但服务没有在运行" | tee -a "$OUT"
    exit 1
  fi
  echo "skip restart: 假设当前服务已是 attn=$ATTN min_len=$MIN_LEN rope=$ROPE shard=$SHARD temp=$TEMP topk=$TOPK topp=$TOPP seed=$SEED" | tee -a "$OUT"
else
  # 重启 serve_worker（固定 env）
  PIDS=$(pgrep -f "serve_worker.py $MODEL_DIR" || true)
  if [ -n "$PIDS" ]; then
    kill $PIDS 2>/dev/null || true
  fi

  # 等 actor 退出、内存回落，避免旧 actor 和新 actor 叠加触发 Ray OOM killer
  for _ in $(seq 1 30); do
    if ! pgrep -f "WorkerActor" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  # 上一次 bench 失败/中断后可能残留 detached actor，名字仍被占用，
  # 直接启动会报 ActorAlreadyExistsError；这里统一清理 rk3588-npu 命名空间。
  /opt/ray-venv/bin/python - <<'PY' || true
import ray
ray.init(address="auto", logging_level=40)
killed = []
for item in ray.util.list_named_actors(all_namespaces=True):
    name = item["name"] if isinstance(item, dict) else item
    ns = item.get("namespace") if isinstance(item, dict) else "rk3588-npu"
    if ns != "rk3588-npu":
        continue
    try:
        ray.kill(ray.get_actor(name, namespace=ns), no_restart=True)
        killed.append(name)
    except Exception:
        pass
if killed:
    print("cleaned stale actors:", ", ".join(killed))
ray.shutdown()
PY
  sleep 3
  free -m | head -2 | tee -a "$OUT"
  AVAIL=$(free -m | awk '/Mem:/ {print $7}')
  if [ "${AVAIL:-0}" -lt 4000 ]; then
    echo "WARNING: available memory ${AVAIL}MB < 4000MB, Ray OOM is likely" | tee -a "$OUT"
  fi
  RKLLM_ATTN_NPU=$ATTN RKLLM_ATTN_NPU_MULTICORE=$ATTNMC RKLLM_ATTN_NPU_MIN_LEN=$MIN_LEN RKLLM_ROPE_NPU=$ROPE \
    RKLLM_NPU_SHARD_QKV_OPROJ=$SHARD RKLLM_NPU_SHARD_MIN_LARGE_DIM=$SHARD_DIM \
    RKLLM_QKV_ROPE_RKNN=$QKVROPE \
    RKLLM_NPU_WEIGHT_DTYPE=$([ "$W8" = "1" ] && echo int8 || echo "") \
    RKLLM_NPU_INT8_SCOPE=$W8_SCOPE RKLLM_NPU_INT8_LAYERS=$W8_LAYERS \
    RKLLM_A8W8_NEON_QUANT=$A8W8_NEON RKLLM_A8W8_HADAMARD=$A8W8_HADAMARD \
    RKLLM_PROFILE=1 \
    /root/start_ray.sh "$MODEL_DIR"
fi

for i in $(seq 1 60); do
  if grep -q "distributed actor ready" "$LOG" 2>/dev/null; then
    break
  fi
  echo "waiting actors... $((i * 5))s (loading ~3min)"
  sleep 5
done
if ! grep -q "distributed actor ready" "$LOG" 2>/dev/null; then
  echo "service not ready, see $LOG"
  exit 1
fi

cd /opt/rk3588-ray/ray_runtime
export PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime

echo "actors ready; 每次 prefill 约 150s，期间没有输出，等结束会打印 summary"
for r in $(seq 1 "$RUNS"); do
  echo "===== run $r (prefill ~150s) =====" | tee -a "$OUT"
  /opt/ray-venv/bin/python bench_pipeline.py "请简单介绍一下你自己" \
      --system "$SYS" --max-new-tokens "$MAX_NEW" \
      --temperature "$TEMP" --top-k "$TOPK" --top-p "$TOPP" --seed "$SEED" \
      2>&1 | tee -a "$OUT" | \
      grep -E "prefill:|decode :|计算 .*ms/token|双板通信|总耗时|输出：|输出 token ids"
done

echo "saved: $OUT"

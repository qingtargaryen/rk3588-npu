#!/bin/bash
# 固定 decode baseline（在 board1 的 22.04 chroot 内运行）
#   run_baseline.sh [runs]
#
# 固定：Qwen2.5-3B、head[0,4)/stage[4,24)/tail[24,36)、greedy、16 new tokens、同一 .so。
#
# 三个性能优化开关默认全关，用环境变量分别打开（可任意组合）：
#   ATTN=1    -> RKLLM_ATTN_NPU=1              decode attention 走 NPU
#   ROPE=1    -> RKLLM_ROPE_NPU=1              decode RoPE 走 NPU（实验，预期更慢）
#   SHARD=1   -> RKLLM_NPU_SHARD_QKV_OPROJ=1   qkv/o_proj 走三核分片（阈值 2048）
# 兼容旧写法：第一个位置参数为 cpu|npu 时等价于 ROPE=0|1。
set -eu

ATTN=${ATTN:-0}
ROPE=${ROPE:-0}
SHARD=${SHARD:-0}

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
  echo "attn_npu=$ATTN attn_min_len=$MIN_LEN rope_npu=$ROPE shard_qkv_oproj=$SHARD runs=$RUNS"
  echo "sampling: temperature=$TEMP top_k=$TOPK top_p=$TOPP seed=$SEED"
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
  sleep 5
  free -m | head -2 | tee -a "$OUT"
  AVAIL=$(free -m | awk '/Mem:/ {print $7}')
  if [ "${AVAIL:-0}" -lt 4000 ]; then
    echo "WARNING: available memory ${AVAIL}MB < 4000MB, Ray OOM is likely" | tee -a "$OUT"
  fi
  RKLLM_ATTN_NPU=$ATTN RKLLM_ATTN_NPU_MIN_LEN=$MIN_LEN RKLLM_ROPE_NPU=$ROPE \
    RKLLM_NPU_SHARD_QKV_OPROJ=$SHARD RKLLM_NPU_SHARD_MIN_LARGE_DIM=$SHARD_DIM \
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
      --system "$SYS" --max-new-tokens 16 \
      --temperature "$TEMP" --top-k "$TOPK" --top-p "$TOPP" --seed "$SEED" \
      2>&1 | tee -a "$OUT" | \
      grep -E "prefill:|平均每 token|head     计算|stage_0  计算|tail     计算|输出："
done

echo "saved: $OUT"

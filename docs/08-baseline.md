# 08 · 固定测试 baseline

目标：一个固定变量、自己可以重复跑的 decode 基线。唯一变化的应该是你要对比的开关。

## 固定项

| 项 | 值 |
|---|---|
| 模型 | `/root/matmul/worker_test/Qwen2.5-3B` |
| 切分 | head `[0,4)` / stage `[4,24)` / tail `[24,36)`（当前 `rk3588_serve.json`） |
| prompt | ~490 token（脚本固定生成，见下；高于 attention 的 256 阈值） |
| 采样 | 默认 greedy；`TEMP>0` 可开启随机采样（见下文） |
| max_new_tokens | 16 |
| 轮次 | 3 次，取中位数；首 token 不计 |
| 客户端 | 只跑一个 bench，板上没有其他请求 |
| Attention | 开关 `ATTN=0/1`（`RKLLM_ATTN_NPU`），**默认 0 关** |
| Attention 多核 | 开关 `ATTNMC=0/1`（`RKLLM_ATTN_NPU_MULTICORE`，需 `ATTN=1`），**默认 0 关** |
| RoPE | 开关 `ROPE=0/1`（`RKLLM_ROPE_NPU`），**默认 0 关** |
| qkv/o_proj 三核分片 | 开关 `SHARD=0/1`（`RKLLM_NPU_SHARD_QKV_OPROJ`），**默认 0 关**（阈值 4096） |
| QKV+bias+RoPE RKNN 子图 | 开关 `QKVROPE=0/1`（`RKLLM_QKV_ROPE_RKNN`），**默认 0 关** |
| 版本 | 记录 `rk3588_engine.so` 的 md5 |

prompt 固定生成命令（脚本里内置）：

```bash
yes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." \
  | head -30 | tr '\n' ' '
# bench 侧固定 user prompt：请简单介绍一下你自己
```

## 开关总览

所有变量都通过 `run_baseline.sh` 的环境变量传入，默认全关/贪心；可任意组合。

| 环境变量 | 映射到引擎 env | 默认 | 作用 |
|---|---|---:|---|
| `ATTN` | `RKLLM_ATTN_NPU` | `0` | `1` 开启 decode attention NPU |
| `ATTNMC` | `RKLLM_ATTN_NPU_MULTICORE` | `0` | `1` = 2核（KV head 分 core0/1）；`3` = 3核（q-head 3/3/2 分 core0/1/2，实验）；需 `ATTN=1` |
| `ROPE` | `RKLLM_ROPE_NPU` | `0` | `1` 开启 decode RoPE NPU（实验，更慢） |
| `SHARD` | `RKLLM_NPU_SHARD_QKV_OPROJ` + `RKLLM_NPU_SHARD_MIN_LARGE_DIM` | `0` | `1` 把分片阈值降到 2048，qkv/o_proj 走三核 |
| `QKVROPE` | `RKLLM_QKV_ROPE_RKNN` | `0` | `1` 开启 decode QKV+bias+RoPE 的 RKNN 编译子图 |
| `W8` | `RKLLM_NPU_WEIGHT_DTYPE=int8` | `0` | `1` 开启 A8W8 量化线性层 |
| `W8_SCOPE` | `RKLLM_NPU_INT8_SCOPE` | `gate_up` | 量化范围：`gate_up/qkv/o_proj/attn/down/mlp/attn_mlp/lm_head/all/off` |
| `W8_LAYERS` | `RKLLM_NPU_INT8_LAYERS` | 空 | 按层筛选量化，如 `4-23` / `all` |
| `A8W8_NEON` | `RKLLM_A8W8_NEON_QUANT` | `0` | `1` 用 NEON 做输入量化 |
| `A8W8_HADAMARD` | `RKLLM_A8W8_HADAMARD` | `0` | `1` 用 Hadamard 变换改善 W8 精度（额外 CPU 开销） |
| `TEMP` | `bench_pipeline.py --temperature` | `0` | `>0` 开启随机采样；`0` 贪心 |
| `TOPK` | `--top-k` | `0` | 0 不限制候选数 |
| `TOPP` | `--top-p` | `1.0` | 1.0 不限制 |
| `SEED` | `--seed` | `-1` | `-1` 随机；`>=0` 同 seed + 同 prompt 可复现 |
| `MIN_LEN` | `RKLLM_ATTN_NPU_MIN_LEN` | `256` | NPU attention 的最小上下文长度 |
| `REPS` | 固定 prompt 重复次数 | `30` | 30 ≈ 498 token，60 ≈ 978 token |
| `SKIP_RESTART` | — | `0` | `1` 不重启服务（要求服务已是目标模式） |

所有 `RKLLM_*` 变量会由 `ray_common.py` 透传给 Ray actor；采样参数由 `bench_pipeline.py`
传给 `DistributedPipelineActor.profile_run` 再由 tail 执行。

## 操作方式

在 board1 的 chroot 里跑：

```bash
# 三个优化开关默认全关；分别用环境变量打开，可任意组合
chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3              # 000 基线
ATTN=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3       # 100
ROPE=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3       # 010
SHARD=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3      # 001
```

- `ATTN=1` → `RKLLM_ATTN_NPU=1`：decode attention 走 NPU（默认 0，走 CPU）；
- `ATTNMC=1` → `RKLLM_ATTN_NPU_MULTICORE=1`：attention NPU 拆 2 个 KV head 到 core0/core1 两线程并行（`rknn_matmul` 组合核掩码不支持，改用 2 个单核 context；需 `ATTN=1`）；
- `ATTNMC=3` → `RKLLM_ATTN_NPU_MULTICORE=3`：3 核实验路径——每个 KV head 的 8 个 q head 拆成 3/3/2，三个 worker 各处理所有 KV head 的一个 head 分片并绑 core0/1/2；实测比 2 核慢（重复读 K/V + 更多 launch），仅保留作实验；
- `ROPE=1` → `RKLLM_ROPE_NPU=1`：decode RoPE 走 NPU（默认 0；实验路径，预期更慢，见 `tmp/10-rope-npu-experiment.md`）；
- `SHARD=1` → `RKLLM_NPU_SHARD_QKV_OPROJ=1`：把大维度分片阈值从 4096 降到 2048，qkv/o_proj 默认走三核（默认 0，旧行为单核）；
  - 高级覆盖仍可用 `RKLLM_NPU_SHARD_MIN_LARGE_DIM=<数值>`（显式数值优先于 0/1 开关）；
- `QKVROPE=1` → `RKLLM_QKV_ROPE_RKNN=1`：decode 时该层 QKV 投影 + bias + RoPE 走 RKNN 编译子图
  `<model_dir>/rknn_qkv_rope/layer_<i>.rknn`（每层一个），替代原 qkv NPU 线性层 + CPU bias/RoPE；
  - 仅 decode（seq=1）走子图，prefill 仍走原路径；文件缺失/初始化/运行失败自动回落原路径；
  - `.rknn` 文件由 `scripts/convert_qkv_rope_rknn.py` 离线生成（板端 chroot 已装 RKNN-Toolkit2 venv：`/opt/rknn-toolkit-venv`）；
  - 目录覆盖：`RKLLM_QKV_ROPE_RKNN_DIR=<dir>`；
  - 多板时 board1 需 `layer_0..3,24..35.rknn`，board2 需 `layer_4..23.rknn`；
- 兼容旧写法：`run_baseline.sh cpu|npu [runs]` 等价于 `ROPE=0|1`；
- `MIN_LEN` 控制 `RKLLM_ATTN_NPU_MIN_LEN`，默认 256；
- `REPS` 控制 prompt 长度：30 -> ~498 token，60 -> ~978 token；
- 长上下文示例：`REPS=60 MIN_LEN=768 ATTN=1 SHARD=1 ./run_baseline.sh 3`；
- `SKIP_RESTART=1` 跳过重启（只适用于当前服务已经是目标模式，只改 REPS 的场景）；
- 脚本会重启 `serve_worker.py`，等 actor ready，然后连续跑 N 次；
- 结果写到 chroot 的 `/dev/shm/baseline_a<0|1>_r<0|1>_s<0|1>_<时间>.log`，日志首行记录三个开关；
- 跑完服务会停在所选模式，不会自动切回。

每次运行的固定开销：prefill 498 token 约 **153 s**，decode 16 token 约 **4 s**；
3 次加上重启大约 **10 分钟/模式**。时间不够就先一次对比。

### 随机采样

默认贪心（`TEMP=0`）。在 `run_baseline.sh` 上通过环境变量开启：

```bash
# temperature=0.7 + top_k=50，seed=42 固定可复现
TEMP=0.7 TOPK=50 TOPP=1.0 SEED=42 \
  chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3

# 采样 + 性能开关组合（attention NPU）
TEMP=0.7 TOPK=50 SEED=42 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3

TEMP=0.7 TOPK=50 SEED=42 ATTN=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3

TEMP=0.7 TOPK=50 SEED=42 ROPE=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3

TEMP=0.7 TOPK=50 SEED=42 SHARD=1 chroot /root/22_04_rootfs /bin/bash /root/run_baseline.sh 3

```

参数语义（与 HTTP API 的 `temperature/top_k/top_p/seed` 一致）：

| 参数 | 默认 | 说明 |
|---|---:|---|
| `temperature` | `0` | `<=0` 为贪心（`argmax`）；`>0` 才启用采样，值越大越随机 |
| `top_k` | `0` | 0 不限制；只保留概率最高的 k 个候选 |
| `top_p` | `1.0` | 1.0 不限制；核采样阈值。`top_p<1` 且不设 `top_k` 时对全词表排序，decode 每 token 多约 40ms |
| `seed` | `-1` | `-1` 随机；`>=0` 按 `(seed, 位置)` 确定性采样，同 seed + 同 prompt 可复现 |

日志首行会打印 `sampling: temperature=... top_k=... top_p=... seed=...`，每次运行 `bench_pipeline.py`
也会打印一行 `sampling: ...`。采样路径：`bench_pipeline.py --temperature ...` →
`DistributedPipelineActor.profile_run(..., temperature/top_k/top_p/seed)` →
`temperature>0` 时 tail 调用 `hidden_to_token_sampled_profiled`（C++ `forward_hidden_to_token_sampled`
→ `sample_token_from_logits`），否则走贪心 `hidden_to_token_profiled`。

注意：

- 采样下不同 run 的输出 token 可能不同，**不能再用“输出 token ids 一致”做对照**，但 decode ms/token 仍可比；
- 只在 distributed 模式支持；full 模式（`--mode full`）的 `LLMEngine::generate()` 仍为贪心；
- HTTP API / 客户端也支持同一组参数，见 [05-api.md](05-api.md) 及下文的 `benchctl.sh` 示例。

## 记录什么

每次运行的输出里固定看这几行：

```text
prefill: 498 token 共 ... ms
平均每 token 总计   xxx ms
head     计算 xx ms
stage_0  计算 xx ms
tail     计算 xx ms
```

对比时只看 **decode 平均 ms/token**；prefill 不作为 decode 指标（除非你在测 prefill）。
同时确认 `输出 token ids` 是否一致：greedy 下 CPU/NPU 应一致；若不一致，说明精度差异，
不是性能噪声。

## 参考值（498 token，3B，双板）

> 下表是历史实测（当时 attention 走 NPU、qkv/o_proj 三核阈值尚未生效，即 SHARD=0）。
> 现在三个开关默认全关，需要复现这些数值时按表中开关组合显式设置。

| Attention | RoPE | 每次 decode | 中位数 |
|---|---|---:|---:|
| NPU（`ATTN=1`） | CPU（`ROPE=0`） | 442.2 / 441.0 / (第 3 次待补) | **~441.0 ms** |
| NPU | NPU（`ROPE=1`） | 未测；978 token 单次实测慢约 16.5 ms | — |
| CPU（`ATTN=0`，历史对照） | CPU | 452.7 / 476.1 / 478.3 | 476.1 ms |

attention 上 NPU 本身是划算的（498 约快 7%，978 约快 9%）；RoPE 上 NPU 不划算。

## 长上下文参考（978 token）

| Attention | RoPE | decode | head | stage | tail |
|---|---|---:|---:|---:|---:|
| NPU（`ATTN=1`） | CPU（`ROPE=0`） | **465.3 ms** | 37.8 | 228.8 | 182.2 |
| NPU | NPU（`ROPE=1`） | 481.8 ms | 41.2 | 236.2 | 186.3 |
| CPU（`ATTN=0`，历史对照） | CPU | 513.4 ms | 40.6 | 267.9 | 186.6 |

RoPE 的 A/B 注意：978 的 NPU RoPE 是单次跑；更可靠的是分阶段 `rope=`：
tail 12 层 CPU 约 0.09 ms，NPU 约 2.26 ms（约 25×/层）。CPU 侧单跑波动 ±25 ms，
所以 RoPE 的端到端差异要用 3 次中位数或直接看 `rope=` 分阶段。

参考值来自 2026-12-07/08 的实测；`.so` md5 见对应实验记录。
板间/热状态不同会有 ±20 ms/token 的波动，所以要求 3 次取中位数。

> 2026-12-17 补充实测（498 token，3B）：
> - 三个开关全关（000）基线：455.3 / 452.1 / 498.2 ms，中位数 455.3 ms；
> - 仅 `ATTN=1`：正常一次 426.2 ms（stage_0 205.3 ms），但另两次 stage_0 约 518–519 ms
>   导致整次 727–735 ms（见下面“已知波动来源”）。

## 已知波动来源：board2 DMC 频率

偶发某一次 run 的 `stage_0` 整段从 ~205 ms 变成 ~520 ms（约 2.5x），而 head/tail 正常、
prefill 耗时不变；`RKLLM_PROFILE` 明细显示 qkv/attention/o_proj/gate_up/down **全部**同比例变慢，
说明是 board2 内存带宽受限，而不是某个算子或代码路径。

排查命令：

```bash
# board2 上查看 DDR 频率档位与 governor 状态
cat /sys/class/devfreq/dmc/available_frequencies   # 528M / 1068M / 1560M / 2112M
cat /sys/class/devfreq/dmc/cur_freq
cat /sys/class/devfreq/dmc/governor                # dmc_ondemand
cat /sys/class/devfreq/dmc/trans_stat              # 可见在 528M 与 2112M 间频繁切换
```

decode 是 M=1 的 memory-bound 场景，DMC 停在 528MHz 时可能慢 ~2.5x。做 A/B 对比前建议
把两块板 DMC 固定到最高频（benchmark 期间）：

```bash
echo performance > /sys/class/devfreq/dmc/governor
# 如需固定频率：
# echo userspace > /sys/class/devfreq/dmc/governor
# echo 2112000000 > /sys/class/devfreq/dmc/userspace/set_freq  # 以实际 sysfs 路径为准
```

另外单次 run 里偶尔会有 1–3 个 decode step 突然慢 200–300ms（看 /dev/shm 日志里的 per-step
表格即可定位），也会抬高 15 步算术平均；对比时建议关注中位数或排除离群步。

## 重启注意

board1 内存临界：旧 tail actor 约 3 GB，如果 kill 后立刻起新 actor，两者叠加会触发
Ray 的 OOM killer（实测会杀掉 tail 和 pipeline actor）。脚本已经加了
「等 WorkerActor 退出 + 内存回落」的等待；不要绕过脚本手工快速重启。

## 远程 API（WSL 侧）

board1 的 chroot 里跑了一个只依赖标准库的控制服务 `/root/baseline_api.py`，
监听 `127.0.0.1:8090`（只在板上可达）。WSL 通过 SSH 隧道访问：

```bash
ssh -f -N -L 8090:127.0.0.1:8090 board1
curl -s http://127.0.0.1:8090/health
```

或者直接用仓库里的 [scripts/benchctl.sh](../scripts/benchctl.sh)，它会自动建隧道：

```bash
# 健康检查
./scripts/benchctl.sh health

# 默认全关（000）：CPU attention + CPU RoPE + 旧分片阈值；复用当前服务跑 3 次
./scripts/benchctl.sh run '{"runs":3,"reps":30,"min_len":256,"skip_restart":true}'

# 单独打开 attention NPU（100）
./scripts/benchctl.sh run '{"attn":1,"runs":3,"reps":30,"min_len":256,"skip_restart":false}'

# attention NPU + 2 核 KV-head 并行（110）
./scripts/benchctl.sh run '{"attn":1,"attnmc":1,"runs":3,"reps":30,"min_len":256,"skip_restart":false}'

# 单独打开 RoPE NPU（010，预期更慢）
./scripts/benchctl.sh run '{"rope":1,"runs":3,"reps":30,"min_len":256,"skip_restart":false}'

# 单独打开 qkv/o_proj 三核分片（001）
./scripts/benchctl.sh run '{"shard":1,"runs":3,"reps":30,"min_len":256,"skip_restart":false}'

# 单独打开 QKV+bias+RoPE 的 RKNN 编译子图（0001）
./scripts/benchctl.sh run '{"qkvrope":1,"runs":3,"reps":30,"min_len":256,"skip_restart":false}'

# 长上下文 + 组合（attention NPU + 三核分片）
./scripts/benchctl.sh run '{"attn":1,"shard":1,"runs":3,"reps":60,"min_len":768,"skip_restart":false}'

# 随机采样（temperature=0.7, top_k=50, seed=42）
./scripts/benchctl.sh run '{"temperature":0.7,"top_k":50,"top_p":1.0,"seed":42,"runs":1,"reps":30,"skip_restart":true}'

# 兼容旧字段：mode=cpu|npu 等价于 rope=0|1
./scripts/benchctl.sh run '{"mode":"npu","runs":3,"reps":30,"skip_restart":false}'

# 查询状态（省略 job 返回最近一个），返回 decode_median_ms / 分阶段 / log_tail
./scripts/benchctl.sh status <job_id>
```

同一时间只允许一个 job（再提交返回 409）。服务端是独立进程，不会因为
`serve_worker` 重启而被杀。API 日志在 chroot 的 `/dev/shm/baseline_api.log`。

## 控制变量清单

- 同一个 `rk3588_engine.so`（脚本会打印 md5）；
- 同一个模型目录和切分；
- 只用 `run_baseline.sh` 生成的 prompt，不要换文本；
- 跑之前确认没有其他 HTTP/chat 请求；
- 优化开关 `ATTN/ROPE/SHARD/QKVROPE` 默认全关，对比时只改其中一个；
- 采样参数 `TEMP/TOPK/TOPP/SEED` 在对比中保持不变（默认 `0/0/1.0/-1` 贪心）；
- `QKVROPE=1` 开启前确认两块板都已有各自层范围的 `.rknn` 文件；
- 板温/频率不完全可以控，所以至少 3 次取中位数；
- CPU attention 是多线程的，受板上其他负载影响，单跑波动可达 ±25 ms；
  **不要用单次结果下结论**，至少 3 次看中位数；
- 不要同时跑 probe 或其他 NPU 程序。

# 06 · 性能实测

本文记录当前实现的实测数据与由此得出的结论。数字是特定时间点的观测值，不是 SLA；跑间波动约 ±20ms/token。

## 1. 环境与方法

- 模型：Qwen2.5-3B-Instruct（36 层，16 attention heads / 2 KV heads，head_dim 128），另有 1.5B 对照。
- 硬件：两块 RK3588，board1 承载 head + tail + Ray 头节点，board2 承载 stage。
- 切分：head `[0,4)` / stage `[4,24)` / tail `[24,36)`。
- 拓扑：Ray centralized，板间 TCP。
- 指标：decode 每 token 中位数；prefill 单次总耗时；分阶段用 `RKLLM_PROFILE=1` 和 actor 侧 compute / wall 计时。
- 端到端数据来自多轮重复取中位数，跑间波动 ±20ms。

## 2. 端到端

| 模型 | prefill | decode | 备注 |
|---|---|---|---|
| Qwen2.5-3B | 36 token ≈ 10.6s | ≈ 410–425 ms/token（2.3–2.4 tok/s） | 双板，当前默认 |
| Qwen2-1.5B | 30 token ≈ 5.1s | ≈ 262 ms/token（3.8 tok/s） | 双板，切分 `[0,4)/[4,12)/[12,28)` |

3B 一次请求的分段累计计算耗时（24 token 生成）：

| 段 | 累计 |
|---|---|
| head（4 层 + embedding） | 2.1s |
| stage（20 层） | 10.4s |
| tail（12 层 + norm + lm_head） | 7.8s |

stage 所在的 board2 是计算主力；head/tail 所在的 board1 还要承担 Ray 头节点和更大的内存压力。

## 3. decode 分阶段

| 阶段 | head 4 层 | tail 12 层 | stage 20 层 | 每层 |
|---|---|---|---|---|
| RoPE | 0.020 ms | 0.070 ms | 0.120 ms | 5–6 µs |
| Attention | 1.18 ms | 3.29 ms | 6.59 ms | ≈ 0.3 ms |

- 36 层 RoPE 合计约 **0.21 ms/token**，占 425ms 的 **0.05%**。
- Attention 随上下文长度线性增长；短上下文（几十 token）时可忽略，接近 1000 token 时会到每层 2–3ms。
- 其余主要时间在 NPU 线性层：qkv、o_proj、gate_up、down_proj、lm_head。

## 4. RoPE：为什么没上向量化

微基准（热数据，20 万次迭代，3B 的 16+2 头 × 128）：

| 实现 | µs/token | 相对 |
|---|---|---|
| 标量（GCC 自动向量化） | 23.8 | 1.00× |
| 手写 NEON | 22.7 | 1.05× |

- `-O3 -ffast-math` 下 GCC 已经自动向量化，手写 NEON 端到端无差异，改动已回退。
- 端到端对比：基线 425.0 ms/token，NEON 版 424.1 ms/token，差异在噪声内。

结论：RoPE 不值得单独优化。

## 5. NPU 调用开销

| 项 | 数值 |
|---|---|
| 单次 `rknn_matmul_run` 固定开销 | 39.5–50.7 µs（M=1, K=64, N=32, 2000 次平均） |
| 每层一次 NPU 调用（36 次/token） | ≥ 1.4 ms/token |
| 逐 head 旋转矩阵（648 次/token） | ≈ 26 ms/token |
| f16 matmul | 建图失败（-5），当前只有 INT8 / INT4 可用 |

由此得到两条设计约束：

1. 小算子不要搬 NPU。RoPE、attention、softmax 的 CPU 成本低于一次 NPU 调用的固定开销。
2. 能融合的线性层尽量融合（qkv 融合、gate/up 融合），减少调用次数。

## 6. 采样开销

tail 在板内完成 softmax / top-k / top-p，logits 不跨板。

| 策略 | 额外开销 |
|---|---|
| greedy（`temperature=0`） | 基准（约 411 ms/token） |
| 纯 temperature（`top_k=0`, `top_p=1`） | 与贪心同速（约 405–415 ms/token），O(n) 累积采样，不排序 |
| 有限 `top_k`（如 50） | +3–7 ms/token，partial_sort |
| `top_p<1` 且不设 `top_k` | +40 ms/token，全词表排序（约 468–473 ms/token） |

建议：需要 top-p 时同时给 `top_k`，把排序限制在候选集内。

## 7. 内存与切分的影响

- 3B 的 `down_proj` K=11008 超过 `rknn_matmul` 上限 10240，走 SplitK；这会增加一次额外调用和累加，但不可避免。
- board1 的 embedding + lm_head 各约 622MB，加上 Ray 头节点，运行期可用内存只剩约 1.4GB。
- `max_position` 直接决定 KV 占用；默认 16384，内存紧时优先调小。
- board1 上行 100M，但每 token hidden 只有 2048×2B ≈ 4KB，传输约 0.3ms，不是瓶颈。

## 8. 结论清单

- NPU 只做线性层，CPU 做其余算子；这是当前硬件下的最优分工。
- NPU 的瓶颈是固定调用开销和大矩阵吞吐，不是算力峰值。
- RoPE 不是瓶颈；NEON、上 NPU 都没有收益。
- 3B 的 decode 约 410–425 ms/token，prefill 远慢于 decode（36 token ≈ 10.6s），首 token 延迟主要由 prefill 决定。
- 采样默认走贪心；需要随机性时优先用纯 temperature 或有限 top-k，避免全词表排序。
- `M=1` 是根本限制：批量、continuous batching 在当前硬件上没有吞吐收益。

## 9. 复现

固定变量、可重复的 decode 基线（固定 prompt、3 次中位数、CPU/NPU 切换、远程 API）
见 [08-baseline.md](08-baseline.md)。

```bash
# 板端 / PC：引擎侧分阶段计时
RKLLM_PROFILE=1 ./qwen2_demo <model_dir> <token ids...>

# 板端：单次 matmul 固定开销
./probe_matmul_w8

# 逐 token / 分阶段（服务已启动）
/opt/ray-venv/bin/python ray_runtime/bench_pipeline.py ...

# 多用户多轮并发（HTTP）
/opt/ray-venv/bin/python ray_runtime/bench_concurrency.py \
  --users 1,2,4,8 --turns 3 --max-tokens 16 --mode session
```

`bench_concurrency.py` 的请求会串行进入 Ray actor，测的是排队与 KV 切换代价，不是并行加速。

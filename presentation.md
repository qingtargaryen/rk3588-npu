# 计算位置

RMSNorm(CPU)
  → qkv 矩阵(NPU 1核)
  → bias + RoPE(CPU) → 写 KV cache(CPU)
  → QKᵀ / softmax / score@V(CPU 多线程)
  → o_proj 矩阵(NPU 1核)
  → 残差 + RMSNorm(CPU)
  → gate_up 矩阵(NPU 3核)
  → SiLU × up(CPU)
  → down_proj 矩阵(NPU 3核)
  → 残差(CPU)
最后一层：final RMSNorm(CPU) → lm_head(NPU 3核) → 采样(CPU)

为什么这样分
- 大矩阵（1024×1024 以上）放 NPU：3 核并行 + 高吞吐，是 3B 能跑起来的关键；
- 小向量/逐元素运算放 CPU：NPU 每次调用有固定开销，attention 在 decode 时是 [1,128]×[seq,128] 的小矩阵，还要处理 KV 非对齐长度，NEON 反而更快；
- 代价：attention 开销随上下文长度线性增长（现在 60 token 时几乎可忽略，1000 token 时会到每层 2–3 ms）。

一句话版本：NPU 只做线性层（qkv、o_proj、gate_up、down_proj、lm_head），其余全部在 CPU。

# 性能实验开关（默认全关，用环境变量分别打开）

| 开关 | 默认 | 打开后 | 实测 |
|---|---|---|---|
| `RKLLM_ATTN_NPU=1` | 0（CPU attention） | decode attention 的 QKᵀ/score@V 走 NPU（native KV） | 978 token decode 513.4 → 465.3 ms/token |
| `RKLLM_ROPE_NPU=1` | 0（CPU RoPE） | decode RoPE 走 NPU（实验） | 更慢：+16.5 ms/token，不建议 |
| `RKLLM_NPU_SHARD_QKV_OPROJ=1` | 0（阈值 4096，qkv/o_proj 单核） | 阈值降到 2048，qkv/o_proj 走 NPU 三核 | qkv 1.00 → 0.86 ms，o_proj 0.85 → 0.74 ms（每层） |

`ray_common.py` 会把所有 `RKLLM_*` 环境变量透传给 Ray actor；基线脚本 `tmp/run_baseline.sh` 用 `ATTN=1` / `ROPE=1` / `SHARD=1` 分别对应上面三个开关。

# RoPE向量化

Qwen2.5-3B，36 层，16+2 头，head_dim 128，decode，单位 ms/token。

端到端（中位数，跑间波动 ±20 ms）：

| 版本 | ms/token |
|---|---|
| 基线 | 425.0 |
| NEON RoPE | 424.1 |

分阶段（decode 中位数）：

| 阶段 | head 4 层 | tail 12 层 | stage 20 层 | 每层 |
|---|---|---|---|---|
| RoPE 基线 | 0.020 | 0.070 | 0.120 | 5–6 µs |
| RoPE NEON | 0.020 | 0.070 | 0.120 | 5–6 µs |
| Attention | 1.18 | 3.29 | 6.59 | ~0.3 ms |

36 层 RoPE 合计 0.21 ms/token，占 425 ms 的 0.05%。

微基准（热数据，20 万次迭代，3B 形状 16+2 头 × 128）：

| 实现 | µs/token | 相对 |
|---|---|---|
| 标量（GCC 自动向量化） | 23.8 | 1.00× |
| 手写 NEON | 22.7 | 1.05× |

NEON 节省 ~1.1 µs/token（端到端 425 ms 的 0.0003%），端到端差异在 ±20 ms 噪声内。

NPU 实测：

| 项 | 数值 |
|---|---|
| 单次 rknn_matmul_run 固定开销 | 39.5–50.7 µs |
| 每层一次 NPU 调用（36 次/token） | ≥1.4 ms/token |
| 逐 head 旋转矩阵（648 次/token） | ≈26 ms/token |
| f16 matmul | 建图失败 -5，仅 INT8/INT4 |
# 计算位置（最优配置：qkv/o_proj 三核 + attention 双核 + RoPE CPU + W8 量化）

RMSNorm(CPU)
  → [CPU 输入量化 FP16→INT8] → qkv 矩阵(NPU 3核，INT8×INT8→INT32) → [CPU 反量化 INT32→FP16]
  → bias + RoPE(CPU)
  → 写 KV cache(CPU)
  → QKᵀ / score@V(NPU 2核，按 KV head 分 core0/core1)
  → softmax(CPU)
  → [CPU 输入量化 FP16→INT8] → o_proj 矩阵(NPU 3核，INT8×INT8→INT32) → [CPU 反量化 INT32→FP16]
  → 残差 + RMSNorm(CPU)
  → [CPU 输入量化 FP16→INT8] → gate_up 矩阵(NPU 3核，INT8×INT8→INT32) → [CPU 反量化 INT32→FP16]
  → SiLU × up(CPU)
  → [CPU 输入量化 FP16→INT8] → down_proj 矩阵(NPU 3核，SplitK，INT8×INT8→INT32) → [CPU 反量化 INT32→FP16]
  → 残差(CPU)
最后一层：final RMSNorm(CPU) → [CPU 输入量化] → lm_head(NPU 3核，INT8×INT8→INT32，argmax 快路径) → 采样(CPU)

W8 量化的计算过程
- 加载时（每层每线性层一次）：FP16 权重 [K,N] → 按输出列求 max_abs → scale = max_abs/127 → clamp(round(w/scale), -127..127) 存 INT8，同时保存每列 FP32 scales_[N]；INT8 权重转 native layout 常驻 NPU B buffer（权重内存/带宽减半）；
- 前向时（每个线性层每次调用）：
  1. CPU：输入激活 FP16 [K] 按行求 max_abs → input_scale = max_abs/127 → 量化成 INT8 写入 NPU A buffer；
  2. NPU：rknn_matmul 做 INT8×INT8→INT32（三核分片：N 维切 3 片分别绑 core0/1/2；down_proj 因 K=11008>10240 先按 K 拆成 5504+5504 再分片）；
  3. CPU：out_f16[n] = int32[n] × input_scale × scales_[n]（Hadamard 模式再除以 block 大小）；
- lm_head：不完整反量化 151936 维 logits，直接在 int32 结果上比较 raw[n] × scales_[n] 找 argmax（`forward_argmax`）；
- 可选：`RKLLM_A8W8_NEON_QUANT=1` 加速 CPU 输入量化；`RKLLM_A8W8_HADAMARD=1` 对权重/激活做随机符号+FWHT 平滑改善精度（额外 CPU 开销）。

为什么这样分
- 大矩阵（1024×1024 以上）放 NPU：三核分片并行 + 高吞吐，是 3B 能跑起来的关键；qkv/o_proj 也通过 `SHARD=1`（阈值 2048）走三核；
- 小向量/逐元素运算放 CPU：NPU 每次调用有固定开销（40–50 µs），RMSNorm、bias、RoPE、SiLU×up、残差、采样都在 CPU；
- decode attention 的 QKᵀ/score@V 放 NPU，按 2 个 KV head 分到 core0/core1 两核并行（native-layout KV），softmax 仍在 CPU；
- RoPE 在 CPU 每层仅 5–6 µs（占 0.05%），上 NPU 反而慢（实测 +16.5 ms/token），保持 CPU；
- 线性层 W8：权重/激活 INT8，权重量化在加载时一次完成，前向只做输入量化+反量化；权重内存减半，decode 提速约 22–28%（按 scope）。

一句话版本：NPU 做 W8 量化线性层（qkv、o_proj、gate_up、down_proj、lm_head，三核分片）+ decode attention（双核）；其余全部在 CPU。

# 性能实验开关（默认全关，用环境变量分别打开）

| 开关 | 默认 | 打开后 | 实测 |
|---|---|---|---|
| `RKLLM_ATTN_NPU=1` | 0（CPU attention） | decode attention 的 QKᵀ/score@V 走 NPU（native KV） | 978 token decode 513.4 → 465.3 ms/token |
| `RKLLM_ATTN_NPU_MULTICORE=1` | 0（单核 NPU attention） | 2 个 KV head 分到 NPU core0/core1 两线程并行 | 单层 1024 token：945 → 651 µs（1.45×）；端到端 498 token：371.6 → 361.2 ms/token（-2.8%） |
| `RKLLM_ROPE_NPU=1` | 0（CPU RoPE） | decode RoPE 走 NPU（实验） | 更慢：+16.5 ms/token，不建议 |
| `RKLLM_NPU_SHARD_QKV_OPROJ=1` | 0（阈值 4096，qkv/o_proj 单核） | 阈值降到 2048，qkv/o_proj 走 NPU 三核 | qkv 1.00 → 0.86 ms，o_proj 0.85 → 0.74 ms（每层） |
| `RKLLM_NPU_WEIGHT_DTYPE=int8` | 0（FP16 线性层） | 线性层 A8W8 量化，范围由 `RKLLM_NPU_INT8_SCOPE` 控制（`gate_up` 默认 / `mlp` / `all` 等） | 498 token decode：337.2 → 261.5 ms（mlp）/ 242.6 ms（all）；权重内存约减半 |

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
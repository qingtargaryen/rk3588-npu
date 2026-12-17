# 10 · RoPE 上 NPU 的实验记录

本文记录把 decode RoPE 搬到 RK3588 NPU 的实现与实测。
**结论：不划算，代码保留但默认关闭（`RKLLM_ROPE_NPU=1` 才启用）。**

## 1. 结论

| 配置（双板 3B，978 token prompt） | decode | 相对 |
|---|---:|---:|
| attention native NPU + **CPU RoPE** | **465.3 ms/token** | 1.00× |
| attention native NPU + **NPU RoPE** | 481.8 ms/token | 0.966×（慢 16.5 ms） |

actor 内 tail 的 RoPE：CPU 约 **0.09 ms / 12 层**（~7.5 µs/层），
NPU 约 **2.26 ms / 12 层**（~188 µs/层），慢约 **25×**。

## 2. 实现方式

RoPE 写成行向量乘旋转矩阵：

```text
q_rot = q · R_m
```

`R_m` 是 `[head_dim, head_dim]` 的分块旋转矩阵，对每个 `i < head_dim/2`：

```text
R[i, i]        =  cos_i
R[i, i+half]   =  sin_i
R[i+half, i]   = -sin_i
R[i+half,i+half]=  cos_i
```

正好等价于 CPU 的：

```text
v[i]      = v0*cos - v1*sin
v[i+half] = v0*sin + v1*cos
```

实现（[op_rope_npu.h](../core/include/ops/op_rope_npu.h)、
[op_rope_npu.cpp](../targets/rk3588/src/ops/op_rope_npu.cpp)）：

- 一个 matmul context：`M = n_heads`，`K = N = head_dim`，`B_layout = 1`（native）；
- `R_m` 只与位置有关，同一 token 的所有层共享；位置变化时才重建并 memcpy 到 B；
- 每次 run 前重绑 B（其他 context 可能改写绑定）；
- Q 和 K 各一次 run：A 分别是 `[n_heads, head_dim]` 和补零到 `n_heads` 行的 K；
- 结果写回 f32 的 q/k；
- 默认关闭，`RKLLM_ROPE_NPU=1` 才启用；失败回落 CPU `apply_rope_cached`。

数值对齐（`probe --check-rope`）：

| 项 | 值 |
|---|---|
| q max_abs / mean_abs | 6.97e-4 / 1.81e-4 |
| k max_abs / mean_abs | 7.36e-4 / 1.79e-4 |
| forward（2 matmul + 转换） | **150.5 µs** |

误差来自 R、A、C 都是 FP16；CPU 路径是 FP32。

## 3. 为什么不划算

### 3.1 CPU 路径：只有 1296 次乘加，5–6 µs/层

CPU 侧 RoPE 就是一个逐元素的二维旋转循环（[core/src/model/qwen2_model.cpp](../core/src/model/qwen2_model.cpp)）：

```cpp
static void apply_rope_cached_one(float* v, int head_dim,
                                  const float* cos_row,
                                  const float* sin_row) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float cos_a = cos_row[i];
        const float sin_a = sin_row[i];
        const float v0 = v[i];
        const float v1 = v[i + half];
        v[i]        = v0 * cos_a - v1 * sin_a;
        v[i + half] = v0 * sin_a + v1 * cos_a;
    }
}
```

对 3B（16 q heads + 2 kv heads，head_dim=128）每个 token 每层要做
`(16+2) × 64 = 1152` 组乘加（约 4600 次浮点运算），全部在 L1/L2 里的连续 float 数组上顺序访问，
`-O3 -ffast-math` 下 GCC 已自动向量化，实测 5–6 µs/层，36 层合计 **~0.21 ms/token**
（占 425 ms 的 0.05%）。注意它还是直接操作 `S.q` / `S.k` 的 FP32 数据，没有格式转换。

### 3.2 NPU 路径：每层多出 2 次 matmul 调用 + 一堆搬运

调用点在 `execute_loaded_layers`（以及单进程的 `forward_internal`）：

```cpp
if (seq == 1 && rope_npu_) {
    rope_done = rope_npu_->forward(
        S.q.data(), S.k.data(), cos_row, sin_row, abs_pos,
        c.num_attention_heads, c.num_kv_heads, c.head_dim);
}
if (!rope_done) {
    apply_rope_cached(...);   // 失败或未启用时回落 CPU
}
```

`NpuRopeDecode::forward`（[targets/rk3588/src/ops/op_rope_npu.cpp](../targets/rk3588/src/ops/op_rope_npu.cpp)）
把旋转写成 `q_rot = q · R_m`，每层每 token 实际执行：

```cpp
// 1) 每层都要重绑 B（注释：其他 context 可能改写当前 B 绑定）
if (rknn_matmul_set_io_mem(ctx_, B, &attr.B) < 0) { ... }

// 2) Q：FP32 -> FP16 写入 A，调一次 rknn_matmul_run，再把 C 转回 FP32
q16_.resize((size_t)n_heads * head_dim);
for (size_t i = 0; i < q16_.size(); ++i) q16_[i] = f32_to_f16(q[i]);
std::memcpy(A->virt_addr, q16_.data(), q16_.size() * sizeof(uint16_t));
if (rknn_matmul_run(ctx_) < 0) { ... }
for (size_t i = 0; i < q16_.size(); ++i) q[i] = f16_to_f32(C[i]);

// 3) K：只有 n_kv_heads=2 行有效，但要按 M=n_heads=16 补零后整块拷进 A，再调一次 run
k16_.assign((size_t)n_heads * head_dim, 0);
for (size_t i = 0; i < (size_t)n_kv_heads * head_dim; ++i) k16_[i] = f32_to_f16(k[i]);
std::memcpy(A->virt_addr, k16_.data(), k16_.size() * sizeof(uint16_t));
if (rknn_matmul_run(ctx_) < 0) { ... }
```

可以看到每层固定开销的来源：

- **2 次 `rknn_matmul_run`**（Q 一次、K 一次；单次固定开销实测 40–50 µs）；
- 每次调用前都有 `f32_to_f16` 转换、`memcpy` 到 `A`、`rknn_matmul_set_io_mem(ctx_, B)`、从 `C` 转回 FP32；
- K 只有 2 行却按 16 行（`M = n_heads`）计算，多算了 14 行零；
- 矩阵只有 `M=16, K=128, N=128`，NPU 的吞吐优势无从发挥，延迟全部由固定 launch/搬运决定；
- `R_m` 重建虽然只在位置变化时做一次（同一 token 的所有层共享），但 `B` 的 `set_io_mem` 每层都要重绑；
- 全部中间量是 FP16，带来 FP16 精度损失（q max_abs ≈ 7e-4，见上表），CPU 路径是 FP32。

### 3.3 量级对比

- CPU RoPE 每层只要 **5–6 µs**，36 层合计 **~0.21 ms/token**（占 425 ms 的 0.05%）；
- 单次 `rknn_matmul_run` 固定开销 **40–50 µs**；每层至少 2 次调用；
- 36 层 × 2 次 × ~45 µs ≈ **3.2 ms/token**，加上转换/绑定/actor 开销，实测 **~16 ms/token**
  （actor 内 tail 12 层 RoPE 从 CPU 0.09 ms 变成 NPU 2.26 ms，约 188 µs/层，慢 ~25×）；
- native layout 只解决了 `set_io_mem(B)` 的 O(K·N) 问题，**解决不了启动开销**；
- 结论：RoPE 这种 128×128 小矩阵、纯逐元素旋转的操作，在 RK3588 上 CPU 才是最优执行位置；
  瓶颈是 NPU 每次调用的固定开销，不是算力，所以换更大模型这项结论也不会变。

## 4. 什么情况下值得重做

- 把 RoPE 融合进已有 NPU 算子（QKV 投影 epilogue、attention 前处理）；
  当前 `rknn_matmul` 没有 epilogue，做不了；
- 或改走整图编译（RKNN / RKLLM），把 RoPE 放进图里，摊薄 launch 开销（见 4.1）；
- 单独的 RoPE matmul 不会赢，即使换更大模型也一样，因为瓶颈是固定开销而不是算力。

### 4.1 备选方案：整图编译（RKNN / RKLLM）

现在的执行方式是 **逐算子动态调用**：C++ 里每层手动调 `rknn_matmul_run`（qkv、
o_proj、gate_up、down…），算子之间在 CPU 上做 bias、RoPE、SiLU、残差、KV 写入。
每次 `rknn_matmul_run` 有 40–50 µs 固定开销，数据还要在 CPU/NPU 之间搬一轮。

整图编译是另一条路径：

1. 用 PyTorch / ONNX 把一段计算图描述出来（一整层 Transformer，或
   QKV+bias+RoPE、gate_up+SiLU 之类的子图）；
2. 离线用 **RKNN-Toolkit2**（或 Rockchip 官方 **RKLLM / rknn-llm**）编译成
   `.rknn` / `.rkllm` 文件，工具链负责图切分、算子融合，以及可选的量化；
3. 运行时调一次 `rknn_run` / `rkllm_run`，由驱动按图连续执行，中间张量尽量留在
   NPU 内存，减少逐算子 launch 和 CPU↔NPU 拷贝。

关于量化：**整图编译不一定必须量化**，取决于路线——

- RKNN-Toolkit2 编译 `.rknn`：可以设置不量化（FP16/浮点图），也可以做 INT8/低比特
  量化；后者需要准备校准数据集并验证精度。RK3588 NPU 本身支持 FP16 matmul
  （本项目的 attention NPU 用的就是 `RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16`，见
  `op_attention_npu.cpp`）。
- RKLLM 编译 `.rkllm`：工具链面向低比特 LLM 部署，转换时需要选量化 dtype
  （如 w4a16 / w8a16），基本可以认为这条路必须量化。
- 现有线性层默认走 `NpuLinearW8`（INT8，加载权重时在线量化、输入逐行量化），
  也是因为这些大矩阵在 INT8 下更快/更省内存。
- 子图原型（路线 B）可以先试不量化 FP16，确认算子是否全部上 NPU、性能如何，
  再决定是否需要量化；量化后必须补数值对齐验证（greedy 输出与 FP16 基线对比）。

如果编译工具能把 RoPE、bias、SiLU、残差等小算子融合进相邻 NPU 算子，或者至少把
一层内多次 host 调用合成一次图执行，之前“每层 2 次 ropematmul × 40–50 µs × 36 层”
的固定开销就能被摊薄，这是这条路线对本项目的潜在收益。

两条验证路线：

| 路线 | 做法 | 能回答的问题 |
|---|---|---|
| A. RKLLM 整模型基准 | 用 `rknn-llm` 把 Qwen2.5-3B 转成 `.rkllm`（支持 w4a16/w8a16 等量化），用 `rkllm_server_demo` 测 decode tok/s | 整图路线在本机上能达到的性能上限，作为自研引擎的对照 |
| B. RKNN-Toolkit2 子图原型 | 只挑一小块（如 gate_up+SiLU 或 QKV+bias+RoPE），按 decode 的 `M=1` 形状导出 ONNX，编译成 `.rknn`，写小 probe 对比“现有 rknn_matmul+CPU”与“编译子图 rknn_run”的耗时 | 融合到底有没有价值、哪个子图值得替换 |

约束 / 为什么不直接走：

- **动态形状与 KV**：decode 是 `seq=1`、prefill 是 `seq=498`，KV Cache 随上下文
  增长且要跨请求复用/快照；静态图需要固定 shape 或分档，外部动态 KV 指针不好表达；
- **算子覆盖**：RKNN Toolkit2 对 MatMul/Add/Mul/SiLU 支持较好，但 RMSNorm、RoPE、
  GQA attention、softmax、动态 mask 不一定都能高效上 NPU，可能回落 CPU 或需要拆成
  很多小算子；`rknn_custom_op` 可注册自定义算子，但需要逐个验证是否真上 NPU；
- **模型/分区部署**：现在一份 `Qwen2Model` 支持 1.5B/3B、任意 `PartitionConfig`
  层区间、双板 head/stage/tail 切分；整图方案要为每个模型、每种切分/上下文档位
  分别编译产物，且 `.rkllm` 是整模型运行时，不直接支持按层跨板拆分；
- **收益不确定**：`M=1` decode 大头是权重读取（内存带宽受限），40–50 µs 的调用
  开销累积只有几 ms，整图融合主要省小算子/转换开销，未必能解决最大瓶颈；
- **不是“给 rknn_matmul 加 epilogue”**：`rknn_matmul` 是闭源固定 API，无法扩展；
  整图编译是唯一能获得类似融合能力的正规路径，但属于换框架级别的工作。

结论：当前定位（`docs/07-roadmap.md`：保留现有 C++ NPU 内核，只做外围重构）下，
整图编译作为备选调研项保留，不在主线上实现；若要做，先走路线 A 拿对照数据，
再决定是否投入路线 B 的某个子图原型。

## 5. 代码与开关

| 文件 | 内容 |
|---|---|
| [op_rope_npu.h](../core/include/ops/op_rope_npu.h) | `IRopeDecodeNpu` 接口 |
| [op_rope_npu.cpp](../targets/rk3588/src/ops/op_rope_npu.cpp) | RK3588 实现 |
| [op_rope_npu.cpp (PC)](../targets/pc/src/ops/op_rope_npu.cpp) | PC stub |
| [qwen2_model.cpp](../core/src/model/qwen2_model.cpp) | decode RoPE 调用与 CPU 兜底 |
| [ray_common.py](../ray_runtime/rr/common/ray_common.py) | 环境变量透传给 Ray actor |

| 变量 | 默认 | 说明 |
|---|---|---|
| `RKLLM_ROPE_NPU` | off | `1/on/npu/true` 才启用 |

## 6. 复现

```bash
# 探针：数值 + 单层耗时
./probe_attention_npu --check-rope

# 多板：构建 rk3588_engine.so 并部署，重启 serve_worker：
RKLLM_ATTN_NPU=1 RKLLM_ROPE_NPU=1 RKLLM_PROFILE=1 ./start_ray.sh Qwen2.5-3B
# 跑 978 token prompt，对比 decode 和 profile 里的 rope=
```

相关：attention 上的 NPU 实验见 [08-attention-npu-experiment.md](08-attention-npu-experiment.md)，
其实现说明见 [09-attention-npu-implementation.md](09-attention-npu-implementation.md)。

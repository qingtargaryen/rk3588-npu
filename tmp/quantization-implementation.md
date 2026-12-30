# 量化实现方案（按代码函数走读）

> 2026-12-24 整理。核心实现：[targets/rk3588/src/backend/npu_linear_w8.cpp](../targets/rk3588/src/backend/npu_linear_w8.cpp)（521 行）、[npu_linear_w8.h](../targets/rk3588/include/backend/npu_linear_w8.h)、[op_linear.cpp](../targets/rk3588/src/ops/op_linear.cpp)、[sharded_npu_linear.cpp](../targets/rk3588/src/backend/sharded_npu_linear.cpp)。

---

## 0. 相关代码文件

| 文件 | 作用 |
|---|---|
| [npu_linear_w8.h](../targets/rk3588/include/backend/npu_linear_w8.h) / [npu_linear_w8.cpp](../targets/rk3588/src/backend/npu_linear_w8.cpp) | `NpuLinearW8`：A8W8 权重/激活量化、matmul、反量化、argmax |
| [op_linear.cpp](../targets/rk3588/src/ops/op_linear.cpp) | 量化开关/scope/按层过滤、`AutoNpuLinear` 规划、`SplitKNpuLinear`、失败回退 |
| [sharded_npu_linear.cpp](../targets/rk3588/src/backend/sharded_npu_linear.cpp) | 三核分片 + W8 分片（`allow_a8w8` / `NpuLinearW8` shards + core mask） |
| [npu_linear.cpp](../targets/rk3588/src/backend/npu_linear.cpp) | FP16 `rknn_matmul` 线性层（W8 fallback 路径） |
| [qwen2_model.cpp](../core/src/model/qwen2_model.cpp) | 加载权重时调用 `init_linear` / 融合线性层，传入 `role`/`layer_idx` |
| [probe_matmul_w8.cpp](../targets/rk3588/src/tools/probe_matmul_w8.cpp) | RKNN INT8/INT4 matmul 支持与固定开销探针 |
| [convert_qkv_rope_rknn.py](../scripts/convert_qkv_rope_rknn.py) | RKNN 子图转换脚本（FP16，不量化） |
| [ray_common.py](../ray_runtime/rr/common/ray_common.py) | `RKLLM_*` 环境变量透传给 Ray actor |
| [run_baseline.sh](run_baseline.sh) | 基线脚本的 `W8/W8_SCOPE/W8_LAYERS/A8W8_*` 开关 |

---

## 1. 总体：这个文件在做什么

`NpuLinearW8` 实现 `ILinearOp` 接口，负责线性层 `y[M,N] = x[M,K] · W[K,N]`：把 FP16 权重和输入都量化为 INT8，用 RKNN 的 `INT8×INT8→INT32` matmul，再在 CPU 上反量化回 FP16。只支持 `M == 1`（逐 token；prefill 默认 `linear_batch_rows()=1` 逐行调用也是 M=1）。

```cpp
class NpuLinearW8 : public ILinearOp {
    int K_ = 0;         // 原始输入宽度
    int K_matmul_ = 0;  // RKNN matmul 实际使用的 K（Hadamard 时可能 pad）
    int N_ = 0;
    bool use_hadamard_;
    int hadamard_block_;
    bool has_core_mask_;
    rknn_core_mask core_mask_;
    rknn_matmul_ctx ctx_;
    rknn_matmul_io_attr io_attr_;
    rknn_tensor_mem* A_mem_;  // int8 激活
    rknn_tensor_mem* B_mem_;  // int8 权重（native layout）
    rknn_tensor_mem* C_mem_;  // int32 输出
    int cur_M_, alloc_M_;
    std::vector<float> scales_;       // 权重每列一个 scale，长度 N
    std::vector<float> hadamard_buf_;
};
```

```text
加载时：FP16 权重 [K,N] → 按输出列量化 → INT8 权重 + scales_[N] → native layout 存 B_mem_

前向时：FP16 输入 [1,K] → 按行量化 → int8 写 A_mem_
        → rknn_matmul_run → C_mem_ (int32[N])
        → CPU: out_f16[n] = C[n] * input_scale * scales_[n] / divisor
```

---

## 1.1 `npu_linear_w8.cpp` 中“与量化直接相关”的代码索引

下面按文件行号列出所有**量化逻辑**所在位置（其余部分是 NPU context/缓冲区管理和线程/多核支持）：

| 行号 | 代码 | 在量化里的作用 |
|---:|---|---|
| [npu_linear_w8.h:35-39,51-52](../targets/rk3588/include/backend/npu_linear_w8.h) | `K_`/`K_matmul_`/`N_`、`use_hadamard_`、`hadamard_block_`、`scales_`、`hadamard_buf_` | 量化参数状态：原始/实际 K、Hadamard 开关与块大小、每列权重 scale、Hadamard 临时缓冲 |
| [43-58](../targets/rk3588/src/backend/npu_linear_w8.cpp#L43) | `env_flag_enabled` / `a8w8_neon_quant_enabled` / `a8w8_hadamard_enabled` | 读取 `RKLLM_A8W8_NEON_QUANT`、`RKLLM_A8W8_HADAMARD` 量化相关开关 |
| [63-78](../targets/rk3588/src/backend/npu_linear_w8.cpp#L63) | `a8w8_hadamard_block(K)` | 读取/校验 `RKLLM_A8W8_HADAMARD_BLOCK`（2 的幂且整除 K） |
| [80-84](../targets/rk3588/src/backend/npu_linear_w8.cpp#L80) | `next_power_of_two(v)` | Hadamard 模式未指定 block 时把 K pad 到 2 的幂 |
| [86-96](../targets/rk3588/src/backend/npu_linear_w8.cpp#L86) | `hadamard_sign(k,K,N)` | Hadamard 前的确定性随机 ±1 符号 |
| [98-136](../targets/rk3588/src/backend/npu_linear_w8.cpp#L98) | `fwht` / `fwht_matrix_k` | Fast Walsh-Hadamard Transform（向量/矩阵沿 K 维；aarch64 NEON） |
| [152-164](../targets/rk3588/src/backend/npu_linear_w8.cpp#L152) | `init()` 中 `use_hadamard_` 分支 | 决定 `K_matmul_` 与 `hadamard_block_` |
| [166-212](../targets/rk3588/src/backend/npu_linear_w8.cpp#L166) | `init()` 中权重分配 + 量化 | **核心：FP16 权重 → INT8 权重 + `scales_[N]`** |
| [168-195](../targets/rk3588/src/backend/npu_linear_w8.cpp#L168) | `init()` Hadamard 路径 | 权重乘符号 + FWHT → 按列量化 |
| [196-212](../targets/rk3588/src/backend/npu_linear_w8.cpp#L196) | `init()` 普通路径 | 按输出列求 `max_abs` → `scale=max_abs/127` → round/clamp 成 int8 |
| [214-222](../targets/rk3588/src/backend/npu_linear_w8.cpp#L214) | `init()` 中 `rknn_matmul_info` | `info.type = RKNN_INT8_MM_INT8_TO_INT32`（量化 matmul 类型） |
| [249-261](../targets/rk3588/src/backend/npu_linear_w8.cpp#L249) | `init()` 中 B 上传 | 把 int8 权重转 native layout 写入 `B_mem_`（量化权重常驻 NPU） |
| [326-384](../targets/rk3588/src/backend/npu_linear_w8.cpp#L326) | `quantize_input_row` | **核心：输入激活逐行对称 INT8 量化**，返回 `input_scale`；328–369 为 NEON 实现，372–383 为标量实现 |
| [386-399](../targets/rk3588/src/backend/npu_linear_w8.cpp#L386) | `quantize_float_row` | Hadamard 模式：对变换后的 FP32 激活量化 |
| [401-413](../targets/rk3588/src/backend/npu_linear_w8.cpp#L401) | `quantize_current_input` | 前向统一入口：普通走 `quantize_input_row`，Hadamard 走符号+FWHT+`quantize_float_row` |
| [415-437](../targets/rk3588/src/backend/npu_linear_w8.cpp#L415) | `scale_output_f16` | **核心：INT32 输出反量化** `raw * input_scale * scales_[n] / divisor` → FP16（NEON 4 路） |
| [439-459](../targets/rk3588/src/backend/npu_linear_w8.cpp#L439) | `forward()` | 串联：447–448 输入量化写 A → 449 `rknn_matmul_run` → 456–457 `scale_output_f16` |
| [461-496](../targets/rk3588/src/backend/npu_linear_w8.cpp#L461) | `forward_argmax()` | **lm_head 量化快路径**：在 `raw[i] * scales_[i]` 上直接 argmax（471–493），不恢复完整 FP16 logits |

**不是量化逻辑、只是公共基础设施**（重构时可抽公共基类）：

| 行号 | 代码 | 作用 |
|---:|---|---|
| [18-37](../targets/rk3588/src/backend/npu_linear_w8.cpp#L18) | `ensure_nofile_limit_w8` | 提高 fd 上限 |
| [275-324](../targets/rk3588/src/backend/npu_linear_w8.cpp#L275) | `rebuild_ac` / `bind_ac` / `ensure_ac` | A/C 显存懒分配、绑定 |
| [498-516](../targets/rk3588/src/backend/npu_linear_w8.cpp#L498) | `release_ac` / `destroy` | 资源释放 |
| [518-521](../targets/rk3588/src/backend/npu_linear_w8.cpp#L518) | `set_core_mask` | 三核分片绑核 |

> 注：`f16_order_key`（39 行）在 W8 里未被使用（是残留下来的死代码）。

---

## 2. 辅助函数（18–137 行）

| 函数 | 行号 | 作用 |
|---|---:|---|
| `ensure_nofile_limit_w8()` | 18 | 把进程 `RLIMIT_NOFILE` 软限制提到 4096，避免几十个 context 的 `rknn_create_mem` 打不开 fd |
| `env_flag_enabled()` | 43 | 判断环境变量是否 `1/true/on/TRUE/ON` |
| `a8w8_neon_quant_enabled()` | 51 | 读 `RKLLM_A8W8_NEON_QUANT` |
| `a8w8_hadamard_enabled()` | 55 | 读 `RKLLM_A8W8_HADAMARD` |
| `a8w8_hadamard_block(K)` | 63 | 读 `RKLLM_A8W8_HADAMARD_BLOCK`，要求是 2 的幂且整除 K；非法/未设返回 0（之后用 `next_power_of_two(K)`） |
| `next_power_of_two(v)` | 80 | 找 ≥v 的最小 2 的幂，用于 Hadamard 时 pad K |
| `hadamard_sign(k,K,N)` | 86 | 哈希确定性返回每个 `k` 的 ±1 符号，用于 Hadamard 前的随机符号翻转 |
| `fwht(data,n)` | 98 | 原地快速 Walsh-Hadamard 变换 |
| `fwht_matrix_k(data,K,N)` | 111 | 对 `[K,N]` 矩阵每一列沿 K 维做 FWHT（aarch64 有 NEON 4 路） |

---

## 3. `NpuLinearW8::init(K, N, weight_kn)`（139–273 行）

**加载阶段**：把 FP16 权重转 INT8 并上传 NPU。

### 3.1 参数检查（140–150）

```cpp
destroy();
ensure_nofile_limit_w8();
if (K <= 0 || N <= 0 || !weight_kn) return false;
if ((N % 32) != 0) { ... return false; }   // A8W8 要求 N 是 32 的倍数
```

`weight_kn` 是 `[K,N]` 行主序 FP16（`init_linear` 已把 PyTorch `[out,in]` 转置好）。

### 3.2 决定 K 和 Hadamard 参数（152–164）

```cpp
K_ = K; N_ = N;
use_hadamard_ = a8w8_hadamard_enabled();
if (use_hadamard_) {
    hadamard_block_ = a8w8_hadamard_block(K_);
    K_matmul_ = hadamard_block_ > 0 ? K_ : next_power_of_two(K_);
    if (hadamard_block_ == 0) hadamard_block_ = K_matmul_;
} else {
    K_matmul_ = K_;
}
```

不启用 Hadamard 时 `K_matmul_ == K`；启用时若 K 不是 2 的幂（如 down_proj 的 11008）会 pad 到 16384，除非用 `HADAMARD_BLOCK` 指定一个整除 K 的 2 的幂块（如 256）。

### 3.3 权重量化（166–212）

```cpp
std::vector<int8_t> weight_i8((size_t)K_matmul_ * N_);
scales_.assign(N_, 1.0f);          // 每个输出列 n 一个 FP32 scale
```

**普通路径（196–212）**：对每个输出列 `n`：

```cpp
for (int n = 0; n < N_; ++n) {
    float max_abs = 0;
    for (int k = 0; k < K_; ++k)
        max_abs = max(max_abs, fabs(f16_to_f32(weight_kn[k*N_ + n])));
    float scale = max_abs > 0 ? max_abs/127 : 1;
    scales_[n] = scale;
    float inv = 1/scale;
    for (int k = 0; k < K_; ++k) {
        int q = lrint(f16_to_f32(weight_kn[k*N_ + n]) * inv);
        weight_i8[k*N_ + n] = clamp(q, -127, 127);
    }
}
```

- 对称 INT8、per-column（每个输出通道一个 scale）；
- 权重存成 `[K,N]` row-major（`K` 是行，`N` 是列）。

**Hadamard 路径（168–195）**：先把 `weight_kn` 转 FP32、每个 `k` 乘 `hadamard_sign(k,K,N)`，按 `hadamard_block_` 做 FWHT；然后对变换后的 `[K_matmul_,N]` 按上面的方式按列量化（pad 行是 0）。

### 3.4 创建 RKNN matmul context（214–247）

```cpp
info.M = 1;
info.K = K_matmul_;
info.N = N_;
info.type = RKNN_INT8_MM_INT8_TO_INT32;   // INT8 × INT8 → INT32
info.B_layout = 1;                         // B native layout
info.AC_layout = 0;
rknn_matmul_create(&ctx_, &info, &io_attr_);

if (has_core_mask_) rknn_matmul_set_core_mask(ctx_, core_mask_);
```

`has_core_mask_/core_mask_` 供三核分片使用：`ShardedNpuLinear` 先 `set_core_mask(CORE_0/1/2)` 再 `init`，这里就会把 context 绑到对应 NPU 核。

### 3.5 上传权重到 B buffer（249–261）

```cpp
B_mem_ = rknn_create_mem(ctx_, io_attr_.B.size);
rknn_B_normal_layout_to_native_layout(weight_i8.data(), B_mem_->virt_addr,
                                      K_matmul_, N_, &info);
rknn_matmul_set_io_mem(ctx_, B_mem_, &io_attr_.B);
```

- 把 `[K,N]` row-major 的 int8 权重转成 NPU B 的 native layout 后写入 `B_mem_`；
- B 绑定一次即可；A/C 不在这里分配（懒分配见下）。

最后打印 `[NpuLinearA8W8] init K=... N=...`。

---

## 4. A/C 缓冲管理（275–324 行）

- **`rebuild_ac(M)`（275–298）**：只支持 `M==1`；`rknn_create_mem(ctx_, io_attr_.A.size)` 和 `C`，失败清理；`alloc_M_ = M`；调用 `bind_ac(M)`。
- **`bind_ac(M, quiet)`（300–314）**：调用 `rknn_matmul_set_io_mem` 把 `A_mem_`、`C_mem_` 绑到 context；`cur_M_ = M`。
- **`ensure_ac(M)`（316–324）**：
  ```cpp
  if (!A_mem_ || !C_mem_ || M > alloc_M_) return rebuild_ac(M);
  if (M != cur_M_) return bind_ac(M, true) || rebuild_ac(M);
  return true;
  ```
  首次 forward 才分配 A/C，之后复用。注释解释了原因：在 `init` 分配会让几百个线性 context 在加载阶段就持有几百个 dmabuf fd。

---

## 5. 输入量化（326–413 行）

### 5.1 `quantize_input_row(K, input_f16, input_i8)`（326–384）

输入一行 FP16 `[K]`，输出 int8 `[K]`，返回标量 `scale`。

- **NEON 路径（aarch64 且 `RKLLM_A8W8_NEON_QUANT=1`，328–369）**：
  1. 每 8 个 FP16（`float16x8_t`）转两个 `float32x4_t`，`vabsq_f32` + `vmaxq_f32` 求 `max_abs`；
  2. 尾部标量补齐；`scale = max_abs/127`；
  3. 再每 8 个乘 `inv`，`vcvtnq_s32_f32` 取整、clamp `[-127,127]`、`vmovn` 收窄成 int8 写回。
- **标量路径（372–383）**：两遍扫描，逻辑相同。

### 5.2 `quantize_float_row(K, input_f32, input_i8)`（386–399）

Hadamard 模式用：对已经变换过的 FP32 数组做同样的两遍量化，返回 scale。

### 5.3 `quantize_current_input(input_f16, input_i8)`（401–413）

前向实际调用：

```cpp
if (!use_hadamard_) return quantize_input_row(K_, input_f16, input_i8);
hadamard_buf_.assign(K_matmul_, 0.0f);        // 0 填充到 K_matmul_
for (k < K_) hadamard_buf_[k] = f16_to_f32(input_f16[k]) * hadamard_sign(k,K_,N_);
for (base = 0; base < K_matmul_; base += hadamard_block_)
    fwht(hadamard_buf_.data() + base, hadamard_block_);
return quantize_float_row(K_matmul_, hadamard_buf_.data(), input_i8);
```

激活也要乘同样的符号、做同样的 FWHT（与权重侧对应）。

---

## 6. `scale_output_f16(raw_int32, input_scale, M, out_f16)`（415–437 行）

NPU 输出 `C_mem_` 是 `int32_t[N]`，反量化公式：

```text
out_f16[n] = f32_to_f16(raw[n] * input_scale * scales_[n] / divisor)
```

- `divisor = use_hadamard_ ? hadamard_block_ : 1.0f`（FWHT 未归一化，要除块长度）；
- aarch64 下 NEON 4 路：`vcvtq_f32_s32(raw) → * scales_[n] → * (input_scale/divisor) → vcvt_f16_f32`；
- 尾部标量处理。

---

## 7. `forward(input_f16, M, output_f16)`（439–459 行）

```cpp
if (!ctx_ || ... || M != 1) return false;
if (!ensure_ac(M)) return false;

// 1) 输入量化，直接写进 A_mem_ 的 int8 缓冲
float input_scale = quantize_current_input(input_f16,
                        reinterpret_cast<int8_t*>(A_mem_->virt_addr));

// 2) NPU INT8 matmul：C_mem_ = A_int8 * B_int8 (INT32)
int ret = rknn_matmul_run(ctx_);
if (ret < 0) { release_ac(); return false; }

// 3) CPU 反量化到 FP16
scale_output_f16(reinterpret_cast<const int32_t*>(C_mem_->virt_addr),
                 input_scale, M, output_f16);
return true;
```

---

## 8. `forward_argmax(input_f16, M, argmax_id, argmax_value)`（461–496 行）

给 `lm_head` 用：不还原完整 `[1,V]`（V=151936）的 FP16 logits，直接在 int32 结果上找最大 token。

```cpp
ensure_ac(M);
float input_scale = quantize_current_input(input_f16, A_mem_ int8);
rknn_matmul_run(ctx_);
const int32_t* raw = C_mem_ 的 int32 数组;

// input_scale 是正常数，argmax(raw[n] * scales_[n]) 等价于 argmax(logit)
int best = 0;
float best_score = raw[0] * scales_[0];
for (i = 1..N-1) {
    float score = raw[i] * scales_[i];
    if (score > best_score) { best_score = score; best = i; }
}
*argmax_id = best;
if (argmax_value)
    *argmax_value = f32_to_f16(best_score * input_scale / divisor);
```

走 `lm_head_argmax_or_fallback()`：后端支持 `forward_argmax`（W8 支持）就直接快路径，否则回退完整的 `forward + argmax`。

---

## 9. `release_ac()` / `destroy()` / `set_core_mask()`（498–521 行）

- `release_ac()`（498）：只释放 A/C 缓冲并重置 `cur_M_/alloc_M_`，不动 B 和 context；
- `destroy()`（505）：`release_ac()` → 销毁 `B_mem_` → `rknn_matmul_destroy(ctx_)`，清空 `scales_`、`hadamard_buf_`、尺寸字段；
- `set_core_mask(mask)`（518）：记下 `core_mask_` 并置 `has_core_mask_=true`；`ShardedNpuLinear` 创建每个 shard 的 `NpuLinearW8` 时先调用它再 `init()`，从而把该 shard 绑到 core0/1/2 之一。

---

## 10. 在 `op_linear.cpp` 里怎么被选中和创建

```text
Qwen2Model::load()
  └─ init_linear() / init_fused_qkv_linear() / init_fused_gate_up_linear()
        ├─ load_tensor_f16(..., transpose=true)   // 权重变成 [K,N] FP16
        └─ make_linear(backend, layer_idx, role)
              └─ AutoNpuLinear::init(K, N, weight)
                    ├─ K > 10240 → SplitKNpuLinear（拆 K，每段仍 AutoNpuLinear）
                    ├─ selected == NPU_SHARDED：
                    │     ShardedNpuLinear::set_allow_a8w8(npu_int8_for_context(...))
                    │     每个 shard: NpuLinearW8 + set_core_mask(CORE_i) + init(...)
                    └─ NPU_SINGLE：
                          npu_int8_for_context(...) ? new NpuLinearW8() : new NpuLinear()
```

`npu_int8_for_context(K, N, layer_idx, role)` 决定某层是否走 W8：

- 总开关 `RKLLM_NPU_WEIGHT_DTYPE`：`int8/INT8/a8w8/A8W8/w8/W8` 打开；`w8a16` 打警告按不支持；未设置走 FP16；
- 范围 `RKLLM_NPU_INT8_SCOPE`（按 `role` 判断）：
  `gate_up`（默认，含 `gate/up`）、`qkv`、`o_proj`、`attn`(=qkv+o_proj)、`down`、`mlp`(=gate_up+down)、`attn_mlp`(=qkv+o_proj+gate_up+down)、`lm_head`、`all`、`off/none`；
- 按层 `RKLLM_NPU_INT8_LAYERS`（逗号分隔，支持 `all/none/off/单层/范围`；`layer_idx<0` 的 lm_head 默认允许）。

W8 能力限制/回退：

- `NpuLinearW8` 要求 `N % 32 == 0`、只支持 `M == 1`；
- `AutoNpuLinear` 里 W8 `init` 失败会打印 `W8 init failed ..., fallback FP16` 并换回 `NpuLinear`；
- `ShardedNpuLinear` 的 `n_align = use_a8w8 ? 32 : kNAlign`；每个 shard 独立量化自己那部分输出列；
- lm_head 在三核分片 + W8 下，三个 shard 各自 int32 argmax，主线程比较取全局最大。

---

## 11. 未实现/边界

- **INT4 线性层**：`probe_matmul_w8.cpp` 验证过 runtime 支持 INT4，但引擎没有 `NpuLinearW4`；
- **离线校准/分组量化**：无 GPTQ/AWQ/per-group scale；只有 per-column 权重对称 + per-row 激活对称 + 可选 Hadamard；
- **KV Cache 量化**：`KVCache` 仍是 FP16；
- **非线性层**：embedding/RMSNorm/RoPE/attention softmax/SiLU/残差/采样保持 FP32/FP16，不参与 W8；
- **RKNN 子图路线**：`convert_qkv_rope_rknn.py` 用 `do_quantization=False`（FP16 图），与 W8 独立；
- **M>1**：`NpuLinearW8` 仅支持 M=1；`RKLLM_LINEAR_BATCH>1` 时 W8 需回退/扩展。

---

## 12. 环境变量速查

| 变量 | 默认 | 说明 |
|---|---|---|
| `RKLLM_NPU_WEIGHT_DTYPE` | 未设置（FP16） | `int8/a8w8/w8` 开启 A8W8；`w8a16` 不支持 |
| `RKLLM_NPU_INT8_SCOPE` | `gate_up` | `gate_up/qkv/o_proj/attn/down/mlp/attn_mlp/lm_head/all/off` |
| `RKLLM_NPU_INT8_LAYERS` | 空（全部允许） | 按层过滤，如 `4-23`、`all`、`none` |
| `RKLLM_A8W8_NEON_QUANT` | off | `1` 使用 NEON 输入量化 |
| `RKLLM_A8W8_HADAMARD` | off | `1` 启用 Hadamard 平滑（权重+激活 FWHT） |
| `RKLLM_A8W8_HADAMARD_BLOCK` | 0（K pad 到 2 的幂） | Hadamard 块大小，2 的幂且整除 K |

`ray_common.py` 透传所有 `RKLLM_*` 给 Ray actor；`tmp/run_baseline.sh` 用 `W8=1 / W8_SCOPE=... / W8_LAYERS=... / A8W8_NEON=1 / A8W8_HADAMARD=1` 映射。

---

## 13. 一次 forward 的数据形状示例（K=2048,N=22016）

```text
输入 x_f16: [2048]
  → quantize_current_input
       max_abs = max|x|
       scale_i = max_abs/127
       A_mem_ (int8): [2048] = clamp(round(x/scale_i), -127, 127)
  → rknn_matmul_run (INT8×INT8→INT32)
       C_mem_ (int32): [22016] = A_int8 · B_int8
  → scale_output_f16
       out_f16[n] = f16(C[n] * scale_i * scales_[n] / divisor)
```

一句话：**`init` 量化权重并上传 B，`forward` 量化输入写 A、跑 matmul、反量化 C；`forward_argmax` 是 lm_head 专用省转换版本；`scales_/Hadamard/NEON/core mask` 分别服务于精度、速度和三核并行。**

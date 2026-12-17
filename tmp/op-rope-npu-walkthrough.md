# op_rope_npu.cpp 逐段详解

对应文件：[targets/rk3588/src/ops/op_rope_npu.cpp](../targets/rk3588/src/ops/op_rope_npu.cpp)

这份代码是「**把 RoPE 写成一次矩阵乘**」的最小实现：`q_rot = q · R_m`。
默认关闭，`RKLLM_ROPE_NPU=1` 才启用；失败时模型回落 CPU `apply_rope_cached`。

## 1. 文件头：数学约定（1-16 行）

CPU 的 RoPE 是：

```text
v[i]      = v0*cos - v1*sin
v[i+half] = v0*sin + v1*cos
```

要写成行向量乘矩阵 `out[j] = Σ_i v[i]·R[i,j]`，反推出每个 2×2 块的 `R`：

```text
R[i, i]           =  cos
R[i, i+half]      =  sin
R[i+half, i]      = -sin
R[i+half, i+half] =  cos
```

其余位置为 0。`R_m` 只和位置有关，和 head / layer 无关。

验证：

```text
out[i]      = v[i]*R[i,i] + v[i+half]*R[i+half,i]
            = v0*cos + v1*(-sin)          ✅
out[i+half] = v[i]*R[i,i+half] + v[i+half]*R[i+half,i+half]
            = v0*sin + v1*cos             ✅
```

## 2. 工具函数（31-41 行）

### 2.1 开关

```cpp
bool rope_enabled_by_env() {
    const char* v = std::getenv("RKLLM_ROPE_NPU");
    ...
}
```

`1 / on / npu / true` 才启用；不设置时返回 false，工厂返回 `nullptr`，模型走 CPU。

### 2.2 native layout 下标

```cpp
inline size_t native_index(int k, int n, int K) {
    return (((size_t)(n / 16) * (K / 32) + (k / 32)) * 16 +
            (n % 16)) * 32 + (k % 32);
}
```

RK3588 f16 的 B native layout 是 `(N/16, K/32, 16, 32)`：

- `n/16` 选 16 列的 n-tile；
- `k/32` 选 32 行的 k-tile；
- tile 内先 `n%16`、再 `k%32`。

对 RoPE 来说 `K = N = head_dim`，所以 `R_m` 是 `[head_dim, head_dim]` 的分块矩阵。

## 3. 类成员（178-190 行）

```cpp
rknn_matmul_ctx ctx_;            // 一个 matmul context
rknn_matmul_io_attr attr;
rknn_tensor_mem *A, *B, *C_mem;
std::vector<uint16_t> r_host_;   // R_m 的 host 副本（native layout）
std::vector<uint16_t> q16_, k16_;
int M_, K_;                      // context 的 M/K
int last_pos_ = -1;              // R_m 当前对应的位置
bool disabled_ = false;          // 失败后永久回落 CPU
```

`r_host_` 是 `head_dim × head_dim` 个 f16；`q16_ / k16_` 是 A 的暂存缓冲区。

## 4. forward 逐段（47-117 行）

### 4.1 参数校验（51-55）

```cpp
if (disabled_) return false;
if (!q || !k || !cos_row || !sin_row) return false;
if (n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads) return false;
if (head_dim <= 0 || (head_dim & 1) != 0) return false;
if ((head_dim & 31) != 0) return false;
```

两个对齐约束：

- **偶数**：RoPE 按 `(i, i+half)` 成对旋转，`half = head_dim/2` 必须是整数；
- **32 的倍数**：`R_m` 同时作为 B 的 K 和 N；native layout 要求 N%16==0、K%32==0，
  而这里 K=N=head_dim，所以 head_dim%32==0。

不满足就返回 false，模型回落到 CPU。

### 4.2 建/复用 context（57-60）

```cpp
if (!ensure(n_heads, head_dim)) { disabled_ = true; return false; }
```

`ensure` 只在形状变化时重建，否则直接复用。

### 4.3 位置变化时重建 R_m（62-77）

```cpp
if (pos != last_pos_) {
    const int half = head_dim / 2;
    std::fill(r_host_.begin(), r_host_.end(), 0);
    for (int i = 0; i < half; ++i) {
        const float c = cos_row[i];
        const float s = sin_row[i];
        r_host_[native_index(i, i, head_dim)]          = f32_to_f16(c);
        r_host_[native_index(i, i + half, head_dim)]   = f32_to_f16(s);
        r_host_[native_index(i + half, i, head_dim)]   = f32_to_f16(-s);
        r_host_[native_index(i + half, i + half, head_dim)] = f32_to_f16(c);
    }
    std::memcpy(B->virt_addr, r_host_.data(),
                head_dim * head_dim * sizeof(uint16_t));
    last_pos_ = pos;
}
```

要点：

- 只写 **4 × 64 = 256 个非零元素**，其余靠 `std::fill` 清零；
- `pos` 没变就不重建。模型里同一个 token 的 36 层共享同一个 `pos`，
  所以**每个 token 只重建一次**（第一层）；
- `memcpy` 到 B 的 dma 内存；host 侧已经是 native layout，不需要再转换。

### 4.4 每次 run 前重绑 B（79-83）

```cpp
if (rknn_matmul_set_io_mem(ctx_, B, &attr.B) < 0) { ... }
```

实测：A/C 的绑定是持久的，但 B 会被其他 context 的调用改写；
所以每次提交前重绑一次 B。A/C 只在 `ensure` 里绑一次。

### 4.5 Q 的旋转（85-97）

```cpp
q16_.resize(n_heads * head_dim);
for (...) q16_[i] = f32_to_f16(q[i]);
std::memcpy(A->virt_addr, q16_.data(), ...);
rknn_matmul_run(ctx_);
const uint16_t* C = ...;
for (...) q[i] = f16_to_f32(C[i]);
```

- A = `[n_heads, head_dim]`，B = `R_m`；
- 输出 C = `q_rot`，转回 f32 写回 `q`；
- Q 的所有 head 一次算完。

### 4.6 K 的旋转（99-115）

```cpp
k16_.assign(n_heads * head_dim, 0);
for (i < n_kv_heads * head_dim) k16_[i] = f32_to_f16(k[i]);
std::memcpy(A->virt_addr, k16_.data(), ...);
rknn_matmul_run(ctx_);
for (i < n_kv_heads * head_dim) k[i] = f16_to_f32(C[i]);
```

为什么补零：

- context 的 M 固定为 `n_heads`（和 Q 共享同一个 B / context）；
- K 只有 `n_kv_heads` 行，放进 A 的前几行，其余补 0；
- C 的前 `n_kv_heads` 行有效，后面忽略。

## 5. destroy（119-131 行）

释放 A/B/C，销毁 context，重置 `last_pos_`、`M_/K_`、`disabled_`。
析构函数会调用它。

## 6. ensure：建 context（134-176 行）

```cpp
info.M = n_heads;
info.K = head_dim;
info.N = head_dim;
info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
info.B_layout = 1;   // native
```

缓冲创建顺序很重要：

1. **先 B**：`create_mem` → `memset 0` → `set_io_mem`；
2. **再 A/C**：`create_mem` → `set_io_mem`。

顺序反了会静默输出 0（attention 实现里踩过这个坑）。

最后分配 `r_host_`、记录 `M_/K_`、`last_pos_ = -1`，打印一行：

```text
[rope-npu] enabled M=16 K=128 N=128
```

## 7. 关键设计点

1. **一个 context、两次 run**：Q 和 K 共用同一个 `R_m`，所以只建一个 context；
   每层 2 次 `rknn_matmul_run`。
2. **R_m 按位置缓存**：`last_pos_` 让同一 token 的 36 层只重建一次。
3. **native layout**：B 直接 memcpy，`set_io_mem` 便宜；
   normal layout 每次要 O(K·N) 转换。
4. **精度**：R、A、C 都是 FP16，`q/k` 回 FP32；实测 `max_abs ≈ 7e-4`。
5. **失败即降级**：`disabled_ = true` 后永远返回 false，模型回落 CPU。

## 8. 性能定位

- 单层 forward **150.5 µs**：
  - 2 次 `rknn_matmul_run`（每次 40–50 µs 固定开销）是大头；
  - R 重建 **15.5 µs**（只有位置变化时发生）；
  - A/C 转换和 memcpy 几微秒。
- 36 层 ≈ 5.4 ms/token，而 CPU RoPE 只要 0.21 ms；
- 所以这份代码的价值是**验证实现和量化成本**，不是生产路径。

## 9. 可做的优化

1. **Q+K 合并成一次 matmul**：A 拼成 `[q(16 行); k(2 行); 补零]`，
   每层从 2 次 run 降到 1 次，预计 150 → ~100 µs/层；仍然远慢于 CPU。
2. **预计算 R_m**：只能省 15.5 µs/token，不值得（4096 个位置要 ~128 MB）。
3. **融合进相邻算子**：q 融进 attention 的 A 准备，k 融进 KV 写入；
   这是 CPU 优化，不是 NPU 路径。

## 10. 常见坑

1. **B 必须先绑**：`set_io_mem` 顺序 B → A → C；反了会静默输出 0。
2. **B 每次 run 前要重绑**：A/C 持久，B 会被其他 context 改写。
3. **不要 memset C**：CPU 提前写 C 会在 cache 留旧值（attention 实现里踩过）。
4. **head_dim 必须是 32 的倍数**：native tile 的 K/N 要求。
5. **失败要能回落**：任何 create/run/bind 失败都置 `disabled_`，让模型走 CPU。

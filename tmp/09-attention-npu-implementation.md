# 09 · Attention 上 NPU 的实现说明

本文只讲**怎么实现**。实验数据、根因分析和方案对比见
[08-attention-npu-experiment.md](08-attention-npu-experiment.md)。

## 1. 总览

只有 decode attention（`seq == 1`）走 NPU；prefill 仍是 CPU `op_attention`。

```text
Qwen2Model::forward_internal / execute_loaded_layers
  ├─ KV 写入 normal cache（FP16）
  └─ seq == 1 且 total_len ∈ [MIN_LEN, CAP] 且 attn_npu_ 可用
        └─ IAttentionDecodeNpu::forward(q, k_cache, v_cache, layer_key, cap, out, ...)
              ├─ 每层 native K/V 缓存：增量追加 / bucket 变化时 re-tile
              ├─ QK^T  : rknn_matmul(native B)
              ├─ softmax (CPU)
              └─ score@V: rknn_matmul(native B)
        └─ 失败或长度不满足 → CPU op_attention_decode
```

关键点：**K/V 由 op 按 rknn_matmul 的 B native layout 维护一份缓存**，
每 token 只做增量写，避免 normal→native 的整块转换。

## 2. 代码地图

| 文件 | 内容 |
|---|---|
| [core/include/ops/op_attention_npu.h](../core/include/ops/op_attention_npu.h) | `IAttentionDecodeNpu` 接口、layout 说明 |
| [targets/rk3588/src/ops/op_attention_npu.cpp](../targets/rk3588/src/ops/op_attention_npu.cpp) | RK3588 实现：native 缓存、分桶、matmul |
| [targets/pc/src/ops/op_attention_npu.cpp](../targets/pc/src/ops/op_attention_npu.cpp) | PC stub，工厂返回 `nullptr` |
| [core/src/model/qwen2_model.cpp](../core/src/model/qwen2_model.cpp) | 加载时创建、decode 调用、reset 钩子 |
| [ray_runtime/rr/common/ray_common.py](../ray_runtime/rr/common/ray_common.py) | 把 `RKLLM_ATTN_NPU` 等环境变量透传给 Ray actor |
| [targets/rk3588/src/tools/probe_attention_npu.cpp](../targets/rk3588/src/tools/probe_attention_npu.cpp) | 独立验证工具 |

## 3. 接口

[op_attention_npu.h](../core/include/ops/op_attention_npu.h)：

```cpp
class IAttentionDecodeNpu {
public:
    virtual bool forward(const float*    q,
                         const uint16_t* k_cache,   // normal [total_len, kv_dim]
                         const uint16_t* v_cache,   // normal [total_len, kv_dim]
                         int             layer_key, // 每层 native 缓存的 key
                         int             cap_t,     // 最大上下文
                         float*          out,
                         int             total_len,
                         int             n_heads,
                         int             n_kv_heads,
                         int             head_dim) = 0;
    virtual void reset() = 0;   // 请求重置 / KV 快照恢复
    virtual void destroy() = 0;
};
```

模型侧只负责传 normal KV cache、层号、容量和当前长度；布局、追加、re-tile、
matmul 全部在 op 内部。

## 4. Native B 布局

RK3588 f16 的 B native layout 是 `(N/16, K/32, 16, 32)`：

```text
index(k, n) = ((n/16) * (K/32) + (k/32)) * 16 * 32 + (n%16) * 32 + (k%32)
```

对应实现：[native_index()](../targets/rk3588/src/ops/op_attention_npu.cpp#L54)。

两个算子的映射：

| 算子 | B 的逻辑形状 | 代码中的 (k, n) |
|---|---|---|
| `QKᵀ` | `Kᵀ[head_dim, bucket]` | `k = d`（head_dim），`n = s`（token） |
| `PV` | `V[bucket, head_dim]` | `k = s`，`n = d` |

每层缓存（`LayerNative`）：

```cpp
std::vector<uint16_t> k;  // [kv_head][head_dim][bucket]，按 native_index(d,s) 排
std::vector<uint16_t> v;  // [kv_head][bucket][head_dim]，按 native_index(s,d) 排
```

公式已用 `rknn_B_normal_layout_to_native_layout` 的输出逐元素验证，
QK/PV × 256/1024 共 4 组形状全部 0 mismatch（`probe --verify-native`）。

## 5. op 内部结构

### 5.1 MatmulIO

[MatmulIO](../targets/rk3588/src/ops/op_attention_npu.cpp#L61) 封装一个 matmul context：

- `B_layout = 1`（native），B 直接 memcpy，`set_io_mem(B)` 很便宜；
- **先创建并绑定 B，再创建绑定 A/C**（顺序反了会静默输出全 0）；
- **不要 memset C**：CPU 提前写 C 会在 cache 留下旧值，run 后可能读到部分 0；
- 只有 B 每次 run 前需要 `set_io_mem`；A/C 的绑定是持久的。

### 5.2 Bucket

[Bucket](../targets/rk3588/src/ops/op_attention_npu.cpp#L130) 是每个 2 的幂长度共享的一组
context：

- `qk`：M=`group`，K=`head_dim`，N=`bucket`
- `pv`：M=`group`，K=`bucket`，N=`head_dim`

跨层共享，只有 B 的内容每次 memcpy 更新。

### 5.3 forward 流程

[forward()](../targets/rk3588/src/ops/op_attention_npu.cpp#L164)：

1. 校验形状；`head_dim % 32 == 0`；`total_len ∈ [min_len, cap]`；
2. `bucket = next_pow2(max(total_len, 64))`；
3. `ensure_bucket()` 懒创建 context；
4. `sync_layer()` 保证该层的 native 缓存覆盖 `[0, total_len)`；
5. Q 转 FP16；
6. 对每个 kv head：
   - A = 该 head group 的 Q；
   - B = `memcpy` 该层的 native K block；
   - `set_io_mem(B)` + `rknn_matmul_run`；
   - C → `scores * (1/sqrt(head_dim))`；
7. `op_softmax(scores, n_heads, total_len)`；
8. 对每个 kv head：
   - A = scores（FP16，尾部补 0 到 bucket）；
   - B = `memcpy` 该层的 native V block；
   - run；
   - C → `out`。

### 5.4 增量追加与 re-tile

[sync_layer()](../targets/rk3588/src/ops/op_attention_npu.cpp#L301) 三种情况：

| 条件 | 动作 |
|---|---|
| `tiled_len == total_len` | 直接返回 |
| `tiled_len == total_len - 1` | 只追加最新一个 token：QK 写一列、PV 写一行 |
| 其他 | 从 normal cache 整体 re-tile `[0, total_len)` |

re-tile 发生在：首次 decode、bucket 变化、请求重置、KV 快照恢复。
它只做一次（或每跨一个 bucket 一次），摊薄后可以忽略。

`reset()` 只是清空 `layers_`；bucket/context 保留复用。

## 6. 与模型的集成

### 6.1 加载

[qwen2_model.cpp:745](../core/src/model/qwen2_model.cpp#L745) 附近：

```cpp
if (is_npu_backend(backend)) {
    attn_npu_ = make_attention_decode_npu();  // env 关闭时返回 nullptr
    if (attn_npu_) {
        int cap = min(RKLLM_ATTN_NPU_CAP (默认 4096), config.max_position);
        attn_npu_cap_ = cap;
    }
}
```

### 6.2 decode 调用

两处（分布式 `execute_loaded_layers` 和单进程 `forward_internal`）逻辑一致：

```cpp
bool attn_done = false;
if (attn_npu_ && total_len <= attn_npu_cap_) {
    attn_done = attn_npu_->forward(
        S.q.data(), kc, vc, li, attn_npu_cap_,
        S.attn_out.data(), total_len,
        n_heads, n_kv_heads, head_dim);
}
if (!attn_done) {
    op_attention_decode(...);  // CPU 兜底
}
```

`li` 是**局部层号**，作为 `layer_key` 区分每层自己的 native 缓存。

### 6.3 reset 钩子

- `reset_kv_cache()`：`attn_npu_->reset()`
- `restore_kv_state()`：先 reset 再恢复，避免 native 缓存和恢复后的 normal cache 不一致

## 7. 分桶、对齐与长度策略

- 对齐：N 必须是 16 的倍数，K 必须是 32 的倍数。
  `bucket` 是 2 的幂且 ≥64，天然满足；`head_dim` 要求 `%32==0`（Qwen2 为 128）。
- bucket：`64, 128, ..., CAP`，按当前 `total_len` 向上取整。
- `RKLLM_ATTN_NPU_MIN_LEN`（默认 256）：低于它直接走 CPU。
- `RKLLM_ATTN_NPU_CAP`（默认 4096）：高于它走 CPU。
- 不满足形状（比如 head_dim 不是 32 的倍数）时 `forward` 返回 false，上层回落。

## 8. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `RKLLM_ATTN_NPU` | off | `1/on/npu/true` 才启用 |
| `RKLLM_ATTN_NPU_MIN_LEN` | 256 | 最小上下文 |
| `RKLLM_ATTN_NPU_CAP` | 4096 | native 缓存容量上限（同时受 `max_position` 限制） |

多板部署时，这些变量需要透传给 Ray actor；
[ray_common.py](../ray_runtime/rr/common/ray_common.py) 的 `init_ray()` 已加入白名单。

## 9. 内存

每层 native 缓存：

```text
K: n_kv_heads * head_dim * bucket * 2 bytes
V: n_kv_heads * bucket * head_dim * 2 bytes
```

3B（2 kv heads / head_dim 128）的参考值：

| bucket | 每层 K+V | 36 层合计 | 分板后（16/20 层） |
|---:|---:|---:|---:|
| 1024 | 1 MB | 36 MB | 16 / 20 MB |
| 2048 | 2 MB | 72 MB | 32 / 40 MB |
| 4096 | 4 MB | 144 MB | 64 / 80 MB |

Bucket 的 dma B 缓冲跨层共享，每个 bucket 约 `head_dim * bucket * 2 * 2` 字节。

## 10. 正确性验证

```bash
# 1) native layout 公式 + 成本
./probe_attention_npu --verify-native

# 2) op（native 缓存）vs CPU op_attention_decode
./probe_attention_npu --check
```

`--check` 在 256/1000/1024/2048 上输出 `max_abs`、`mean_abs`、`cos`；
当前结果 `max_abs ≈ 1.2e-4`、`cos ≈ 1.0`，误差来自 FP16 的 score/PV 舍入。

## 11. 已知坑

1. **B 必须先绑**：`rknn_matmul_set_io_mem` 的顺序为 B → A → C；反过来会静默输出 0。
2. **不要 memset C**：CPU 提前写 C 会在 cache 留旧值，run 后可能读到部分 0。
3. **只有 B 需要每次重绑**：A/C 的绑定持久；用 mask 实验确认过。
4. **normal layout 的 `set_io_mem(B)` 是 O(K·N)**：这是第一版失败的原因，
   也是必须用 native 缓存的原因。
5. **head_dim 必须是 32 的倍数**：native tile 的 K 维度要求。
6. **请求/快照切换必须 reset**：否则 native 缓存和 normal cache 可能不一致。
7. **默认关闭**：避免在不支持的形状/硬件上静默退化；需要显式 `RKLLM_ATTN_NPU=1`。

## 12. 性能

978 token、3B、双板：decode **513.4 ms/token（CPU）→ 465.3 ms/token（NPU native）**，
stage attention **4.44 → 1.59 ms/层**。完整数据和方案对比见
[08-attention-npu-experiment.md](08-attention-npu-experiment.md)。

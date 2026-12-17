# `Qwen2Model::forward_internal` 逐段讲解

> 临时笔记，不是正式文档，看完可删。  
> 文件位置：`core/src/model/qwen2_model.cpp:1179`  
> 行号以当前提交为准；代码移动后按函数名搜。

---

## 0. 它是什么

```cpp
int Qwen2Model::forward_internal(const std::vector<int>& tokens)
```

- 输入：token ids，长度 `seq`；
- 输出：下一个 token id（greedy）；
- 副作用：推进 KV cache 的 `cur_pos`；
- 只用于**全模型**实例（`can_generate_tokens()` 为真）。

prefill 和 decode 都走它：

- prefill：`seq = prompt_len`；
- decode：`seq = 1`。

---

## 1. 开头：位置与容量

```cpp
const int seq       = tokens.size();
const int pos       = kv_cache_.cur_pos();
const int total_len = pos + seq;
```

- `pos`：历史已写入的 token 数；
- `seq`：本次输入数；
- `total_len`：本次算完后的总长度。

容量检查：

```cpp
if (total_len > kv_cache_.capacity()) throw ...
```

---

## 2. 伪代码

```text
embedding
for each layer:
    RMSNorm
    QKV projection
    bias + RoPE
    写 KV cache
    attention（seq==1 走 decode，否则 causal prefill）
    o_proj + 残差
    RMSNorm
    gate/up
    SiLU(gate) × up
    down_proj + 残差
final norm（只算最后一个 token）
lm_head + argmax
更新 kv_cache.cur_pos
return next_token
```

---

## 3. 逐段解释

### 3.1 Embedding（[:1217-1221](../core/src/model/qwen2_model.cpp#L1217-L1221)）

```cpp
S.hidden.resize(seq * H);
op_embedding_lookup(embed_tokens_.data(), tokens, S.hidden.data(), H);
```

- `S.hidden` 是整个残差流，FP32；
- 后面每层的输出都累加回这里；
- `embed_tokens_` 是 `[vocab, hidden]` 的 FP16 表，查行后转 FP32。

### 3.2 每层循环（[:1225-1379](../core/src/model/qwen2_model.cpp#L1225-L1379)）

#### ① RMSNorm（[:1228-1232](../core/src/model/qwen2_model.cpp#L1228-L1232)）

```cpp
op_rmsnorm_to_f16(S.hidden.data(), L.input_layernorm.data(),
                  S.npu_in.data(), seq, H, c.rms_norm_eps);
```

- 直接输出 FP16 到 `S.npu_in`；
- 因为下一步要喂 NPU，省一次 FP32→FP16 转换。

#### ② QKV projection（[:1234-1279](../core/src/model/qwen2_model.cpp#L1234-L1279)）

分两种情况：

**板端 NPU：fused QKV**

```cpp
if (L.qkv_proj) {
    const int qkv_dim = H + kv_dim * 2;
    run_linear_batched_or_throw(L.qkv_proj, ...,
                                S.npu_in.data(), seq, H, qkv_dim,
                                S.qkv_f16.data());
    // 一次算出 q / k / v 拼在一起的 [seq, qkv_dim]
}
```

**PC：三个独立 linear**

```cpp
run_linear_batched_or_throw(L.q_proj, ...);
run_linear_batched_or_throw(L.k_proj, ...);
run_linear_batched_or_throw(L.v_proj, ...);
```

然后对每一行：

```cpp
f16_to_f32_add_bias(qsrc, L.q_bias.data(), qrow, H);
f16_to_f32_add_bias(ksrc, L.k_bias.data(), krow, kv_dim);
f16_to_f32_add_bias(vsrc, L.v_bias.data(), vrow, kv_dim);
```

得到 FP32 的 `S.q / S.k / S.v`。

**为什么板端 fused？** 减少 NPU 调用次数。每次 NPU 调用有 40–50µs 固定开销。

#### ③ RoPE（[:1281-1294](../core/src/model/qwen2_model.cpp#L1281-L1294)）

```cpp
ensure_rope_cache(total_len);

for sidx in 0..seq:
    const int abs_pos = pos + sidx;
    cos_row = rope_cos_ + abs_pos * half;
    sin_row = rope_sin_ + abs_pos * half;
    apply_rope_cached(S.q + sidx * H,
                      S.k + sidx * kv_dim,
                      n_heads, n_kv_heads, head_dim,
                      cos_row, sin_row);
```

- cos/sin 预计算并缓存；
- 按绝对位置 `pos + sidx` 取；
- 只旋转 Q 和 K，不旋转 V；
- 支持 GQA：Q 有 `n_heads` 个 head，K 只有 `n_kv_heads` 个。

#### ④ 写 KV cache（[:1296-1308](../core/src/model/qwen2_model.cpp#L1296-L1308)）

```cpp
uint16_t* kc = kv_cache_.k_ptr(li);
uint16_t* vc = kv_cache_.v_ptr(li);

for sidx in 0..seq:
    const float* ksrc = S.k + sidx * kv_dim;
    const float* vsrc = S.v + sidx * kv_dim;
    uint16_t* kdst = kc + (pos + sidx) * kv_dim;
    uint16_t* vdst = vc + (pos + sidx) * kv_dim;
    op_f32_to_f16(ksrc, kdst, kv_dim);
    op_f32_to_f16(vsrc, vdst, kv_dim);
```

- 每层一块连续 KV：`[max_position, kv_dim]`；
- 写入位置是 `pos + sidx`；
- K/V 以 FP16 存储，attention 内部再转 FP32。

#### ⑤ Attention（[:1310-1321](../core/src/model/qwen2_model.cpp#L1310-L1321)）

```cpp
if (seq == 1) {
    op_attention_decode(S.q.data(), kc, vc, S.attn_out.data(),
                        total_len, n_heads, n_kv_heads, head_dim);
} else {
    op_attention(S.q.data(), kc, vc, S.attn_out.data(),
                 seq, total_len, n_heads, n_kv_heads, head_dim,
                 /*pos_base=*/pos);
}
```

- `seq == 1`：decode，Q 只有 1 行；
- `seq > 1`：prefill，Q 有 seq 行，带 causal mask；
- attention 在 CPU 上做：QKᵀ → scale → mask → softmax → ×V；
- 读历史 KV，使用 `total_len` 个位置。

#### ⑥ o_proj + 残差（[:1323-1329](../core/src/model/qwen2_model.cpp#L1323-L1329)）

```cpp
run_linear_f32_accumulate_or_throw(L.o_proj, "o_proj",
                                   S.attn_out.data(), seq, H, H,
                                   S.npu_in, S.npu_out,
                                   S.hidden.data());
```

语义：

```text
hidden += o_proj(attn_out)
```

- 优先走后端 `forward_f32_accumulate`；
- 没有就 `op_f32_to_f16` + `forward` + 手动累加；
- 省一次单独的残差遍历。

#### ⑦ Post-attention RMSNorm（[:1331-1335](../core/src/model/qwen2_model.cpp#L1331-L1335)）

```cpp
op_rmsnorm_to_f16(S.hidden.data(), L.post_attention_layernorm.data(),
                  S.npu_in.data(), seq, H, c.rms_norm_eps);
```

和 ① 一样，直接写 FP16 到 `S.npu_in`。

#### ⑧ gate / up projection（[:1337-1356](../core/src/model/qwen2_model.cpp#L1337-L1356)）

**板端 fused gate_up：**

```cpp
if (fused_gate_up) {
    run_linear_batched_or_throw(L.gate_up_proj, ...,
                                S.npu_in.data(), seq, H, IS * 2,
                                S.gate_up_f16.data());
}
```

**PC 分开算：**

```cpp
run_linear_batched_or_throw(L.gate_proj, ...);
run_linear_batched_or_throw(L.up_proj, ...);
```

输出都是 FP16。

#### ⑨ SiLU(gate) × up（[:1358-1371](../core/src/model/qwen2_model.cpp#L1358-L1371)）

```cpp
swiglu_lut_to_f16(gate, up, out, n, silu_lut);
```

- 用 SiLU 查表；
- 结果直接写 FP16 到 `S.ffn_in_f16`；
- 下一步 down_proj 直接喂 NPU。

#### ⑩ down_proj + 残差（[:1373-1378](../core/src/model/qwen2_model.cpp#L1373-L1378)）

```cpp
run_linear_accumulate_or_throw(L.down_proj, "down_proj",
                               S.ffn_in_f16.data(), seq, IS, H,
                               S.ffn_out_f16, S.hidden.data());
```

语义：

```text
hidden += down_proj(ffn_in)
```

---

### 3.3 Final norm（[:1381-1386](../core/src/model/qwen2_model.cpp#L1381-L1386)）

```cpp
op_rmsnorm(S.hidden.data() + (seq - 1) * H,
           norm_weight_.data(),
           S.last.data(),
           1, H, c.rms_norm_eps);
```

**只算最后一个 token**。

原因：我们只需要下一个 token 的 logits，前面位置的 final norm 没有用。

---

### 3.4 lm_head + argmax（[:1388-1397](../core/src/model/qwen2_model.cpp#L1388-L1397)）

```cpp
op_f32_to_f16(S.last.data(), S.lm_in.data(), H);
lm_head_argmax_or_fallback(lm_head_, S.lm_in.data(), c.vocab_size,
                           lm_logits_f16_, next_token);
```

- 板端 NPU：走 `forward_argmax` 快路径；
- PC CPU/GPU：没有 argmax 快路径，就完整 `forward` + 本机 argmax；
- 输出完整词表 `[1, V]` 只在需要采样时才保留。

---

### 3.5 更新 KV 位置（[:1399-1400](../core/src/model/qwen2_model.cpp#L1399-L1400)）

```cpp
kv_cache_.set_cur_pos(total_len);
```

- 只有成功走完才推进；
- 中途抛异常，`LLMEngine::generate` 会 `reset_kv_cache()`。

---

## 4. 三个关键设计点

### ① NPU 边界用 FP16

```text
hidden / q / k / v / 残差：FP32
NPU 输入/输出：FP16
```

RMSNorm 直接写 FP16，SiLU×up 直接写 FP16，减少转换。

### ② 残差和线性层融合

```cpp
run_linear_accumulate_or_throw(...)       // hidden += down_proj(...)
run_linear_f32_accumulate_or_throw(...)   // hidden += o_proj(...)
```

后端有快路径就用，没有就 fallback。

### ③ prefill 和 decode 共用一套代码

```cpp
seq = tokens.size()
```

- prefill：`seq = prompt_len`，attention 走 causal 分支；
- decode：`seq = 1`，attention 走 decode 快路径。

没有单独的 `prefill()` / `decode()` 函数。

---

## 5. 和 `execute_loaded_layers` 的关系

| | `forward_internal` | `execute_loaded_layers` |
|---|---|---|
| 用途 | 全模型生成 | 分段推理 |
| 输入 | token ids | hidden |
| embedding | ✅ | ❌ |
| final norm + lm_head | ✅ | ❌ |
| 循环层数 | `num_hidden_layers` | `layers_.size()` |
| `pos` 来源 | `kv_cache_.cur_pos()` | 调用方传 `pos_base` |
| GPU attention | 目前没有 | 有（PC CUDA 构建） |

两套循环目前重复，后续可以合并成：

```text
forward_internal:
    embedding
    → execute_loaded_layers(hidden, seq, pos)
    → final norm
    → lm_head
```

---

## 6. 读它时的两个坑

1. **`layers_[li]` 假设全模型**
   它按 `num_hidden_layers` 循环，所以只能用于 full 实例。分段实例会越界或语义错误。

2. **没有 GPU 分支**
   `forward_internal` 里 attention 只有 CPU 路径。PC 全模型 generate 即使初始化了 `gpu_kv_cache_`，也不会用 CUDA attention；GPU 分支只在 `execute_loaded_layers` 里。

---

## 7. 它不是“一次完整请求”

这段只是**一次模型前向**。完整请求还要外面一层：

```text
LLMEngine::generate:
    token0 = forward_internal(prompt)        # prefill
    loop:
        stop? push
        token = forward_internal([token])    # decode
    return output_ids
```

双板时，每一层循环还会被拆到 head / stage / tail 三个 rank 上。

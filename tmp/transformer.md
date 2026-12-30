# Qwen2.5-3B 多头 GQA 每一步矩阵维度

以当前项目实际模型配置为准：

```text
hidden_size H = 2048
num_attention_heads = 16       # Q head 数
num_key_value_heads = 2        # K/V head 数
head_dim d = 128
group = 16 / 2 = 8             # 每个 KV head 被 8 个 Q head 共享
intermediate_size I = 11008
vocab_size V = 151936
layers L = 36
```

记号：

- `S`：本次 forward 输入的 query token 数。prefill 为 498，decode 为 1；
- `T`：当前 KV Cache 总长度。全新 prefill 时 `T=S`；decode 时随生成 token 递增；
- 权重按 `[out, in]` 存储，线性层计算 `Y = X @ Wᵀ + b`；
- 下面出现的 `[S, 2, 8, T]` 与 `[S, 16, T]` 是同一份数据的两种写法。

---

## 1. Embedding

```text
token_ids: [S]
embed_tokens.weight: [151936, 2048]
hidden: [S, 2048]
```

decode 时：

```text
token_ids: [1]
hidden: [1, 2048]
```

---

## 2. RMSNorm

```text
输入 hidden:        [S, 2048]
gamma:              [2048]
输出 normalized:    [S, 2048]
```

维度不变。

---

## 3. Q/K/V 投影

### 3.1 分开的权重

```text
Wq: [2048, 2048]      bq: [2048]
Wk: [256, 2048]       bk: [256]
Wv: [256, 2048]       bv: [256]
```

计算：

```text
Q = normalized @ Wqᵀ + bq
  = [S, 2048] @ [2048, 2048] + [2048]
  = [S, 2048]

K = normalized @ Wkᵀ + bk
  = [S, 2048] @ [2048, 256] + [256]
  = [S, 256]

V = normalized @ Wvᵀ + bv
  = [S, 2048] @ [2048, 256] + [256]
  = [S, 256]
```

按 head 拆分：

```text
Q: [S, 2048]  → reshape → [S, 16, 128]
K: [S, 256]   → reshape → [S, 2, 128]
V: [S, 256]   → reshape → [S, 2, 128]
```

### 3.2 NPU 融合 QKV

NPU 路径把三个权重拼在一起：

```text
Wqkv: [2560, 2048]     # 2048 + 256 + 256 = 2560
bqkv: [2560]
```

```text
QKV = normalized @ Wqkvᵀ + bqkv
    = [S, 2048] @ [2048, 2560] + [2560]
    = [S, 2560]
```

切分：

```text
Q = QKV[:, 0:2048]        → [S, 16, 128]
K = QKV[:, 2048:2304]     → [S, 2, 128]
V = QKV[:, 2304:2560]     → [S, 2, 128]
```

---

## 4. RoPE

RoPE 作用于 Q 和 K，V 不变。

Q 有 16 个 head，K 有 2 个 head，每个 head 都是 128 维；每个 head 内部按 64 对旋转：

```text
half = 128 / 2 = 64
配对：(0,64), (1,65), ..., (63,127)
```

每个位置需要 64 个角度：

```text
cos: [S, 64]
sin: [S, 64]
```

维度变化：

```text
Q: [S, 16, 128] → [S, 16, 128]
K: [S, 2, 128]  → [S, 2, 128]
V: [S, 2, 128]  → [S, 2, 128]
```

RoPE 不改变维度，只改变 Q/K 的数值。

---

## 5. 写入 KV Cache

每层有独立的 KV Cache。

每个位置的 K/V：

```text
K: [2, 128]   → 256 个数
V: [2, 128]   → 256 个数
```

整个缓存：

```text
K_cache: [T, 2, 128]   # 等价于 [T, 256]
V_cache: [T, 2, 128]   # 等价于 [T, 256]
```

prefill 后如果 `S=498`、没有前缀缓存：

```text
K_cache: [498, 2, 128]
V_cache: [498, 2, 128]
```

decode 每一步新增 1 个位置：

```text
K_cache: [T, 2, 128]
V_cache: [T, 2, 128]
```

---

## 6. GQA 分组

```text
Q head 0~7   → KV head 0
Q head 8~15  → KV head 1
```

把 Q 按 KV head 分组：

```text
Q: [S, 16, 128]
→ reshape [S, 2, 8, 128]

第 0 组: Q[:, 0, :, :] → [S, 8, 128]
第 1 组: Q[:, 1, :, :] → [S, 8, 128]
```

K/V 每组只有一个 head，但被 8 个 Q head 共享：

```text
K_g: [T, 128]
V_g: [T, 128]
```

---

## 7. QKᵀ 打分

### 按 KV head 分组计算

对第 `g` 组（`g=0` 或 `1`）：

```text
Q_g: [S, 8, 128]
K_g^T: [128, T]

scores_g = Q_g @ K_g^T / sqrt(128)
         = [S, 8, 128] @ [128, T]
         = [S, 8, T]
```

两组拼起来：

```text
scores: [S, 2, 8, T]
```

等价于：

```text
scores: [S, 16, T]
```

### prefill

`S=498, T=498`：

```text
scores: [498, 16, 498]     # 等价 [498, 2, 8, 498]
```

### decode

`S=1, T=当前 KV Cache 长度`：

```text
scores: [1, 16, T]
```

例如 `T=500`：

```text
scores: [1, 16, 500]
```

---

## 8. Causal Mask + Softmax

prefill 时在 `[S, 16, T]` 上加 causal mask，形状不变。

softmax 在最后一维 `T` 上做：

```text
P = softmax(scores, dim = T)
```

维度：

```text
prefill: P: [498, 16, 498]
decode : P: [1, 16, T]
```

每个 head 独立做 softmax，每行权重在 `T` 上求和为 1。

---

## 9. P @ V

对每个 KV head 组：

```text
P_g: [S, 8, T]
V_g: [T, 128]

out_g = P_g @ V_g
      = [S, 8, T] @ [T, 128]
      = [S, 8, 128]
```

两组：

```text
out: [S, 2, 8, 128]
```

拍平 head：

```text
out: [S, 16, 128]
```

拼回 hidden 维度：

```text
[S, 16, 128] → reshape → [S, 2048]
```

### prefill

```text
P: [498, 16, 498]
V_cache: [498, 2, 128]
结果: [498, 16, 128] → [498, 2048]
```

### decode

```text
P: [1, 16, T]
V_cache: [T, 2, 128]
结果: [1, 16, 128] → [1, 2048]
```

### NPU attention 内部实际计算形状

按每个 KV head 分组：

```text
QKᵀ : [8, 128] × [128, bucket] → [8, bucket]
softmax: 对 bucket 的前 total_len 个有效位置做
PV  : [8, bucket] × [bucket, 128] → [8, 128]
```

其中 `bucket` 是 `total_len` 向上对齐后的缓存长度；两组结果写回 `attn_out` 的对应区间，同时把 FP16 转成 FP32。

---

## 10. o_proj

```text
attn_out: [S, 2048]
Wo: [2048, 2048]

proj_out = attn_out @ Woᵀ
         = [S, 2048] @ [2048, 2048]
         = [S, 2048]
```

---

## 11. Residual 加回 hidden

```text
hidden:   [S, 2048]
proj_out: [S, 2048]
hidden = hidden + proj_out → [S, 2048]
```

---

## 12. Post-Attention RMSNorm

```text
hidden:     [S, 2048]
gamma:      [2048]
normalized: [S, 2048]
```

---

## 13. MLP

### gate_proj

```text
normalized: [S, 2048]
Wgate: [11008, 2048]

gate = normalized @ Wgateᵀ
     = [S, 2048] @ [2048, 11008]
     = [S, 11008]
```

### up_proj

```text
Wup: [11008, 2048]

up = normalized @ Wupᵀ
   = [S, 11008]
```

### SwiGLU

```text
gate: [S, 11008]
up:   [S, 11008]
ffn = SiLU(gate) * up → [S, 11008]
```

融合 gate_up 时：

```text
Wgate_up: [22016, 2048]
gate_up: [S, 22016]
再切回 gate [S, 11008]、up [S, 11008]
```

### down_proj

```text
ffn: [S, 11008]
Wdown: [2048, 11008]

mlp_out = ffn @ Wdownᵀ
        = [S, 11008] @ [11008, 2048]
        = [S, 2048]
```

### MLP residual

```text
hidden = hidden + mlp_out → [S, 2048]
```

---

## 14. 重复 36 层

每层输入输出维度不变：

```text
输入 hidden: [S, 2048]
输出 hidden: [S, 2048]
```

---

## 15. Final RMSNorm

推理只取最后一个 token：

```text
hidden[-1]: [1, 2048]
last:       [1, 2048]
```

---

## 16. lm_head

```text
lm_head.weight: [151936, 2048]   # 与 embedding 权重共享

logits = last @ lm_head.weightᵀ
       = [1, 2048] @ [2048, 151936]
       = [1, 151936]
```

logits 是未归一化分数，不是概率；softmax 后才是 151936 个 token 上的概率分布。贪心直接 argmax，采样则基于温度/top_k/top_p 处理后再抽 token。

---

## 汇总表

| 步骤 | prefill (`S=498, T=498`) | decode (`S=1, T=当前长度`) |
|---|---|---|
| Embedding | `[498] → [498,2048]` | `[1] → [1,2048]` |
| QKV 投影（分开） | Q `[498,2048]`，K/V `[498,256]` | Q `[1,2048]`，K/V `[1,256]` |
| QKV 投影（融合） | `[498,2048] @ [2048,2560] → [498,2560]` | `[1,2048] @ [2048,2560] → [1,2560]` |
| Q 按 head 拆分 | `[498,16,128]` | `[1,16,128]` |
| K/V 按 head 拆分 | `[498,2,128]` | `[1,2,128]` |
| KV Cache | K/V 各 `[498,2,128]` | K/V 各 `[T,2,128]` |
| Q 按 KV 分组 | `[498,2,8,128]` | `[1,2,8,128]` |
| QKᵀ | 每组 `[498,8,128] × [128,498] → [498,8,498]` | 每组 `[1,8,128] × [128,T] → [1,8,T]` |
| 完整 scores | `[498,16,498]` | `[1,16,T]` |
| softmax | `[498,16,498]` | `[1,16,T]` |
| P @ V | `[498,16,498] × [498,2,128] → [498,16,128]` | `[1,16,T] × [T,2,128] → [1,16,128]` |
| attention 输出拍平 | `[498,16,128] → [498,2048]` | `[1,16,128] → [1,2048]` |
| o_proj | `[498,2048] @ [2048,2048] → [498,2048]` | `[1,2048] @ [2048,2048] → [1,2048]` |
| post RMSNorm | `[498,2048]` | `[1,2048]` |
| gate/up | `[498,11008]` | `[1,11008]` |
| SwiGLU | `[498,11008]` | `[1,11008]` |
| down_proj | `[498,11008] @ [11008,2048] → [498,2048]` | `[1,11008] @ [11008,2048] → [1,2048]` |
| Final norm | `[1,2048]` | `[1,2048]` |
| lm_head | `[1,2048] @ [2048,151936] → [1,151936]` | `[1,2048] @ [2048,151936] → [1,151936]` |

关键点：Q 是 16 个 128 维 head，K/V 是 2 个 128 维 head；每 8 个 Q head 共享一组 K/V；attention 先按 2 组 KV head 计算 `[S, 8, T]`，再拼回 `[S, 16, 128] → [S, 2048]` 进入 `o_proj`。

# Qwen2.5-3B 假设单头（Single-Head）每一步矩阵维度

用于与多头 GQA 文档 [model-matrix-dimensions.md](model-matrix-dimensions.md) 对照。

假设整个模型只有一个 attention head（标准单头）：

```text
hidden_size H = 2048
num_attention_heads = 1
num_key_value_heads = 1
head_dim d = 2048            # 单头时 head_dim = hidden_size
intermediate_size I = 11008
vocab_size V = 151936
layers L = 36
```

记号：

- `S`：本次 forward 输入的 query token 数。prefill 为 498，decode 为 1；
- `T`：当前 KV Cache 总长度；全新 prefill 时 `T=S`，decode 时随生成递增；
- 权重按 `[out, in]` 存储，线性层计算 `Y = X @ Wᵀ + b`。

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

单头时 Q、K、V 都是 2048 维：

```text
Wq: [2048, 2048]      bq: [2048]
Wk: [2048, 2048]      bk: [2048]
Wv: [2048, 2048]      bv: [2048]
```

计算：

```text
Q = normalized @ Wqᵀ + bq
  = [S, 2048] @ [2048, 2048] + [2048]
  = [S, 2048]

K = normalized @ Wkᵀ + bk
  = [S, 2048] @ [2048, 2048] + [2048]
  = [S, 2048]

V = normalized @ Wvᵀ + bv
  = [S, 2048] @ [2048, 2048] + [2048]
  = [S, 2048]
```

按唯一 head reshape：

```text
Q: [S, 2048] → [S, 1, 2048]
K: [S, 2048] → [S, 1, 2048]
V: [S, 2048] → [S, 1, 2048]
```

如果融合 QKV：

```text
Wqkv: [6144, 2048]      # 2048 + 2048 + 2048
bqkv: [6144]

QKV = normalized @ Wqkvᵀ + bqkv
    = [S, 2048] @ [2048, 6144] + [6144]
    = [S, 6144]
```

切分：

```text
Q = QKV[:, 0:2048]      → [S, 2048] → [S, 1, 2048]
K = QKV[:, 2048:4096]   → [S, 2048] → [S, 1, 2048]
V = QKV[:, 4096:6144]   → [S, 2048] → [S, 1, 2048]
```

---

## 4. RoPE

单头时 `head_dim=2048`，按 1024 对旋转：

```text
half = 2048 / 2 = 1024
配对：(0,1024), (1,1025), ..., (1023,2047)
```

每个位置需要 1024 个角度：

```text
cos: [S, 1024]
sin: [S, 1024]
```

维度变化：

```text
Q: [S, 1, 2048] → [S, 1, 2048]
K: [S, 1, 2048] → [S, 1, 2048]
V: [S, 1, 2048] → [S, 1, 2048]
```

RoPE 只改数值，不改变维度。

> 注：如果强行保留 `head_dim=128` 且只有 1 个 head，那么 Q/K/V 只有 128 维，attention 输出也只有 128 维，需要额外 up-projection 到 2048；那不属于标准单头设计。标准单头是 `head_dim=hidden_size=2048`。

---

## 5. 写入 KV Cache

每层每个位置存 2048 维 K 和 2048 维 V：

```text
K_cache: [T, 1, 2048]   # 等价 [T, 2048]
V_cache: [T, 1, 2048]   # 等价 [T, 2048]
```

prefill 后（`S=498`, 无前缀缓存）：

```text
K_cache: [498, 2048]
V_cache: [498, 2048]
```

decode 每步追加 1 行：

```text
K_cache: [T, 2048]
V_cache: [T, 2048]
```

与多头 GQA 相比，单头每 token 每层的 K/V 元素数从 `512` 变成 `4096`，约 8 倍。

---

## 6. QKᵀ 打分

### prefill

```text
S=498, T=498
Q: [498, 2048]
K_cache: [498, 2048]
K_cacheᵀ: [2048, 498]

scores = Q @ K_cacheᵀ / sqrt(2048)
       = [498, 2048] @ [2048, 498]
       = [498, 498]
```

加 causal mask（未来位置置极小值）后，对每行做 softmax：

```text
P = softmax(scores, dim=T)  → [498, 498]
```

### decode

```text
S=1, T=当前 KV Cache 长度
Q: [1, 2048]
K_cacheᵀ: [2048, T]

scores = Q @ K_cacheᵀ / sqrt(2048)
       = [1, 2048] @ [2048, T]
       = [1, T]

P = softmax(scores) → [1, T]
```

单头只有一组 softmax 权重，所有 2048 个特征共享同一套上下文权重。

---

## 7. P @ V

### prefill

```text
P: [498, 498]
V_cache: [498, 2048]

attn_out = P @ V_cache
         = [498, 498] @ [498, 2048]
         = [498, 2048]
```

### decode

```text
P: [1, T]
V_cache: [T, 2048]

attn_out = P @ V_cache
         = [1, T] @ [T, 2048]
         = [1, 2048]
```

单头输出直接就是 2048 维，不需要 head 拼接。

---

## 8. o_proj

```text
attn_out: [S, 2048]
Wo: [2048, 2048]

proj_out = attn_out @ Woᵀ
         = [S, 2048] @ [2048, 2048]
         = [S, 2048]
```

---

## 9. Residual 加回 hidden

```text
hidden:   [S, 2048]
proj_out: [S, 2048]
hidden = hidden + proj_out → [S, 2048]
```

---

## 10. Post-Attention RMSNorm

```text
hidden:     [S, 2048]
gamma:      [2048]
normalized: [S, 2048]
```

---

## 11. MLP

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

## 12. 重复 36 层

每层输入输出维度不变：

```text
输入 hidden: [S, 2048]
输出 hidden: [S, 2048]
```

---

## 13. Final RMSNorm

只取最后一个 token：

```text
hidden[-1]: [1, 2048]
last:       [1, 2048]
```

---

## 14. lm_head

```text
lm_head.weight: [151936, 2048]   # 与 embedding 权重共享

logits = last @ lm_head.weightᵀ
       = [1, 2048] @ [2048, 151936]
       = [1, 151936]
```

logits 是未归一化分数；softmax 后才是 151936 个 token 上的概率分布。

---

## 单头汇总表

| 步骤 | prefill (`S=498, T=498`) | decode (`S=1, T=当前长度`) |
|---|---|---|
| Embedding | `[498] → [498,2048]` | `[1] → [1,2048]` |
| QKV 投影（分开） | Q/K/V 各 `[498,2048]` | Q/K/V 各 `[1,2048]` |
| QKV 投影（融合） | `[498,2048] @ [2048,6144] → [498,6144]` | `[1,2048] @ [2048,6144] → [1,6144]` |
| Q/K/V reshape | 各 `[498,1,2048]` | 各 `[1,1,2048]` |
| KV Cache | K/V 各 `[498,2048]` | K/V 各 `[T,2048]` |
| QKᵀ | `[498,2048] @ [2048,498] → [498,498]` | `[1,2048] @ [2048,T] → [1,T]` |
| softmax | `[498,498]` | `[1,T]` |
| P @ V | `[498,498] @ [498,2048] → [498,2048]` | `[1,T] @ [T,2048] → [1,2048]` |
| o_proj | `[498,2048] @ [2048,2048] → [498,2048]` | `[1,2048] @ [2048,2048] → [1,2048]` |
| post RMSNorm | `[498,2048]` | `[1,2048]` |
| gate/up | `[498,11008]` | `[1,11008]` |
| SwiGLU | `[498,11008]` | `[1,11008]` |
| down_proj | `[498,11008] @ [11008,2048] → [498,2048]` | `[1,11008] @ [11008,2048] → [1,2048]` |
| Final norm | `[1,2048]` | `[1,2048]` |
| lm_head | `[1,2048] @ [2048,151936] → [1,151936]` | `[1,2048] @ [2048,151936] → [1,151936]` |

---

## 单头 vs 多头 GQA 对照

| 项目 | 单头 | 当前多头 GQA |
|---|---|---|
| Q head 数 | 1 | 16 |
| KV head 数 | 1 | 2 |
| head_dim | 2048 | 128 |
| Q 输出维度 | 2048 | 2048 |
| K/V 输出维度 | 2048 / 2048 | 256 / 256 |
| Wq | `[2048, 2048]` | `[2048, 2048]` |
| Wk / Wv | `[2048, 2048]` / `[2048, 2048]` | `[256, 2048]` / `[256, 2048]` |
| Fused Wqkv | `[6144, 2048]` | `[2560, 2048]` |
| QKᵀ | `[S,2048] × [2048,T] → [S,T]` | 16 个 `[S,128] × [128,T] → [S,T]` |
| score 张量 | `[S, T]` | `[S, 16, T]`，等价 `[S, 2, 8, T]` |
| softmax 次数 | 每个 query 位置 1 次 | 每个 query 位置、每个 head 各 1 次（共 16 次） |
| P @ V | `[S,T] × [T,2048] → [S,2048]` | 16 个 `[S,T] × [T,128] → [S,128]`，再拼成 `[S,2048]` |
| KV Cache 每 token 每层 | K/V 各 2048，共 4096 个数 | K/V 各 256，共 512 个数 |
| head 拼接 | 不需要，输出天然 2048 维 | `[S,16,128] → [S,2048]` |

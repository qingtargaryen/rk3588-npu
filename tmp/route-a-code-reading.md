# 路线 A：推理内核代码导读

> 临时笔记，不是正式文档，看完可删。  
> 行号以当前提交为准；代码移动后按函数名搜。

---

## 第 1 站：`core/include/api/llm_engine.h`

只看公开方法，不看实现。它把内核能力分成三组。

### A. 全模型生成

```cpp
GenerationResult generate(input_ids, cfg, on_token);
```

“给我 token ids，还我一串新 token”。

### B. 三段式分段推理

```cpp
forward_tokens_to_hidden(...)       // head：token ids -> hidden
forward_hidden_states(...)          // stage：hidden -> hidden
forward_hidden_to_token(...)        // tail：hidden -> 下一个 token
forward_hidden_to_token_sampled(...)
```

“给我一段 hidden / token，我算完这一段再还给你”。

### C. 状态管理

```cpp
load(...)
destroy()
reset()
snapshot_kv_state() / restore_kv_state()
```

另外几个 `supports_*()` 是能力查询，Ray actor 用它判断当前段能干什么。

**要记住：** `LLMEngine` 是内核边界。CLI、Python binding、Ray actor 都只碰它，不直接碰 `Qwen2Model` 内部。

---

## 第 2 站：`core/src/api/llm_engine.cpp` 的 `generate`

跳到 [llm_engine.cpp:78](../core/src/api/llm_engine.cpp#L78)。

### Prefill（[:91-96](../core/src/api/llm_engine.cpp#L91-L96)）

```cpp
int next_id = model_->forward_next_token(input_ids);
```

- 整个 prompt 一次送进模型；
- 内部做 embedding、逐层、final norm、lm_head；
- 返回第一个预测 token。

### Decode 循环（[:100-129](../core/src/api/llm_engine.cpp#L100-L129)）

每一步：

1. 检查 stop token（[:103](../core/src/api/llm_engine.cpp#L103)）；
2. 把 `next_id` push 进 `output_ids`（[:108](../core/src/api/llm_engine.cpp#L108)）；
3. 重复检测（[:110-117](../core/src/api/llm_engine.cpp#L110-L117)）；
4. 把刚生成的 token 作为下一步输入（[:123-124](../core/src/api/llm_engine.cpp#L123-L124)）；
5. 调 `on_token` 回调，用于流式输出（[:127](../core/src/api/llm_engine.cpp#L127)）。

### 注意

`generate` 只走**全模型**路径。分段路径走后面四个 `forward_*` 方法（[:140](../core/src/api/llm_engine.cpp#L140) 起），它们只是：

- 检查 `model_` 是否加载；
- 调 `Qwen2Model` 对应方法；
- 捕获异常并 `reset_kv_cache()`。

**读完后应能回答：** 一次请求 generate，prefill 调用几次前向？decode 调用几次？

---

## 第 3 站：`core/include/model/qwen2_model.h`

先看三样东西。

### 1. `PartitionConfig`（约 [:30](../core/include/model/qwen2_model.h#L30)）

```cpp
int layer_begin;
int layer_end;
bool include_embedding;
bool include_final_norm_and_head;
```

它决定“这个实例加载哪些层、带不带 embedding/lm_head”：

- full：`[0, 28)` + embedding + final norm + lm_head；
- head：`[0,4)` + embedding；
- stage：`[4,12)`；
- tail：`[12,28)` + final norm + lm_head。

### 2. `can_*()`（约 [:85](../core/include/model/qwen2_model.h#L85)）

```cpp
can_generate_tokens()
can_tokens_to_hidden()
can_hidden_to_token()
can_forward_hidden()
```

由 `PartitionConfig` 和 `layers_` 推导，Ray actor 用它们判断某段能不能接某个 RPC。

### 3. `KvState`

就是 `KVCache::State` 的包装，用于 session 快照/恢复。

**要记住：** 模型层不只是“28 层循环”，它还要知道自己被切成了哪一段。

---

## 第 4 站：`core/src/model/qwen2_model.cpp` 的 `load`

跳到 [qwen2_model.cpp:682](../core/src/model/qwen2_model.cpp#L682)。只看加载顺序。

### 1. 覆盖结构参数

```cpp
config_ = config;   // 由 Python 从 config.json 解析后传入
backend_ = backend;
partition_ = partition;
```

### 2. 计算层区间

```cpp
layer_begin = max(0, partition_.layer_begin);
layer_end   = partition_.layer_end < 0 ? IL : min(IL, partition_.layer_end);
```

### 3. Embedding（[:715-719](../core/src/model/qwen2_model.cpp#L715-L719)）

只有 `include_embedding` 才加载。

### 4. lm_head 先于层加载（[:721-734](../core/src/model/qwen2_model.cpp#L721-L734)）

板端内存约束的关键：

- lm_head 是 622MB 级的大块 dma 分配；
- 必须趁进程内存最充足时先分配；
- 如果先加载十几层再分配，board1 会直接失败。

这里还有一个分支：

```cpp
LinearBackend lm_head_backend = is_npu_backend(backend)
    ? select_lm_head_backend() : backend;
```

- 板端：可受 `RKLLM_LM_HEAD_BACKEND` 控制；
- PC：直接用模型后端（CPU/GPU）。

### 5. 逐层加载（[:736-782](../core/src/model/qwen2_model.cpp#L736-L782)）

每层：

- `input_layernorm`
- q/k/v：NPU 走 fused qkv，PC 走三个独立 linear
- q/k/v bias
- `o_proj`
- `post_attention_layernorm`
- gate/up：NPU 走 fused gate_up，PC 走两个独立 linear
- `down_proj`

**为什么板端 fused、PC 不 fused？** 板端要减少 NPU 调用次数（每次 40–50µs 固定开销）；PC 上没有这个问题。

### 6. KV Cache（[:785-795](../core/src/model/qwen2_model.cpp#L785-L795)）

```cpp
kv_cache_.init(layers_.size(), max_position, kv_dim);
#ifdef WORKER_PC_ENABLE_CUDA
if (backend_ == kGpu) gpu_kv_cache_.init(...);
#endif
```

注意：KV 的层数是 `layers_.size()`，不是模型总层数。每个 rank 只分配自己那段。

**读完后应能回答：** head/stage/tail 三种实例，`load` 各自会跳过哪一步？

---

## 第 5 站：两个前向循环（重点）

`qwen2_model.cpp` 里有两套几乎一样的逐层循环。

### 循环 A：`forward_internal`（[qwen2_model.cpp:1179](../core/src/model/qwen2_model.cpp#L1179)）

- 用于**全模型生成**；
- 入口 `forward_next_token` → `generate`；
- 自己先做 embedding；
- 循环 `c.num_hidden_layers`；
- 最后 final norm + lm_head；
- **假设 `layers_` 覆盖全部层**。

### 循环 B：`execute_loaded_layers`（[qwen2_model.cpp:953](../core/src/model/qwen2_model.cpp#L953)）

- 用于**分段推理**；
- 入口 `forward_tokens_to_hidden` / `forward_hidden_states` / `forward_hidden_to_token`；
- 输入已经是 hidden，不再做 embedding；
- 只循环 `layers_.size()`；
- 由调用方负责 `pos_base`；
- PC 的 GPU KV/attention 分支只在这里。

### 两者的关系

目前是**复制出来的两套循环**，内容 90% 相同。B2 合并时保留了板端原有结构，所以重复还在。下一步可以把 `forward_internal` 改成：

```text
embedding → execute_loaded_layers() → final norm → lm_head
```

这样只留一套循环。现在先理解行为，不要急着改。

### 一个要注意的后果

PC 的 GPU attention 分支只在 `execute_loaded_layers` 里：

- PC **分段推理**（Ray distributed）会用 GPU KV / CUDA attention；
- PC **全模型 generate** 走 `forward_internal`，即使初始化了 `gpu_kv_cache_` 也不会用，仍是 CPU attention。

这是已知限制，不影响正确性，只影响 GPU 全模型性能。

---

## 第 6 站：`execute_loaded_layers` 的单层流程

从 [qwen2_model.cpp:953](../core/src/model/qwen2_model.cpp#L953) 往里看，按注释编号走：

```text
1. RMSNorm            op_rmsnorm_to_f16
2. QKV / Q,K,V         run_linear_batched_or_throw
3. RoPE                apply_rope_cached
4. 写 KV cache         op_f32_to_f16
5. Attention           op_attention_decode / op_attention
6. O proj              run_linear_f32_accumulate_or_throw
7. 残差 + RMSNorm      run_linear_* 内部累加 / op_rmsnorm_to_f16
8. gate/up             run_linear_batched_or_throw
9. SiLU(gate) × up     swiglu_lut_to_f16
10. down proj          run_linear_accumulate_or_throw
```

三个关键 helper：

### `run_linear_batched_or_throw`（[:253](../core/src/model/qwen2_model.cpp#L253)）

- 默认 `batch_rows = 1`；
- 后端 `supports_batch(M)` 为假时逐行 `M=1`；
- 支持时一次算一个 chunk，失败自动退回 M=1。

### `run_linear_accumulate_or_throw`（[:493](../core/src/model/qwen2_model.cpp#L493)）

- 优先走后端 `forward_accumulate`；
- 没有就 `forward` + 累加；
- 用于把 o_proj/down_proj 直接累加进残差。

### `lm_head_argmax_or_fallback`（[:515](../core/src/model/qwen2_model.cpp#L515)）

- 优先走后端 `forward_argmax`（板端 NPU 快路径）；
- 没有就完整 `forward` + 本机 argmax（PC CPU/GPU）；
- B2 合并时补的，否则 PC 的 generate 会直接失败。

**读完后应能回答：** 为什么 NPU 的 qkv 是一次调用，而 PC 是三次？

---

## 第 7 站：分段方法的差异

回到 [qwen2_model.cpp:813](../core/src/model/qwen2_model.cpp#L813)：

| 方法 | 输入 | 输出 | embedding | lm_head |
|---|---|---|---|---|
| `forward_tokens_to_hidden` | token ids | hidden | ✅ | ❌ |
| `forward_hidden_states` | hidden | hidden | ❌ | ❌ |
| `forward_hidden_to_token` | hidden | token id | ❌ | ✅ argmax |
| `forward_hidden_to_token_sampled` | hidden | token id | ❌ | ✅ 采样 |

它们共同做三件事：

1. 把输入转成 `scratch_.hidden`；
2. 调 `execute_loaded_layers`；
3. `kv_cache_.set_cur_pos(total_len)`。

`pos_base` 由调用方（驱动 / pipeline actor）传入，决定 RoPE 和 KV 写入位置。

---

## 第 8 站：线性层抽象

看 [core/include/ops/op_linear.h](../core/include/ops/op_linear.h)：

```cpp
class ILinearOp {
    init(K, N, weight)
    forward(input_f16, M, output_f16)
    forward_accumulate(...)       // 可选
    forward_f32_accumulate(...)   // 可选
    forward_argmax(...)           // 可选
    supports_batch(M)
    destroy()
};
```

工厂：

- 板端：[targets/rk3588/src/ops/op_linear.cpp](../targets/rk3588/src/ops/op_linear.cpp)
  - `make_linear` → `AutoNpuLinear` / `SplitKNpuLinear` / `CpuLinear`
- PC：[targets/pc/src/ops/op_linear.cpp](../targets/pc/src/ops/op_linear.cpp)
  - `make_linear` → `CpuLinear` / `GpuLinear`

具体后端：

- [npu_linear_w8.cpp](../targets/rk3588/src/backend/npu_linear_w8.cpp)：INT8 matmul、量化、argmax 快路径；
- [sharded_npu_linear.cpp](../targets/rk3588/src/backend/sharded_npu_linear.cpp)：N 维切 3 片；
- [cpu_linear.cpp](../targets/rk3588/src/backend/cpu_linear.cpp)：fallback。

**要记住：** 模型层只认 `ILinearOp`，不认具体后端。换后端只改工厂。

---

## 第 9 站（可选）：KV 和权重

- [kv_cache.h](../core/include/model/kv_cache.h)：每层一块 `[max_position, kv_dim]` FP16；
- [weight_loader.cpp](../core/src/model/weight_loader.cpp)：safetensors 解析、统一转 FP16。

这两块比较独立，第一遍可以最后看。

---

## 读完后自测

1. `generate` 里 prefill 和 decode 各调用几次 `forward_next_token`？
2. `forward_internal` 和 `execute_loaded_layers` 的区别是什么？
3. head / stage / tail 三种实例，`load` 分别跳过哪一步？
4. 为什么 lm_head 要在层循环之前加载？
5. 为什么板端 fused qkv/gate_up，PC 不 fused？
6. `run_linear_batched_or_throw` 默认为什么是 M=1？
7. `lm_head_argmax_or_fallback` 解决了什么问题？
8. `pos_base` 在分段路径里由谁决定？

---

## 当前代码的两个已知点

1. **两套逐层循环**：`forward_internal` 和 `execute_loaded_layers` 重复，后续应合并；
2. **GPU 分支只在 `execute_loaded_layers`**：PC 全模型 generate 仍走 CPU attention；分段路径才会用 GPU KV。

不影响正确性，但值得下一轮重构处理。

# `qwen2_model.cpp` 实现走读：整个模型是怎么实现的

> 2026-12-23 整理，对应 `core/src/model/qwen2_model.cpp`（约 1544 行）与 `core/include/model/qwen2_model.h`。
> 行号按当前工作树；代码经过切片加载、NPU attention/RoPE、RKNN 子图、量化等实验改动，均不影响下面的主干逻辑。

---

## 1. 类结构与成员（qwen2_model.h）

`Qwen2Model` 是板端和 PC 共用的模型组织层，核心成员：

```cpp
Qwen2Config config_;                       // 结构参数（H/layers/heads/kv_heads/head_dim/IS/V/eps/rope_theta）
BackendKind backend_;                      // kNpu/kNpuSingle/kNpuSharded/kCpu/kGpu/kAuto
PartitionConfig partition_;                // layer_begin/layer_end/include_embedding/include_final_norm_and_head

std::vector<uint16_t> embed_tokens_;       // [V, H] FP16 embedding 查表矩阵
std::vector<std::unique_ptr<TransformerLayer>> layers_;  // 本实例负责的层
std::vector<float> norm_weight_;           // [H] final RMSNorm weight
std::unique_ptr<ILinearOp> lm_head_;       // [H, V] 输出投影（tied embed_tokens 转置）
std::vector<uint16_t> lm_logits_f16_;      // sampling 路径的完整词表输出
std::vector<float> lm_logits_f32_;

KVCache kv_cache_;                         // [层][capacity][kv_dim] FP16 K/V
std::unique_ptr<IAttentionDecodeNpu> attn_npu_;  // decode attention NPU 加速（可选）
int attn_npu_cap_ = 0;
std::unique_ptr<IRopeDecodeNpu> rope_npu_;       // decode RoPE NPU 实验（可选）
std::vector<std::unique_ptr<IQkvRopeRknn>> qkv_rope_rknn_; // QKV+bias+RoPE RKNN 子图（可选）

ForwardScratch scratch_;                   // 前向临时缓冲（hidden/q/k/v/scores/...）
std::vector<float> rope_cos_, rope_sin_;   // 预计算 RoPE cos/sin 缓存
```

- `PartitionConfig` + 四个 `can_*()`：一个实例只加载完整模型的一段（embedding / 几层 / final norm+lm_head），这是双板按层流水线的基础；
- `TransformerLayer`（`core/include/model/transformer_layer.h`）只是每层权重容器：`input_layernorm`、`qkv_proj`（或 q/k/v）、`o_proj`、`post_attention_layernorm`、`gate_up_proj`（或 gate/up）、`down_proj`、q/k/v bias；不含 forward 逻辑，forward 都在 `qwen2_model.cpp` 里统一管理 buffer。

四个能力查询：

```cpp
can_generate_tokens()       : include_embedding && include_final_norm_and_head   // 整模型 forward_next_token
can_tokens_to_hidden()      : include_embedding && !layers_.empty()             // head
can_hidden_to_token()       : !layers_.empty() && include_final_norm_and_head    // tail
can_forward_hidden()        : !layers_.empty()                                  // stage
```

---

## 2. 加载：`load()`（692–860 行）

三个重载最终落到：

```cpp
bool Qwen2Model::load(model_dir, backend, partition, config)
```

流程：

1. **覆盖 config、记录 backend/partition**
   ```cpp
   config_ = config;
   return load(model_dir, backend, partition);
   ```
   三参数重载里：
   ```cpp
   destroy();
   backend_ = backend;
   partition_ = partition;
   ```

2. **解析 safetensors 文件头**
   ```cpp
   TensorMap meta = load_safetensors_meta(model_dir + "/model.safetensors");
   ```
   只读 header（张量名 → dtype/shape/data_offsets），数据按需再读。

3. **计算维度并裁剪层区间**：`H=hidden_size`、`IL=num_hidden_layers`、`kvd=kv_dim()`、`IS=intermediate_size`、`V=vocab_size`；`layer_begin = max(0, partition_.layer_begin)`，`layer_end = partition_.layer_end < 0 ? IL : min(IL, ...)`。

4. **Embedding（735 行）**：`include_embedding` 为真时读 `model.embed_tokens.weight` 到 `embed_tokens_`（FP16 `[V,H]`）。

5. **final norm + lm_head（741 行）**
   - `model.norm.weight` → `norm_weight_`；
   - `lm_head_backend`：NPU 下可由 `RKLLM_LM_HEAD_BACKEND` 选择（默认 NPU），否则跟随 `backend`；
   - `init_linear(lm_head_, ..., "model.embed_tokens.weight", H, V, -1, "lm_head")`：**tied weights**，复用 embedding 权重转置成 `[H,V]`；
   - 注释说明顺序：lm_head 的 B 是 ~622MB 大块 DMA，必须放在层加载之前（内存最充足时）。

6. **NPU 加速对象初始化（760 行附近）**：NPU 后端下创建 `rope_npu_`（`RKLLM_ROPE_NPU`）和 `attn_npu_`（`RKLLM_ATTN_NPU`，容量 `RKLLM_ATTN_NPU_CAP`，默认 4096，clamp 到 `max_position`）。

7. **逐层加载（756 行起）**
   ```cpp
   for (int i = layer_begin; i < layer_end; ++i) {
       std::unique_ptr<TransformerLayer> L(new TransformerLayer());
       std::string pfx = "model.layers." + std::to_string(i) + ".";
       L->input_layernorm = load_tensor_f32(...);          // [H]
       // QKV：NPU 融合 init_fused_qkv_linear → [H, H+2*kvd]
       //      否则 init_linear 分别 q_proj/k_proj/v_proj
       // bias：q_bias [H]、k_bias/v_bias [kvd]，FP32
       // o_proj：init_linear(..., H, H, i, "o_proj")
       // post_attention_layernorm = load_tensor_f32(...)
       // MLP：NPU 融合 init_fused_gate_up_linear → [H, 2*IS]
       //      否则 gate_proj/up_proj 分开
       // down_proj：init_linear(..., IS, H, i, "down")
       layers_[i - layer_begin] = std::move(L);
   }
   ```
   `init_linear()` 的流程（134–152 行）：
   - `load_tensor_f16(sf_path, meta.at(name), /*transpose=*/true)`：PyTorch `[out,in]` → `[in,out]=[K,N]` FP16；
   - `make_linear(backend, layer_idx, role)`：由 targets 工厂创建具体 `ILinearOp`（NPU：`AutoNpuLinear` → 单核 `NpuLinear`/`NpuLinearW8`、三核 `ShardedNpuLinear`、`SplitKNpuLinear`；PC：`CpuLinear`/`GpuLinear`）；
   - `linear->init(K, N, weight)`；失败 `destroy` 并返回 false。

   融合加载函数：`init_fused_qkv_linear`（153 行）把 q/k/v 权重转置后在 N 维拼接成 `[H, H+2*kvd]`；`init_fused_gate_up_linear`（191 行）把 gate/up 拼成 `[H, 2*IS]`。

   同时检查 `<model_dir>/rknn_qkv_rope/layer_<i>.rknn`（`RKLLM_QKV_ROPE_RKNN=1`），存在则创建 `IQkvRopeRknn` 存入 `qkv_rope_rknn_`。

8. **KV Cache（845 行附近）**：
   ```cpp
   kv_cache_.init(static_cast<int>(layers_.size()), c.max_position, kvd);
   ```
   只按本实例加载的层数分配；`#ifdef WORKER_PC_ENABLE_CUDA` 且 `backend_ == kGpu` 时再初始化 `gpu_kv_cache_` 显存镜像。

加载阶段不做任何计算。

---

## 3. 每层前向：`execute_loaded_layers()`（1013–1268 行）

所有分段/双板路径共用的核心计算：

```cpp
for (int li = 0; li < layers_.size(); ++li) {
    TransformerLayer& L = *layers_[li];

    // 1. Input RMSNorm -> S.npu_in (FP16，直接给 NPU 线性层用)
    op_rmsnorm_to_f16(hidden, L.input_layernorm, S.npu_in, seq, H, eps);

    // 2. QKV 投影 -> S.q/S.k/S.v (FP32)
    //    - 普通：run_linear(qkv_proj) + 加 q/k/v bias
    //    - 或 seq==1 且有 qkv_rope_rknn_[li]：一次 RKNN 子图得到 bias+RoPE 后的 q/k/v
    //    - 或非 NPU/分开权重：q/k/v_proj 分别算 + bias

    // 3. RoPE（普通路径需要）：按 pos 从 rope_cos_/rope_sin_ 旋转 q/k
    //    seq==1 && rope_npu_ 时尝试 NPU 版本，失败回落 CPU apply_rope_cached

    // 4. 写 KV Cache：k/v 转 FP16，写到 kv_cache_ 当前层第 (pos_base + sidx) 行

    // 5. Attention：
    //    - CUDA 路径：op_attention_{decode,cuda}
    //    - seq==1 && attn_npu_ && total_len<=cap：attn_npu_->forward(...)
    //      （支持 RKLLM_ATTN_NPU_MULTICORE=1 双核：按 2 个 KV head 分 core0/1）
    //    - 否则：CPU op_attention_decode（decode）/ op_attention（prefill，因果 mask）
    //    GQA：16 Q head 分 2 组共用 2 个 KV head

    // 6. O_proj + 残差：
    run_linear_f32_accumulate_or_throw(L.o_proj, ..., hidden);   // 直接累加到 hidden

    // 7. Post-Attention RMSNorm -> S.npu_in

    // 8. Gate/Up 投影：融合 gate_up_proj（[seq, 2*IS]）或分开 gate/up

    // 9. SwiGLU：swiglu_lut_to_f16 → SiLU(gate) * up → ffn_in [seq, IS]

    // 10. down_proj + 残差：
    run_linear_accumulate_or_throw(L.down_proj, ..., hidden);
}
```

要点：

- **原地更新 `hidden`**：`o_proj`、`down_proj` 输出通过 `forward_accumulate`/`forward_f32_accumulate` 直接加到 `hidden`，残差不需要额外循环；
- **精度边界**：NPU 线性层输入/输出 FP16（`S.npu_in`、`S.qkv_f16` 等）；RMSNorm、RoPE、attention、SwiGLU、残差在 CPU 用 FP32，之间 `op_f32_to_f16`/`f16_to_f32`；
- **层号是局部索引 `li`**：KV Cache、`attn_npu_` 的 `layer_key` 都用本实例层号，所以 head/stage/tail 各自维护自己的层；
- **prefill vs decode**：`seq>1` 一次处理整个 prompt，attention 走带 causal mask 的 `op_attention`；`seq==1` 是 decode，只算当前 token 的 Q/K/V，attention 读缓存里全部历史 K/V；
- **profiling**：每段用 `profile_block(prof.xxx_us, ...)` 包裹，`RKLLM_PROFILE=1` 时打印 `[profile-stages] ... embedding=... rmsnorm=... qkv=... rope=... attention=... o_proj=... gate_up=... silu_mul=... down=... lm_head=...`。

---

## 4. 四条对外前向路径

### 4.1 整模型：`forward_next_token` → `forward_internal`（1279 行起）

```text
embedding：op_embedding_lookup(embed_tokens_, tokens, S.hidden)
  → 每层（与 execute_loaded_layers 逻辑相同，但内联写在此函数里）
  → final RMSNorm（只处理最后一个位置）
  → lm_head：lm_head_argmax_or_fallback(...) → next_token
  → kv_cache_.set_cur_pos(total_len)
```

要求 `can_generate_tokens()`（`include_embedding && include_final_norm_and_head`）。

### 4.2 流水线 head：`forward_tokens_to_hidden`（873–896 行）

- 要求 `can_tokens_to_hidden()`（embedding + 至少一层）；
- `op_embedding_lookup` → `execute_loaded_layers` → FP32 hidden 转 FP16 输出给下一段。

### 4.3 流水线 stage：`forward_hidden_states`（897–922 行）

- 要求 `can_forward_hidden()`（至少一层）；
- 输入 FP16 hidden 转 FP32 到 `scratch_.hidden`；
- `execute_loaded_layers` 跑本层区间 → 转 FP16 输出；
- `kv_cache_.set_cur_pos(total_len)`。

### 4.4 流水线 tail：`forward_hidden_to_token`（923–959 行）/ `forward_hidden_to_token_sampled`（960–1012 行）

- 要求 `can_hidden_to_token()`（至少一层 + final norm/lm_head）；
- 输入 hidden 转 FP32 → `execute_loaded_layers`；
- 取最后一个位置 hidden → `op_rmsnorm(..., norm_weight_, ...)` → 转 FP16；
- **greedy**：`lm_head_argmax_or_fallback`（NPU 支持分片局部 argmax，CPU/GPU 回退完整 forward + argmax）；
- **sampled**：`lm_head_->forward` 得到完整 `[1, V]` logits（可能转 FP32）→ `sample_token_from_logits`（temperature / top-k / top-p / seed）；
- 更新 KV cache position。

`PartitionConfig` 的四个字段对应这四条路径的能力判断（`can_*()`）。

---

## 5. KV Cache

- `KVCache::init(layers_.size(), max_position, kv_dim)`：每层一块 FP16 `[capacity, kv_dim]`；
- **写入**：每层算完 K/V 后按 `pos_base + sidx` 写到对应层缓存；
- **读取**：attention 每次都读 `[0, total_len)` 的全部历史；
- **reset**：`reset_kv_cache()` 只把 `cur_pos_=0`（旧数据不再被读，不 memset 整块），并 reset NPU attention 的 native 缓存；
- **快照/恢复**：`snapshot_kv_state/restore_kv_state` 拷贝/恢复整份 K/V + position，供 Ray 多会话复用（`KVCache::State` 经 pybind 暴露给 Python）。

---

## 6. 采样与停止

- `sample_token_from_logits`（38–127 行）：`temperature<=0` 走 greedy argmax；否则 temperature/top-k/top-p。`seed>=0` 时按 `seed*1000003 + pos` 播种可复现；纯 temperature 路径 O(n) 累积采样（不排序），`top_p<1` 才排序；
- stop token / 重复检测在 `LLMEngine`/`api_server` 层处理，`Qwen2Model` 只负责“输入 token 序列 → 下一个 token/hidden”。

---

## 7. 与其它模块的边界

- **依赖 targets 的工厂**：`make_linear`、`make_attention_decode_npu`、`make_rope_decode_npu`、`make_qkv_rope_rknn`；core 只声明接口，板端/PC 各自实现。
- **依赖 core 的 CPU 算子**：`op_embedding_lookup`、`op_rmsnorm(_to_f16)`、`op_f32_to_f16`、`op_attention(_decode)`、`op_softmax` 等。
- **被上层调用**：`LLMEngine`（`core/src/api/llm_engine.cpp`）以及 pybind/CLI/`qwen2_demo`。
- 所有可选优化（三核分片、SplitK、INT8/W8、NPU attention/多核、NPU RoPE、RKNN QKV+RoPE 子图）都通过成员指针/环境变量/工厂接入；关闭时走原路径。

### `backend_` 的说明

`backend_` 只是枚举变量，不是实现：

```cpp
enum class BackendKind {
    kAuto = 0, kCpu, kGpu, kNpu, kNpuSingle, kNpuSharded,
    CPU = kCpu, NPU = kNpu, NPU_SINGLE = kNpuSingle, NPU_SHARDED = kNpuSharded,
};
using LinearBackend = BackendKind;
using ComputeDevice = BackendKind;
```

| 取值 | 实现类（targets 侧） |
|---|---|
| `kNpu` | `AutoNpuLinear`（自动规划单核/分片/SplitK/INT8） |
| `kNpuSingle` | `NpuLinear`(FP16)/`NpuLinearW8`(INT8) |
| `kNpuSharded` | `ShardedNpuLinear`（3 线程分别绑 NPU core0/1/2） |
| `kCpu` | `CpuLinear` |
| `kGpu` | `GpuLinear`（仅 PC CUDA 构建） |
| `kAuto` | 外壳解析（PC 按 GPU 可用性回退 CPU；板端等价 `kNpu`） |

`qwen2_model.cpp` 里它的用途：`is_npu_backend()` 决定是否走 NPU 专属逻辑；传给 `init_linear → make_linear` 创建具体后端；PC CUDA 下判断是否初始化 `gpu_kv_cache_`。

---

## 8. 一句话总结

```text
load():
  safetensors 解析 → 按 PartitionConfig 加载
  embed_tokens_ / norm_weight_ / lm_head_ / layers_[0..n)
  + KV Cache + 可选 NPU/RKNN 加速对象

forward_*():
  head : embedding → execute_loaded_layers → FP16 hidden
  stage: FP16 hidden → execute_loaded_layers → FP16 hidden
  tail : FP16 hidden → execute_loaded_layers → final norm → lm_head → token
  full : embedding → 各层 → final norm → lm_head → token

execute_loaded_layers() 每层：
  RMSNorm → QKV(+bias+RoPE) → 写 KV → Attention → o_proj+残差
  → RMSNorm → gate_up → SiLU×up → down+残差
```

`qwen2_model.cpp` 是 Qwen2 架构的 C++ 推理实现本体；其它目录分别负责：算子（`core/src/ops`）、权重读取/KV（`core/src/model` 其它文件）、后端实现（`targets/*/src/backend`）、引擎循环（`core/src/api/llm_engine.cpp`）、Python 桥接与 Ray 编排（`bindings/`、`ray_runtime/`）。

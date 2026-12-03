# 02 · 推理内核架构

本文描述 `core/`（共享内核）、`targets/rk3588/`（板端外壳）和 `targets/pc/`（参考实现）的内部结构；分布式编排见 [03-distributed.md](03-distributed.md)，启动命令见 [04-deploy.md](04-deploy.md)。

## 1. 分层

```text
入口层    qwen2_demo / qwen2_chat（单板诊断 CLI）
   │
API 层    LLMEngine（generate / forward_tokens_to_hidden /
   │      forward_hidden_states / forward_hidden_to_token）
   │
模型层    Qwen2Model + TransformerLayer + KVCache + WeightLoader
   │
算子层    attention / rmsnorm / softmax / cast / embedding / linear 接口
   │
后端层    NpuLinearW8 | ShardedNpuLinear | SplitKNpuLinear | CpuLinear
   │
Core      half.h | data_types.h | model_config.h
```

依赖只向下：`core ← backend ← ops ← model ← api ← 入口`。内核不依赖任何网络或传输代码。

## 2. 实际目录

```text
core/                         # 板端与 PC 共用
├── include/
│   ├── backend/   backend_type.h（BackendKind）
│   ├── core/      half.h  data_types.h
│   ├── ops/       op_linear.h  op_attention.h  op_rmsnorm.h
│   │              op_softmax.h  op_cast.h  op_embedding.h
│   ├── model/     qwen2_model.h  kv_cache.h  transformer_layer.h  weight_loader.h
│   └── api/       llm_engine.h  generation_config.h
└── src/
    ├── ops/       op_attention.cpp  op_rmsnorm.cpp  op_softmax.cpp
    │              op_cast.cpp  op_embedding.cpp
    ├── model/     qwen2_model.cpp  kv_cache.cpp  weight_loader.cpp
    └── api/       llm_engine.cpp

targets/rk3588/               # 板端外壳
├── include/
│   ├── core/      model_config.h
│   └── backend/   cpu_linear.h  npu_linear.h  npu_linear_w8.h
│                  sharded_npu_linear.h
├── src/
│   ├── ops/       op_linear.cpp（工厂）
│   ├── backend/   cpu_linear.cpp  npu_linear.cpp  npu_linear_w8.cpp
│   │              sharded_npu_linear.cpp
│   ├── main.cpp   chat_main.cpp
│   └── tools/     probe_matmul_w8.cpp
├── lib/           rknpu2 SDK
├── build-linux.sh
└── CMakeLists.txt

targets/pc/                   # PC 外壳
├── include/
│   ├── core/      model_config.h
│   └── backend/   device_type.h  cpu_linear.h  gpu_linear.h  gpu_kv_cache.h
├── src/
│   ├── ops/       op_linear.cpp（工厂）  op_attention_cuda_stub.cpp
│   │              op_attention_cuda.cu（可选）
│   ├── backend/   device_type.cpp  cpu_linear.cpp  gpu_linear.cpp  gpu_kv_cache.cpp
│   └── main.cpp   chat_main.cpp  gpu_probe.cpp
└── CMakeLists.txt
```

注意：RoPE、SiLU、残差、采样没有独立的 `op_*.cpp`，实现位于 `targets/*/src/model/qwen2_model.cpp`。`worker_arch.md` 等旧文档里列的 `op_rope.h` / `op_silu.h` / `op_elementwise.h` / `op_sampling.h` 在当前代码中不存在。

## 3. CPU / NPU 分工

| 阶段 | 位置 | 说明 |
|---|---|---|
| embedding lookup | CPU | 从权重表查行，转 FP32 |
| RMSNorm | CPU | 逐元素，规模小 |
| QKV projection | NPU | 融合 q/k/v，大矩阵 |
| bias + RoPE | CPU | 逐 head 旋转，实测每层 5–6 µs |
| 写 KV cache | CPU | FP32 → FP16 |
| QKᵀ / softmax / score·V | CPU | decode 时是 `[1,128] × [seq,128]`，多线程 |
| o_proj | NPU | 大矩阵 |
| 残差 + RMSNorm | CPU | |
| gate / up projection | NPU | 融合，三核分片 |
| SiLU(gate) × up | CPU | 逐元素 |
| down_proj | NPU | 3B 需要 SplitK |
| 残差 | CPU | |
| final RMSNorm | CPU | 最后一层 |
| lm_head | NPU | 词表 151936；支持 argmax 快路径 |
| 采样 | CPU | greedy / temperature / top-k / top-p |

单 token（decode）的数据流：

```text
RMSNorm(CPU)
  → qkv(NPU) → bias+RoPE(CPU) → 写 KV(CPU)
  → attention(CPU) → o_proj(NPU) → 残差+RMSNorm(CPU)
  → gate_up(NPU) → SiLU×up(CPU) → down_proj(NPU) → 残差(CPU)
最后一层：final RMSNorm(CPU) → lm_head(NPU) → 采样(CPU)
```

为什么这样分：大矩阵交给 3 核 NPU；小矩阵和逐元素运算留在 CPU。NPU 每次调用有 40–50 µs 固定开销，attention 在 decode 时规模很小，放 NPU 反而更慢。代价是 attention 随上下文长度线性增长（约 0.3 ms/层/千 token 量级）。

## 4. 线性层后端

所有线性层都是 `ILinearOp`，由 `make_linear(backend, layer_idx, role)` 创建。后端类型统一为 `BackendKind`（`core/include/backend/backend_type.h`），并保留 `LinearBackend` / `ComputeDevice` 兼容别名。

| 取值 | 行为 |
|---|---|
| `NPU` | 板端：按 `K*N` 阈值决定单核还是三核分片 |
| `NPU_SINGLE` | 板端：强制单核 |
| `NPU_SHARDED` | 板端：强制按 N 切 3 片，绑 3 个 NPU core |
| `CPU` | 板端 fallback / PC 默认 |
| `GPU` | PC：CUDA 后端，不可用时回退 CPU |
| `AUTO` | PC：按 GPU 可用性解析；板端等价于 NPU |

默认 NPU 路径的实际后端：

- `NpuLinearW8`：INT8 权重 / 激活的 `rknn_matmul`，加载权重时量化，逐行量化输入；lm_head 走 `forward_argmax` 快路径，避免把完整 logits 搬来搬去。
- `ShardedNpuLinear`：把 N 维均分给 3 个 worker 线程，每个线程绑一个 NPU core；带一个线程池，避免每次调用重建线程。
- `SplitKNpuLinear`：当 `K > 10240` 时按 K 均分（例如 11008 → 5504 + 5504），各段结果累加到同一输出。3B 的 `down_proj` 走这条路径。
- `npu_linear.cpp` 里的 FP16 matmul 是早期实现；当前板子的 `rknn_matmul` 建 f16 图会失败（-5），默认不使用。

环境变量可以临时调整策略：

```bash
RKLLM_NPU_AUTO_SHARD=0          # 关闭自动三核分片
RKLLM_NPU_SHARD_MIN_OPS=3000000 # 调整触发分片的 K*N 阈值
RKLLM_LM_HEAD_BACKEND=CPU       # lm_head 切 CPU，排查 NPU 内存问题
```

完整列表见 `targets/rk3588/src/` 中的 `getenv("RKLLM_...")`。

## 5. 权重与内存

- `WeightLoader` 直接解析 safetensors，无第三方依赖；BF16 / FP16 / FP32 统一转 FP16。
- PyTorch 权重是 `[out, in]`，加载时转置成 `[K, N]`，再按后端要求做量化或 native layout 重排。
- 3B 的 embedding 和 lm_head 各约 622MB（151936 × 2048 × 2B）。board1 上两者都要放，内存是主要约束。
- **lm_head 必须在层循环之前加载**：此时进程内存最充足；反过来先加载 12 层再加载 lm_head，`rknn_create_mem(B)` 会失败。
- `max_position` 决定 KV cache 占用，默认截到 16384，可用 `RK3588_MAX_POSITION` 调小。

详细的内存/切分约束见 [03-distributed.md](03-distributed.md)。

## 6. KV Cache

```text
KVCache
  k_cache_[layer] : [max_position, kv_dim]  FP16
  v_cache_[layer] : [max_position, kv_dim]  FP16
  cur_pos : 已写入的 token 数
```

- 每层一块连续内存，attention 直接按指针访问。
- `reset()` 清零；`snapshot` / `restore` 用于 Ray 侧的 session 复用（整段 KV 快照，不是 block 级缓存）。
- 分段模式下，每个 worker 只持有自己层区间的 KV；驱动负责 `pos_base`，各段据此定位 RoPE 和 KV 写入位置。

## 7. 模型加载与分区

`Qwen2Model::load` 接收 `PartitionConfig`：

```cpp
struct PartitionConfig {
    int layer_begin;
    int layer_end;
    bool include_embedding;
    bool include_final_norm_and_head;
};
```

角色映射：

| 模式 | embedding | 层区间 | final norm + lm_head |
|---|---|---|---|
| `full` | ✓ | 全部 | ✓ |
| `head` | ✓ | `[0, head_end)` | ✗ |
| `stage` | ✗ | `[begin, end)` | ✗ |
| `tail` | ✗ | `[tail_begin, num_layers)` | ✓ |

结构参数由 `config.json` 解析后传入；不传时使用 `model_config.h` 的 Qwen2-1.5B 默认值。

## 8. core / targets / bindings

```text
core/              共享：算子实现、KV 与基础头
targets/rk3588/    板端外壳：NPU 后端、模型/引擎、单板诊断 CLI
targets/pc/        PC 外壳：CPU / CUDA 后端
bindings/          pybind11：把两套外壳包装成 runtime.create_engine(target)
```

- 共享算子、attention、KV、`weight_loader`、模型、引擎和 `BackendKind` 已归位到 `core/`；剩余 target-specific 代码是 `op_linear.cpp`（工厂）、各 backend 实现、`cpu_linear.h` 和 `model_config.h`（CLI 默认值）。
- `model_config.h` 的默认值仍按目标不同：板端 3B/16384，PC 1.5B/32768。生产路径由 `config.json` 覆盖；CLI 直接用编译默认值。
- PC 构建启用 CUDA 时，`core/src/model/qwen2_model.cpp` 里的 GPU KV / CUDA attention 分支通过 `WORKER_PC_ENABLE_CUDA` 编入；板端构建不包含这些分支。
- `bindings/python/runtime/engine.py` 暴露统一接口：`load / reset / generate / tokens_to_hidden / hidden_forward / hidden_to_token / hidden_to_token_sampled / snapshot_kv_state / restore_kv_state`。
- `device` 字符串映射：`pc` → `cpu/gpu/auto`；`rk3588` → `npu/auto/single/sharded/npu_single/npu_sharded`。

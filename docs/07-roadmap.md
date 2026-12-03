# 07 · 重构路线：vLLM-shaped 引擎

本文是下一阶段的交接规格。**重构在新仓库进行**；当前仓库继续维护现有可用系统，只做外围整理。

## 1. 结论先行

采用 **vLLM-shaped 自研引擎**：

- 保留现有 C++ NPU 内核、三核分片、SplitK 和双板流水线；
- 借用 vLLM 的分层：`EngineCore / Scheduler / KVCacheManager / Worker / Sampler`；
- 对外保持 OpenAI 兼容 API；
- 不把 vLLM 当作运行时搬过来。

## 2. 为什么不用 vLLM 本体

| 冲突 | 说明 |
|---|---|
| 没有 RK3588 NPU 后端 | 上游只支持 CUDA / ROCm / CPU；非 CUDA 硬件需要 out-of-tree platform plugin + 自定义 attention backend + 每个算子注册 `CustomOp` |
| batching 无收益 | RKNN matmul 必须 `M=1`，NPU 同一时刻只跑一条推理；vLLM 的 continuous batching 换不来吞吐 |
| 不支持按层跨板 | vLLM 的 PP 依赖 NCCL/GPU，没有 head/stage/tail over RPC 的抽象 |
| 社区路径不同 | RK3588 上的事实标准是 RKLLM（`rknn-llm`），`rkllm_server_demo` 从 v1.2.1 起自带 OpenAI 兼容接口 |

值得抄的是工程结构，不是运行时。参考：

- vLLM Plugin System：<https://docs.vllm.ai/en/latest/design/plugin_system/>
- vLLM CustomOp：<https://docs.vllm.ai/en/latest/design/custom_op/>
- Hardware-Agnostic Models in vLLM：<https://pytorch.org/blog/hardware-agnostic-models-in-vllm/>
- Rockchip RKLLM：<https://github.com/airockchip/rknn-llm>

## 3. 目标架构

```text
serving/                 OpenAI HTTP 网关
  └─ engine/             EngineCore：add_request / step / abort / stream
       ├─ scheduler/     请求队列、优先级、抢占、abort、prefix 复用决策
       ├─ kv_cache/      block manager + block table（paged KV）
       ├─ sampler/       temperature / top-k / top-p / repetition penalty
       └─ executor/      调度 → worker
            └─ worker/   rank 抽象：full / head / stage / tail
                 ├─ model/   Qwen2 模型（层区间可配置）
                 ├─ ops/     CPU 算子
                 └─ backend/ NPU(w8) | CPU | CUDA(PC)
transport/               rank 之间：inproc | Ray
deploy/                  切分方案、板端脚本、chroot/venv
bench/                   性能与正确性基线
```

关键决定：

- **用 rank 表达分段**，不再给 head/stage/tail 写三套特例。双板是 `pp_size=2` 的一种，PC 单机是 `pp_size=1`；Ray 和直连 RPC 只是 `Transport` 的两个实现。这样现在并行的两条链路就被统一了。
- **KV 从「每层一大块」换成 block table**，为 prefix cache 和多会话铺路；attention 算子改成按 block id 寻址。
- **Scheduler 默认 batch=1**，但接口按 N 设计。将来硬件支持 `M>1` 或换加速器时，上层不用改。
- **采样放在 tail 板内**，logits 不跨板，保持现有做法。

## 4. 接口契约

```cpp
// EngineCore
RequestId add_request(const Request& req);   // prompt / session / sampling
StepOutput step();                           // 推进一次调度 + 执行
void abort(RequestId id);
std::vector<TokenOutput> take_outputs();     // 流式 token

// Scheduler
std::vector<ScheduledBatch> schedule();
void on_finished(RequestId id);
void on_preempted(RequestId id);

// KVCacheManager
BlockTable allocate(int seq_len);
void free(BlockTable);
BlockId lookup_prefix(const std::vector<int>& tokens);
void append(BlockTable&, const KVTensor&);

// Worker（每个 rank 一个）
void load(const ModelConfig&, const PartitionConfig&);
bool forward_tokens_to_hidden(...);
bool forward_hidden_states(...);
bool forward_hidden_to_token(...);

// Transport
void send(rank, Tensor);
Tensor recv(rank);
```

原则：`EngineCore` 不认识 NPU、Ray、HTTP；`Worker` 不认识调度；`Transport` 不认识模型。

## 5. 现有模块 → 目标模块

| 现有 | 目标 | 处理 |
|---|---|---|
| `core/src/model/qwen2_model.cpp` | `engine/worker/model/` | 保留计算逻辑，拆出调度与生成循环 |
| `targets/rk3588/src/ops/*` | `engine/worker/ops/` | 保留 |
| `targets/rk3588/src/backend/npu_linear_w8.cpp` 等 | `engine/worker/backend/npu/` | 保留，补统一接口 |
| `targets/rk3588/src/backend/cpu_linear.cpp` | `engine/worker/backend/cpu/` | 保留 |
| `core/src/api/llm_engine.cpp` | `engine/engine_core.cpp` | 重写为 `add_request/step/abort` |
| `core/src/model/kv_cache.cpp` | `engine/kv_cache/` | 替换为 block manager |
| `core/src/model/weight_loader.cpp` | `engine/worker/model/` | 保留 |
| `core/src/ops/*` | `engine/worker/ops/` | 保留，继续合并分叉算子 |
| `core/include/backend/backend_type.h` | `engine/backend/` | 统一 `BackendKind` |
| `targets/{rk3588,pc}/src/ops/op_linear.cpp` | `engine/backend/` | 合并为后端注册机制 |
| `targets/pc/src/backend/gpu_linear.cpp` | `engine/worker/backend/cuda/` | 保留，迁入共享 core |
| `targets/pc/src/ops/*` | 与 `targets/rk3588` 的工厂合并 | 消除双胞胎 |
| `ray_runtime/rr/engine/actors.py` | `transport/ray/` + `serving/` | 拆出编排与传输 |
| `ray_runtime/rr/server/api_server.py` | `serving/` | 保留，去掉 actor 细节 |

原生 C++ RPC 控制面（`worker_rpc_server`、`worker_pc_rpc_server`、`scheduler/`、`common/protocol.h`）已移除，不再迁入新架构。

## 6. 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M0 | 新仓骨架 + golden 基线（固定 prompt / greedy 的 token 序列、延迟） | 基线可一键复现 |
| M1 | 抽出共享 core，worker 与 worker-pc 合并，backend 目录化 | 单板输出与基线逐位一致 |
| M2 | 新 `EngineCore` + `Worker(rank)`，先跑单板 full | 输出一致，延迟不退化 |
| M3 | paged KV + block manager + prefix cache | 多轮第二轮 prefill 明显加速；单轮结果不变 |
| M4 | scheduler：队列、流式、abort、多会话 | 并发不串会话，可中断 |
| M5 | pipeline rank 落到 `Transport`，实现 Ray | 双板复现基线 |
| M6 | serving 收敛（OpenAI API、metrics），下线旧入口 | 只保留一套主链路 |

每个里程碑都跑同一套 golden test，避免「重构完了不知道对不对」。

## 7. 新仓边界

- 新仓从 M0 开始，独立于当前仓库；当前仓库不改 C++ 内核和板端部署。
- 现有系统继续可用，作为新仓的对照实现和回退方案。
- 模型切分、`rk3588_serve.json` 可以直接复用；原生 RPC 协议已随控制面移除。
- 新仓的第一份文档就是本文的扩展版，而不是复制当前的 01–06。

## 8. 风险

| 风险 | 应对 |
|---|---|
| 抽共享 core 时破坏板端 | M1 先做，golden test 锁输出，单板验证后再动双板 |
| paged KV 与 CPU attention 的寻址开销 | 先测量再决定 block 大小；保留连续 KV 作为 fallback |
| Ray 版本升级导致 actor API 变化 | 固定 Ray 版本，保留一组 transport 契约测试 |
| 新仓范围膨胀 | 不做 continuous batching、不做 GPU/NPU 混合调度，除非硬件变化 |

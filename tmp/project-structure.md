# 项目结构梳理 & 重构前后对比

> 2026-12-15 整理，对应仓库 `rk3588-npu`，当前分支 `exp/attention-npu-probe`（含未提交实验改动）。
> 构建/入口的详细命令另见 `tmp/compile-structure.md`。

---

## 一、项目定位

在 RK3588 NPU 上运行 Qwen2 系列模型（Qwen2-1.5B / Qwen2.5-3B），支持：

1. **PC 参考实现**（CPU / 可选 CUDA）——正确性验证与 golden 回归基线
2. **单板全模型**——一块 RK3588 加载全部权重生成
3. **双板按层流水线**——board1 head + tail，board2 stage，Ray 编排，OpenAI 兼容 HTTP API

硬约束：

- RK3588 单板 8GB 内存放不下 3B 全模型（~6.2GB 权重 + 系统/Ray），所以按 Transformer 层切开；
- 板端只有 C++ 推理内核，Python（Ray / tokenizer / HTTP）跑在板子的 chroot 环境里；
- NPU 只做线性层大矩阵（`rknn_matmul`）；RMSNorm、RoPE、Attention、Softmax、SiLU、残差、采样都在 CPU；
- `rknn_matmul` M=1 逐 token 调用，每次调用有固定开销（~40–50µs）；K ≤ 10240，3B 的 `down_proj`（K=11008）必须 SplitK。

---

## 二、当前目录结构

```text
rk3588-npu/
├── core/                        ★ 共享推理内核（平台无关 + 平台接口）
│   ├── include/
│   │   ├── api/                 llm_engine.h、generation_config.h
│   │   ├── model/               qwen2_model.h、transformer_layer.h、
│   │   │                        kv_cache.h、weight_loader.h
│   │   ├── ops/                 op_linear.h（只声明）、op_attention.h、
│   │   │                        op_attention_npu.h（接口）、op_rope_npu.h（接口）、
│   │   │                        op_rmsnorm.h、op_softmax.h、op_cast.h、op_embedding.h
│   │   ├── backend/             backend_type.h（统一 BackendKind 枚举）
│   │   └── core/                half.h、data_types.h
│   ├── src/
│   │   ├── api/llm_engine.cpp           引擎 API（generate / 分段 forward / 采样 / KV 快照）
│   │   ├── model/qwen2_model.cpp        ★ load / execute_loaded_layers / forward_* / 采样
│   │   ├── model/kv_cache.cpp           KV Cache 分配、快照、恢复
│   │   ├── model/weight_loader.cpp      零依赖 safetensors 解析与读取
│   │   └── ops/                         CPU 算子：op_rmsnorm / op_softmax /
│   │                                    op_cast / op_embedding / op_attention
│   ├── CMakeLists.txt           -> libcore_common.a
│
├── targets/rk3588/              ★ 板端外壳（只在板端构建的东西）
│   ├── include/backend/         npu_linear.h、npu_linear_w8.h、sharded_npu_linear.h、cpu_linear.h
│   ├── include/core/            model_config.h（3B 默认：2048/36 层/11008/max_pos=16384）
│   ├── src/backend/             NpuLinear / NpuLinearW8 / ShardedNpuLinear / CpuLinear
│   ├── src/ops/                 op_linear.cpp（make_linear 工厂 + AutoNpuLinear +
│   │                            SplitKNpuLinear）、op_attention_npu.cpp、op_rope_npu.cpp
│   ├── src/main.cpp             qwen2_demo（token id 命令行）
│   ├── src/chat_main.cpp        qwen2_chat（stdin/stdout REPL）
│   ├── src/tools/               probe_matmul_w8.cpp、probe_attention_npu.cpp
│   ├── lib/rknpu2/              RKNN SDK 头文件 + librknnrt.so（板端 aarch64）
│   └── CMakeLists.txt           -> libworker_core.a + qwen2_demo/qwen2_chat/probe_*
│
├── targets/pc/                  ★ PC 外壳
│
├── bindings/                    ★ C++ 内核 → Python 的唯一桥
│   ├── src/pc_engine_module.cpp      PyPcEngine -> pc_engine*.so
│   ├── src/rk3588_engine_module.cpp  PyRk3588Engine -> rk3588_engine.so
│   ├── python/runtime/engine.py      create_engine("pc"|"rk3588") 适配器 + GenerateResult
│   ├── python/runtime/*.so           构建产物（pc 本机 / rk3588 交叉）
│   └── CMakeLists.txt                汇总 core + targets，出 pybind 模块
│
├── ray_runtime/                 ★ Python 编排、HTTP、客户端、压测（无构建）
│   ├── rr/
│   ├── assets/chat_page.html         网页聊天页
│   └── *.py                          顶层兼容 shim（真实实现在 rr/）
│
├── models/                      纯数据：权重、config.json、tokenizer、
│                                shard-board1/2、rk3588_serve.json（切分计划）
├── scripts/                     合并/切分 safetensors、模型下载/结构图、环境脚本、
│                                benchctl.sh（本分支新增）
├── tests/golden/                PC CPU 固定输入 greedy 回归基线（expected.json / run_pc.py/sh）
├── docs/                       正式文档 01–08（08-baseline 本分支新增）；archive/ 历史归档
├── tmp/                        实验文档与临时脚本（gitignored，不入库）
├── presentation.md
├── requirements.txt
└── .sysroot/                   交叉编译 rk3588_engine.so 用的 Python 3.10 头文件
```

### 分层依赖

```text
入口层   ray_runtime (Python/Ray/HTTP) / pybind 模块 / C++ CLI
   │
API 层   LLMEngine（api/llm_engine.h）
   │
模型层   Qwen2Model + TransformerLayer + KVCache + WeightLoader
   │
算子层   ILinearOp / IAttentionDecodeNpu / IRopeDecodeNpu / CPU ops
   │
后端层   targets/rk3588: NPU(W8/分片/SplitK)/CPU   |   targets/pc: CPU/CUDA/GPU KV
```

依赖只向下，`core` 不含网络/分布式代码；平台相关部分通过各 target 的工厂（`make_linear` 等）注入。

### 一次推理数据流

```text
整模型 / 单板：
tokens → op_embedding_lookup → execute_loaded_layers（每层：
  RMSNorm → QKV → RoPE → 写 KV Cache → Attention → O_proj+残差
  → RMSNorm → gate_up → SwiGLU → down_proj+残差）
  → final RMSNorm → lm_head（tied embed_tokensᵀ）→ argmax/采样 → next token

双板流水线（3B：head [0,4) / stage [4,24) / tail [24,36)）：
board1 head:  tokens → embedding → 0..3 层 → hidden FP16
        ══> board2 stage: 4..23 层 → hidden FP16
        ══> board1 tail: 24..35 层 → final norm → lm_head → next token
```

- 分区由 `PartitionConfig { layer_begin, layer_end, include_embedding, include_final_norm_and_head }` 描述；
- 每块板只加载自己负责的权重与对应层的 KV Cache；
- 板间只传 FP16 hidden states；`pos_base` 由 pipeline actor 统一推进；
- 会话复用是 actor 级整段 KV 快照/恢复，不是 paged prefix cache。

---

## 三、与重构前的结构对比

重构发生在四个连续 commit（都在 `2f0d5d7` 之后）：

| commit | 主题 | 主要动作 |
|---|---|---|
| `1ade6f2` | 重建文档体系、清理死代码并纳入 HTTP API 工具 | 删除 `board_queue/`；文档重建为 `docs/01–08`，旧文档移入 `docs/archive/`；`ray_runtime/api_server.py` 等纳入仓库 |
| `1b4ceda` | 移除原生 RPC 控制面，统一到 Ray | 删除 `scheduler/`（约 30 个文件）、`common/include/distributed/protocol.h`（710 行）、`worker*-pc` 里的 `network/` 与 `worker_rpc_server`；分布式只保留 Ray 路径 |
| `690b032` | 拆分 ray_runtime、补充 golden 基线并整理 models | `ray_runtime/*.py` 的大文件拆进 `rr/{engine,server,common,client,tools}/`，顶层保留 shim；新增 `tests/golden/`；`models/download_instruct.py`、`model_graph.py` 移到 `scripts/` |
| `d8bd812` | 抽取共享 core，合并模型与引擎 | 新建 `core/`；`worker/` → `targets/rk3588/`，`worker-pc/` → `targets/pc/`；模型/引擎/算子去重；`BackendKind` 统一后端枚举 |

### 3.1 重构前的目录结构（`2f0d5d7`）

```text
rk3588-npu/
├── worker/                板端完整实现（56 个文件）
│   ├── include/api, include/model, include/ops, include/core, include/backend/...
│   ├── include/network/ + src/network/ + src/worker_rpc_server.cpp
│   ├── src/api, src/model, src/ops, src/backend, src/main.cpp, src/chat_main.cpp
│   ├── src/tools/probe_matmul_w8.cpp
│   ├── lib/rknpu2/、build-linux.sh、pre_start.sh、rate_test.sh
│   └── CMakeLists.txt
├── worker-pc/             PC 完整实现（43 个文件，与 worker 大量重复）
│   ├── include/api, include/model, include/ops, include/core, include/backend/...
│   ├── include/network/ + src/network/ + src/worker_rpc_server.cpp
│   ├── src/api, src/model, src/ops（含 CUDA）, src/backend, src/main.cpp, src/chat_main.cpp
│   └── CMakeLists.txt
├── scheduler/             原生 C++ 调度器 + RPC 控制面（约 30 个文件）
│   ├── include/coordinator.h、worker_interface.h、registry/、strategy/、
│   │           tokenizer/、network/rpc_client.h ...
│   ├── src/corresponding .cpp
│   └── tools/scheduler_cli.cpp、distributed_*_demo.cpp、ray_generate.py ...
├── common/include/distributed/protocol.h   板间 RPC 协议（710 行）
├── board_queue/           板端任务队列（实验性，后被删）
├── bindings/              pybind11 绑定（pc_engine / rk3588_engine）
├── ray_runtime/           扁平脚本：actors.py(~980行)、api_server.py(~1127行)、
│                          serve_worker.py、chat.py、bench_*.py ...
├── models/                权重 + download_instruct.py + model_graph.py
├── scripts/               merge/split safetensors 等
├── test/test.py
└── docs/                  12 个平铺文档（project_overview / build_and_run /
                           running_guide / worker_arch / scheduler_design ...）
```

### 3.2 关键差异对比表

| 维度 | 重构前（`2f0d5d7`） | 重构后（`d8bd812` / 当前） |
|---|---|---|
| 核心代码位置 | `worker/` 与 `worker-pc/` **各存一份完整实现** | 抽出 `core/`，板端/PC 只保留外壳 `targets/rk3588/`、`targets/pc/` |
| 代码重复 | 两边 34 个相对路径同名文件，其中 16 个内容完全相同；`qwen2_model.cpp`、`llm_engine.cpp` 各维护两份且已经漂移 | 模型、引擎、KV、weight_loader、纯 CPU 算子只保留一份 `core/` |
| 平台差异表达 | 两份代码各自复制修改（例如 PC 版多了 `gpu_kv_cache.h`、`device_type.h`；板端版多了 NEON/LUT/采样优化） | 平台差异集中到：`BackendKind` 枚举、`make_linear` 工厂、`op_attention_npu`/`op_rope_npu` 工厂（PC 返回 nullptr 桩）、`model_config.h` 默认值、`#ifdef WORKER_PC_ENABLE_CUDA` |
| 后端类型 | 板端 `LinearBackend`（NPU/NPU_SINGLE/NPU_SHARDED/CPU）与 PC `ComputeDevice`（CPU/GPU/AUTO）是两套枚举 | 统一 `BackendKind`（`core/include/backend/backend_type.h`），旧名保留为别名过渡 |
| 设备选择策略 | 写在模型/引擎内部 | 上移到外壳（PC CLI / binding 调 `resolve_device_config`；板端由 `op_linear` 内部的规划器决定） |
| GPU 代码隔离 | PC 的 `qwen2_model.h` 直接包含 `gpu_kv_cache.h`，GPU 分支与公共逻辑混在一起 | `core` 里 GPU 分支全部包在 `#ifdef WORKER_PC_ENABLE_CUDA` 中；PC 未启用 CUDA 时 `core` 照常编译 |
| 分布式控制面 | C++ `scheduler/` + `common/protocol.h` 原生 TCP/RPC + `worker_rpc_server`；同时又有 Ray 方案，两套并存 | 删除原生 RPC 全部代码，统一到 Ray（`ray_runtime/rr/`）；板间只由 Ray actor 传 FP16 hidden |
| 板端任务队列 | `board_queue/` 独立 C++ 模块 | 删除 |
| Python 编排代码 | `ray_runtime/` 平铺大文件（`actors.py` ~980 行，`api_server.py` ~1127 行，client/tool 混在一起） | 拆为 `rr/engine`、`rr/server`、`rr/common`、`rr/client`、`rr/tools` 包；顶层 `*.py` 仅保留兼容 shim |
| 模型/脚本边界 | `models/` 里混有 `download_instruct.py`、`model_graph.py`；`test/test.py` 占位 | `models/` 只放权重/配置/切分计划；脚本归 `scripts/`；回归基线归 `tests/golden/` |
| 测试基线 | 无自动化回归 | `tests/golden/`：固定输入 + greedy，`expected.json` 逐 token 对比（PC CPU） |
| 文档组织 | `docs/` 12 个平铺文件，含设计/部署/分工/历史记录 | `docs/01–08` 正式文档（概览/架构/分布式/部署/API/性能/路线图/基线），历史文档进 `docs/archive/` |
| 构建入口 | `worker/` 和 `worker-pc/` 两个独立 CMake 工程，与 `bindings/` 各自重复配置 include/source | `core/CMakeLists.txt` 作为子工程被两侧复用；`bindings/CMakeLists.txt` 统一编排 pc / rk3588 两个构建 |
| 抽取 core 时的行为修正 | 板端有 `forward_argmax` 快路径，PC 后端没有，逻辑各写一份 | `core` 新增 `lm_head_argmax_or_fallback`，PC/CPU/GPU 统一走 fallback；`can_*()` 能力查询集中到 `Qwen2Model` |
| 采样/性能统计等 | 两份实现，功能不完全对齐 | 统一收进 `core/src/model/qwen2_model.cpp`（采样、profiling、NPU RoPE/attention 分支都在同一份代码里） |

### 3.3 为什么这样改（重构前的问题）

1. **双份实现漂移**：`worker/` 和 `worker-pc/` 各有一份 `qwen2_model.cpp`（约 1000+ 行）和 `llm_engine.cpp`。新功能（采样、性能拆解、分段 forward、KV 快照）要改两遍，PC 版和板端版结构逐渐分叉（PC 版有单独的 `ensure_scratch/apply_rope/add_bias` 实现，板端版用 LUT/NEON 优化）。
2. **两套控制面并存**：`scheduler/` + `common/protocol.h` 的原生 RPC 与 `ray_runtime/` 的 Ray 方案重复，部署和排障复杂；实际生产路径已经统一到 Ray，原生 RPC 成了死代码（`1b4ceda` 整体删除）。
3. **平台差异散落**：设备枚举、CUDA 头文件包含、`model_config.h` 默认值分散在两个目录的复制品里，容易改漏。
4. **文档/脚本/测试混杂**：`models/` 混脚本、`docs/` 平铺历史文档、没有回归基线，重构后通过 `scripts/`、`tests/golden/`、`docs/01–08 + archive/` 归类。

### 3.4 重构后仍然保留的“有意的重复/差异”

- `targets/rk3588/include/core/model_config.h` 与 `targets/pc/include/core/model_config.h` 仍各一份（默认模型参数不同：板端默认 3B + max_pos 16384，PC 默认 1.5B + max_pos 32768）；CMake 的 include 顺序让 target 自己的头文件优先于 `core/include`。
- `targets/*/include/backend/cpu_linear.h` 两侧内容略有差异（注释/用途说明不同），实现文件各自保留。
- `targets/rk3588/` 与 `targets/pc/` 的 `src/ops/op_linear.cpp` 是**工厂契约的两个实现**：共同声明在 `core/include/ops/op_linear.h`，具体返回哪种后端由外壳决定。新增平台算子时需要在 `core/include/ops/` 定义接口、在两个 target 的 `src/ops/` 各给实现（无此能力的平台给空桩）。
- `core/src/model/qwen2_model.cpp` 与 `core/src/api/llm_engine.cpp` 位于 `core/` 但**不编进 `core_common`**，而是被两个 target 的 `SHARED_SOURCES` 各编一份进各自核心库，因为要链接平台工厂符号。

### 3.5 当前工作树相对重构后 HEAD 的额外改动（未提交，`exp/attention-npu-probe`）

结构相关的新增/修改：

- 新增平台算子接口与实现：`core/include/ops/op_attention_npu.h`、`core/include/ops/op_rope_npu.h`；`targets/rk3588/src/ops/op_attention_npu.cpp`（真实实现）、`op_rope_npu.cpp`；`targets/pc/src/ops/` 下同名空桩文件；`qwen2_model.h/cpp` 增加 `attn_npu_`、`rope_npu_`、`attn_npu_cap_` 与分支回落逻辑。
- 新增微基准工具：`targets/rk3588/src/tools/probe_attention_npu.cpp`（CMake 里作为独立可执行目标，不依赖整个 `worker_core`）。
- 新增实验/基线配套：`docs/08-baseline.md`、`scripts/benchctl.sh`、`docs/06-performance.md`/`01-overview.md` 更新；`ray_runtime/rr/common/ray_common.py` 小改。
- `llm_engine.cpp`、`qwen2_model.cpp` 增加约 150 行 NPU attention/RoPE 相关路径与开关（`RKLLM_ATTN_NPU_CAP`、`RKLLM_ROPE_NPU` 等）。

这部分仍遵循重构后的分层：接口在 `core/include/ops/`，板端实现和 PC 空桩在各自 `src/ops/`，模型层只做“尝试 NPU、失败回落 CPU”的分支。

---

## 四、新旧结构对照一句话

- **重构前**：`worker/`（板端）和 `worker-pc/`（PC）各自拥有完整的模型+引擎+算子副本，加上 `scheduler/` + `common/protocol.h` 原生 RPC 控制面，以及扁平的 `ray_runtime/` 脚本和混杂的 `models/`/`docs/`。
- **重构后**：`core/` 放共享内核，`targets/rk3588/` 和 `targets/pc/` 只放平台外壳（NPU/CUDA 后端、工厂、默认配置、CLI、工具），`bindings/` 做唯一 Python 桥，`ray_runtime/rr/` 做唯一分布式控制面，`tests/golden/` 做回归，`docs/01–08 + archive/` 做文档分层。新增算子的模式固定为“core 定义接口 + 两个 target 各自实现/空桩”。

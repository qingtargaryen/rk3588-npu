# 编译结构与入口说明

> 2026-12-14 整理。对应仓库 `rk3588-npu` 当前工作树。

## 1. 总览：四种产物，三条构建路径

仓库里 C++ 部分由 **4 个 CMake 工程**组成（`core/` 不是一个独立工程入口，而是被其它工程 `add_subdirectory` 复用）：

```text
bindings/CMakeLists.txt  ──┬──> add_subdirectory(targets/pc)      ──> libworker_pc_core.a  ──> pc_engine.so（本机编译）
                           └──> add_subdirectory(targets/rk3588)  ──> libworker_core.a     ──> rk3588_engine.so（交叉编译）
targets/rk3588/CMakeLists.txt ──> qwen2_demo / qwen2_chat / probe_matmul_w8 / probe_attention_npu（交叉编译）
targets/pc/CMakeLists.txt     ──> qwen2_pc_demo / qwen2_pc_chat / worker_pc_gpu_probe（本机编译）
        └── 都依赖 add_subdirectory(core) ──> libcore_common.a（共享纯 CPU 算子，与平台无关）

ray_runtime/  ── 纯 Python，无构建步骤（仅需 PYTHONPATH 指向 bindings/python）
```

产物一览：

| 产物 | 构建方式 | 位置 | 谁在用 |
|---|---|---|---|
| `libcore_common.a` | 任意 target 构建时自动构建 | `<build>/core_build/` | 下面两个核心库 |
| `libworker_core.a` | `./targets/rk3588/build-linux.sh`（交叉） | `targets/rk3588/build/aarch64/` | 板端 CLI、`rk3588_engine.so` |
| `libworker_pc_core.a` | `cmake -S bindings`（本机） | `bindings/build/worker-pc-build/` | PC CLI、`pc_engine*.so` |
| `qwen2_demo` / `qwen2_chat` | 同上（交叉） | `targets/rk3588/install/` | 板端直接命令行/REPL |
| `probe_matmul_w8` / `probe_attention_npu` | 同上（交叉） | `targets/rk3588/install/` | 板端 NPU 微基准工具 |
| `qwen2_pc_demo` / `qwen2_pc_chat` / `worker_pc_gpu_probe` | `cmake -S bindings` | `bindings/build/worker-pc-build/` | PC 本地调试 |
| `pc_engine.cpython-311-x86_64-linux-gnu.so` | `cmake -S bindings -B bindings/build` | `bindings/python/runtime/` | Py3.11，PC 参考实现 / golden 测试 |
| `rk3588_engine.so` | 交叉编译（CMake 或手工 g++，见下） | `bindings/python/runtime/` → 部署到 `/opt/rk3588-ray/python/runtime/` | 板端 Ray actor |

`targets/rk3588/install/` 里的 `librknnrt.so` 是 `cmake --install` 从 `targets/rk3588/lib/rknpu2/...` 拷出来的运行库。

## 2. 源码分层与“共享 / 外壳”切分

```text
core/include/                core/src/
├── api/                     ├── api/llm_engine.cpp        ← SHARED
│   llm_engine.h             │
│   generation_config.h      ├── model/qwen2_model.cpp     ← SHARED
├── model/                   ├── model/kv_cache.cpp        ← core_common
│   qwen2_model.h            ├── model/weight_loader.cpp   ← core_common
│   transformer_layer.h      └── ops/                      ← core_common
│   kv_cache.h                   op_rmsnorm.cpp
│   weight_loader.h              op_softmax.cpp
├── ops/                         op_cast.cpp
│   op_linear.h (仅接口)          op_embedding.cpp
│   op_attention.h               op_attention.cpp
│   op_attention_npu.h (仅接口)
│   op_rope_npu.h (仅接口)
│   op_rmsnorm/softmax/cast/embedding.h
├── core/  data_types.h, half.h
└── backend/backend_type.h  (BackendKind 统一枚举：kCpu/kGpu/kNpu/...)
```

`core/` 只放**平台无关**的实现；**平台相关**的东西由 `targets/<platform>/` 提供：

| 能力 | `core/` 里 | `targets/rk3588/` 提供 | `targets/pc/` 提供 |
|---|---|---|---|
| 线性层工厂 `make_linear()` | 只有声明（`op_linear.h`） | `src/ops/op_linear.cpp`：`AutoNpuLinear`（自动规划单核/分片/INT8、K>10240 走 `SplitKNpuLinear`）、`make_linear` 返回 NPU/CPU 实现 | `src/ops/op_linear.cpp`：返回 `CpuLinear` / `GpuLinear` |
| 线性层后端 | — | `backend/npu_linear*.cpp`、`sharded_npu_linear.cpp`、`cpu_linear.cpp` | `backend/cpu_linear.cpp`、`gpu_linear.cpp`、`gpu_kv_cache.cpp`、`device_type.cpp` |
| decode attention NPU 加速 | 接口 `IAttentionDecodeNpu` | `src/ops/op_attention_npu.cpp`（真实 rknn_matmul 实现） | `src/ops/op_attention_npu.cpp`（返回 `nullptr`，回退 CPU） |
| decode RoPE NPU | 接口 `IRopeDecodeNpu` | `src/ops/op_rope_npu.cpp`（实验实现，`RKLLM_ROPE_NPU=1` 启用） | 同上，返回 `nullptr` |
| `Qwen2Config` 默认值 | — | `include/core/model_config.h`（3B 默认：2048/36 层/11008/max_pos 16384） | `include/core/model_config.h`（1.5B 默认：1536/28 层/8960/max_pos 32768） |
| CUDA | — | — | `src/ops/op_attention_cuda.cu`，CMake 自动探测 CUDA toolkit，找到则定义 `WORKER_PC_ENABLE_CUDA=1` |

注意：
- `core/src/model/qwen2_model.cpp` 和 `core/src/api/llm_engine.cpp` **不在** `core/CMakeLists.txt` 里，而是由每个 target 的 `SHARED_SOURCES` 各自编进 `worker_core` / `worker_pc_core`。因为它们要调用平台工厂（`make_linear`、`make_attention_decode_npu` 等），必须跟对应 target 的后端链在一起。
- 两个 target 各有一份 `include/core/model_config.h` 和 `include/backend/cpu_linear.h`，内容（默认值/注释）有差异。CMake 的 `include_directories` 顺序是 **target 的 `include` 在前、`core/include` 在后**。`qwen2_model.cpp` 里的 `#include "core/model_config.h"` 因此解析到 target 自己的那份——这是有意的“默认配置按平台区分”。
- `transformer_layer.h` 只做权重容器，forward 逻辑统一写在 `qwen2_model.cpp`。
- 板端编译选项：`-O3 -ffast-math -funroll-loops -march=armv8.2-a+fp16`（aarch64 时）；PC 额外尝试 `-march=native`；C++ 标准 `core/targets` 为 C++14/17、`bindings` 与 `targets/pc` 为 C++17。

### 依赖关系图（链接视角）

```text
qwen2_demo / qwen2_chat / probe_matmul_w8
        └── libworker_core.a
                ├── targets/rk3588: op_linear.cpp, op_attention_npu.cpp, op_rope_npu.cpp
                │                   cpu_linear.cpp, npu_linear.cpp, npu_linear_w8.cpp, sharded_npu_linear.cpp
                ├── shared:         core/src/model/qwen2_model.cpp, core/src/api/llm_engine.cpp
                ├── libcore_common.a  (rmsnorm/softmax/cast/embedding/attention + kv_cache + weight_loader)
                └── librknnrt.so, m, pthread
rk3588_engine.so ── pybind11 + libworker_core.a + libcore_common.a(静态链接时需显式带上) + librknnrt

qwen2_pc_demo / qwen2_pc_chat / worker_pc_gpu_probe
        └── libworker_pc_core.a
                ├── targets/pc:  op_linear.cpp, op_attention_npu.cpp(空), op_rope_npu.cpp(空), op_attention_cuda_stub.cpp
                │                 cpu_linear.cpp, gpu_linear.cpp, gpu_kv_cache.cpp, device_type.cpp
                ├── shared:       qwen2_model.cpp, llm_engine.cpp
                └── libcore_common.a + m + pthread (+ cudart, cublas 若启用 CUDA)
pc_engine*.so ── pybind11 + libworker_pc_core.a
```

`probe_attention_npu` 是特例：不拉 `worker_core`，只编 `probe_attention_npu.cpp + op_attention_npu.cpp + op_rope_npu.cpp + core op_attention.cpp + op_softmax.cpp`，方便在没完整模型的板子上单独编。

## 3. 运行时调用链与入口

### 3.1 主链路（分布式 / HTTP）

```text
HTTP / OpenAI SDK / 网页
  └─ ray_runtime/api_server.py（真实实现 rr/server/api_server.py；只做 HTTP/JSON/ChatML/tokenize，不加载权重）
      └─ ray.get_actor("full-model-worker") → DistributedPipelineActor（rr/engine/actors.py）
           ├─ HeadWorkerActor   board1: tokens_to_hidden
           ├─ StageWorkerActor  board2: hidden_forward
           └─ TailWorkerActor   board1: hidden_to_token(_sampled)
                │
                ▼
        bindings/python/runtime/engine.py :: create_engine("rk3588") → Rk3588EngineAdapter
                │  importlib.import_module(".rk3588_engine")
                ▼
        rk3588_engine.so（bindings/src/rk3588_engine_module.cpp）
           PyRk3588Engine::load(model_dir, backend, layer_begin, layer_end,
                                include_embedding, include_final_norm_and_head, config)
                │  parse_qwen2_config(dict) 由 Python 从 config.json 解析后传入
                ▼
        LLMEngine（core/src/api/llm_engine.cpp）→ Qwen2Model（core/src/model/qwen2_model.cpp）
                │  load() 时按 partition 只加载自己的层 + embedding/lm_head，并按 BackendKind 走 make_linear()
                ▼
        ILinearOp：npulinear / sharded / split-K（板端），CpuLinear / GpuLinear（PC）
```

启动入口是 `ray_runtime/rr/server/serve_worker.py`（顶层 `ray_runtime/serve_worker.py` 只是兼容 shim）：解析 `model_dir`、`--target pc|rk3588`、`--mode full|distributed`、`--num-stages`、`--head-end/--tail-begin`（优先级：命令行 > `<model_dir>/rk3588_serve.json` > 启发式），在 Ray 里创建 detached actor。`FullModelWorkerActor` 走 `engine.generate()`；`DistributedPipelineActor` 把模型切成 head/stage/tail 三个（或更多）actor，按 `tokens_to_hidden → hidden_forward → hidden_to_token(_sampled)` 驱动流水线。

板间只传 FP16 hidden states（`vector<uint16_t>`），每个 actor 通过 `load` 的 `layer_begin/layer_end/include_embedding/include_final_norm_and_head` 决定自己持有哪些权重，正好对应 `Qwen2Model` 上那四个 `can_*()` 能力判断。

### 3.2 PC 参考 / 回归测试入口

```text
tests/golden/run_pc.sh
  └─ tests/golden/run_pc.py
       └─ runtime.create_engine("pc") → PcEngineAdapter → pc_engine*.so
            └─ PyPcEngine（bindings/src/pc_engine_module.cpp）→ LLMEngine → Qwen2Model
                 └─ CpuLinear / GpuLinear（op_linear.cpp 工厂）
```

`bindings/python/runtime/engine.py` 是唯一 Python 适配层：`create_engine("pc"|"rk3588")` 返回 `_ModuleEngineAdapter` 子类，统一暴露 `load/reset/destroy/snapshot_kv_state/restore_kv_state/generate/tokens_to_hidden/hidden_forward/hidden_to_token/hidden_to_token_sampled`。

### 3.3 C++ 直接入口（诊断用）

| 可执行文件 | 源文件 | 用法 |
|---|---|---|
| `qwen2_demo`（板端） | `targets/rk3588/src/main.cpp` | `./qwen2_demo <model_dir> <token_id...>`，可选 `RKLLM_DEMO_LAYER_BEGIN/END` 只加载部分层；打印 top5 |
| `qwen2_chat`（板端） | `targets/rk3588/src/chat_main.cpp` | 常驻 REPL：stdin 每行 token id → stdout `OK <gen_ids>`，支持 `RESET`/`EXIT` |
| `qwen2_pc_demo` / `qwen2_pc_chat`（PC） | `targets/pc/src/main.cpp` / `chat_main.cpp` | 同上，多 `--device cpu|gpu|auto` |
| `worker_pc_gpu_probe` | `targets/pc/src/gpu_probe.cpp` | 打印 CUDA 是否编入、设备数、auto 设备解析结果 |
| `probe_matmul_w8` | `targets/rk3588/src/tools/probe_matmul_w8.cpp` | 验证 RKNN 低比特 matmul 支持与固定开销 |
| `probe_attention_npu` | `targets/rk3588/src/tools/probe_attention_npu.cpp` | 测 QK^T/PV 上 NPU 的代价，对比 CPU `op_attention_decode` |

## 4. 构建命令速查

### 4.1 PC binding（本机，Python 3.11）

```bash
conda activate rk3588            # 必须与 pc_engine.so 的 ABI 一致
pip install pybind11
cmake -S bindings -B bindings/build
cmake --build bindings/build -j4
# 产物: bindings/python/runtime/pc_engine.cpython-311-x86_64-linux-gnu.so
# 注意 bindings/CMakeLists.txt 里 pybind11 通过 `python -m pybind11 --cmakedir` 和 `find_package(Python3)` 找到当前解释器
```

### 4.2 板端 CLI + 微基准（交叉编译）

```bash
cd targets/rk3588
export GCC_COMPILER=aarch64-linux-gnu   # 或显式指向交叉工具链前缀
./build-linux.sh
# 等价于 cmake targets/rk3588 -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
#            -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=${CC} -DCMAKE_CXX_COMPILER=${CXX}
# make -j && make install
# 产物: targets/rk3588/install/{qwen2_demo,qwen2_chat,probe_matmul_w8,probe_attention_npu,librknnrt.so}
```

### 4.3 板端 pybind 模块 `rk3588_engine.so`（交叉编译）

CMake 方式：

```bash
cmake -S bindings -B bindings/build-rk3588 \
  -DBUILD_PC_PYTHON=OFF -DBUILD_RK3588_PYTHON=ON \
  -DRK3588_PYTHON_INCLUDE_DIR=.sysroot/include \
  -DRK3588_PYTHON_CONFIG_INCLUDE_DIR=.sysroot/include/python3.10 \
  -DRK3588_PYTHON_LIBRARY=<target libpython3.10.so> \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++
cmake --build bindings/build-rk3588 -j4
```

实测手工方式（先构建 PIC 版 targets/rk3588）：

```bash
cmake --build targets/rk3588/build/aarch64-pic -j$(nproc)   # 需先以 -DCMAKE_POSITION_INDEPENDENT_CODE=ON 配置
aarch64-linux-gnu-g++ -O3 -fPIC -std=gnu++17 -shared \
  -I bindings/include -I targets/rk3588/include -I core/include \
  -I targets/rk3588/lib/rknpu2/runtime/Linux/librknn_api/include \
  -I targets/rk3588/lib/rknpu2/fp16/include \
  -I <pybind11>/include -I .sysroot/include -I .sysroot/include/python3.10 \
  bindings/src/rk3588_engine_module.cpp \
  targets/rk3588/build/aarch64-pic/libworker_core.a \
  targets/rk3588/build/aarch64-pic/core_build/libcore_common.a \
  -L targets/rk3588/lib/rknpu2/runtime/Linux/librknn_api/aarch64 \
  -lrknnrt -lpthread -ldl \
  -o bindings/python/runtime/rk3588_engine.so
```

关键点：
- 目标端是 Python 3.10（板端 `/opt/ray-venv`），PC 是 Python 3.11；两者不能混用 `.so`。
- 静态链接 `libworker_core.a` 时必须同时显式给 `libcore_common.a`，否则算子符号未解析。
- `.sysroot/include` 与 `.sysroot/include/python3.10` 两个 include 路径都要带（Python 3.10 的 `pyconfig.h` 会 include `<aarch64-linux-gnu/python3.10/pyconfig.h>`）。
- `BUILD_RK3588_PYTHON=ON` 时 `bindings/CMakeLists.txt` 会把 `BUILD_WORKER_APPS` 强制 OFF、只编 `worker_core`，并给 `worker_core` 打开 PIC。
- 部署：`rk3588_engine.so` 和 `engine.py` → `/opt/rk3588-ray/python/runtime/`；整个 `ray_runtime/**`（含 `rr/` 包和 `assets/`，顶层 `*.py` 只是 shim）→ `/opt/rk3588-ray/ray_runtime/`。两块板都要更新。

## 5. 构建相关开关与环境变量

CMake 选项：

| 选项 | 位置 | 默认 | 作用 |
|---|---|---|---|
| `BUILD_WORKER_APPS` | targets/rk3588 | ON | 是否编 `qwen2_demo` / `qwen2_chat` |
| `BUILD_WITH_RKNN` | targets/rk3588 | ON | 是否链接 `librknnrt.so` |
| `BUILD_WORKER_PC_APPS` | targets/pc | ON | 是否编 PC CLI |
| `BUILD_WORKER_PC_GPU_STUB` | targets/pc | ON | 定义 `WORKER_PC_ENABLE_GPU_STUB=1` |
| `BUILD_WORKER_PC_CUDA` | targets/pc | ON | 自动找 CUDA toolkit；找到则编译 `.cu` 并定义 `WORKER_PC_ENABLE_CUDA=1` |
| `BUILD_PC_PYTHON` | bindings | ON | 构建 `pc_engine` |
| `BUILD_RK3588_PYTHON` | bindings | OFF | 构建 `rk3588_engine` |
| `RK3588_ENGINE_SMOKE_TEST` | bindings | OFF | 不链接 `worker_core`，只产一个 `import` 冒烟模块 |

运行时环境变量（主要影响板端 `op_linear` 的 NPU 规划，见 `targets/rk3588/src/ops/op_linear.cpp`）：`RKLLM_NPU_AUTO_SHARD`、`RKLLM_NPU_SHARD_MIN_OPS`、`RKLLM_NPU_SHARD_MIN_N`、`RKLLM_NPU_SHARD_QKV_OPROJ`（0/1，默认 0；1 把阈值降到 2048 让 qkv/o_proj 走三核）、`RKLLM_NPU_SHARD_MIN_LARGE_DIM`（显式数值覆盖，优先于上一个开关）、`RKLLM_NPU_SHARD_SCOPE`、`RKLLM_NPU_AUTOTUNE`、`RKLLM_NPU_WEIGHT_DTYPE`、`RKLLM_NPU_INT8_SCOPE`、`RKLLM_NPU_INT8_LAYERS`、`RKLLM_ROPE_NPU`、`RKLLM_ATTN_NPU`、`RKLLM_ATTN_NPU_MIN_LEN`、`RKLLM_ATTN_NPU_CAP`；demo 入口还有 `RKLLM_DEMO_LAYER_BEGIN/END`。所有 `RKLLM_*` 变量都会由 `ray_common.py` 透传给 Ray actor。

## 6. 一眼看懂的最小改代码路径

- 改算子/模型 forward：改 `core/src/...`，然后重编两边 target（`targets/rk3588` 交叉 + `bindings` PC）；改了 `qwen2_model.cpp` 记得同时重出 `rk3588_engine.so` 和 `pc_engine*.so`。
- 改板端 NPU 行为：改 `targets/rk3588/src/ops/` 或 `src/backend/`；PC 不受影响。
- 改 PC/CUDA 行为：改 `targets/pc/src/`；板端不受影响。
- 加新的平台算子：在 `core/include/ops/` 定义接口，在两个 target 的 `src/ops/` 各给一个实现（没有该能力的平台返回空/fallback），并确保各自的 `CMakeLists.txt` 源文件列表都更新。
- 改 Ray 编排/API：只改 `ray_runtime/rr/` 下的 Python，无需重编。

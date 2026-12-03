# 04 · 构建与部署

本文是唯一放启动命令的地方。设计原理见 [02-architecture.md](02-architecture.md) 和 [03-distributed.md](03-distributed.md)。

## 1. 环境

PC（WSL Ubuntu 22.04）：

```bash
sudo apt-get install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
conda create -y -n rk3588 python=3.11   # 与 pc_engine 的 ABI 保持一致
conda activate rk3588
pip install -r requirements.txt
pip install pybind11
```

pybind11 模块与 Python 版本绑定：换解释器（比如系统 python3.14）后必须重编 binding，否则 `import runtime.pc_engine` 会失败。板端 chroot 是 Python 3.10，专门用于 `rk3588_engine`。

板端：

- host 系统为 18.04，交叉编译产物需要 glibc 2.34，所以统一在 `/root/22_04_rootfs` 的 22.04 chroot 内运行；
- Ray / Python 环境在 `/opt/ray-venv`；
- 绑定与运行时代码在 `/opt/rk3588-ray`；
- 模型与二进制在 `/root/matmul/worker_test`；
- NPU 运行库 `librknnrt.so` 需在 `LD_LIBRARY_PATH` 中。

## 2. 构建矩阵

| 产物 | 在哪构建 | 用途 |
|---|---|---|
| `worker/install/*` | PC 交叉编译 | 板端内核与原生 RPC server |
| `pc_engine*.so` | PC 本机 | PC 参考实现、本地开发 |
| `rk3588_engine.so` | PC 交叉编译 | 板端 Ray 的 pybind11 模块 |
| `scheduler/build/*` | PC 本机或交叉 | C++ 调度器与 token 驱动 |

### 2.1 worker（aarch64）

```bash
cd worker
export GCC_COMPILER=aarch64-linux-gnu   # 脚本找不到编译器时设置
./build-linux.sh
```

产物在 `worker/install/`：`qwen2_demo`、`qwen2_chat`、`worker_rpc_server`、`librknnrt.so`。

### 2.2 PC binding

```bash
# 用运行时会用的同一个解释器执行 CMake（当前为 rk3588 环境的 Python 3.11）
cmake -S bindings -B bindings/build
cmake --build bindings/build -j4
```

产物：`bindings/python/runtime/pc_engine*.so`。

### 2.3 rk3588 binding

CMake 入口：

```bash
cmake -S bindings -B bindings/build-rk3588 \
  -DBUILD_PC_PYTHON=OFF \
  -DBUILD_RK3588_PYTHON=ON \
  -DRK3588_PYTHON_INCLUDE_DIR=.sysroot/include \
  -DRK3588_PYTHON_CONFIG_INCLUDE_DIR=.sysroot/include/python3.10 \
  -DRK3588_PYTHON_LIBRARY=<target libpython3.10.so> \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++
cmake --build bindings/build-rk3588 -j4
```

实测可用的手工命令（改了 C++ 后必须重出；`worker/build/aarch64-pic` 需先用 `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` 配置）：

```bash
cmake --build worker/build/aarch64-pic -j$(nproc)

aarch64-linux-gnu-g++ -O3 -fPIC -std=gnu++17 -shared \
  -I bindings/include -I worker/include -I common/include \
  -I worker/lib/rknpu2/runtime/Linux/librknn_api/include \
  -I worker/lib/rknpu2/fp16/include \
  -I <pybind11>/include \
  -I .sysroot/include -I .sysroot/include/python3.10 \
  bindings/src/rk3588_engine_module.cpp \
  worker/build/aarch64-pic/libworker_core.a \
  -L worker/lib/rknpu2/runtime/Linux/librknn_api/aarch64 \
  -lrknnrt -lpthread -ldl \
  -o bindings/python/runtime/rk3588_engine.so
```

关键点：Python 3.10 的 `pyconfig.h` 会 include `<aarch64-linux-gnu/python3.10/pyconfig.h>`，所以 `.sysroot/include` 和 `.sysroot/include/python3.10` **两个都要加**。

部署目标：

```text
/opt/rk3588-ray/python/runtime/rk3588_engine.so
/opt/rk3588-ray/python/runtime/engine.py
/opt/rk3588-ray/ray_runtime/*.py
```

board1 和 board2 都要更新 `rk3588_engine.so`（stage actor 在 board2 上跑）。

### 2.4 scheduler（可选）

```bash
cmake -S scheduler -B scheduler/build -DSCHEDULER_USE_WORKER_CORE=OFF
cmake --build scheduler/build -j4
```

## 3. 模型准备

worker 的加载器只认单文件 `<model_dir>/model.safetensors`；HuggingFace 下载的多分片需要先合并：

```bash
python3 scripts/merge_safetensors.py \
  --index models/qwen2.5-3b-instruct/model.safetensors.index.json \
  --out   models/qwen2.5-3b-instruct/model.safetensors
```

按板切权重（保持原始 dtype 和字节，不改数值）：

```bash
# board1: embedding + 前 4 层 + 后 12 层 + final norm
python3 scripts/split_safetensors.py \
  models/qwen2.5-3b-instruct/model.safetensors \
  models/qwen2.5-3b-instruct/shard-board1/model.safetensors \
  --layers 0-3,24-35 --embed --norm

# board2: 中间 20 层
python3 scripts/split_safetensors.py \
  models/qwen2.5-3b-instruct/model.safetensors \
  models/qwen2.5-3b-instruct/shard-board2/model.safetensors \
  --layers 4-23
```

每个板端模型目录还需要：

| 文件 | 用途 | 放哪 |
|---|---|---|
| `model.safetensors` | 本板负责的权重 | 两块板 |
| `config.json` | 结构参数 | 两块板 |
| `rk3588_serve.json` | 切分方案 | board1（board2 有无害） |
| `tokenizer.json` | 客户端编解码 | board1 |

`rk3588_serve.json` 示例见 [03-distributed.md](03-distributed.md#3-当前切分)。

## 4. 板端目录布局

```text
/root/22_04_rootfs/
├── root/matmul/worker_test/
│   ├── Qwen2.5-3B/{model.safetensors, config.json, rk3588_serve.json, tokenizer.json}
│   ├── Qwen1.5B/{...}
│   ├── qwen2_demo / qwen2_chat / worker_rpc_server
│   └── librknnrt.so
└── opt/
    ├── rk3588-ray/{python, ray_runtime}
    └── ray-venv/
```

进入 chroot 后每次新 shell：

```bash
chroot /root/22_04_rootfs
cd /root/matmul/worker_test
export LD_LIBRARY_PATH=/root/matmul/worker_test:$LD_LIBRARY_PATH
ulimit -n 4096
```

## 5. 启动 Ray 集群

两块板必须能互相直连。角色资源按当前切分分配：board1 放 head + tail + pipeline，board2 放 stage。

board1（Ray head）：

```bash
ray start --head --port=6379 \
  --node-ip-address=<board1-ip> \
  --resources='{"role_head": 1, "role_tail": 1, "role_pipeline": 1}'
```

board2：

```bash
ray start --address='<board1-ip>:6379' \
  --node-ip-address=<board2-ip> \
  --resources='{"role_stage": 1}'
```

板端一键脚本 `/root/start_ray.sh` 会处理集群检查、角色资源和启动顺序；集群没起来时它会打印两板正确的 `ray start` 命令。脚本包含实际 IP，不随仓库分发。

## 6. 创建 actors

```bash
export PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime

/opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/serve_worker.py \
  /root/matmul/worker_test/Qwen2.5-3B \
  --target rk3588 \
  --device npu \
  --mode distributed \
  --pipeline-mode centralized \
  --num-stages 1 \
  --actor-name full-model-worker \
  --head-resource role_head \
  --stage-resource role_stage \
  --tail-resource role_tail \
  --pipeline-resource role_pipeline
```

- `--detach-only`：创建完 actor 后启动器退出，actor 留在 Ray 里。
- `--device` 可选 `npu`（自动分片）、`single`、`sharded`、`cpu`。
- 层区间默认读 `<model_dir>/rk3588_serve.json`，可用 `--head-end/--tail-begin` 覆盖。
- 常驻进程不要直接 `Ctrl+C` 后不管；停服务用：

```bash
/opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/stop_worker.py \
  --actor-name full-model-worker
```

## 7. 启动 HTTP 网关

```bash
chroot /root/22_04_rootfs env \
  PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime \
  /opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/api_server.py \
    --host 0.0.0.0 \
    --port 8000 \
    --actor-name full-model-worker
```

看到下面两行即就绪：

```text
[api] ready actor=full-model-worker namespace=rk3588-npu distributed=True ...
[api] listening on http://0.0.0.0:8000 ...
```

接口说明见 [05-api.md](05-api.md)。

## 8. PC 单机开发

不占板子，先在本机验证模型与编排：

```bash
# 一次请求
PYTHONPATH=bindings/python python3 ray_runtime/single_worker_demo.py \
  models/qwen1.5b-instruct/Qwen2-1.5B-Instruct \
  --target pc --device cpu \
  151644 8948 198

# 常驻 actor
PYTHONPATH=bindings/python RAY_memory_monitor_refresh_ms=0 \
python3 ray_runtime/serve_worker.py \
  models/qwen1.5b-instruct/Qwen2-1.5B-Instruct \
  --target pc --device cpu --actor-name pc-full-model

# 发请求
PYTHONPATH=bindings/python python3 ray_runtime/generate_request.py \
  --actor-name pc-full-model 151644 8948 198
```

PC 上 `--target pc` 使用 `pc_engine`；`--device gpu` 需要构建时启用 CUDA，否则回退 CPU。

## 9. 原生 RPC 链路（无 Python）

board1：

```bash
sleep infinity | ./worker_rpc_server --mode head  --layer-begin 0  --layer-end 4  Qwen2.5-3B 0.0.0.0:5001 > head.log 2>&1 &
sleep infinity | ./worker_rpc_server --mode stage --layer-begin 4  --layer-end 24 Qwen2.5-3B 0.0.0.0:5002 > stage.log 2>&1 &
```

board2：

```bash
sleep infinity | ./worker_rpc_server --mode tail --layer-begin 24 --layer-end 36 Qwen2.5-3B 0.0.0.0:5004 > tail.log 2>&1 &
```

board1 驱动：

```bash
./distributed_token_demo \
  --head 127.0.0.1:5001 \
  --stage 127.0.0.1:5002 \
  --tail <board2-ip>:5004 \
  --max-new 32 \
  --tokens 151644 8948 198
```

`--tokens` 必须放在最后，其后的参数全部按 token id 解析。worker 会阻塞在 stdin，后台启动必须加 `sleep infinity |`。

## 10. 排障

| 现象 | 处理 |
|---|---|
| `GLIBC_2.34 not found` | 进 `/root/22_04_rootfs` chroot 再运行 |
| `librknnrt.so: cannot open shared object file` | 把所在目录加入 `LD_LIBRARY_PATH` |
| `failed to allocate handle` / `Too many open files` | `ulimit -n 4096`；仍失败重启板子；用 `RKLLM_LM_HEAD_BACKEND=CPU` 判断是否 lm_head 内存问题 |
| `./build-linux.sh` 报"请设置 GCC_COMPILER" | `export GCC_COMPILER=aarch64-linux-gnu` |
| 后台进程立刻退出 | 加 `sleep infinity \|`，worker 读 stdin |
| 首次加载很慢 | 3B 权重和量化耗时；tail 通常最慢，等日志就绪再发请求 |
| prefill 刷 `[ShardedNpuLinear] shard forward failed` | 已知回退：SplitK 在 M>1 时逐行重算，输出正确 |
| `ActorAlreadyExistsError` | 先 `stop_worker.py` 或 `ray stop`，再重新创建 |
| Ray 因内存阈值杀 actor | `export RAY_memory_monitor_refresh_ms=0` |
| `tokenizer.json` 找不到 | 只放在 board1；`chat.py` 会从 actor metadata 的 model_dir 自动找 |
| 板端没有外网，装不了 `tokenizers` | 用本机下载的 aarch64 wheel 离线装进 `/opt/ray-venv` |

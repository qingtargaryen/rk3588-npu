# rk3588-npu

在 RK3588 NPU 上运行 Qwen2 系列模型（Qwen2-1.5B / Qwen2.5-3B）的实验性推理系统，支持单板全模型、双板按层流水线、Ray 编排，以及 OpenAI 兼容的 HTTP API。

> 状态：研究 / 实训项目，非生产级。当前主链路已在两块 RK3588 上跑通 Qwen2.5-3B 分布式推理。

## 当前主链路

```text
HTTP / OpenAI SDK / 网页
  └─ ray_runtime/api_server.py                  OpenAI 兼容网关
       └─ Ray actor: full-model-worker          DistributedPipelineActor
            ├─ head   [0,4)   + embedding          board1
            ├─ stage  [4,24)                       board2
            └─ tail   [24,36) + final norm + lm_head  board1
       └─ runtime.create_engine("rk3588")       pybind11
            └─ targets/rk3588/  C++ 推理内核（NPU 线性层 + CPU 其余算子）
```

- 层区间不是写死的：由 `<model_dir>/rk3588_serve.json` 或 `--head-end/--tail-begin` 决定，层数读 `config.json`。
- 板间只传 FP16 hidden states；每块板只加载自己负责的层和对应的 KV cache。
- NPU 只做线性层；RMSNorm、RoPE、Attention、Softmax、SiLU、残差、采样都在 CPU。

## 目录

| 目录 | 内容 |
|---|---|
| `core/` | 共享内核：算子、KV、模型、引擎 |
| `targets/rk3588/` | 板端外壳：NPU 后端、单板诊断 CLI |
| `targets/pc/` | PC 外壳：CPU / CUDA 后端 |
| `bindings/` | pybind11 模块：`pc_engine`、`rk3588_engine` |
| `ray_runtime/` | Ray 编排、HTTP 网关、客户端与压测；实现集中在 `rr/`，顶层保留兼容入口 |
| `models/` | 纯数据：权重、`config.json`、tokenizer、按板切片（大文件不入库） |
| `scripts/` | safetensors 合并 / 切分、模型下载与结构检查、环境脚本 |
| `tests/` | `tests/golden/`：PC CPU 参考基线 |
| `docs/` | 新文档（01–08）；`docs/archive/` 为历史文档存档 |

## 快速开始

### 1. 在 PC 上验证推理内核（不碰板子）

```bash
# 解释器版本必须与 pybind11 模块一致；当前 pc_engine 是 Python 3.11 构建
conda activate rk3588

cmake -S bindings -B bindings/build
cmake --build bindings/build -j4

PYTHONPATH=bindings/python python3 ray_runtime/single_worker_demo.py \
  models/qwen1.5b-instruct/Qwen2-1.5B-Instruct \
  --target pc --device cpu \
  151644 8948 198
```

### 2. 交叉编译板端内核

```bash
cd targets/rk3588
export GCC_COMPILER=aarch64-linux-gnu   # 脚本找不到编译器时设置
./build-linux.sh
```

产物在 `targets/rk3588/install/`，部署步骤见 [docs/04-deploy.md](docs/04-deploy.md)。

### 3. 板上启动服务

板端一键脚本 `start_ray.sh` 位于板子自身（`/root/start_ray.sh`），不在本仓库内：

```bash
/root/start_ray.sh                 # 默认 Qwen2.5-3B
/root/start_ray.sh Qwen1.5B        # 切到 1.5B
```

完整的手工启动、环境变量和排障见 [docs/04-deploy.md](docs/04-deploy.md)。

### 4. 跑回归基线

```bash
PYTHON=~/miniconda3/envs/rk3588/bin/python ./tests/golden/run_pc.sh
```

固定输入 + greedy，逐 token 对比；改内核或抽 core 前先跑一遍。说明见 [tests/golden/README.md](tests/golden/README.md)。

### 5. 调 HTTP API

```bash
curl http://board1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-3B","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

接口、流式和客户端见 [docs/05-api.md](docs/05-api.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [01-overview.md](docs/01-overview.md) | 定位、硬件约束、能力边界、术语 |
| [02-architecture.md](docs/02-architecture.md) | 推理内核分层、CPU/NPU 分工、KV、后端 |
| [03-distributed.md](docs/03-distributed.md) | 双板流水线、Ray 编排与切分 |
| [04-deploy.md](docs/04-deploy.md) | 构建、切片、板端启动、排障 |
| [05-api.md](docs/05-api.md) | OpenAI 兼容接口与客户端 |
| [06-performance.md](docs/06-performance.md) | 实测数据、profiling 与优化结论 |
| [07-roadmap.md](docs/07-roadmap.md) | vLLM-shaped 重构的目标架构与里程碑 |
| [08-baseline.md](docs/08-baseline.md) | 固定 decode 测试基线：操作方式、参考值、远程 API |

## 已知边界

- RKNN matmul 按 `M=1` 逐 token 调用；没有 continuous batching，也没有 paged prefix cache。
- 跨请求的 KV 复用是 **actor 级整段快照 / 恢复**（按 session），不是 block 级 prefix cache。
- 双板 3B 已验证；更多 stage 的拓扑接口支持但未实测。
- 板端 Ray 依赖 22.04 chroot、`/opt/rk3588-ray` 和 `/opt/ray-venv`。

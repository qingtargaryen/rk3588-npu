# 01 · 项目概览

## 1. 定位

把 Qwen2 系列模型放进 RK3588 板子：单板上能跑完整模型；单板放不下时，按 Transformer 层切到多块板，板间只传 hidden states。

推理内核是 C++。板端原生链路不需要 Python；Ray 链路在板子的 22.04 chroot 内使用 Python 3.10 + Ray，Python 只做编排和编解码，不参与算子计算。

## 2. 硬件与硬约束

| 项 | 现状 | 对设计的影响 |
|---|---|---|
| NPU | RK3588，3 核，6 TOPS（INT8） | 大矩阵按 N 维切 3 片，绑 3 个核并行 |
| 内存 | 每板 8GB | 3B 无法单板舒适放下；board1 还要承载 Ray 头节点 |
| matmul 形状 | RKNN `M=1` 逐 token | 不做 `M=seq` 批量；没有 continuous batching |
| matmul K 上限 | `K ≤ 10240` | 3B 的 `down_proj`（K=11008）必须 SplitK |
| matmul 精度 | 实测只有 INT8 / INT4 可用 | 权重在加载时量化；f16 matmul 建图失败（-5） |
| 板端系统 | host 18.04，产品需 glibc 2.34 | 二进制在 22.04 chroot 内运行 |
| 网络 | 两板同一交换 L2；board1 上行 100M | hidden 每 token 仅几 KB，网络不是瓶颈 |

## 3. 模型

| 模型 | 层数 | hidden | heads / kv | intermediate | vocab | 备注 |
|---|---|---|---|---|---|---|
| Qwen2-1.5B-Instruct | 28 | 1536 | 12 / 2 | 8960 | 151936 | 单板可全量 |
| Qwen2.5-3B-Instruct | 36 | 2048 | 16 / 2 | 11008 | 151936 | 双板，tied embeddings |

结构参数运行时从 `<model_dir>/config.json` 读取，不再写死在 C++ 里；同一份 `rk3588_engine.so` 可以加载不同尺寸的 Qwen2 模型。

## 4. 能力边界

已验证：

- 单板全模型（1.5B）；
- 双板 3B：head / stage / tail + Ray；
- 板端原生 C++ RPC 双板链路（1.5B）；
- OpenAI 兼容 HTTP API（流式 / 非流式）、网页与 CLI 客户端；
- 随机采样（temperature / top-k / top-p / seed）；
- 按 session 的 KV 快照与恢复。

未实现 / 未验证：

- continuous batching（受 `M=1` 限制）；
- paged KV、block 级 prefix cache；
- 超过两个 stage 的实机拓扑；
- 跨请求的调度公平性、抢占、超时重试。

## 5. 三条执行路径

```text
① Ray 主链路（当前主线）
   api_server → Ray actor → rk3588_engine → worker/ 内核
   优点：常驻、可命名、可多机、按角色落点；板端需要 chroot Python。

② 原生 C++ RPC（备用）
   distributed_token_demo → worker_rpc_server --mode head/stage/tail
   优点：纯 C++，板端无 Python；没有 HTTP，输入输出是 token id。

③ PC 参考实现（开发用）
   pc_engine / worker-pc → CPU 或 CUDA
   优点：本机即可验证模型逻辑与分布式协议，不占板子。
```

三者共用同一套 `LLMEngine` 语义：`generate`（全模型）以及 `tokens_to_hidden` / `hidden_forward` / `hidden_to_token`（分段）。差别只在传输与编排。

## 6. 术语

| 术语 | 含义 |
|---|---|
| head | 第一段：embedding + `[0, head_end)` 层，输入 token ids，输出 hidden |
| stage | 中间段：`[begin, end)` 层，输入 / 输出都是 hidden |
| tail | 最后一段：`[begin, num_layers)` 层 + final norm + lm_head，输出下一个 token id |
| rank | 流水线中的一段；head / stage / tail 是 rank 的角色化命名 |
| hidden | `[seq, hidden_size]` 的激活，板间以 FP16 传输 |
| serve plan | `<model_dir>/rk3588_serve.json`，定义 head_end / stage_ranges / tail_begin / max_position |
| SplitK | K 超过 `rknn_matmul` 上限时，把 K 拆成多段累加 |
| 三核分片 | 把输出的 N 维切 3 片，分别绑到 3 个 NPU core |
| w8 | 当前 NPU 线性层后端：INT8 权重 / 激活的 `rknn_matmul` |

## 7. 相关文档

- 内核结构：[02-architecture.md](02-architecture.md)
- 双板与协议：[03-distributed.md](03-distributed.md)
- 构建与启动：[04-deploy.md](04-deploy.md)
- 接口：[05-api.md](05-api.md)
- 性能：[06-performance.md](06-performance.md)
- 重构方向：[07-roadmap.md](07-roadmap.md)

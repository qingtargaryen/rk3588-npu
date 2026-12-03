# 项目概览

## 1. 项目定位

在 RK3588 NPU 上运行 Qwen2-1.5B-Instruct，并支持从单板扩展到多块板，按 Transformer 层做流水线推理。

核心约束：

- 板端只有 C++，没有 Python；
- PC 只负责交叉编译、上传，以及可选的文本 token 化；
- 推理链路可以在两块板之间独立完成，不依赖 PC。

## 2. 两种运行形态

**单板全模型**

一个 `worker_rpc_server` 加载全部 28 层，`qwen2_demo` / `qwen2_chat` 直接在本机推理，或由 PC 上的 `scheduler_cli` 通过 RPC 调用。

**多板流水线**

把 28 层切成 `head` / `stage` / `tail`，每段只加载自己的层，hidden states 以 FP16 在板间传递。两块板时通常是：

```text
板 A：head [0,4) + stage [4,12)
板 B：tail [12,28) + final norm + lm_head
```

角色和层区间都可以调整，只要相邻片段首尾相接、覆盖 `[0,28)`。

## 3. 仓库结构

| 目录 | 内容 |
|---|---|
| `worker/` | RK3588 推理引擎、RKNN 算子、`worker_rpc_server`、`qwen2_demo`、`qwen2_chat` |
| `worker-pc/` | PC 上的 CPU/GPU 参考实现，用于对照验证 |
| `scheduler/` | 调度器、RPC 客户端、分布式驱动、文本 tokenizer 适配 |
| `common/` | 板间 RPC 协议 `distributed/protocol.h` |
| `bindings/` | Python 绑定，主要服务 Ray 路径 |
| `ray_runtime/` | Ray actor 实现，属于 PC 侧方案 |
| `models/` | Qwen2-1.5B-Instruct 权重和 tokenizer |
| `docs/` | 设计、运行、部署文档 |

## 4. 单板推理分工

NPU 负责主要矩阵乘：

- fused QKV projection
- o_proj
- fused gate/up projection
- down_proj
- lm_head

CPU 负责其余部分：

- embedding、RMSNorm、RoPE
- attention / softmax
- SwiGLU
- 残差、采样、FP16/FP32 转换

几个固定约定：

- RKNN matmul 保持 `M=1` 逐 token 调用，不改成 `M=seq`，否则可能得到错误 logits；
- 默认对满足阈值的矩阵按 N 维切 3 片，绑定 3 个 NPU core；
- 可用 `RKLLM_PROFILE=1` 看各阶段耗时；
- 可用 `RKLLM_LM_HEAD_BACKEND=CPU` 排查 lm_head 的 NPU 内存分配问题。

## 5. 分布式流水线

三段角色的职责：

| 角色 | 层 | 额外模块 | RPC 命令 |
|---|---|---|---|
| head | `[0,4)` | embedding | `TOKENS_TO_HIDDEN` |
| stage | `[4,12)` | 无 | `FORWARD_STAGE` |
| tail | `[12,28)` | final norm + lm_head | `HIDDEN_TO_TOKEN` |

一次生成：

```text
token ids → head → stage → tail → 下一个 token id
```

- 第一个 step 送整个 prompt（prefill），之后每步送 1 个 token（decode）；
- 每个 worker 只维护自己那几层的 KV cache；
- 驱动负责计算 `pos_base`，并在每次生成前向三段发 `RESET_CACHE`；
- 板端没有 tokenizer，所以板间链路的输入输出都是 token id；文本转换在 PC 上离线完成。

## 6. 构建与部署

- 本地 WSL Ubuntu 22.04 交叉编译 worker；
- 板端在 22.04 chroot 中运行，需要 `librknnrt.so`；
- 二进制放 `/root/matmul/worker_test/`，模型目录名固定为 `Qwen1.5B`。

具体命令见 [build_and_run.md](build_and_run.md)。

## 7. 当前状态

已完成：

- 单板全模型推理；
- RK3588 worker 的 head / stage / tail 分区加载与 RPC handler；
- 板端 token-id 驱动 `distributed_token_demo`；
- 双板流水线实测跑通，输出 token 可正常解码。

已知限制：

- 每次生成前会 reset KV，跨请求没有 prefix cache；
- 阶段边界 hidden 转 FP16，和单板全模型可能存在个别 token 差异；
- tail 只返回 argmax，没有采样参数；
- 板端不支持文本 tokenizer，输入输出都需要 token id；
- 层区间必须连续且覆盖 `[0,28)`。

## 8. 文档索引

- [build_and_run.md](build_and_run.md)：编译、上传、启动
- [distributed_implementation.md](distributed_implementation.md)：双板分布式实现说明
- [code_reading_guide.md](code_reading_guide.md)：本次改动的代码阅读顺序
- [running_guide.md](running_guide.md)：单板运行、profile、常见问题
- [worker_arch.md](worker_arch.md)：worker 内部结构
- [scheduler_design.md](scheduler_design.md)：调度器设计

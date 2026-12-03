# 03 · 双板流水线

本文描述按层切分的分布式形态：角色契约、板间协议、位置与 KV、两种控制面（Ray / 原生 RPC），以及当前切分和限制。

## 1. 为什么按层切

Qwen2.5-3B 的权重约 6.2GB。单板 8GB 还要放系统、Ray 和运行时缓冲，放不下；board1 还要额外承担 embedding、lm_head 和 Ray 头节点。按 Transformer 层切开后，每块板只加载自己那一段权重和 KV。

约束只有两条：

- 层区间连续；
- 所有区间首尾相接，合并覆盖 `[0, num_layers)`。

## 2. 角色契约

| 角色 | 加载内容 | 输入 | 输出 | 额外模块 |
|---|---|---|---|---|
| head | `[0, head_end)` | token ids | `[seq, hidden]` FP16 | embedding |
| stage | `[begin, end)` | `[seq, hidden]` FP16 | `[seq, hidden]` FP16 | 无 |
| tail | `[tail_begin, num_layers)` | `[seq, hidden]` FP16 | 下一个 token id | final norm + lm_head |

每个 rank 只维护自己层区间的 KV cache。驱动/编排层负责：

- 计算 `pos_base`，随 prefill / decode 推进；
- prefill 第一个 step 送完整 prompt，之后每步只送 1 个 token；
- 会话切换时恢复对应 rank 的 KV 状态（Ray 路径）或统一 reset（原生路径）。

## 3. 当前切分

3B（`rk3588_serve.json`）：

```json
{
  "head_end": 4,
  "stage_ranges": [[4, 24]],
  "tail_begin": 24,
  "num_layers": 36,
  "max_position": 16384
}
```

| 板 | 角色 | 层数 | 额外内容 |
|---|---|---|---|
| board1 | head `[0,4)` + tail `[24,36)` + pipeline | 16 | embedding、final norm、lm_head、Ray 头节点 |
| board2 | stage `[4,24)` | 20 | 无 |

1.5B 的典型切分是 head `[0,4)` / stage `[4,12)` / tail `[12,28)`。

切分优先级：命令行 `--head-end/--tail-begin` > `<model_dir>/rk3588_serve.json` > 按层数的启发式规则。启发式默认 head 取 `min(max(1, L/8), 4)`，tail 取最后约 1/3。实际部署建议始终显式提供 `rk3588_serve.json`。

## 4. 板间协议（原生 RPC）

定义在 `common/include/distributed/protocol.h`，TCP 上「文本命令头 + 二进制 payload」：

| 命令 | 请求 | 响应 |
|---|---|---|
| `kResetCache` | 无 | 原始 `"OK"` |
| `kTokensToHidden` | token ids | `TokensToHiddenResponse{status, output_tensor}` |
| `kForwardStage` | hidden + `pos_base` | `StageForwardResponse{status, output_tensor}` |
| `kHiddenToToken` | hidden + `pos_base` | `HiddenToTokenResponse{status, output_token_id}` |

关键结构：

- `RequestContext`：`session_id / request_id / route.pos_base / route.hop_index`；
- `TensorPayload`：`dtype / shape / bytes`，阶段边界统一 FP16；
- `is_success` 判断状态。

`pos_base` 的语义是「本次输入的第一个 token 在完整序列中的绝对位置」。它同时决定 RoPE 的旋转角和 KV 写入偏移，必须在所有 rank 上一致。

## 5. 两种控制面

### 5.1 Ray（主线）

```text
DistributedPipelineActor
  → HeadWorkerActor.tokens_to_hidden
  → StageWorkerActor.hidden_forward × N
  → TailWorkerActor.hidden_to_token
```

- actor 由 `ray_runtime/serve_worker.py` 创建；层区间来自 `plan_split()`。
- 所有 actor 常驻，模型只加载一次。
- `centralized`：pipeline actor 串行调用各 rank，当前真正可用。
- `p2p`：保留了模式入口和接口抽象，底层仍由 Ray 编排，不是真正的 rank 直连。
- 每个 actor 返回 `(结果, compute_ms)`；pipeline 侧再测 wall time，两者之差是 Ray 调度 + 序列化 + 网络，汇总在 `hop_ms` 里。
- 会话复用：head/stage/tail 各自按 `session_id` 保存 / 恢复 KV 快照；pipeline actor 负责在切换会话时逐段激活。

### 5.2 原生 C++ RPC（备用）

```text
distributed_token_demo
  → worker_rpc_server --mode head
  → worker_rpc_server --mode stage × N
  → worker_rpc_server --mode tail
```

- `worker_rpc_server` 按 `--mode/--layer-begin/--layer-end` 加载层，暴露上面的四个命令。
- `distributed_token_demo` 是板端驱动，只处理 token id；输入输出都是 token id。
- 每次生成前向所有段发 `RESET_CACHE`，请求间完全隔离，没有跨请求 KV 复用。
- 这条链路不依赖 Python，适合板端最小闭环和故障排查。

两种控制面共用同一个 `LLMEngine` 分段接口，差异只在「谁算 pos_base、怎么传 hidden、何时 reset」。

## 6. 内存与加载顺序

板端最紧的是 board1：

- Ray 头节点约 1.7GB；
- embedding 约 622MB；
- head 4 层 + tail 12 层；
- lm_head 约 622MB（3 个分片，各约 207MB）。

因此：

- **final norm + lm_head 在层循环之前加载**，利用进程内存最充足的时刻；
- 3B 的 `down_proj` K=11008 超过 `rknn_matmul` 上限 10240，必须 SplitK；
- `max_position` 默认 16384，内存紧时优先调小；
- 运行期 board1 的 available 只有约 1.4GB，不能再加负载。

## 7. 已知限制

- `M=1`，同一时刻只有一条请求在算；跨请求靠串行排队。
- KV 复用是整段快照，不是 paged / block 级 prefix cache。
- 阶段边界 FP16 会引入轻微数值差异，个别 token 可能与单板全模型不同。
- tail 采样在板内完成，logits 不跨板；这正是为了避免 151936 × 2B 的传输。
- 原生 RPC 驱动是单请求串行，没有并发、超时和重试。
- 超过两个 stage 的拓扑只有接口支持，未做整机验证。

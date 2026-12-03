# 本次改动代码阅读指南

改动分四层：**协议 → 启动参数 → worker 服务 → 板端驱动**，外加一个 CMake 目标。按下面顺序看，每层只看一个入口。

## 0. 先建立调用链

```text
worker 启动：
worker_rpc_server.cpp 解析 --mode/--layer-*
  → WorkerService::register_service  按模式决定加载哪些层
  → WorkerRpcServer accept 循环
  → WorkerService::handle_request    按命令分发
  → handle_tokens_to_hidden / handle_stage_forward / handle_hidden_to_token
  → LLMEngine::forward_*

生成：
distributed_token_demo main
  → RpcClient::send_tokens_to_hidden / send_forward_stage / send_hidden_to_token
  → 协议序列化 → 对应 worker
```

## 1. 协议（约 5 分钟）

[protocol.h](../common/include/distributed/protocol.h)

- `RpcCommand`（[:29](../common/include/distributed/protocol.h#L29)）：`kResetCache`、`kTokensToHidden`、`kForwardStage`、`kHiddenToToken`；
- `RequestContext`（[:64](../common/include/distributed/protocol.h#L64)）：`session_id`、`request_id`、`route.pos_base`、`route.hop_index`；
- `TensorPayload`（[:81](../common/include/distributed/protocol.h#L81)）：`dtype / shape / bytes`；
- 三组请求响应结构（[:110-148](../common/include/distributed/protocol.h#L110-L148)）；
- `is_success`（[:706](../common/include/distributed/protocol.h#L706)）。

先确认一件事：**head 收发什么、stage 收发什么、tail 收发什么**，后面代码都是围绕这几个结构转。

## 2. worker 启动参数（约 5 分钟）

[worker_rpc_server.cpp](../worker/src/worker_rpc_server.cpp)

- 参数解析（[:17-66](../worker/src/worker_rpc_server.cpp#L17-L66)）：`--mode`、`--layer-begin`、`--layer-end`、`--backend`；
- 参数校验（[:85-93](../worker/src/worker_rpc_server.cpp#L85-L93)）：`full` 强制 `[0,-1)`，其他模式要求 `begin < end`；
- 调用 `register_service`（[:100-108](../worker/src/worker_rpc_server.cpp#L100-L108)）。

## 3. 模式和服务配置（约 10 分钟）

[worker_service.h](../worker/include/network/worker_service.h)

- `RuntimeMode` 和 `ServiceConfig`（[:11-25](../worker/include/network/worker_service.h#L11-L25)）；
- 三个 handler 的声明。

[worker_service.cpp](../worker/src/network/worker_service.cpp)

- `register_service`（[:138-163](../worker/src/network/worker_service.cpp#L138-L163)）：模式 → `PartitionConfig` 的映射，重点看两行布尔值：
  - `include_embedding`：`full` / `head` 为 true；
  - `include_final_norm_and_head`：`full` / `tail` 为 true；
- 分区结构本身在 [qwen2_model.h:29](../worker/include/model/qwen2_model.h#L29)。

## 4. 三个 handler（约 20 分钟）

都在 [worker_service.cpp](../worker/src/network/worker_service.cpp)：

| 内容 | 位置 |
|---|---|
| hidden 反序列化/类型转换 | [:74](../worker/src/network/worker_service.cpp#L74) |
| `handle_tokens_to_hidden` | [:246](../worker/src/network/worker_service.cpp#L246) |
| `handle_stage_forward` | [:288](../worker/src/network/worker_service.cpp#L288) |
| `handle_hidden_to_token` | [:331](../worker/src/network/worker_service.cpp#L331) |
| 命令分发（含 `RESET_CACHE`） | [:431-500](../worker/src/network/worker_service.cpp#L431-L500) |

每个 handler 开头都有相同的模式检查，例如 `mode != kHead` 直接报 `worker instance is not running in head mode`。这一层只是校验和转发，真正的计算在：

[llm_engine.h:61-77](../worker/include/api/llm_engine.h#L61-L77)

- `forward_tokens_to_hidden`：token ids → hidden；
- `forward_hidden_states`：hidden → hidden，带 `pos_base`；
- `forward_hidden_to_token`：hidden → token id。

## 5. 板端驱动（约 20 分钟）

[distributed_token_demo.cpp](../scheduler/tools/distributed_token_demo.cpp)

- `main`（[:38](../scheduler/tools/distributed_token_demo.cpp#L38)）；
- 参数解析（[:45-84](../scheduler/tools/distributed_token_demo.cpp#L45-L84)）：`--stage` 可重复，`--tokens` 必须最后；
- 连接和 reset（[:86-111](../scheduler/tools/distributed_token_demo.cpp#L86-L111)）；
- 生成循环（[:116-169](../scheduler/tools/distributed_token_demo.cpp#L116-L169)）：
  - `pos_base` 计算（[:120-121](../scheduler/tools/distributed_token_demo.cpp#L120-L121)）；
  - head → 逐个 stage → tail；
  - 停止 token 判断和输出。

发送侧封装在 [rpc_client.h](../scheduler/include/network/rpc_client.h)（[:11-20](../scheduler/include/network/rpc_client.h#L11-L20)）。

## 6. 构建接入（约 2 分钟）

[scheduler/CMakeLists.txt:54-58](../scheduler/CMakeLists.txt#L54-L58) 新增 `distributed_token_demo` 目标，[:85-90](../scheduler/CMakeLists.txt#L85-L90) 是它自己的 include 和链接。

## 7. 出问题先看哪里

| 现象 | 优先看 |
|---|---|
| worker 起不来、层数不对 | `worker_rpc_server.cpp` 参数校验；启动日志 `mode=... layers=[...)` |
| `not running in head/stage/tail mode` | 对应 handler 开头的模式检查 |
| hidden 维度/类型报错 | `decode_tensor_payload`（worker_service.cpp:74） |
| reset 失败 | `handle_request` 的 `RESET_CACHE` 分支 |
| 输出 token 错乱、位置不对 | 驱动 `pos_base`；`forward_hidden_states` 的 `pos_base` 传递 |
| `connect failed` | 驱动的连接段；板间 IP/端口是否可达 |
| 只有驱动终端有输出 | worker 日志被重定向到了 `head.log` 等文件，属于预期 |

如果只想跑起来，不用读代码，直接看 [distributed_implementation.md](distributed_implementation.md) 第 7 节。

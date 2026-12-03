# 双板分布式推理实现说明

本文说明本次实现的双板（可扩展为多板）按层流水线方案：板端不依赖 Python、不依赖 PC，由板上的一个驱动进程直接调用 head → stage → tail 三段 worker 完成生成。

## 1. 目标

- 把 Qwen2-1.5B-Instruct 的 28 层拆到多块 RK3588 上，每块板只加载自己负责的层；
- 板间只传 hidden states，不传中间文本；
- 推理过程中不需要 PC 参与，两块板用原生 IP 直接通信；
- 输入输出使用 token id（板上没有 tokenizer），文本转换在 PC 上离线完成。

## 2. 拓扑

本次实测的两板拓扑：

```text
板 A（169.254.1.217）
  worker_rpc_server --mode head  :5001   layers [0,4)
  worker_rpc_server --mode stage :5002   layers [4,12)
  distributed_token_demo                驱动（同机运行）

板 B（169.254.1.133）
  worker_rpc_server --mode tail  :5004   layers [12,28) + final norm + lm_head
```

板 A 驱动通过 `169.254.1.133:5004` 直连板 B；两块板之间也可以走 `192.168.168.x` 网段。层区间和 stage 数量都可调整，规则只有两条：区间连续、合并覆盖 `[0,28)`。

## 3. 角色划分

| 角色 | 加载内容 | 对外命令 | 输入 | 输出 |
|---|---|---|---|---|
| head | embedding + `[begin,end)` 层 | `TOKENS_TO_HIDDEN` | token ids | `[seq,1536]` hidden |
| stage | `[begin,end)` 层 | `FORWARD_STAGE` | `[seq,1536]` hidden | `[seq,1536]` hidden |
| tail | `[begin,end)` 层 + final norm + lm_head | `HIDDEN_TO_TOKEN` | `[seq,1536]` hidden | 下一个 token id |

- `full` 模式仍然保留，等价于原来的单板全模型；
- head 的 `pos_base` 由驱动计算，板上各段据此定位 RoPE 和 KV 位置；
- 每个 worker 的 KV cache 只覆盖自己的层，`RESET_CACHE` 由驱动统一发送。

## 4. 协议

协议定义在 `common/include/distributed/protocol.h`，沿用原有文本命令头 + 二进制 payload 的形式：

```text
kResetCache      -> 原始 "OK"
kTokensToHidden  -> TokensToHiddenResponse{status, output_tensor}
kForwardStage    -> StageForwardResponse{status, output_tensor}
kHiddenToToken   -> HiddenToTokenResponse{status, output_token_id}
```

`TensorPayload` 带 `dtype / shape / bytes`，当前阶段边界统一使用 FP16。

一次生成内，驱动每步按顺序做：

```text
head(TOKENS_TO_HIDDEN) -> stage 1..N(FORWARD_STAGE) -> tail(HIDDEN_TO_TOKEN)
```

第一个 step 送完整 prompt（prefill），之后每个 step 只送上一步生成的 1 个 token（decode）。

## 5. worker 侧修改

### 5.1 `worker/include/network/worker_service.h`

新增运行模式和服务配置：

```cpp
enum class RuntimeMode { kFullModel, kHead, kStage, kTail };

struct ServiceConfig {
    RuntimeMode mode = kFullModel;
    LinearBackend backend = NPU;
    int layer_begin = 0;
    int layer_end = -1;
};
```

`register_service` 增加带 `ServiceConfig` 的重载，并新增三个 handler 声明：

```cpp
handle_tokens_to_hidden(...)
handle_stage_forward(...)
handle_hidden_to_token(...)
```

### 5.2 `worker/src/network/worker_service.cpp`

- `register_service` 把模式映射成 `PartitionConfig`：
  - `full` / `head` 带 embedding；
  - `full` / `tail` 带 final norm + lm_head；
  - 启动时打印 `mode=... layers=[begin,end)` 便于确认加载范围。
- 新增 `decode_tensor_payload`：校验 `[seq, hidden]`，FP16 直接拷贝，FP32 转 FP16。
- 三个 handler 都先检查 `service_cfg_.mode`，模式不对直接返回错误，避免配置错位时静默算错。
- `handle_request` 增加三个命令的分发，并识别 `RESET_CACHE` 后调用 `engine_.reset()`、返回原始 `"OK"`。

### 5.3 `worker/src/worker_rpc_server.cpp`

新增启动参数：

```bash
./worker_rpc_server --mode head  --layer-begin 0  --layer-end 4  Qwen1.5B 0.0.0.0:5001
./worker_rpc_server --mode stage --layer-begin 4  --layer-end 12 Qwen1.5B 0.0.0.0:5002
./worker_rpc_server --mode tail  --layer-begin 12 --layer-end 28 Qwen1.5B 0.0.0.0:5004
```

参数约束：

- `--backend npu|cpu|single|sharded`，默认 `npu`；
- `full` 忽略层区间，固定为 `[0,-1)`（全部层）；
- 非 `full` 必须满足 `0 <= begin < end`；
- `tail` 需要显式传 `--layer-end 28`。

## 6. 板端驱动 `distributed_token_demo`

新增 `scheduler/tools/distributed_token_demo.cpp`，原因是原有 `distributed_generate_demo` 和 `scheduler_cli` 的文本路径依赖 PC 上的 tokenizer（通过 `transformers` 子进程），板端无法使用。新驱动只处理 token id，不链接 tokenizer。

用法：

```bash
./distributed_token_demo \
  --head 127.0.0.1:5001 \
  --stage 127.0.0.1:5002 \
  --tail 169.254.1.133:5004 \
  --max-new 32 \
  --tokens 151644 8948 198 2610 525 264 10950 17847 13 151645 ...
```

`--tokens` 必须放在最后，其后的参数全部按 token id 解析。

实现要点：

- 连接 head / tail / 所有 stage，任何一段连不上直接失败；
- 生成前向所有段发送 `RESET_CACHE`，保证请求间状态隔离；
- 维护 `pos_base = prompt_len + generated_len - current_input_len`，prefill 后每步推进；
- `hop_index` 按 head=0、stage 递增、tail 最后递增，用于链路追踪；
- 遇到 `151645`（`<|im_end|>`）或 `151643`（`<|endoftext|>`）停止；
- 每步把 `step=N token_id=X` 打到 stderr，最终 token 序列打到 stdout，方便脚本提取。

### 6.1 编译接入

`scheduler/CMakeLists.txt` 新增目标：

```cmake
add_executable(distributed_token_demo
    tools/distributed_token_demo.cpp
    src/network/rpc_client.cpp
)
target_include_directories(distributed_token_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/include
)
target_link_libraries(distributed_token_demo PRIVATE pthread)
```

板端不需要 worker_core，因此交叉编译时关闭它：

```bash
cmake -S scheduler -B build-aarch64 \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DSCHEDULER_USE_WORKER_CORE=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-aarch64 -j4
```

产物复制到 `worker/install/distributed_token_demo`，由 `script.sh` 和其他 worker 程序一起上传。

## 7. 部署与运行

板 A：

```bash
cd /root/matmul/worker_test
export LD_LIBRARY_PATH=/root/matmul/worker_test:$LD_LIBRARY_PATH
ulimit -n 4096

sleep infinity | ./worker_rpc_server --mode head  --layer-begin 0  --layer-end 4  Qwen1.5B 0.0.0.0:5001 > head.log 2>&1 &
sleep infinity | ./worker_rpc_server --mode stage --layer-begin 4  --layer-end 12 Qwen1.5B 0.0.0.0:5002 > stage.log 2>&1 &
```

板 B：

```bash
cd /root/matmul/worker_test
export LD_LIBRARY_PATH=/root/matmul/worker_test:$LD_LIBRARY_PATH
ulimit -n 4096

sleep infinity | ./worker_rpc_server --mode tail --layer-begin 12 --layer-end 28 Qwen1.5B 0.0.0.0:5004 > tail.log 2>&1 &
```

确认日志出现 `mode=... layers=[...)` 和 `Worker RPC server listening` 后，在板 A 执行驱动：

```bash
./distributed_token_demo --head 127.0.0.1:5001 --stage 127.0.0.1:5002 \
  --tail 169.254.1.133:5004 --max-new 32 --tokens 151644 8948 198 ...
```

注意：

- worker 会阻塞在 stdin 上，后台启动必须加 `sleep infinity |`，否则进程立刻退出；
- 后台运行时日志重定向到文件，终端里只有驱动会打印结果；
- tail 加载 16 层，首次启动耗时明显长于 head/stage，需要等日志就绪再跑驱动。

## 8. 验证结果

实测两板拓扑：

- head `[0,4)` + stage `[4,12)` 在板 A，tail `[12,28)` 在板 B；
- 驱动一次生成 32 个 token，正常在 `151645` 停止；
- 输出用 PC 上的 Qwen2 tokenizer 解码，语句连贯，例如：

```text
您好！关于“我国督查的价格”，我需要更多的信息来回答您的问题。
您能提供更多的背景信息吗？例如，您是在谈论哪个领域的
```

说明层间 hidden 传递、RoPE 位置、KV cache 和分段 lm_head 都是通的。

## 9. 已知限制

- 每次生成前 reset 全部 KV，没有跨请求 prefix cache；
- 阶段边界 FP16 传输会引入轻微数值差异，和单板全模型可能有个别 token 不同；
- tail 目前直接取 argmax，没有 temperature / top-p；
- 没有多层 stage 的自动切分策略，层区间需要手工指定；
- 驱动是单请求串行模型，没有并发调度和超时重试。

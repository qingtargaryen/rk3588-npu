# 对外 HTTP API（OpenAI-compatible）

`ray_runtime/api_server.py` 是加在 Ray 推理服务前面的 HTTP 网关。它不加载模型，
只负责 HTTP/JSON、ChatML 模板、tokenize/detokenize 和流式转发。

```
HTTP 客户端
  -> api_server.py
  -> ray.get_actor("full-model-worker", namespace="rk3588-npu")
  -> DistributedPipelineActor.generate / generate_stream
  -> head / stage / tail -> rk3588_engine -> Qwen2Model
```

## 1. 前置条件

- Ray 集群已启动；
- `serve_worker.py` 已创建好 actor（默认名字 `full-model-worker`，
  命名空间 `rk3588-npu`；如果启动时传了 `--actor-name`，这里用同名）；
- 模型目录里有 `tokenizer.json`（3B 目录已带）。

## 2. 启动

在 board1 的 chroot 内运行：

```bash
chroot /root/22_04_rootfs env \
  PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime \
  /opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/api_server.py \
    --host 0.0.0.0 \
    --port 8000 \
    --actor-name full-model-worker
```

后台启动：

```bash
ssh board1 'nohup chroot /root/22_04_rootfs env \
  PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime \
  /opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/api_server.py \
    --host 0.0.0.0 --port 8000 --actor-name full-model-worker \
    > /tmp/rk3588_api.log 2>&1 < /dev/null &'
```

启动日志里出现下面两行就绪：

```text
[api] ready actor=full-model-worker namespace=rk3588-npu distributed=True model=Qwen2.5-3B ...
[api] listening on http://0.0.0.0:8000 ...
```

## 3. 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活/就绪检查，未就绪返回 503 |
| GET | `/chat` | 网页聊天页面 |
| GET | `/metrics` | 网关累计请求 / 在途 / token 指标 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/chat/completions` | 多轮对话，支持 `stream=true` |
| POST | `/v1/completions` | 文本续写，支持 `stream=true` |

### 3.1 非流式对话

```bash
curl http://board1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen2.5-3B",
    "messages": [
      {"role": "system", "content": "你是一个简洁的助手。"},
      {"role": "user", "content": "用一句话介绍你自己"}
    ],
    "max_tokens": 64,
    "temperature": 0
  }'
```

返回 OpenAI 风格：

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "Qwen2.5-3B",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 35, "completion_tokens": 24, "total_tokens": 59}
}
```

### 3.2 流式对话（SSE）

```bash
curl -N http://board1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": true
  }'
```

输出：

```text
data: {"object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant","content":""}}]}
data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"你好"}}]}
...
data: {"object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

需要最后一块带 `usage` 时加：

```json
"stream_options": {"include_usage": true}
```

### 3.3 文本续写

```bash
curl http://board1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

### 3.4 健康检查 / 模型列表

```bash
curl http://board1:8000/health
curl http://board1:8000/v1/models
```

### 3.5 OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://board1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen2.5-3B",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=64,
    temperature=0,
)
print(resp.choices[0].message.content)
```

流式：

```python
stream = client.chat.completions.create(
    model="Qwen2.5-3B",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=64,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### 3.6 网页聊天页

浏览器打开：

```text
http://板子IP:8000/chat
```

从 PC 访问板子时先建 SSH 隧道：

```bash
ssh -N -L 8000:127.0.0.1:8000 board1
# 然后打开 http://127.0.0.1:8000/chat
```

页面特性：

- 浏览器自己维护 `messages` 历史，自动带 `X-Session-Id`；
- 流式逐字显示，支持中途滚动；
- “新对话”会清空历史并换新 session；
- 可选填 API Key（仅当服务端开了鉴权时需要）；
- 右下角显示 token 用量。

页面参数固定为 `max_tokens=512, temperature=0.7, top_k=50`，需要调整直接改
[ray_runtime/chat_page.html](ray_runtime/chat_page.html) 里的 `sendMessage()`。

### 3.7 命令行客户端

```bash
# 先建隧道（如果不在板子上）
ssh -N -L 8000:127.0.0.1:8000 board1

python3 ray_runtime/chat_client.py
```

进入后直接输入问题，客户端会维护多轮历史并流式打印；交互命令：

```text
/exit, /quit    退出
/reset          清空当前会话，换新 session id
/session        打印当前 session id
/stats          打印上一轮 token 用量
/system <文本>  设置 system prompt 并重置会话
/help           帮助
```

一次性提问：

```bash
python3 ray_runtime/chat_client.py "用一句话介绍你自己"
```

指定地址 / 采样参数：

```bash
python3 ray_runtime/chat_client.py \
  --base-url http://127.0.0.1:8000 \
  --max-tokens 128 --temperature 0.7 --top-k 50
```

## 4. 参数

| 字段 | 默认 | 说明 |
|---|---|---|
| `messages` / `prompt` | 必填 | 对话消息 / 续写开头 |
| `max_tokens` | 256 | 生成上限，服务端封顶 `--max-tokens-limit`（默认 1024） |
| `temperature` | 0 | 0 = 贪心；>0 启用采样 |
| `top_p` | 1.0 | nucleus 采样 |
| `top_k` | 0 | Qwen 扩展，0 = 不限制 |
| `seed` | -1 | >=0 时同 seed 可复现采样 |
| `stop` | 无 | 停止词；当前只识别单 token 字符串 |
| `stream` | false | SSE 流式 |
| `n` | 1 | 只支持 1 |

`frequency_penalty`、`presence_penalty`、`logit_bias`、`tools` 等暂不生效。

## 5. 多轮会话与 KV 复用

OpenAI 协议本身是无状态的：客户端每次发完整 `messages`。

默认行为（不带 session）：

- 每个请求 `reset_kv=True`，从零 prefill；
- 正确但多轮会重复计算历史。

想复用上一轮 KV：

```bash
curl http://board1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: demo-user-1' \
  -d '{"messages":[{"role":"user","content":"1+1=?"}],"temperature":0}'
```

第二轮继续带同一个 `X-Session-Id`，并发送完整对话历史。网关会传
`session_id` + `reset_kv=False`，actor 按公共前缀只 prefill 新增部分。

也可以放在 body 里：`"session_id": "demo-user-1"`。

注意：

- actor 同一时刻只保留一个活跃会话的 KV；切换 session 会回退成全量 prefill；
- 网关使用 `snapshot_kv=False`，不复制整份 KV 快照（3B 一份约 576MB）；
- 多用户并发时不要依赖 session 复用，建议每个请求 `reset_kv=True`。

## 6. 部署与安全

- 网关默认监听 `0.0.0.0:8000`，只应在可信局域网内使用；
- 需要鉴权时设置环境变量或参数：

  ```bash
  RK3588_API_KEY=xxx ...
  # 或 --api-key xxx
  ```

  之后请求带 `Authorization: Bearer xxx` 或 `X-API-Key: xxx`。

- 出公网建议在前面放 nginx/caddy 做 TLS、限流；**不要**直接暴露 Ray 的
  6379 / 10001 端口。
- `/health` 不校验 API key，方便监控；`/v1/*` 校验。

## 7. 已知限制

- Ray actor 是 `max_concurrency=1`，请求会串行排队；这是单模型单实例的限制。
- `full` 模式 actor 没有 `generate_stream` 和采样参数：网关会自动退回
  一次性返回 + 贪心生成；流式与 temperature/top_k/top_p 需要 `distributed` 模式。
- `top_p < 1` 且 `top_k = 0` 时，C++ 采样器会对 15 万词表排序，约多
  +40ms/token；建议同时给 `top_k`（例如 50）。
- `stop` 只支持编码后恰好一个 token 的字符串；多 token 停止词会被忽略。
- 暂不支持真正的取消/中断；客户端断开后网关停止发送，actor 侧可能跑完当前请求。

## 8. 监控与并发压测

### 8.1 `/metrics`

```bash
curl http://127.0.0.1:8000/metrics
```

```json
{
  "requests_total": 120,
  "requests_ok": 118,
  "requests_error": 2,
  "in_flight": 3,
  "tokens_out_total": 5621,
  "uptime_s": 3600.2,
  "actor_name": "full-model-worker",
  "model": "Qwen2.5-3B",
  "ready": true
}
```

`in_flight` 是网关正在处理、尚未返回的请求数（包含在 actor 队列里等待的）。

### 8.2 调试字段

请求加 `X-RK3588-Debug: 1` 后，响应里会多一个顶层 `rk3588` 对象：

- 非流式：在 JSON 响应里；
- 流式：在最后一块 `chat.completion.chunk` 里（带 `finish_reason` 的那块）。

字段包括：

- `cache_reused`
- `reused_tokens`
- `effective_prefill_tokens`
- `prefill_ms` / `decode_ms` / `decode_avg_ms`
- `tokens_per_s`
- `segment_avg_ms` / `network_avg_ms` / `hop_ms`

> 注意：当前 actor 的 `cache_reused` 在 KV 为空时也可能返回 `true`，
> 它表示“这次没有触发 reset”，不代表真的复用到了 token。
> 判断是否命中请用 `reused_tokens > 0` 或比较
> `effective_prefill_tokens` 与 `prefill_tokens`。

### 8.3 并发压测

`ray_runtime/bench_concurrency.py` 会启动多个虚拟用户，每个用户各自连续多轮对话：

```bash
python3 ray_runtime/bench_concurrency.py \
  --base-url http://127.0.0.1:8000 \
  --users 1,2,4,8 \
  --turns 2 \
  --max-tokens 8 \
  --mode session
```

输出每个并发级别的：

- wall time、QPS、输出 token/s；
- TTFT 和端到端延迟的 mean/P50/P90/P99；
- `reused_tokens`、`effective_prefill_tokens`、`cache_reused`；
- 按轮次拆分的 TTFT / 复用情况。

`--mode stateless` 会发送完整历史但不带 session，作为“没有 KV 复用”的对照组。
原始记录默认写到 `/tmp/rk3588_bench_concurrency.json`。

> 当前 `DistributedPipelineActor` 是 `max_concurrency=1`，所以并发用户数增加时
> 吞吐基本不变、延迟线性增长；多个 session 交替还会让 KV 被切掉，后续轮次
> 退化成全量 prefill。这是当前单 actor 架构的预期行为。

## 9. 排障

| 现象 | 处理 |
|---|---|
| `/health` 返回 503 | 确认 `serve_worker.py` 已创建名为 `full-model-worker` 的 actor |
| 启动日志 `找不到 Ray actor` | 检查 `--ray-namespace` / `--actor-name`，或用 `ray list actors` |
| `找不到 tokenizer` | 用 `--tokenizer` 指定，或确认模型目录有 `tokenizer.json` |
| 启动报 Ray 初始化失败 | 先确认 Ray 集群在跑；`--ray-address auto` 需要和 cluster 同机或可达 |
| 长请求很慢 | 看 actor 返回的 `decode_avg_ms`；`top_p<1` 时补 `top_k` |
| Ray 报 session 目录空间不足 | 清理 `/tmp/ray/session_*` 旧日志后再启动 |

相关文件：

- [ray_runtime/api_server.py](ray_runtime/api_server.py)
- [ray_runtime/actors.py](ray_runtime/actors.py)（`generate` / `generate_stream`）
- [ray_runtime/serve_worker.py](ray_runtime/serve_worker.py)（actor 创建与命名）

# 05 · HTTP API

`ray_runtime/api_server.py` 是一个不加载模型的 HTTP 网关：负责 HTTP/JSON、ChatML 模板、tokenize / detokenize 和流式转发。请求最终进入 Ray 里的 pipeline actor。

```text
HTTP 客户端
  → api_server.py
  → Ray actor（默认 full-model-worker，namespace rk3588-npu）
  → head / stage / tail → rk3588_engine → Qwen2Model
```

## 1. 启动

```bash
chroot /root/22_04_rootfs env \
  PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime \
  /opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/api_server.py \
    --host 0.0.0.0 \
    --port 8000 \
    --actor-name full-model-worker
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` / `--port` | `0.0.0.0` / `8000` | 监听地址 |
| `--ray-address` | `auto` | Ray 集群地址 |
| `--ray-namespace` | `rk3588-npu` | 与 `serve_worker.py` 一致 |
| `--actor-name` | `full-model-worker` | 目标 actor 名 |
| `--tokenizer` | 自动 | 默认从 actor metadata 的 model_dir 找 `tokenizer.json` |
| `--model-name` | 自动 | `/v1/models` 返回的名字 |
| `--default-max-tokens` | `256` | 请求未指定时的上限 |
| `--max-tokens-limit` | `1024` | 硬上限 |
| `--api-key` | `RK3588_API_KEY` | 设置后要求 `Authorization: Bearer` 或 `X-API-Key` |
| `--max-body-mb` | `8` | 请求体上限 |
| `--startup-timeout` | `60` | 等待 actor 就绪 |

## 2. 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活 / 就绪；未就绪返回 503 |
| GET | `/chat` | 网页聊天页 |
| GET | `/metrics` | 网关累计请求、在途、token 指标 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/chat/completions` | 多轮对话，支持 SSE |
| POST | `/v1/completions` | 文本续写，支持 SSE |

## 3. 对话（非流式）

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

## 4. 流式（SSE）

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

```text
data: {"object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant","content":""}}]}
data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"你好"}}]}
...
data: {"object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

需要最后一块带 `usage` 时加 `"stream_options": {"include_usage": true}`。

## 5. 采样参数

| 字段 | 默认 | 说明 |
|---|---|---|
| `temperature` | `0` | `0` = 贪心；`>0` 启用采样 |
| `top_k` | `0` | 0 = 不限 |
| `top_p` | `1.0` | 累积概率截断 |
| `seed` | `-1` | `>=0` 时同 seed + 同 prompt 可复现 |
| `max_tokens` | `256` | 也接受 `max_completion_tokens` |

注意：

- 这些参数只在 distributed actor（head/stage/tail）上生效；full 模式 actor 会忽略并提示。
- 采样在 tail 板内完成，logits 不跨板。
- `top_k=0` 且 `top_p<1` 会对 15 万词表全排序，约 +40ms/token；建议同时给 `top_k`（如 50）。

## 6. 会话与 KV 复用

- 请求头 `X-Session-Id` 或 body 字段 `session_id` 指定会话。
- 网关把完整历史发给 actor；actor 按 session 保存 / 恢复 KV 快照，只 prefill 新增部分。
- 不带 session 时每次全量 prefill。
- 想看复用情况，加请求头 `X-RK3588-Debug: 1`，响应里会带 `cache_reused`、`reused_tokens`、`effective_prefill_tokens`。

## 7. 客户端与工具

| 文件 | 用途 |
|---|---|
| `ray_runtime/assets/chat_page.html` | 浏览器聊天页，`GET /chat` |
| `ray_runtime/chat.py` | 板端交互式多轮 CLI（chroot 内运行） |
| `ray_runtime/chat_client.py` | PC 端 CLI，经 SSH 隧道访问 `http://127.0.0.1:8000` |
| `ray_runtime/chat_request.py` | 单次提问 |
| `ray_runtime/generate_request.py` | 绕过 HTTP，直接调用 Ray actor |
| `ray_runtime/bench_concurrency.py` | 多用户多轮并发压测（session / stateless） |
| `ray_runtime/bench_pipeline.py` | 逐 token / 分阶段性能测量 |

本机访问板端服务：

```bash
ssh -N -L 8000:127.0.0.1:8000 board1
```

然后即可用 `http://127.0.0.1:8000`。

## 8. OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://board1:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="Qwen2.5-3B",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=32,
)
print(resp.choices[0].message.content)
```

## 9. 限制

- 所有请求串行进入同一个 pipeline actor（`max_concurrency=1`）；并发只会排队，不会并行加速。
- 网关不做 paged prefix cache；KV 复用粒度是整段 session 快照。
- 默认不鉴权；对外暴露时设置 `--api-key`。
- 请求体默认上限 8MB；超长 prompt 需要调 `--max-body-mb`。

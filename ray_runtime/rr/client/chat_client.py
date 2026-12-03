#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通过 HTTP 和板上的 Qwen2.5 连续对话。

和 api_server.py 配套使用：客户端维护完整 messages 历史，每轮带同一个
X-Session-Id，服务端据此复用板上 KV cache，只 prefill 新增部分。

用法：

    python3 ray_runtime/chat_client.py
    python3 ray_runtime/chat_client.py "你好"
    python3 ray_runtime/chat_client.py --base-url http://板子IP:8000

交互命令：

    /exit, /quit   退出
    /reset         清空当前会话，换新 session id
    /session       打印当前 session id
    /stats         打印上一轮 token 用量
    /system <文本> 设置 system prompt 并重置会话
    /help          帮助

从 PC 访问板子时，先建 SSH 隧道：

    ssh -N -L 8000:127.0.0.1:8000 board1
    python3 ray_runtime/chat_client.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

try:
    import requests
except ImportError as exc:  # pragma: no cover
    raise SystemExit("缺少 requests，请先 pip install requests") from exc


DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "Qwen2.5-3B"


class ChatClient:
    def __init__(self, args: argparse.Namespace) -> None:
        self.base_url = args.base_url.rstrip("/")
        self.session_id = args.session_id or uuid.uuid4().hex
        self.system = args.system
        self.messages: list[dict] = []
        self.last_usage: dict | None = None
        self.api_key = (args.api_key or "").strip()
        self.timeout = args.timeout
        if self.system is not None:
            self.messages.append({"role": "system", "content": self.system})
        self.model = args.model or self._fetch_model()

    # ---------- HTTP ----------

    def _headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "X-Session-Id": self.session_id,
        }
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _fetch_model(self) -> str:
        try:
            resp = requests.get(self.base_url + "/v1/models",
                                headers=self._headers(), timeout=5)
            if resp.ok:
                data = resp.json()
                name = data["data"][0]["id"]
                if name:
                    return str(name)
        except (requests.RequestException, KeyError, IndexError, ValueError):
            pass
        return DEFAULT_MODEL

    def health(self) -> dict:
        try:
            resp = requests.get(self.base_url + "/health", timeout=5)
            return resp.json()
        except (requests.RequestException, ValueError):
            return {}

    def _endpoint(self) -> str:
        return self.base_url + "/v1/chat/completions"

    def _post(self, text: str, stream: bool) -> requests.Response:
        payload = {
            "model": self.model,
            "messages": self.messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "seed": self.seed,
            "stream": stream,
            "stream_options": {"include_usage": True},
        }
        return requests.post(
            self._endpoint(),
            headers=self._headers(),
            json=payload,
            stream=stream,
            timeout=(10, self.timeout),
        )

    # ---------- 会话 ----------

    def reset(self) -> None:
        self.messages = []
        if self.system is not None:
            self.messages.append({"role": "system", "content": self.system})
        self.session_id = uuid.uuid4().hex
        self.last_usage = None

    def set_system(self, text: str) -> None:
        self.system = text
        self.reset()

    def ask(self, text: str, stream: bool = True) -> tuple[str, dict | None]:
        self.messages.append({"role": "user", "content": text})

        try:
            resp = self._post(text, stream)
        except requests.RequestException as exc:
            self.messages.pop()  # 请求没发出去，回滚历史
            raise RuntimeError(f"连接失败: {exc}") from exc

        if not resp.ok:
            detail = resp.text
            try:
                payload = resp.json()
                detail = payload["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            self.messages.pop()
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")

        try:
            if stream:
                reply, usage = self._read_stream(resp)
            else:
                data = resp.json()
                reply = data["choices"][0]["message"]["content"]
                usage = data.get("usage")
        except Exception:
            self.messages.pop()
            raise

        self.messages.append({"role": "assistant", "content": reply})
        self.last_usage = usage
        if usage:
            print(
                "\n[tokens] prompt={prompt_tokens} completion={completion_tokens} "
                "total={total_tokens}".format(**usage),
                file=sys.stderr,
                flush=True,
            )
        return reply, usage

    @staticmethod
    def _read_stream(resp: requests.Response) -> tuple[str, dict | None]:
        reply = ""
        usage = None
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if not raw.startswith("data:"):
                continue
            payload = raw[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                continue
            if obj.get("error"):
                raise RuntimeError(obj["error"].get("message", "服务端返回错误"))
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    reply += text
            if obj.get("usage"):
                usage = obj["usage"]
        sys.stdout.write("\n")
        sys.stdout.flush()
        return reply, usage

    # ---------- 参数 ----------

    max_tokens = 512
    temperature = 0.7
    top_k = 50
    top_p = 1.0
    seed = -1


HELP = """命令：
  /exit, /quit    退出
  /reset          清空当前会话，换新 session id
  /session        打印当前 session id
  /stats          打印上一轮 token 用量
  /system <文本>  设置 system prompt 并重置会话
  /help           显示帮助
其他输入都会作为用户消息发给模型。"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="通过 HTTP 和 RK3588 上的 Qwen2.5 连续对话")
    parser.add_argument("prompt", nargs="*", help="可选：一次性提问；不填则进入 REPL")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"API 地址，默认 {DEFAULT_BASE_URL}")
    parser.add_argument("--model", default=None,
                        help=f"模型名；默认从 /v1/models 获取，失败时用 {DEFAULT_MODEL}")
    parser.add_argument("--system", default=None,
                        help="system prompt；不传则使用服务端默认 system")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="0=贪心，默认 0.7")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=-1,
                        help=">=0 时同 seed 可复现采样")
    parser.add_argument("--session-id", default=None,
                        help="指定 session id；默认随机生成")
    parser.add_argument("--api-key", default=os.environ.get("RK3588_API_KEY"),
                        help="服务端开启鉴权时使用；默认读 RK3588_API_KEY")
    parser.add_argument("--no-stream", action="store_true",
                        help="关闭流式输出")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="读取超时秒数，默认 600")
    args = parser.parse_args()

    # 参数直接挂到 client 上，避免 ask() 里到处传
    args._max_tokens = args.max_tokens
    return args


def run_once(client: ChatClient, prompt: str, stream: bool) -> None:
    try:
        client.ask(prompt, stream=stream)
    except KeyboardInterrupt:
        print("\n[中断]", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] {exc}", file=sys.stderr)


def run_repl(client: ChatClient, stream: bool) -> None:
    health = client.health()
    if health.get("ready"):
        print(f"[连接] {client.base_url}  model={client.model}  "
              f"session={client.session_id[:8]}…", flush=True)
    else:
        print(f"[警告] {client.base_url} 未就绪: {health or '无响应'}",
              file=sys.stderr, flush=True)

    print("输入 /help 查看命令，Ctrl-D 或 /exit 退出。", flush=True)

    interactive = sys.stdin.isatty()
    while True:
        try:
            line = input("你: " if interactive else "")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        text = line.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/help":
            print(HELP)
            continue
        if text == "/reset":
            client.reset()
            print(f"[新会话] session={client.session_id[:8]}…")
            continue
        if text == "/session":
            print(client.session_id)
            continue
        if text == "/stats":
            if client.last_usage:
                print(json.dumps(client.last_usage, ensure_ascii=False))
            else:
                print("(还没有用量数据)")
            continue
        if text.startswith("/system"):
            value = text[len("/system"):].strip()
            client.set_system(value)
            print(f"[system 已设置] {value!r}，会话已重置")
            continue

        try:
            client.ask(text, stream=stream)
        except KeyboardInterrupt:
            print("\n[中断]", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[错误] {exc}", file=sys.stderr)


def main() -> int:
    args = parse_args()
    client = ChatClient(args)
    client.max_tokens = args._max_tokens
    client.temperature = args.temperature
    client.top_k = args.top_k
    client.top_p = args.top_p
    client.seed = args.seed

    stream = not args.no_stream
    if args.prompt:
        if stream:
            print(f"你: {' '.join(args.prompt)}")
        run_once(client, " ".join(args.prompt), stream)
        return 0

    run_repl(client, stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

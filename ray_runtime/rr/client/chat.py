"""连续对话客户端：终端里只打印模型的回答，完整 JSON 逐轮追加到日志文件。

用法（board1 的 chroot 里）：
    cd /opt/rk3588-ray/ray_runtime
    export PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime
    /opt/ray-venv/bin/python chat.py

进入后直接输入问题回车，回答会紧接着打印；会话历史由本进程维护，
每轮把完整上下文发给服务端，服务端按公共前缀复用 KV cache，
所以第二轮起只 prefill 新增的一段。

交互命令（单独一行输入）：
    /exit, /quit   退出（Ctrl-D 也可以）
    /json          打印本轮/上一轮的原始 JSON 结果
    /log           打印日志文件路径
    /reset         清空对话历史，下一轮重新开始
    /help          打印帮助

一次性提问（只输出回答）：
    /opt/ray-venv/bin/python chat.py "你好，介绍一下你自己"

日志：默认 ~/chat_history.jsonl，每轮一行 JSON（含完整服务端返回）。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import sys
import time
import uuid

import ray
from tokenizers import Tokenizer

from rr.common.ray_common import add_runtime_args, init_ray

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DEFAULT_TOKENIZER = "/root/matmul/worker_test/Qwen2.5-3B/tokenizer.json"
DEFAULT_LOG = os.path.expanduser("~/chat_history.jsonl")
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_STOP_TOKENS = (151645, 151643)


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen2.5 连续对话（只输出回答，JSON 落日志）")
    parser.add_argument("prompt", nargs="*", help="可选：一次性提问；不填则进入连续对话")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.json 路径；默认用服务端 model_dir/tokenizer.json，"
                             "再退回内置默认路径")
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--repetition-window", type=int, default=6)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--log", default=DEFAULT_LOG, help="JSONL 日志路径")
    parser.add_argument("--no-cache", action="store_true",
                        help="每轮都清空 KV cache（慢，但最省内存/最稳）")
    parser.add_argument("--no-stream", action="store_true",
                        help="关闭流式输出（默认边算边打印）")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help=">0 启用随机采样；0（默认）= 贪心")
    parser.add_argument("--top-k", type=int, default=0, help="top-k 截断，0=不限")
    parser.add_argument("--top-p", type=float, default=1.0, help="top-p 截断，1.0=不限")
    parser.add_argument("--seed", type=int, default=-1,
                        help=">=0 时同 seed+同 prompt 可复现采样")
    parser.add_argument("--json", action="store_true",
                        help="一次性模式下改为打印完整 JSON（回答不另打印）")
    add_runtime_args(parser)
    return parser.parse_args()


def resolve_tokenizer_path(actor, explicit: str | None) -> str:
    """按服务端加载的模型目录找 tokenizer.json，换模型不用改命令。"""
    if explicit:
        return explicit
    try:
        metadata = ray.get(actor.metadata.remote())
    except Exception:  # noqa: BLE001 - metadata 拿不到就退回默认
        metadata = {}
    model_dir = (metadata or {}).get("model_dir")
    if model_dir:
        candidate = os.path.join(model_dir, "tokenizer.json")
        if os.path.isfile(candidate):
            return candidate
    if os.path.isfile(DEFAULT_TOKENIZER):
        return DEFAULT_TOKENIZER
    raise SystemExit("找不到 tokenizer.json：请用 --tokenizer 指定，"
                     "或把 tokenizer.json 放进模型目录")


def render(messages: list[dict], system: str) -> str:
    text = f"{IM_START}system\n{system}{IM_END}\n"
    for message in messages:
        text += f"{IM_START}{message['role']}\n{message['content']}{IM_END}\n"
    text += f"{IM_START}assistant\n"
    return text


class ChatLog:
    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class ChatSession:
    def __init__(self, actor, tokenizer, args, session_id: str) -> None:
        self._actor = actor
        self._tokenizer = tokenizer
        self._args = args
        self._system = args.system
        self._session_id = session_id
        self._log = ChatLog(args.log)
        self.messages: list[dict] = []
        self.turn = 0
        self.last_result: dict | None = None
        self.last_prompt = ""

    def reset(self) -> None:
        self.messages = []
        self.turn = 0

    def ask(self, prompt: str, stream: bool = True) -> tuple[str, bool]:
        """返回 (reply, 是否已经边算边打印过)。"""
        self.turn += 1
        self.messages.append({"role": "user", "content": prompt})
        text = render(self.messages, self._system)
        input_ids = self._tokenizer.encode(text).ids

        reset_kv = bool(self._args.no_cache) or self.turn == 1
        kwargs = dict(
            max_new_tokens=self._args.max_new_tokens,
            repetition_window=self._args.repetition_window,
            stop_tokens=list(DEFAULT_STOP_TOKENS),
            reset_kv=reset_kv,
            session_id=self._session_id,
            # 连续对话时 KV 一直留在各 actor 里，不做整份快照拷贝
            snapshot_kv=False,
            temperature=self._args.temperature,
            top_k=self._args.top_k,
            top_p=self._args.top_p,
            seed=self._args.seed,
        )
        started = time.time()
        printed = False
        result = None

        gen = None
        if stream:
            try:
                gen = self._actor.generate_stream.remote(input_ids, **kwargs)
            except AttributeError:
                gen = None  # full 模式没有流式接口，退回一次性返回
        if gen is not None:
            printed = True
            ids: list[int] = []
            printed_len = 0
            while True:
                try:
                    ref = next(gen)
                except StopIteration:
                    break
                chunk = ray.get(ref)
                event = chunk.get("event")
                if event == "token":
                    ids.append(chunk["token_id"])
                    partial = self._tokenizer.decode(ids, skip_special_tokens=True)
                    if len(partial) > printed_len:
                        sys.stdout.write(partial[printed_len:])
                        sys.stdout.flush()
                        printed_len = len(partial)
                elif event == "done":
                    result = chunk["result"]
            sys.stdout.write("\n")
            sys.stdout.flush()

        if result is None:
            result = ray.get(self._actor.generate.remote(input_ids, **kwargs))
        client_elapsed_ms = (time.time() - started) * 1000.0
        reply = self._tokenizer.decode(result["output_ids"], skip_special_tokens=True)

        self.messages.append({"role": "assistant", "content": reply})
        self.last_result = result
        self.last_prompt = prompt
        self._log.append({
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "session_id": self._session_id,
            "turn": self.turn,
            "prompt": prompt,
            "reply": reply,
            "input_tokens": len(input_ids),
            "reply_tokens": len(result["output_ids"]),
            "reset_kv": reset_kv,
            "sampling": {
                "temperature": self._args.temperature,
                "top_k": self._args.top_k,
                "top_p": self._args.top_p,
                "seed": self._args.seed,
            },
            "client_elapsed_ms": client_elapsed_ms,
            "result": result,
        })
        return reply, printed


HELP = """命令：
  /exit, /quit  退出
  /json         打印上一轮的原始 JSON 结果
  /log          打印日志文件路径
  /reset        清空对话历史（下一轮从头开始）
  /help         显示本帮助
其他输入一律当作问题发给模型。"""


def run_repl(session: ChatSession) -> None:
    while True:
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            print()
            break
        if not line:
            break
        text = line.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/help":
            print(HELP)
            continue
        if text == "/log":
            print(session._log.path)
            continue
        if text == "/json":
            if session.last_result is None:
                print("(还没有请求)")
            else:
                print(json.dumps(session.last_result, ensure_ascii=False, indent=2))
            continue
        if text == "/reset":
            session.reset()
            continue
        reply, printed = session.ask(text, stream=not session._args.no_stream)
        if not printed:
            print(reply, flush=True)


def main() -> None:
    args = parse_args()

    # 只输出回答：把 Ray 的 INFO 日志压掉
    logging.getLogger("ray").setLevel(logging.ERROR)

    init_ray(args.ray_address or "auto", args.ray_namespace,
             args.object_store_memory_mb, logging_level=logging.ERROR)
    actor = ray.get_actor(args.actor_name, namespace=args.ray_namespace)
    tokenizer = Tokenizer.from_file(resolve_tokenizer_path(actor, args.tokenizer))
    session_id = args.session_id or f"chat-{uuid.uuid4().hex[:8]}"
    session = ChatSession(actor, tokenizer, args, session_id)

    try:
        if args.prompt:
            # --json 时需要纯净的 JSON，不能混入流式文本
            reply, printed = session.ask(
                " ".join(args.prompt), stream=(not args.no_stream and not args.json))
            if args.json:
                print(json.dumps(session.last_result, ensure_ascii=False, indent=2))
            elif not printed:
                print(reply, flush=True)
        else:
            run_repl(session)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ray.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

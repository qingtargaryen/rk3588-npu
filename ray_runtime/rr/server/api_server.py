#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible HTTP gateway for the RK3588 Ray inference service.

调用链：

    HTTP 客户端
        -> api_server.py（本文件）
        -> ray.get_actor("full-model-worker", namespace="rk3588-npu")
        -> DistributedPipelineActor.generate / generate_stream
        -> head / stage / tail -> rk3588_engine -> Qwen2Model

本进程只做 HTTP / JSON / ChatML / tokenize / 流式解码，不加载模型权重。
模型常驻在 Ray actor 里，所以网关可以随时重启。

运行（board1 的 chroot 内）：

    PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime \
    /opt/ray-venv/bin/python /opt/rk3588-ray/ray_runtime/api_server.py \
        --host 0.0.0.0 --port 8000 --actor-name full-model-worker

支持的接口：

    GET  /health
    GET  /v1/models
    POST /v1/chat/completions     （支持 stream=true）
    POST /v1/completions          （支持 stream=true）

额外的兼容/扩展字段：
    - 请求头 X-Session-Id 或 body.session_id：复用 KV cache 做多轮续聊
    - body.top_k / body.seed：Qwen 采样扩展
    - body.reset_kv：强制清空 KV
"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import ray

try:
    from tokenizers import Tokenizer
except ImportError as exc:  # pragma: no cover - 板端环境缺少依赖时给出明确提示
    raise SystemExit(
        "缺少 tokenizers，请用 board 上的 /opt/ray-venv/bin/python 运行本文件"
    ) from exc


DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_STOP_TOKENS = (151645, 151643)  # <|im_end|>, <|endoftext|>
DEFAULT_REPETITION_WINDOW = 6
CHAT_PAGE_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "chat_page.html"))


# ============================================================
# 异常与工具函数
# ============================================================

class GatewayNotReady(RuntimeError):
    """Ray actor 或 tokenizer 还没准备好。"""


class RequestError(Exception):
    """客户端请求错误，返回 OpenAI 风格的 error JSON。"""

    def __init__(self, message: str, status: int = 400,
                 error_type: str = "invalid_request_error",
                 code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.code = code


def content_to_text(value: Any) -> str:
    """OpenAI messages[].content 既可能是字符串，也可能是 text part 列表。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in (None, "text") and "text" in item:
                    parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(value)


def render_chatml(messages: list[dict], default_system: str) -> str:
    """按 Qwen2.5 的 ChatML 模板拼 prompt。

    模型目录里只有 tokenizer.json，没有 tokenizer_config.json，
    所以这里直接手写模板，和 ray_runtime/chat.py 的 render 保持一致。
    """
    if default_system and not any(
            isinstance(m, dict) and m.get("role") == "system" for m in messages):
        messages = [{"role": "system", "content": default_system}, *messages]

    chunks: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            raise RequestError("messages[] 里的每一项都必须是对象")
        role = str(message.get("role") or "user")
        content = content_to_text(message.get("content"))
        chunks.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    chunks.append(f"{IM_START}assistant\n")
    return "".join(chunks)


def usage_from(result: dict, input_ids: list[int]) -> dict:
    output_ids = result.get("output_ids") or []
    prompt_tokens = int(result.get("prefill_tokens") or len(input_ids))
    completion_tokens = int(result.get("decode_tokens") or len(output_ids))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def finish_reason(result: dict | None, output_ids: list[int],
                  stop_tokens: set[int]) -> str:
    if result is not None and result.get("hit_stop"):
        return "stop"
    if output_ids and output_ids[-1] in stop_tokens:
        return "stop"
    return "length"


# ============================================================
# Ray actor 网关
# ============================================================

class Gateway:
    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._lock = threading.RLock()
        self._actor = None
        self._tokenizer: Tokenizer | None = None
        self._metadata: dict = {}
        self._model_name = args.model_name or "rk3588-model"
        self._is_distributed = False
        self._ready = False
        self._sampling_warned = False

        self._metrics_lock = threading.Lock()
        self._metrics = {
            "requests_total": 0,
            "requests_ok": 0,
            "requests_error": 0,
            "in_flight": 0,
            "tokens_out_total": 0,
        }
        self._started_at = time.time()

    # ---------- 请求指标 ----------

    def metrics_start(self) -> None:
        with self._metrics_lock:
            self._metrics["requests_total"] += 1
            self._metrics["in_flight"] += 1

    def metrics_finish(self, ok: bool) -> None:
        key = "requests_ok" if ok else "requests_error"
        with self._metrics_lock:
            self._metrics["in_flight"] = max(0, self._metrics["in_flight"] - 1)
            self._metrics[key] += 1

    def metrics_add_tokens(self, count: int) -> None:
        if count <= 0:
            return
        with self._metrics_lock:
            self._metrics["tokens_out_total"] += int(count)

    def metrics_snapshot(self) -> dict:
        with self._metrics_lock:
            snapshot = dict(self._metrics)
        snapshot.update({
            "uptime_s": round(time.time() - self._started_at, 3),
            "actor_name": self._args.actor_name,
            "model": self._model_name,
            "ready": self._ready,
        })
        return snapshot

    def debug_info(self, result: dict) -> dict:
        """actor 返回的耗时/KV 字段，仅在 X-RK3588-Debug: 1 时暴露。"""
        keys = (
            "cache_reused", "reused_tokens", "effective_prefill_tokens",
            "prefill_tokens", "decode_tokens",
            "prefill_ms", "prefill_compute_ms", "prefill_network_ms",
            "decode_ms", "decode_avg_ms", "compute_avg_ms", "network_avg_ms",
            "tokens_per_s", "segment_avg_ms", "hop_ms",
        )
        return {key: result.get(key) for key in keys if key in result}

    # ---------- 生命周期 ----------

    @property
    def default_system(self) -> str:
        return self._args.system

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            raise GatewayNotReady("tokenizer 尚未加载")
        return self._tokenizer

    @property
    def model_name(self) -> str:
        return self._model_name

    def probe_actor(self):
        """只做 GCS 名字查找，不调用 actor 方法，避免被正在推理的请求堵住。"""
        try:
            actor = ray.get_actor(self._args.actor_name,
                                  namespace=self._args.ray_namespace)
        except Exception:
            with self._lock:
                if not self._ready:
                    self._actor = None
            return None
        with self._lock:
            self._actor = actor
        return actor

    def actor(self):
        with self._lock:
            if self._actor is not None:
                return self._actor
        actor = self.probe_actor()
        if actor is None:
            raise GatewayNotReady(
                f"找不到 Ray actor {self._args.actor_name!r} "
                f"(namespace={self._args.ray_namespace!r})，"
                "请先启动 serve_worker.py 并等待 actor 创建完成"
            )
        return actor

    def ensure_ready(self, wait_seconds: float = 0.0) -> None:
        deadline = time.time() + max(0.0, wait_seconds)
        last_error: Exception | None = None
        while True:
            with self._lock:
                if self._ready:
                    return
                try:
                    self._load_locked()
                    self._ready = True
                    return
                except Exception as exc:  # noqa: BLE001 - 启动阶段统一重试
                    last_error = exc
            if time.time() >= deadline:
                raise GatewayNotReady(str(last_error)) from last_error
            time.sleep(0.5)

    def _load_locked(self) -> None:
        actor = self.actor()
        try:
            metadata = ray.get(actor.metadata.remote(), timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            raise GatewayNotReady(f"读取 actor metadata 失败: {exc}") from exc
        if not isinstance(metadata, dict):
            metadata = {}

        self._metadata = metadata
        # DistributedPipelineActor.metadata() 有 num_stages；FullModelWorkerActor 没有。
        self._is_distributed = "num_stages" in metadata

        model_dir = metadata.get("model_dir")
        if self._args.tokenizer:
            tokenizer_path = self._args.tokenizer
        elif model_dir:
            tokenizer_path = os.path.join(str(model_dir), "tokenizer.json")
        else:
            raise GatewayNotReady(
                "actor metadata 里没有 model_dir，请用 --tokenizer 显式指定 tokenizer.json"
            )
        if not os.path.isfile(tokenizer_path):
            raise GatewayNotReady(
                f"找不到 tokenizer: {tokenizer_path}（可用 --tokenizer 覆盖）"
            )

        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        if self._args.model_name:
            self._model_name = self._args.model_name
        elif model_dir:
            name = os.path.basename(str(model_dir).rstrip("/"))
            if name:
                self._model_name = name

        print(
            f"[api] ready actor={self._args.actor_name} "
            f"namespace={self._args.ray_namespace} "
            f"distributed={self._is_distributed} model={self._model_name} "
            f"model_dir={model_dir} tokenizer={tokenizer_path}",
            flush=True,
        )

    def health(self) -> tuple[int, dict]:
        actor_ok = self.probe_actor() is not None
        tokenizer_ok = self._tokenizer is not None
        ready = actor_ok and tokenizer_ok
        payload = {
            "status": "ok" if ready else "starting",
            "ready": ready,
            "actor_name": self._args.actor_name,
            "actor_found": actor_ok,
            "tokenizer_loaded": tokenizer_ok,
            "model": self._model_name,
            "distributed": self._is_distributed,
        }
        return (200 if ready else 503), payload

    def models(self) -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": self._model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "rk3588-npu",
                }
            ],
        }

    # ---------- 请求参数 ----------

    def encode_text(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return [int(i) for i in ids]

    def resolve_stop_tokens(self, stop: Any) -> list[int]:
        tokens = list(DEFAULT_STOP_TOKENS)
        if stop is None:
            return tokens
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list):
            raise RequestError("stop 必须是字符串或字符串数组")
        for item in stop:
            text = str(item)
            if not text:
                continue
            ids = self.encode_text(text)
            if len(ids) == 1:
                tokens.append(ids[0])
            else:
                print(
                    f"[api] 忽略多 token 的 stop={text!r}（当前只支持单 token 停止词）",
                    file=sys.stderr,
                    flush=True,
                )
        return list(dict.fromkeys(tokens))

    def _actor_kwargs(self, input_ids: list[int], params: dict,
                      request_id: str) -> dict:
        kwargs = {
            "input_ids": list(input_ids),
            "max_new_tokens": int(params["max_new_tokens"]),
            "repetition_window": int(params["repetition_window"]),
            "stop_tokens": list(params["stop_tokens"]),
            "reset_kv": bool(params["reset_kv"]),
            "request_id": request_id,
            "session_id": params.get("session_id"),
            # 连续对话场景不做整份 KV 快照（3B 一份约 576MB），
            # KV 保持在各 actor 里；切会话时会自动回退成全量 prefill。
            "snapshot_kv": False,
        }
        if self._is_distributed:
            kwargs.update(
                temperature=float(params["temperature"]),
                top_k=int(params["top_k"]),
                top_p=float(params["top_p"]),
                seed=int(params["seed"]),
            )
        elif float(params["temperature"]) > 0 and not self._sampling_warned:
            self._sampling_warned = True
            print(
                "[api] 当前是 full 模式 actor，不支持 temperature/top_k/top_p，"
                "本次按贪心生成；需要采样请使用 distributed 模式",
                file=sys.stderr,
                flush=True,
            )
        return kwargs

    def generate(self, input_ids: list[int], params: dict,
                 request_id: str) -> dict:
        actor = self.actor()
        try:
            result = ray.get(actor.generate.remote(
                **self._actor_kwargs(input_ids, params, request_id)))
        except ray.exceptions.RayActorError as exc:
            with self._lock:
                self._actor = None
            raise GatewayNotReady(f"actor 调用失败: {exc}") from exc
        return result if isinstance(result, dict) else {}

    def stream_generate(self, input_ids: list[int], params: dict,
                        request_id: str) -> Iterator[tuple[str, Any]]:
        """yield ("token", token_id) / ("done", result)。"""
        actor = self.actor()
        if not self._is_distributed:
            # FullModelWorkerActor 没有 generate_stream：退回一次性生成。
            result = self.generate(input_ids, params, request_id)
            yield "done", result
            return

        kwargs = self._actor_kwargs(input_ids, params, request_id)
        try:
            generator = actor.generate_stream.remote(**kwargs)
        except AttributeError:
            result = self.generate(input_ids, params, request_id)
            yield "done", result
            return

        try:
            while True:
                try:
                    ref = next(generator)
                except StopIteration:
                    break
                chunk = ray.get(ref)
                if not isinstance(chunk, dict):
                    continue
                event = chunk.get("event")
                if event == "token":
                    yield "token", int(chunk["token_id"])
                elif event == "done":
                    result = chunk.get("result")
                    yield "done", result if isinstance(result, dict) else {}
        except ray.exceptions.RayActorError as exc:
            with self._lock:
                self._actor = None
            raise GatewayNotReady(f"actor 流式调用失败: {exc}") from exc
        finally:
            close = getattr(generator, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass


# ============================================================
# HTTP handler
# ============================================================

class ApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "rk3588-api/1.0"
    gateway: Gateway  # 由 main() 在启动前赋值

    # ---------- 日志 ----------

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(
            "%s [api] %s %s\n"
            % (time.strftime("%Y-%m-%d %H:%M:%S"), self.address_string(), fmt % args)
        )
        sys.stderr.flush()

    # ---------- 响应工具 ----------

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, X-Session-Id, X-API-Key",
        )
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, payload: dict,
                   extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error(self, status: int, message: str,
                    error_type: str = "invalid_request_error",
                    code: str | None = None,
                    extra_headers: dict[str, str] | None = None) -> None:
        self._send_json(
            status,
            {"error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }},
            extra_headers,
        )

    def _send_chat_page(self) -> None:
        try:
            with open(CHAT_PAGE_PATH, "rb") as handle:
                body = handle.read()
        except OSError as exc:
            self._send_error(
                500,
                f"找不到聊天页面 {CHAT_PAGE_PATH}: {exc}",
                "server_error",
                "chat_page_missing",
            )
            return
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _check_auth(self) -> bool:
        expected = self.gateway._args.api_key
        if not expected:
            return True
        provided = ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
        elif self.headers.get("X-API-Key"):
            provided = self.headers.get("X-API-Key", "").strip()
        if hmac.compare_digest(provided, expected):
            return True
        self._send_error(
            401, "invalid API key", "authentication_error", "invalid_api_key",
            {"WWW-Authenticate": "Bearer"},
        )
        return False

    def _read_json(self) -> dict:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestError("缺少 Content-Length", 411)
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestError("Content-Length 不是合法整数") from exc
        if length <= 0:
            raise RequestError("请求体为空")
        limit = self.gateway._args.max_body_mb * 1024 * 1024
        if length > limit:
            raise RequestError(
                f"请求体过大（{length} bytes，上限 {limit} bytes）", 413)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RequestError("请求体不是合法 JSON") from exc
        if not isinstance(body, dict):
            raise RequestError("请求体必须是 JSON 对象")
        return body

    # ---------- 路由 ----------

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            status, payload = self.gateway.health()
            self._send_json(status, payload)
            return
        if path in ("/chat", "/chat/"):
            self._send_chat_page()
            return
        if path == "/metrics":
            self._send_json(200, self.gateway.metrics_snapshot())
            return
        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(200, self.gateway.models())
            return
        if path == "/":
            self._send_json(200, {
                "service": "rk3588-openai-api",
                "chat_page": "/chat",
                "endpoints": [
                    "GET /health",
                    "GET /chat",
                    "GET /metrics",
                    "GET /v1/models",
                    "POST /v1/chat/completions",
                    "POST /v1/completions",
                ],
            })
            return
        self._send_error(404, f"unknown path: {path}", "invalid_request_error",
                         "not_found")

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_auth():
            return
        path = self.path.split("?", 1)[0]
        counted = path in ("/v1/chat/completions", "/v1/completions")
        ok = False
        if counted:
            self.gateway.metrics_start()
        try:
            body = self._read_json()
            if path == "/v1/chat/completions":
                self._handle_chat(body)
            elif path == "/v1/completions":
                self._handle_completions(body)
            else:
                self._send_error(404, f"unknown path: {path}",
                                 "invalid_request_error", "not_found")
                return
            ok = True
        except RequestError as exc:
            self._send_error(exc.status, str(exc), exc.error_type, exc.code)
        except GatewayNotReady as exc:
            self._send_error(503, str(exc), "server_error", "model_not_ready")
        except Exception as exc:  # noqa: BLE001
            print(f"[api] 未处理异常: {exc!r}", file=sys.stderr, flush=True)
            self._send_error(500, f"internal error: {exc}", "server_error")
        finally:
            if counted:
                self.gateway.metrics_finish(ok)

    # ---------- 参数 ----------

    def _parse_common_params(self, body: dict) -> dict:
        args = self.gateway._args

        try:
            n = int(body.get("n", 1))
        except (TypeError, ValueError) as exc:
            raise RequestError("n 必须是整数") from exc
        if n != 1:
            raise RequestError("当前只支持 n=1")

        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            max_tokens = body.get("max_completion_tokens")
        if max_tokens is None:
            max_tokens = args.default_max_tokens
        try:
            max_tokens = int(max_tokens)
        except (TypeError, ValueError) as exc:
            raise RequestError("max_tokens 必须是整数") from exc
        if max_tokens <= 0:
            raise RequestError("max_tokens 必须大于 0")
        max_tokens = min(max_tokens, args.max_tokens_limit)

        temperature = body.get("temperature", args.default_temperature)
        if temperature is None:
            temperature = args.default_temperature
        try:
            temperature = float(temperature)
        except (TypeError, ValueError) as exc:
            raise RequestError("temperature 必须是数字") from exc
        if temperature < 0:
            raise RequestError("temperature 不能为负数")

        top_p = body.get("top_p", 1.0)
        try:
            top_p = float(top_p)
        except (TypeError, ValueError) as exc:
            raise RequestError("top_p 必须是数字") from exc
        top_p = min(max(top_p, 0.0), 1.0)

        top_k = body.get("top_k", 0)
        try:
            top_k = int(top_k)
        except (TypeError, ValueError) as exc:
            raise RequestError("top_k 必须是整数") from exc
        if top_k < 0:
            raise RequestError("top_k 不能为负数")

        seed = body.get("seed", -1)
        if seed is None:
            seed = -1
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise RequestError("seed 必须是整数") from exc

        session_id = self.headers.get("X-Session-Id") or body.get("session_id")
        if session_id is not None:
            session_id = str(session_id).strip()[:256] or None

        reset_kv = body.get("reset_kv")
        if reset_kv is None:
            # 不带 session 的请求默认无状态；带 session 的请求默认复用 KV。
            reset_kv = session_id is None

        return {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stop_tokens": self.gateway.resolve_stop_tokens(body.get("stop")),
            "repetition_window": args.repetition_window,
            "session_id": session_id,
            "reset_kv": bool(reset_kv),
        }

    # ---------- chat ----------

    def _debug_enabled(self) -> bool:
        value = self.headers.get("X-RK3588-Debug", "")
        return value.strip().lower() in ("1", "true", "yes", "on")

    def _handle_chat(self, body: dict) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RequestError("messages 不能为空")
        text = render_chatml(messages, self.gateway.default_system)
        input_ids = self.gateway.encode_text(text)
        if not input_ids:
            raise RequestError("编码后 input_ids 为空，检查 tokenizer / prompt")

        params = self._parse_common_params(body)
        model = str(body.get("model") or self.gateway.model_name)
        if bool(body.get("stream")):
            self._stream_chat(body, input_ids, params, model)
            return

        request_id = "chatcmpl-" + uuid.uuid4().hex
        result = self.gateway.generate(input_ids, params, request_id)
        output_ids = [int(i) for i in (result.get("output_ids") or [])]
        reply = self.gateway.tokenizer.decode(output_ids, skip_special_tokens=True)
        stop_set = set(params["stop_tokens"])
        usage = usage_from(result, input_ids)
        self.gateway.metrics_add_tokens(usage["completion_tokens"])
        response = {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": finish_reason(result, output_ids, stop_set),
            }],
            "usage": usage,
        }
        if self._debug_enabled():
            response["rk3588"] = self.gateway.debug_info(result)
        self._send_json(200, response)

    def _stream_chat(self, body: dict, input_ids: list[int],
                     params: dict, model: str) -> None:
        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        include_usage = bool(
            (body.get("stream_options") or {}).get("include_usage", False)
            if isinstance(body.get("stream_options"), dict) else False
        )

        def chunk(delta: dict, finish: str | None = None,
                  usage: dict | None = None,
                  debug: dict | None = None) -> dict:
            payload = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }],
            }
            if usage is not None:
                payload["usage"] = usage
            if debug is not None:
                payload["rk3588"] = debug
            return payload

        self._sse_start()
        try:
            self._sse_event(chunk({"role": "assistant", "content": ""}))

            ids: list[int] = []
            emitted = 0
            result: dict | None = None

            for kind, value in self.gateway.stream_generate(
                    input_ids, params, request_id):
                if kind == "token":
                    ids.append(int(value))
                    full = self.gateway.tokenizer.decode(
                        ids, skip_special_tokens=True)
                    # 字节级 BPE 可能把 UTF-8 字符拆到多个 token，末尾的
                    # U+FFFD 先不发，等下一个 token 补齐再发。
                    stable = full.rstrip("�")
                    if len(stable) > emitted:
                        self._sse_event(chunk({"content": stable[emitted:]}))
                        emitted = len(stable)
                elif kind == "done":
                    result = value if isinstance(value, dict) else {}

            output_ids = [int(i) for i in ((result or {}).get("output_ids") or ids)]
            full = self.gateway.tokenizer.decode(
                output_ids, skip_special_tokens=True)
            if len(full) > emitted:
                self._sse_event(chunk({"content": full[emitted:]}))
                emitted = len(full)

            stop_set = set(params["stop_tokens"])
            usage_all = usage_from(result or {}, input_ids)
            self.gateway.metrics_add_tokens(usage_all["completion_tokens"])
            usage = usage_all if include_usage else None
            debug = self.gateway.debug_info(result or {}) if self._debug_enabled() else None
            self._sse_event(chunk({}, finish_reason(result, output_ids, stop_set),
                                  usage, debug))
            self._sse_done()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[api] 流式生成异常: {exc!r}", file=sys.stderr, flush=True)
            try:
                self._sse_event({"error": {
                    "message": str(exc),
                    "type": "server_error",
                    "param": None,
                    "code": None,
                }})
                self._sse_done()
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            self._sse_finish()

    # ---------- completions ----------

    def _handle_completions(self, body: dict) -> None:
        prompt = body.get("prompt", "")
        if isinstance(prompt, str):
            input_ids = self.gateway.encode_text(prompt)
        elif isinstance(prompt, list) and all(isinstance(x, int) for x in prompt):
            input_ids = [int(x) for x in prompt]
        elif isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            input_ids = self.gateway.encode_text(prompt[0])
        else:
            raise RequestError("prompt 只支持字符串、单个字符串数组或 token id 数组")
        if not input_ids:
            raise RequestError("编码后 input_ids 为空")

        params = self._parse_common_params(body)
        model = str(body.get("model") or self.gateway.model_name)
        if bool(body.get("stream")):
            self._stream_completion(body, input_ids, params, model)
            return

        request_id = "cmpl-" + uuid.uuid4().hex
        result = self.gateway.generate(input_ids, params, request_id)
        output_ids = [int(i) for i in (result.get("output_ids") or [])]
        text = self.gateway.tokenizer.decode(output_ids, skip_special_tokens=True)
        stop_set = set(params["stop_tokens"])
        usage = usage_from(result, input_ids)
        self.gateway.metrics_add_tokens(usage["completion_tokens"])
        response = {
            "id": request_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason(result, output_ids, stop_set),
            }],
            "usage": usage,
        }
        if self._debug_enabled():
            response["rk3588"] = self.gateway.debug_info(result)
        self._send_json(200, response)

    def _stream_completion(self, body: dict, input_ids: list[int],
                           params: dict, model: str) -> None:
        request_id = "cmpl-" + uuid.uuid4().hex
        created = int(time.time())
        include_usage = bool(
            (body.get("stream_options") or {}).get("include_usage", False)
            if isinstance(body.get("stream_options"), dict) else False
        )

        def chunk(text: str, finish: str | None = None,
                  usage: dict | None = None,
                  debug: dict | None = None) -> dict:
            payload = {
                "id": request_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "logprobs": None,
                    "finish_reason": finish,
                }],
            }
            if usage is not None:
                payload["usage"] = usage
            if debug is not None:
                payload["rk3588"] = debug
            return payload

        self._sse_start()
        try:
            ids: list[int] = []
            emitted = 0
            result: dict | None = None

            for kind, value in self.gateway.stream_generate(
                    input_ids, params, request_id):
                if kind == "token":
                    ids.append(int(value))
                    full = self.gateway.tokenizer.decode(
                        ids, skip_special_tokens=True)
                    stable = full.rstrip("�")
                    if len(stable) > emitted:
                        self._sse_event(chunk(stable[emitted:]))
                        emitted = len(stable)
                elif kind == "done":
                    result = value if isinstance(value, dict) else {}

            output_ids = [int(i) for i in ((result or {}).get("output_ids") or ids)]
            full = self.gateway.tokenizer.decode(
                output_ids, skip_special_tokens=True)
            if len(full) > emitted:
                self._sse_event(chunk(full[emitted:]))

            stop_set = set(params["stop_tokens"])
            usage_all = usage_from(result or {}, input_ids)
            self.gateway.metrics_add_tokens(usage_all["completion_tokens"])
            usage = usage_all if include_usage else None
            debug = self.gateway.debug_info(result or {}) if self._debug_enabled() else None
            self._sse_event(chunk("", finish_reason(result, output_ids, stop_set),
                                  usage, debug))
            self._sse_done()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[api] 流式生成异常: {exc!r}", file=sys.stderr, flush=True)
            try:
                self._sse_event({"error": {
                    "message": str(exc),
                    "type": "server_error",
                    "param": None,
                    "code": None,
                }})
                self._sse_done()
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            self._sse_finish()

    # ---------- SSE / chunked ----------

    def _sse_start(self) -> None:
        self._sse_started = True
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(("%X\r\n" % len(data)).encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _sse_event(self, payload: dict) -> None:
        data = ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")
        self._write_chunk(data.encode("utf-8"))

    def _sse_done(self) -> None:
        self._write_chunk(b"data: [DONE]\n\n")

    def _sse_finish(self) -> None:
        if not getattr(self, "_sse_started", False):
            return
        self._sse_started = False
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


# ============================================================
# 入口
# ============================================================

class ApiHTTPServer(ThreadingHTTPServer):
    """并发压测时默认 backlog=5 太小，这里放到 64。"""
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RK3588 Ray 推理服务的 OpenAI-compatible HTTP 网关")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ray-address", default="auto",
                        help="auto / 127.0.0.1:6379 / ray://host:10001")
    parser.add_argument("--ray-namespace", default="rk3588-npu")
    parser.add_argument("--actor-name", default="full-model-worker")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.json 路径；默认用 actor metadata 的 model_dir")
    parser.add_argument("--model-name", default=None,
                        help="对外展示的模型名；默认取 model_dir 的 basename")
    parser.add_argument("--system", default=DEFAULT_SYSTEM,
                        help="客户端没给 system message 时使用的默认 system prompt；"
                             "传空字符串可关闭")
    parser.add_argument("--default-max-tokens", type=int, default=256)
    parser.add_argument("--max-tokens-limit", type=int, default=1024)
    parser.add_argument("--default-temperature", type=float, default=0.0,
                        help="请求里没带 temperature 时使用；0=贪心")
    parser.add_argument("--repetition-window", type=int,
                        default=DEFAULT_REPETITION_WINDOW)
    parser.add_argument("--api-key", default=os.environ.get("RK3588_API_KEY"),
                        help="设置后要求 Authorization: Bearer <key>；"
                             "默认读环境变量 RK3588_API_KEY")
    parser.add_argument("--max-body-mb", type=int, default=8)
    parser.add_argument("--startup-timeout", type=float, default=60.0,
                        help="启动时等待 actor 出现的秒数；超时也继续监听，"
                             "/health 会返回 503")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.ERROR,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    try:
        ray.init(
            address=args.ray_address,
            namespace=args.ray_namespace,
            logging_level=logging.ERROR,
            log_to_driver=False,
            ignore_reinit_error=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[api] Ray 初始化失败: {exc}", file=sys.stderr, flush=True)
        return 2

    gateway = Gateway(args)
    try:
        gateway.ensure_ready(args.startup_timeout)
    except GatewayNotReady as exc:
        print(
            f"[api] 启动时 actor 尚未就绪：{exc}\n"
            f"[api] HTTP 服务继续监听，actor 出现后 /health 会变为 ready",
            file=sys.stderr,
            flush=True,
        )

    ApiHandler.gateway = gateway

    httpd = ApiHTTPServer((args.host, args.port), ApiHandler)

    def _stop(signum, _frame):  # noqa: ANN001
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(
        f"[api] listening on http://{args.host}:{args.port} "
        f"actor={args.actor_name} namespace={args.ray_namespace} "
        f"api_key={'on' if args.api_key else 'off'}",
        flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n[api] shutting down", file=sys.stderr, flush=True)
    finally:
        httpd.server_close()
        try:
            ray.shutdown()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

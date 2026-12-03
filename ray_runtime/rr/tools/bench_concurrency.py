#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""连续会话并发压测：多用户各自多轮对话，采集延迟 / 吞吐 / KV 复用指标。

前提：api_server.py 已启动，且带 X-RK3588-Debug 支持。

用法（board1 的 chroot 内）：

    /opt/ray-venv/bin/python bench_concurrency.py \
        --users 1,2,4,8 --turns 3 --max-tokens 16 --mode session

也可以从 PC 经 SSH 隧道跑：

    ssh -N -L 8000:127.0.0.1:8000 board1
    python3 ray_runtime/bench_concurrency.py --base-url http://127.0.0.1:8000

输出：
  - 每个并发级别的汇总表；
  - 每轮次（第 1/2/3 轮）的 TTFT、E2E、cache_reused、effective_prefill；
  - JSON 原始记录，默认写到 /tmp/rk3588_bench_concurrency.json。

说明：
  - mode=session：每个用户带自己的 X-Session-Id，模拟连续对话；
  - mode=stateless：发送完整历史但不带 session，每轮全量 prefill；
  - 所有请求 temperature=0，避免采样波动；
  - 请求会串行进入 Ray actor，因此该测试衡量的是排队与 KV 切换代价，
    不是并行加速。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import requests


DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "Qwen2.5-3B"
DEFAULT_PROMPT = "请用一句话介绍你自己。"
MEMORY_FIRST = "我叫小明，请记住这个名字。回答尽量简短。"
MEMORY_ASK = "我叫什么名字？回答尽量简短。"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="连续会话并发压测")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=None,
                   help=f"默认从 /v1/models 获取，失败时用 {DEFAULT_MODEL}")
    p.add_argument("--api-key", default=os.environ.get("RK3588_API_KEY"))
    p.add_argument("--mode", choices=("session", "stateless"), default="session",
                   help="session=带 X-Session-Id；stateless=不带 session")
    p.add_argument("--users", default="1,2,4,8",
                   help="并发用户数列表，逗号分隔")
    p.add_argument("--turns", type=int, default=3, help="每个用户的连续轮数")
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--system", default=None,
                   help="可选 system prompt；不传则用服务端默认")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--think-time", type=float, default=0.0,
                   help="每轮之间的间隔秒数；0=背靠背")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--verify-memory", action="store_true",
                   help="第一轮自我介绍名字，后续轮问名字，统计回答中是否包含'小明'")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--json-out", default="/tmp/rk3588_bench_concurrency.json",
                   help="原始记录输出路径；传空字符串则不写文件")
    return p.parse_args()


# ============================================================
# 统计工具
# ============================================================

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return float(values[0])
    k = (len(values) - 1) * p / 100.0
    low = math.floor(k)
    high = math.ceil(k)
    if low == high:
        return float(values[int(k)])
    return float(values[low] * (high - k) + values[high] * (k - low))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def latency_stats(values: list[float]) -> dict:
    return {
        "mean": mean(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
    }


class Progress:
    def __init__(self, total: int, label: str) -> None:
        self.total = total
        self.done = 0
        self.label = label
        self.lock = threading.Lock()
        self.started = time.perf_counter()

    def tick(self, ok: bool, detail: str = "") -> None:
        with self.lock:
            self.done += 1
            elapsed = time.perf_counter() - self.started
            print(
                f"[{self.label}] {self.done}/{self.total} "
                f"ok={int(ok)} elapsed={elapsed:.1f}s {detail}",
                file=sys.stderr,
                flush=True,
            )


# ============================================================
# HTTP 辅助
# ============================================================

def auth_headers(api_key: str | None) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def resolve_model(session: requests.Session, args: argparse.Namespace) -> str:
    if args.model:
        return args.model
    try:
        resp = session.get(args.base_url.rstrip("/") + "/v1/models",
                           headers=auth_headers(args.api_key), timeout=5)
        if resp.ok:
            return str(resp.json()["data"][0]["id"])
    except (requests.RequestException, KeyError, IndexError, ValueError):
        pass
    return DEFAULT_MODEL


def fetch_metrics(args: argparse.Namespace) -> dict | None:
    try:
        resp = requests.get(args.base_url.rstrip("/") + "/metrics", timeout=5)
        if resp.ok:
            return resp.json()
    except (requests.RequestException, ValueError):
        pass
    return None


def warmup(args: argparse.Namespace, model: str) -> None:
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }
    try:
        resp = requests.post(url, headers=auth_headers(args.api_key),
                             json=body, timeout=(10, args.timeout))
        print(f"[warmup] http={resp.status_code}", file=sys.stderr, flush=True)
    except requests.RequestException as exc:
        print(f"[warmup] 失败: {exc}", file=sys.stderr, flush=True)


# ============================================================
# 单个虚拟用户
# ============================================================

def run_user(user_index: int, args: argparse.Namespace, mode: str, model: str,
             barrier: threading.Barrier, progress: Progress) -> list[dict]:
    base = args.base_url.rstrip("/")
    url = base + "/v1/chat/completions"
    session = requests.Session()
    session_id = uuid.uuid4().hex if mode == "session" else None
    messages: list[dict] = []
    if args.system is not None:
        messages.append({"role": "system", "content": args.system})

    records: list[dict] = []
    barrier.wait(timeout=60)

    for turn in range(args.turns):
        if args.verify_memory:
            prompt = MEMORY_FIRST if turn == 0 else MEMORY_ASK
        else:
            prompt = args.prompt

        messages.append({"role": "user", "content": prompt})
        headers = auth_headers(args.api_key)
        headers["X-RK3588-Debug"] = "1"
        if session_id:
            headers["X-Session-Id"] = session_id

        body = {
            "model": model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "seed": args.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        record = {
            "mode": mode,
            "users": None,       # 由 main 回填
            "user": user_index,
            "turn": turn,
            "session_id": session_id,
            "ok": False,
            "http_status": None,
            "ttft_ms": None,
            "e2e_ms": None,
            "reply_chars": 0,
            "usage": None,
            "debug": None,
            "error": None,
            "memory_hit": None,
        }

        started = time.perf_counter()
        reply = ""
        ttft_ms = None
        try:
            resp = session.post(url, headers=headers, json=body,
                                stream=True, timeout=(10, args.timeout))
            record["http_status"] = resp.status_code
            try:
                if not resp.ok:
                    detail = resp.text
                    try:
                        detail = resp.json()["error"]["message"]
                    except (ValueError, KeyError, TypeError):
                        pass
                    raise RuntimeError(f"HTTP {resp.status_code}: {detail}")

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
                        raise RuntimeError(obj["error"].get("message", "server error"))
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content") or ""
                        if text:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - started) * 1000.0
                            reply += text
                    if obj.get("usage"):
                        record["usage"] = obj["usage"]
                    if obj.get("rk3588"):
                        record["debug"] = obj["rk3588"]
            finally:
                resp.close()

            record["ok"] = True
            messages.append({"role": "assistant", "content": reply})
            if args.verify_memory and turn > 0:
                record["memory_hit"] = "小明" in reply
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {exc}"
            messages.pop()  # 回滚这一轮 user，避免下轮历史里挂一条没有回答的消息

        record["ttft_ms"] = ttft_ms
        record["e2e_ms"] = (time.perf_counter() - started) * 1000.0
        record["reply_chars"] = len(reply)
        records.append(record)

        progress.tick(record["ok"],
                      f"user={user_index} turn={turn} "
                      f"e2e={record['e2e_ms']:.0f}ms")
        if args.think_time > 0:
            time.sleep(args.think_time)

    session.close()
    return records


# ============================================================
# 单个并发级别
# ============================================================

def summarize(records: list[dict], wall_s: float, args: argparse.Namespace,
              users: int, metrics_before: dict | None,
              metrics_after: dict | None) -> dict:
    ok_records = [r for r in records if r["ok"]]
    errors = [r for r in records if not r["ok"]]

    e2e = [r["e2e_ms"] for r in ok_records if r["e2e_ms"] is not None]
    ttft = [r["ttft_ms"] for r in ok_records if r["ttft_ms"] is not None]
    completion_tokens = sum(
        int((r.get("usage") or {}).get("completion_tokens") or 0)
        for r in ok_records)

    cache_hits = 0
    reused_tokens = []
    eff_prefill = []
    prefill_ms = []
    decode_ms = []
    debug_records = 0
    for r in ok_records:
        debug = r.get("debug") or {}
        if not debug:
            continue
        debug_records += 1
        # 注意：actor 的 cache_reused 在 cached_tokens 为空时也会是 true，
        # 不能当命中率；真正命中要看 reused_tokens > 0。
        reused = debug.get("reused_tokens")
        if reused is not None:
            reused_tokens.append(float(reused))
            if float(reused) > 0:
                cache_hits += 1
        if debug.get("effective_prefill_tokens") is not None:
            eff_prefill.append(float(debug["effective_prefill_tokens"]))
        if debug.get("prefill_ms") is not None:
            prefill_ms.append(float(debug["prefill_ms"]))
        if debug.get("decode_ms") is not None:
            decode_ms.append(float(debug["decode_ms"]))

    per_turn = []
    for turn in range(args.turns):
        turn_records = [r for r in ok_records if r["turn"] == turn]
        turn_reused = [float((r.get("debug") or {}).get("reused_tokens") or 0)
                       for r in turn_records]
        turn_hits = sum(1 for value in turn_reused if value > 0)
        turn_eff = [float((r.get("debug") or {}).get("effective_prefill_tokens"))
                    for r in turn_records
                    if (r.get("debug") or {}).get("effective_prefill_tokens") is not None]
        per_turn.append({
            "turn": turn,
            "count": len(turn_records),
            "ttft_ms_mean": mean([r["ttft_ms"] for r in turn_records
                                  if r["ttft_ms"] is not None]),
            "e2e_ms_mean": mean([r["e2e_ms"] for r in turn_records
                                 if r["e2e_ms"] is not None]),
            "cache_hits": turn_hits,
            "reused_tokens_mean": mean(turn_reused),
            "effective_prefill_tokens_mean": mean(turn_eff),
        })

    memory_checked = [r for r in ok_records if r.get("memory_hit") is not None]
    memory_hits = sum(1 for r in memory_checked if r["memory_hit"])

    return {
        "mode": args.mode,
        "users": users,
        "turns": args.turns,
        "max_tokens": args.max_tokens,
        "wall_s": wall_s,
        "requests": len(records),
        "ok": len(ok_records),
        "errors": len(errors),
        "qps": len(records) / wall_s if wall_s > 0 else 0.0,
        "completion_tokens": completion_tokens,
        "tps": completion_tokens / wall_s if wall_s > 0 else 0.0,
        "ttft_ms": latency_stats(ttft),
        "e2e_ms": latency_stats(e2e),
        "cache_hits": cache_hits,
        "cache_hit_rate": (cache_hits / debug_records) if debug_records else 0.0,
        "reused_tokens_mean": mean(reused_tokens),
        "effective_prefill_tokens_mean": mean(eff_prefill),
        "prefill_ms_mean": mean(prefill_ms),
        "decode_ms_mean": mean(decode_ms),
        "per_turn": per_turn,
        "memory_checked": len(memory_checked),
        "memory_hits": memory_hits,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "error_samples": [r["error"] for r in errors[:5]],
    }


def run_level(args: argparse.Namespace, users: int, model: str) -> tuple[dict, list[dict]]:
    label = f"users={users}"
    print(f"\n=== {label} mode={args.mode} turns={args.turns} "
          f"max_tokens={args.max_tokens} ===", flush=True)

    metrics_before = fetch_metrics(args)
    barrier = threading.Barrier(users)
    progress = Progress(users * args.turns, label)
    started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=users) as executor:
        futures = [
            executor.submit(run_user, i, args, args.mode, model, barrier, progress)
            for i in range(users)
        ]
        results = [future.result() for future in futures]

    wall_s = time.perf_counter() - started
    records = [record for user_records in results for record in user_records]
    for record in records:
        record["users"] = users

    metrics_after = fetch_metrics(args)
    summary = summarize(records, wall_s, args, users, metrics_before, metrics_after)
    print_summary(summary)
    return summary, records


def print_summary(summary: dict) -> None:
    ttft = summary["ttft_ms"]
    e2e = summary["e2e_ms"]
    print(
        f"wall={summary['wall_s']:.1f}s  requests={summary['requests']} "
        f"ok={summary['ok']} errors={summary['errors']}  "
        f"qps={summary['qps']:.3f}  tps={summary['tps']:.2f} tok/s")
    print(
        f"TTFT ms   mean={ttft['mean']:.0f}  p50={ttft['p50']:.0f}  "
        f"p90={ttft['p90']:.0f}  p99={ttft['p99']:.0f}  "
        f"min={ttft['min']:.0f}  max={ttft['max']:.0f}")
    print(
        f"E2E  ms   mean={e2e['mean']:.0f}  p50={e2e['p50']:.0f}  "
        f"p90={e2e['p90']:.0f}  p99={e2e['p99']:.0f}  "
        f"min={e2e['min']:.0f}  max={e2e['max']:.0f}")
    print(
        f"KV        reuse={summary['cache_hits']}/{summary['ok']} "
        f"(rate={summary['cache_hit_rate']:.2f})  "
        f"reused_tokens_mean={summary['reused_tokens_mean']:.1f} tok  "
        f"eff_prefill_mean={summary['effective_prefill_tokens_mean']:.1f} tok  "
        f"prefill_mean={summary['prefill_ms_mean']:.0f} ms  "
        f"decode_mean={summary['decode_ms_mean']:.0f} ms")
    if summary["memory_checked"]:
        print(f"记忆检查  {summary['memory_hits']}/{summary['memory_checked']} 轮回答包含'小明'")
    for turn in summary["per_turn"]:
        print(
            f"turn {turn['turn']}: n={turn['count']}  "
            f"ttft={turn['ttft_ms_mean']:.0f} ms  "
            f"e2e={turn['e2e_ms_mean']:.0f} ms  "
            f"reuse={turn['cache_hits']}/{turn['count']}  "
            f"reused_tokens={turn['reused_tokens_mean']:.1f}  "
            f"eff_prefill={turn['effective_prefill_tokens_mean']:.1f} tok")
    if summary["error_samples"]:
        print("errors:", summary["error_samples"])


# ============================================================
# 入口
# ============================================================

def main() -> int:
    args = parse_args()
    levels = [int(x) for x in args.users.split(",") if x.strip()]
    if not levels:
        raise SystemExit("--users 不能为空")
    if args.turns <= 0 or args.max_tokens <= 0:
        raise SystemExit("--turns / --max-tokens 必须大于 0")

    probe = requests.Session()
    model = resolve_model(probe, args)
    probe.close()
    print(f"[bench] base={args.base_url} model={model} "
          f"mode={args.mode} users={levels} turns={args.turns} "
          f"max_tokens={args.max_tokens} verify_memory={args.verify_memory}",
          flush=True)

    if not args.no_warmup:
        warmup(args, model)

    all_summaries = []
    all_records = []
    for users in levels:
        summary, records = run_level(args, users, model)
        all_summaries.append(summary)
        all_records.extend(records)

    print("\n" + "=" * 100)
    print("SUMMARY")
    print(f"{'mode':<10} {'users':>5} {'turns':>5} {'wall_s':>8} "
          f"{'qps':>7} {'tps':>7} {'ttft_mean':>10} {'e2e_mean':>10} "
          f"{'reuse':>9} {'reused_tok':>11} {'eff_prefill':>12}")
    for summary in all_summaries:
        print(
            f"{summary['mode']:<10} {summary['users']:>5} {summary['turns']:>5} "
            f"{summary['wall_s']:>8.1f} {summary['qps']:>7.3f} "
            f"{summary['tps']:>7.2f} {summary['ttft_ms']['mean']:>10.0f} "
            f"{summary['e2e_ms']['mean']:>10.0f} "
            f"{summary['cache_hits']:>4}/{summary['ok']:<4} "
            f"{summary['reused_tokens_mean']:>10.1f} "
            f"{summary['effective_prefill_tokens_mean']:>10.1f} tok")

    if args.json_out:
        payload = {
            "args": vars(args),
            "model": model,
            "summaries": all_summaries,
            "records": all_records,
        }
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\n原始记录: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

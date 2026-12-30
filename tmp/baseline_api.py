#!/usr/bin/env python3
"""固定 baseline 的远程控制 API（在 board1 的 22.04 chroot 内运行）。

只依赖 Python 标准库。它调用 /root/run_baseline.sh，和 serve_worker 分属不同进程，
所以脚本重启 Ray actor 不会影响本服务。

启动：
    setsid nohup /usr/bin/python3 /root/baseline_api.py --port 8090 \
        > /dev/shm/baseline_api.log 2>&1 < /dev/null &

接口：
    GET  /health
    POST /run       {"attn":0,"attnmc":0,"rope":0,"shard":0,"qkvrope":0,"runs":3,"reps":30,
                     "min_len":256,"skip_restart":false,
                     "temperature":0,"top_k":0,"top_p":1.0,"seed":-1,
                     "w8":0,"w8_scope":"gate_up","w8_layers":"",
                     "a8w8_neon":0,"a8w8_hadamard":0}
                     # 优化开关默认全关（0），可任意组合由 1 打开：
                     #   attn    -> RKLLM_ATTN_NPU                decode attention 走 NPU
                     #   attnmc  -> RKLLM_ATTN_NPU_MULTICORE     0=单核, 1=2核KV-head, 3=3核q-head分片
                     #   rope    -> RKLLM_ROPE_NPU                decode RoPE 走 NPU
                     #   shard   -> RKLLM_NPU_SHARD_QKV_OPROJ=1   qkv/o_proj 三核分片
                     #   qkvrope -> RKLLM_QKV_ROPE_RKNN=1         decode QKV+bias+RoPE 走 RKNN 子图
                     # 采样：temperature<=0 贪心（默认）；>0 开启随机采样，
                     #       top_k=0/top_p=1.0 不限制，seed>=0 可复现
                     # 兼容旧字段 mode=cpu|npu（等价于 rope=0|1）
    GET  /status?job=<id>      # 省略 job 时返回最近一个
    GET  /jobs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = "/root/run_baseline.sh"
JOB_DIR = "/dev/shm/baseline_api"
os.makedirs(JOB_DIR, exist_ok=True)

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
CURRENT: str | None = None


def parse_results(text: str) -> dict:
    decodes = [float(x) for x in re.findall(r"平均每 token 总计\s+([\d.]+) ms", text)]
    heads = [float(x) for x in re.findall(r"head\s+计算 ([\d.]+) ms", text)]
    stages = [float(x) for x in re.findall(r"stage_0\s+计算 ([\d.]+) ms", text)]
    tails = [float(x) for x in re.findall(r"tail\s+计算 ([\d.]+) ms", text)]
    m = re.search(r"prefill: (\d+) token 共 ([\d.]+) ms", text)
    result = {
        "decode_ms": decodes,
        "decode_median_ms": statistics.median(decodes) if decodes else None,
        "head_ms": heads,
        "stage_ms": stages,
        "tail_ms": tails,
        "prompt_tokens": int(m.group(1)) if m else None,
        "prefill_ms": float(m.group(2)) if m else None,
        "invalid_runs": len(decodes) == 0,
    }
    return result


def _run_job(job: dict) -> None:
    global CURRENT
    env = os.environ.copy()
    env["MIN_LEN"] = str(job["min_len"])
    env["REPS"] = str(job["reps"])
    env["ATTN"] = str(job["attn"])
    env["ATTNMC"] = str(job["attnmc"])
    env["ROPE"] = str(job["rope"])
    env["SHARD"] = str(job["shard"])
    env["QKVROPE"] = str(job["qkvrope"])
    env["W8"] = str(job["w8"])
    env["W8_SCOPE"] = str(job["w8_scope"])
    env["W8_LAYERS"] = str(job["w8_layers"])
    env["A8W8_NEON"] = str(job["a8w8_neon"])
    env["A8W8_HADAMARD"] = str(job["a8w8_hadamard"])
    env["TEMP"] = str(job["temperature"])
    env["TOPK"] = str(job["top_k"])
    env["TOPP"] = str(job["top_p"])
    env["SEED"] = str(job["seed"])
    env["SKIP_RESTART"] = "1" if job["skip_restart"] else "0"
    with open(job["log"], "wb") as f:
        p = subprocess.Popen(
            ["/bin/bash", SCRIPT, str(job["runs"])],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd="/root")
        job["pid"] = p.pid
        job["state"] = "running"
        job["started"] = time.time()
        rc = p.wait()
    job["finished"] = time.time()
    job["returncode"] = rc
    job["state"] = "done" if rc == 0 else "failed"
    try:
        with open(job["log"], errors="ignore") as f:
            job["result"] = parse_results(f.read())
    except Exception as exc:  # noqa: BLE001
        job["error"] = str(exc)
    with LOCK:
        CURRENT = None


def _log_tail(path: str, lines: int = 40) -> str:
    try:
        with open(path, errors="ignore") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 静音默认访问日志
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "busy": CURRENT is not None})
        if self.path.startswith("/jobs"):
            with LOCK:
                return self._send(200, {"jobs": list(JOBS.values())[-20:]})
        if self.path.startswith("/status"):
            job_id = None
            if "job=" in self.path:
                job_id = self.path.split("job=", 1)[1].split("&", 1)[0]
            with LOCK:
                if not JOBS:
                    return self._send(404, {"error": "no jobs"})
                job = JOBS.get(job_id) if job_id else list(JOBS.values())[-1]
            if not job:
                return self._send(404, {"error": "unknown job"})
            return self._send(200, {**job, "log_tail": _log_tail(job["log"])})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        global CURRENT
        if self.path != "/run":
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "invalid json"})
        mode = body.get("mode")
        if mode is not None and mode not in ("cpu", "npu"):
            return self._send(400, {"error": "mode must be cpu|npu"})
        legacy_rope = 1 if mode == "npu" else 0
        try:
            attn = int(body.get("attn", 0))
            attnmc = int(body.get("attnmc", 0))
            rope = int(body.get("rope", legacy_rope))
            shard = int(body.get("shard", 0))
            qkvrope = int(body.get("qkvrope", 0))
        except (TypeError, ValueError):
            return self._send(400, {"error": "attn/rope/shard/qkvrope must be 0 or 1"})
        if (attn not in (0, 1) or attnmc not in (0, 1, 3) or rope not in (0, 1)
                or shard not in (0, 1) or qkvrope not in (0, 1)):
            return self._send(
                400, {"error": "attn/rope/shard/qkvrope must be 0 or 1; attnmc must be 0/1/3"})
        try:
            temperature = float(body.get("temperature", 0.0))
            top_k = int(body.get("top_k", 0))
            top_p = float(body.get("top_p", 1.0))
            seed = int(body.get("seed", -1))
        except (TypeError, ValueError):
            return self._send(400, {"error": "invalid sampling params"})
        if temperature < 0 or top_k < 0 or top_p < 0 or top_p > 1.0:
            return self._send(400, {"error": "invalid temperature/top_k/top_p"})
        job = {
            "id": uuid.uuid4().hex[:12],
            "attn": attn,
            "attnmc": attnmc,
            "rope": rope,
            "shard": shard,
            "qkvrope": qkvrope,
            "w8": int(body.get("w8", 0)),
            "w8_scope": str(body.get("w8_scope", "gate_up")),
            "w8_layers": str(body.get("w8_layers", "")),
            "a8w8_neon": int(body.get("a8w8_neon", 0)),
            "a8w8_hadamard": int(body.get("a8w8_hadamard", 0)),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "runs": int(body.get("runs", 3)),
            "reps": int(body.get("reps", 30)),
            "min_len": int(body.get("min_len", 256)),
            "skip_restart": bool(body.get("skip_restart", False)),
            "state": "queued",
            "created": time.time(),
        }
        job["log"] = os.path.join(JOB_DIR, job["id"] + ".log")
        with LOCK:
            if CURRENT is not None:
                return self._send(409, {"error": "busy", "job": CURRENT})
            JOBS[job["id"]] = job
            CURRENT = job["id"]
        threading.Thread(target=_run_job, args=(job,), daemon=True).start()
        return self._send(202, {"job_id": job["id"], "state": "running"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"baseline_api listening on {args.bind}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

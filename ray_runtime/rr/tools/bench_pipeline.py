"""拆解分布式流水线的每 token 耗时：计算 vs 传输/调度。

用法（board1 的 chroot 里，服务已启动）：
    cd /opt/rk3588-ray/ray_runtime
    export PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime
    /opt/ray-venv/bin/python bench_pipeline.py
    /opt/ray-venv/bin/python bench_pipeline.py "写一首五言绝句" --max-new-tokens 32

输出：
  - 每个 step 一行：每段的计算时间（actor 内部计时）和传输/调度时间
    （pipeline 侧 wall time 减去计算时间）；
  - decode 段平均每 token 的总时间、计算、传输，以及吞吐 tok/s；
  - 每段一次空调用（metadata）的 RPC 往返时间，用来判断传输耗时是否合理。

注意：compute_ms 是 actor 进程里 engine 调用的耗时，包含 Python->C++ 绑定；
rpc_ms 是 Ray 调度 + 序列化 + 板间网络。两者相加才是端到端。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import ray
from tokenizers import Tokenizer

from rr.common.ray_common import add_runtime_args, init_ray

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DEFAULT_TOKENIZER = "/root/matmul/worker_test/Qwen2.5-3B/tokenizer.json"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_STOP_TOKENS = (151645, 151643)


def parse_args():
    parser = argparse.ArgumentParser(description="分布式流水线 per-token 耗时拆解")
    parser.add_argument("prompt", nargs="*", default=None,
                        help="默认：你好，简单介绍一下你自己")
    parser.add_argument("--tokenizer", default=None,
                        help="默认取服务端 model_dir/tokenizer.json")
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--max-new-tokens", type=int, default=24,
                        help="<=0 表示不限制，只靠 stop token 停止")
    parser.add_argument("--warmup", type=int, default=0,
                        help="先跑一次这么多个 token 的热身请求（结果不计入）")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="<=0 为贪心；>0 开启随机采样")
    parser.add_argument("--top-k", type=int, default=0, help="top-k，0 表示不限制")
    parser.add_argument("--top-p", type=float, default=1.0, help="top-p，1.0 表示不限制")
    parser.add_argument("--seed", type=int, default=-1,
                        help=">=0 时同 seed + 同 prompt 可复现采样")
    parser.add_argument("--json", action="store_true", help="额外打印原始 JSON")
    add_runtime_args(parser)
    return parser.parse_args()


def build_chatml(system: str, user: str) -> str:
    return (
        f"{IM_START}system\n{system}{IM_END}\n"
        f"{IM_START}user\n{user}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


def resolve_tokenizer_path(actor, explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        model_dir = (ray.get(actor.metadata.remote()) or {}).get("model_dir")
    except Exception:  # noqa: BLE001
        model_dir = None
    if model_dir:
        candidate = os.path.join(model_dir, "tokenizer.json")
        if os.path.isfile(candidate):
            return candidate
    return DEFAULT_TOKENIZER


def segment_names(record: dict) -> list[str]:
    return ["head"] + [stage["name"] for stage in record.get("stages", [])] + ["tail"]


def get_segment(record: dict, name: str) -> dict:
    if name == "head":
        return record["head"]
    if name == "tail":
        return record["tail"]
    return next(stage for stage in record["stages"] if stage["name"] == name)


def print_steps(steps: list[dict]) -> None:
    names = segment_names(steps[0])
    header = f"{'step':>4} {'tok':>4} " + " ".join(f"{name + '_c':>10}" for name in names)
    header += f" {'compute':>10} {'rpc':>8} {'total':>10}"
    print(header)
    print("-" * len(header))
    for record in steps:
        row = f"{record['step']:>4} {record['input_tokens']:>4} "
        row += " ".join(f"{get_segment(record, name)['compute_ms']:>10.1f}" for name in names)
        row += (f" {record['compute_total_ms']:>10.1f} {record['rpc_total_ms']:>8.1f}"
                f" {record['total_ms']:>10.1f}")
        print(row)


def summarize(result: dict) -> dict:
    steps = result["steps"]
    prefill, decode = steps[0], steps[1:]
    names = segment_names(prefill)
    prefill_tokens = max(1, prefill["input_tokens"])
    prefill_segments = {}
    for name in names:
        seg = get_segment(prefill, name)
        prefill_segments[name] = {
            "compute_ms_per_token": seg["compute_ms"] / prefill_tokens,
            "rpc_ms_per_token": seg["rpc_ms"] / prefill_tokens,
            "bytes": seg["bytes"],
        }
    # 双板通信：除 head（与 pipeline 同板）之外的远程段 rpc 总和（两段式就是 tail）
    remote_names = [name for name in names if name != "head"]
    prefill_comm_per_token = sum(
        get_segment(prefill, name)["rpc_ms"] for name in remote_names) / prefill_tokens
    summary: dict = {
        "prefill": {
            "tokens": prefill["input_tokens"],
            "total_ms": prefill["total_ms"],
            "per_token_ms": prefill["total_ms"] / prefill_tokens,
            "compute_ms": prefill["compute_total_ms"],
            "compute_ms_per_token": prefill["compute_total_ms"] / prefill_tokens,
            "rpc_ms": prefill["rpc_total_ms"],
            "comm_ms_per_token": prefill_comm_per_token,
            "segments": prefill_segments,
        },
        "decode": {},
        "baseline_rtt_ms": result["baseline_rtt_ms"],
        "segment_names": names,
        "remote_names": remote_names,
    }
    if decode:
        count = len(decode)
        total = sum(step["total_ms"] for step in decode)
        compute = sum(step["compute_total_ms"] for step in decode)
        rpc = sum(step["rpc_total_ms"] for step in decode)
        segments = {}
        for name in names:
            seg_compute = sum(get_segment(step, name)["compute_ms"] for step in decode)
            seg_rpc = sum(get_segment(step, name)["rpc_ms"] for step in decode)
            seg_bytes = sum(get_segment(step, name)["bytes"] for step in decode) / count
            segments[name] = {
                "compute_ms": seg_compute / count,
                "rpc_ms": seg_rpc / count,
                "bytes": seg_bytes,
            }
        summary["decode"] = {
            "tokens": count,
            "total_ms": total,
            "avg_total_ms": total / count,
            "avg_compute_ms": compute / count,
            "avg_rpc_ms": rpc / count,
            "comm_ms_per_token": sum(segments[name]["rpc_ms"] for name in remote_names),
            "tokens_per_s": (count * 1000.0 / total) if total > 0 else 0.0,
            "segments": segments,
        }
    summary["total_ms"] = prefill["total_ms"] + (summary["decode"].get("total_ms", 0.0) or 0.0)
    summary["total_tokens"] = summary["prefill"]["tokens"] + (summary["decode"].get("tokens", 0) or 0)
    summary["avg_total_ms_per_token"] = (
        summary["total_ms"] / summary["total_tokens"] if summary["total_tokens"] else 0.0)
    return summary


def print_summary(summary: dict, tokenizer: Tokenizer, output_ids: list[int]) -> None:
    prefill = summary["prefill"]
    print()
    print("=" * 72)
    print(f"输出：{tokenizer.decode(output_ids, skip_special_tokens=True)}")
    print("输出 token ids: " + " ".join(str(x) for x in output_ids))
    print("-" * 72)
    print(f"prefill: {prefill['tokens']} token 共 {prefill['total_ms']:.1f} ms "
          f"(平均 {prefill['per_token_ms']:.1f} ms/token)")
    print(f"        计算 {prefill['compute_ms_per_token']:.1f} ms/token, "
          f"双板通信 {prefill['comm_ms_per_token']:.1f} ms/token")
    for name, seg in prefill["segments"].items():
        print(f"          {name:<8} 计算 {seg['compute_ms_per_token']:.1f} ms/token, "
              f"传输 {seg['rpc_ms_per_token']:.1f} ms/token, 载荷 {seg['bytes']:.0f} B")
    decode = summary.get("decode") or {}
    if decode:
        print(f"decode : {decode['tokens']} token 共 {decode['total_ms']:.1f} ms "
              f"(平均 {decode['avg_total_ms']:.1f} ms/token)")
        print(f"        计算 {decode['avg_compute_ms']:.1f} ms/token, "
              f"双板通信 {decode['comm_ms_per_token']:.1f} ms/token "
              f"(吞吐 {decode['tokens_per_s']:.2f} tok/s)")
        for name, seg in decode["segments"].items():
            print(f"          {name:<8} 计算 {seg['compute_ms']:.1f} ms/token, "
                  f"传输 {seg['rpc_ms']:.1f} ms/token, 载荷 {seg['bytes']:.0f} B")
    print(f"总耗时 : {summary['total_ms']:.1f} ms "
          f"({summary['total_tokens']} token, 平均 {summary['avg_total_ms_per_token']:.1f} ms/token)")
    baseline = summary["baseline_rtt_ms"]
    line = ", ".join(f"{name} {value:.2f}" for name, value in baseline.items())
    print(f"RPC 基线（空调用往返）: {line} ms")
    print("=" * 72)


def main() -> None:
    args = parse_args()
    logging.getLogger("ray").setLevel(logging.ERROR)

    init_ray(args.ray_address or "auto", args.ray_namespace,
             args.object_store_memory_mb, logging_level=logging.ERROR)
    actor = ray.get_actor(args.actor_name, namespace=args.ray_namespace)
    tokenizer = Tokenizer.from_file(resolve_tokenizer_path(actor, args.tokenizer))

    prompt = " ".join(args.prompt) if args.prompt else "你好，简单介绍一下你自己"
    input_ids = tokenizer.encode(build_chatml(args.system, prompt)).ids
    print(f"prompt: {prompt!r} ({len(input_ids)} token)")
    sampling_mode = (
        f"temperature={args.temperature} top_k={args.top_k} "
        f"top_p={args.top_p} seed={args.seed}"
        if args.temperature > 0 else "greedy"
    )
    print(f"sampling: {sampling_mode}")

    sampling_kwargs = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
    }

    if args.warmup > 0:
        print(f"热身 {args.warmup} token ...", flush=True)
        ray.get(actor.profile_run.remote(input_ids, args.warmup,
                                         list(DEFAULT_STOP_TOKENS),
                                         **sampling_kwargs))

    started = time.time()
    result = ray.get(actor.profile_run.remote(
        input_ids, args.max_new_tokens, list(DEFAULT_STOP_TOKENS),
        **sampling_kwargs))
    client_ms = (time.time() - started) * 1000.0

    print_steps(result["steps"])
    summary = summarize(result)
    print_summary(summary, tokenizer, result["output_ids"])
    print(f"客户端观察总耗时 {client_ms:.1f} ms "
          f"(平均 {client_ms / summary['total_tokens']:.1f} ms/token)"
          if summary["total_tokens"] else f"客户端观察总耗时 {client_ms:.1f} ms")

    if args.json:
        print(json.dumps({"summary": summary, "steps": result["steps"]},
                         ensure_ascii=False, indent=2))

    ray.shutdown()


if __name__ == "__main__":
    main()

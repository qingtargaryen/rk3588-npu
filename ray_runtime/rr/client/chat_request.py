"""自然语言客户端：自动做 ChatML 编码 / 输出解码，直接收发文本。

用法（在 board1 的 chroot 里）：
    cd /opt/rk3588-ray/ray_runtime
    export PYTHONPATH=/opt/rk3588-ray/python:/opt/rk3588-ray/ray_runtime
    /opt/ray-venv/bin/python chat_request.py "你好，请用一句话介绍你自己。"

    # 指定系统提示 / 生成长度
    /opt/ray-venv/bin/python chat_request.py "写一首五言绝句" \
        --system "你是一位中文诗人" --max-new-tokens 80

    # 不做 ChatML 包装，直接编码原始文本
    /opt/ray-venv/bin/python chat_request.py "今天天气" --raw

依赖：tokenizers（已装在 /opt/ray-venv），tokenizer.json 放在模型目录下。
"""
from __future__ import annotations

import argparse
import json
import os
import time

import ray
from tokenizers import Tokenizer

from rr.common.ray_common import add_runtime_args, init_ray

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DEFAULT_TOKENIZER = "/root/matmul/worker_test/Qwen2.5-3B/tokenizer.json"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
# Qwen2.5 的 eos：<|im_end|> 和 <|endoftext|>
DEFAULT_STOP_TOKENS = (151645, 151643)


def parse_args():
    parser = argparse.ArgumentParser(description="自然语言请求 Qwen2.5（自动编码/解码）")
    parser.add_argument("prompt", nargs="+", help="用户问题，自然语言")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.json 路径；默认取服务端 model_dir/tokenizer.json")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="系统提示")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repetition-window", type=int, default=6)
    parser.add_argument("--session-id", default=None,
                        help="会话 id，配合 --keep-kv 可复用 KV cache 续聊")
    parser.add_argument("--keep-kv", action="store_true",
                        help="不清空 KV cache（默认每次请求重置）")
    parser.add_argument("--raw", action="store_true",
                        help="不做 ChatML 包装，直接编码 prompt")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help=">0 启用随机采样；0（默认）= 贪心")
    parser.add_argument("--top-k", type=int, default=0, help="top-k 截断，0=不限")
    parser.add_argument("--top-p", type=float, default=1.0, help="top-p 截断，1.0=不限")
    parser.add_argument("--seed", type=int, default=-1,
                        help=">=0 时同 seed+同 prompt 可复现采样")
    parser.add_argument("--show-ids", action="store_true", help="打印输入/输出 token id")
    parser.add_argument("--json", action="store_true", help="额外打印原始 JSON 结果")
    add_runtime_args(parser)
    return parser.parse_args()


def build_chatml(system: str, user: str) -> str:
    return (
        f"{IM_START}system\n{system}{IM_END}\n"
        f"{IM_START}user\n{user}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


def main():
    args = parse_args()
    prompt_text = " ".join(args.prompt)

    init_ray(args.ray_address or "auto", args.ray_namespace, args.object_store_memory_mb)
    actor = ray.get_actor(args.actor_name, namespace=args.ray_namespace)

    tokenizer_path = args.tokenizer
    if not tokenizer_path:
        try:
            model_dir = (ray.get(actor.metadata.remote()) or {}).get("model_dir")
        except Exception:  # noqa: BLE001
            model_dir = None
        if model_dir and os.path.isfile(os.path.join(model_dir, "tokenizer.json")):
            tokenizer_path = os.path.join(model_dir, "tokenizer.json")
        else:
            tokenizer_path = DEFAULT_TOKENIZER
    tokenizer = Tokenizer.from_file(tokenizer_path)

    text = prompt_text if args.raw else build_chatml(args.system, prompt_text)
    input_ids = tokenizer.encode(text).ids
    if not input_ids:
        raise SystemExit("编码结果为空，检查 prompt/tokenizer")

    started = time.time()
    result = ray.get(
        actor.generate.remote(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            repetition_window=args.repetition_window,
            stop_tokens=list(DEFAULT_STOP_TOKENS),
            reset_kv=not args.keep_kv,
            session_id=args.session_id,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
    )
    client_elapsed_ms = (time.time() - started) * 1000.0

    output_ids = result["output_ids"]
    reply = tokenizer.decode(output_ids, skip_special_tokens=True)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    print("=" * 60)
    print(f"问：{prompt_text}")
    print(f"答：{reply}")
    print("=" * 60)
    print(f"输入 {len(input_ids)} token / 输出 {len(output_ids)} token")
    print(f"prefill {result['prefill_ms']:.0f} ms, "
          f"decode {result['decode_ms']:.0f} ms "
          f"({result.get('decode_avg_ms', 0):.1f} ms/token, "
          f"{result.get('tokens_per_s', 0):.2f} tok/s)")
    print(f"端到端 {client_elapsed_ms:.0f} ms, "
          f"hit_stop={result['hit_stop']}, hit_repetition={result['hit_repetition']}")
    if args.show_ids:
        print(f"输入 ids: {input_ids}")
        print(f"输出 ids: {output_ids}")

    ray.shutdown()


if __name__ == "__main__":
    main()

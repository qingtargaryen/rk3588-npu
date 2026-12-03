#!/usr/bin/env python3
"""PC CPU 参考基线：固定输入 + greedy，比对 token 序列。

用法：
    PYTHON=~/miniconda3/envs/rk3588/bin/python ./tests/golden/run_pc.sh
    PYTHON=... ./tests/golden/run_pc.sh --case qwen1.5b-greet-1

更新基线（确认行为变化是有意的时候）：
    PYTHON=... ./tests/golden/run_pc.sh --update
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from runtime import create_engine  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None, help="只跑指定 case id")
    parser.add_argument("--update", action="store_true", help="用当前输出重写 expected.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_path = Path(__file__).resolve().parent / "expected.json"
    payload = json.loads(expected_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            print(f"case not found: {args.case}", file=sys.stderr)
            return 2

    engine = create_engine("pc")
    current_model: str | None = None
    failures = 0

    try:
        for case in cases:
            model_dir = str(REPO_ROOT / case["model_dir"])
            if model_dir != current_model:
                if current_model is not None:
                    engine.destroy()
                    engine = create_engine("pc")
                print(f"[load] {case['model_dir']} device={case.get('device', 'cpu')}", flush=True)
                engine.load(model_dir, case.get("device", "cpu"))
                current_model = model_dir

            engine.reset()
            result = engine.generate(
                case["tokens"],
                max_new_tokens=int(case["max_new_tokens"]),
            )
            got = list(result.output_ids)

            if args.update:
                case["output_ids"] = got
                print(f"[update] {case['id']}: {got}", flush=True)
                continue

            want = list(case["output_ids"])
            ok = got == want
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {case['id']}  got={got}  want={want}", flush=True)
            failures += 0 if ok else 1
    finally:
        engine.destroy()

    if args.update:
        expected_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[done] updated {expected_path}")
        return 0

    print(f"[done] {len(cases) - failures}/{len(cases)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""兼容入口：真实实现已移动到 rr.tools.bench_concurrency。"""
from rr.tools.bench_concurrency import main

if __name__ == "__main__":
    raise SystemExit(main())

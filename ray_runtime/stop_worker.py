"""兼容入口：真实实现已移动到 rr.tools.stop_worker。"""
from rr.tools.stop_worker import main

if __name__ == "__main__":
    raise SystemExit(main())

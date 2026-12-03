"""兼容入口：真实实现已移动到 rr.tools.net_probe。"""
from rr.tools.net_probe import main

if __name__ == "__main__":
    raise SystemExit(main())

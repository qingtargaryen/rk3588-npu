"""兼容入口：真实实现已移动到 rr.server.serve_worker。"""
from rr.server.serve_worker import main

if __name__ == "__main__":
    raise SystemExit(main())

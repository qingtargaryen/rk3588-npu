"""兼容入口：真实实现已移动到 rr.server.api_server。"""
from rr.server.api_server import main

if __name__ == "__main__":
    raise SystemExit(main())

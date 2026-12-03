"""兼容入口：真实实现已移动到 rr.client.generate_request。"""
from rr.client.generate_request import main

if __name__ == "__main__":
    raise SystemExit(main())

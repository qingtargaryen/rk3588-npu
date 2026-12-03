"""兼容入口：真实实现已移动到 rr.client.chat。"""
from rr.client.chat import main

if __name__ == "__main__":
    raise SystemExit(main())

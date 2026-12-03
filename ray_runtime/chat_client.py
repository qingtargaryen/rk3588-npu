"""兼容入口：真实实现已移动到 rr.client.chat_client。"""
from rr.client.chat_client import main

if __name__ == "__main__":
    raise SystemExit(main())

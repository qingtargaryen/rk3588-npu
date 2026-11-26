"""板间网络探测：测两块板之间实际的网络往返/带宽（不含 Ray 开销）。

用法（board2 起服务端，board1 跑客户端）：

    # board2 (chroot) —— 后台起 8 秒后自动退出
    python net_probe.py --server --seconds 30

    # board1 (chroot)
    python net_probe.py --client --host 169.254.1.217 --size 4096 --count 20

输出 RTT 的 min/avg/max，以及对应载荷大小下的单向传输估算。
默认端口 5555，可用 --port 修改。
"""
from __future__ import annotations

import argparse
import socket
import time

DEFAULT_PORT = 5555


def run_server(port: int, seconds: float) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.listen(1)
    sock.settimeout(seconds)
    print(f"[net_probe] listening on 0.0.0.0:{port} for {seconds:.0f}s", flush=True)
    deadline = time.time() + seconds
    try:
        while time.time() < deadline:
            try:
                conn, addr = sock.accept()
            except socket.timeout:
                break
            print(f"[net_probe] connection from {addr}", flush=True)
            with conn:
                while True:
                    data = conn.recv(1 << 20)
                    if not data:
                        break
                    conn.sendall(data)
    finally:
        sock.close()
    print("[net_probe] server exit", flush=True)


def run_client(host: str, port: int, size: int, count: int) -> None:
    payload = bytes(size)
    sock = socket.create_connection((host, port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rtts = []
    for _ in range(count):
        started = time.perf_counter()
        sock.sendall(payload)
        received = 0
        while received < size:
            chunk = sock.recv(size - received)
            if not chunk:
                raise RuntimeError("connection closed by peer")
            received += len(chunk)
        rtts.append((time.perf_counter() - started) * 1000.0)
    sock.close()

    rtts.sort()
    avg = sum(rtts) / len(rtts)
    print(f"payload {size} B x {count} 次")
    print(f"RTT  min {rtts[0]:.3f} ms | avg {avg:.3f} ms | max {rtts[-1]:.3f} ms")
    print(f"估算单向 {avg / 2:.3f} ms（含两端协议栈开销，纯链路通常更小）")
    bandwidth = size * 2 / (avg / 1000.0) / 1e6  # 一去一回
    print(f"等效双向吞吐 ≈ {bandwidth:.2f} MB/s（小包受 RTT 限制）")


def parse_args():
    parser = argparse.ArgumentParser(description="板间网络探测")
    parser.add_argument("--server", action="store_true", help="作为服务端（在 board2 上跑）")
    parser.add_argument("--client", action="store_true", help="作为客户端（在 board1 上跑）")
    parser.add_argument("--host", default="169.254.1.217", help="服务端 IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--size", type=int, default=4096, help="每次发送字节数（默认 4KB）")
    parser.add_argument("--count", type=int, default=20, help="往返次数")
    parser.add_argument("--seconds", type=float, default=30.0, help="服务端存活秒数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.server:
        run_server(args.port, args.seconds)
    elif args.client:
        run_client(args.host, args.port, args.size, args.count)
    else:
        raise SystemExit("用法：--server（board2）或 --client（board1），见文件头注释")


if __name__ == "__main__":
    main()

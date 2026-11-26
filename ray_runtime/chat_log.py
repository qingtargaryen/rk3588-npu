"""查看对话日志：把 ~/chat_history.jsonl 里最近几轮问答和耗时排版打出来。

用法（board1/board2 的 chroot 里，登录 shell 已带 PYTHONPATH）：
    python chat_log.py               # 最近一次问答 + 耗时
    python chat_log.py -n 3          # 最近 3 次
    python chat_log.py --full        # 原始 JSON（对齐缩进输出）
    python chat_log.py --log /path/to/chat_history.jsonl

每轮记录来自 chat.py 写入的 JSONL（含服务端返回的完整 result）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_LOG = os.path.expanduser("~/chat_history.jsonl")


def parse_args():
    parser = argparse.ArgumentParser(description="查看对话日志和耗时")
    parser.add_argument("-n", "--count", type=int, default=1, help="显示最近 N 轮（默认 1）")
    parser.add_argument("--log", default=DEFAULT_LOG, help="JSONL 路径")
    parser.add_argument("--full", action="store_true", help="打印原始 JSON（缩进）")
    parser.add_argument("--ping", default=None, metavar="HOST",
                        help="额外 ping 另一块板测物理链路 RTT，例如 169.254.1.217")
    return parser.parse_args()


def load_records(path: str, count: int) -> list[dict]:
    if not os.path.isfile(path):
        sys.exit(f"日志不存在：{path}")
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records[-max(1, count):]


def _icmp_checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) + data[i + 1]
    total = (total >> 16) + (total & 0xFFFF)
    total += total >> 16
    return (~total) & 0xFFFF


def _raw_icmp_rtt(host: str, count: int = 5, timeout: float = 1.0) -> float | None:
    """不依赖 ping 命令的 ICMP 探测（需要 root / CAP_NET_RAW）。"""
    import os
    import socket
    import struct
    import time
    try:
        dest = socket.gethostbyname(host)
        sock = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
    except OSError:
        return None
    sock.settimeout(timeout)
    ident = os.getpid() & 0xFFFF
    rtts = []
    try:
        for seq in range(1, count + 1):
            payload = b"rk3588-probe" * 3
            header = struct.pack("!BBHHH", 8, 0, 0, ident, seq)
            checksum = _icmp_checksum(header + payload)
            packet = struct.pack("!BBHHH", 8, 0, checksum, ident, seq) + payload
            started = time.perf_counter()
            sock.sendto(packet, (dest, 0))
            while True:
                data, addr = sock.recvfrom(1024)
                ihl = (data[0] & 0x0F) * 4
                icmp = data[ihl:]
                if icmp and icmp[0] == 0 and addr[0] == dest:
                    rtts.append((time.perf_counter() - started) * 1000.0)
                    break
    except (socket.timeout, OSError):
        pass
    finally:
        sock.close()
    return sum(rtts) / len(rtts) if rtts else None


def ping_rtt(host: str) -> float | None:
    """ping 5 次取平均 RTT（毫秒）：优先用 ping 命令，没有就用原始 ICMP。"""
    import re
    import subprocess
    try:
        out = subprocess.run(["ping", "-c", "5", "-q", host],
                             capture_output=True, text=True, timeout=8).stdout
        match = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", out)
        if match:
            return float(match.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return _raw_icmp_rtt(host)


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value / 1000:.2f} s"
    return f"{value:.0f} ms"


def show(record: dict) -> None:
    result = record.get("result") or {}
    reply = record.get("reply") or ""
    prompt = record.get("prompt") or ""
    width = 76
    print("=" * width)
    print(f"回合 {record.get('turn', '?')}  {record.get('ts', '')}  session={record.get('session_id', '')}")
    print(f"问: {prompt}")
    print(f"答: {reply}")
    sampling = record.get("sampling") or {}
    if sampling:
        if sampling.get("temperature", 0) > 0:
            print(f"模式: 采样 temperature={sampling['temperature']} "
                  f"top_k={sampling.get('top_k', 0)} top_p={sampling.get('top_p', 1.0)} "
                  f"seed={sampling.get('seed', -1)}")
        else:
            print("模式: 贪心")
    print("-" * width)
    print(f"输入 {record.get('input_tokens', len(result.get('output_ids', [])))} token / "
          f"输出 {record.get('reply_tokens', len(result.get('output_ids', [])))} token")

    prefill = result.get("prefill_ms")
    decode = result.get("decode_ms")
    avg = result.get("decode_avg_ms")
    qps = result.get("tokens_per_s")
    print(f"prefill {fmt_ms(prefill)}   decode {fmt_ms(decode)}", end="")
    if avg:
        print(f"   {avg:.1f} ms/token   {qps:.2f} tok/s")
    else:
        print()

    compute = result.get("compute_avg_ms")
    network = result.get("network_avg_ms")
    if compute is not None and network is not None:
        print(f"每 token：计算 {compute:.1f} ms，传输/调度 {network:.1f} ms")

    segments = result.get("segment_avg_ms") or {}
    if segments:
        parts = []
        for name, seg in segments.items():
            parts.append(f"{name} {seg['total_ms']:.1f}(算{seg['compute_ms']:.1f}/网{seg['network_ms']:.1f})")
        print("分段(每 token): " + "  ".join(parts))

        # 物理网络估算：跨板段( stage_* )的 网络 减去同板段(head/tail)的基线，
        # 剩下的才是跨板多出来的部分（含 Ray 跨节点开销，是上界）。
        same_board = [segments[name]["network_ms"] for name in segments
                      if name in ("head", "tail")]
        cross_board = [segments[name]["network_ms"] for name in segments
                       if name.startswith("stage_")]
        if same_board and cross_board:
            baseline = sum(same_board) / len(same_board)
            cross = sum(cross_board) / len(cross_board)
            wire = max(0.0, cross - baseline)
            print(f"物理网络估算: {wire:.1f} ms/token"
                  f"（跨板段网络 {cross:.1f} − 同板基线 {baseline:.1f}；含 Ray 跨节点开销，是上界）")

    if record.get("client_elapsed_ms"):
        print(f"客户端端到端 {fmt_ms(record['client_elapsed_ms'])}")


def main() -> None:
    args = parse_args()
    rtt = ping_rtt(args.ping) if args.ping else None
    for record in load_records(args.log, args.count):
        if args.full:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            show(record)
            if rtt is not None:
                print(f"物理链路 RTT: {rtt:.2f} ms（ping {args.ping} 5 次平均）")


if __name__ == "__main__":
    main()

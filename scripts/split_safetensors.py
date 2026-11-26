#!/usr/bin/env python3
"""把 HuggingFace safetensors 按层/按张量裁剪成子集，供分布式分片部署使用。

用法：
    # board1: embedding + layer 0-3 + layer 12-27 + final norm
    python3 split_safetensors.py SRC DST --layers 0-3,12-27 --embed --norm
    # board2: 只保留 layer 4-11
    python3 split_safetensors.py SRC DST --layers 4-11

生成的文件保持原始 dtype（BF16/F16/F32）和数据字节，不改动任何数值。
"""
import argparse
import json
import os
import re
import struct
import sys

LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def parse_ranges(spec):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SystemExit(f"bad safetensors header: {path}")
        n = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(n))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return header.get("__metadata__"), tensors, 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--layers", default="", help="如 0-3,12-27")
    ap.add_argument("--embed", action="store_true", help="保留 model.embed_tokens.weight")
    ap.add_argument("--norm", action="store_true", help="保留 model.norm.weight")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 dst")
    args = ap.parse_args()

    if os.path.exists(args.dst) and not args.force:
        raise SystemExit(f"dst exists: {args.dst} (use --force)")

    metadata, tensors, data_base = read_header(args.src)

    keep_layers = parse_ranges(args.layers) if args.layers else set()
    keep = set()
    for name in tensors:
        m = LAYER_RE.match(name)
        if m and int(m.group(1)) in keep_layers:
            keep.add(name)
    if args.embed:
        keep.add("model.embed_tokens.weight")
    if args.norm:
        keep.add("model.norm.weight")

    missing = [k for k in keep if k not in tensors]
    if missing:
        raise SystemExit("tensors not found in source: " + ", ".join(missing))
    if not keep:
        raise SystemExit("nothing selected (check --layers/--embed/--norm)")

    # 缺失的层要报错，避免切出一个不完整的 shard
    layers_present = {int(m.group(1)) for k in tensors if (m := LAYER_RE.match(k))}
    layers_missing = keep_layers - layers_present
    if layers_missing:
        raise SystemExit(f"layers not in source: {sorted(layers_missing)}")

    order = sorted(keep)
    new_tensors = {}
    offset = 0
    for name in order:
        meta = tensors[name]
        begin, end = meta["data_offsets"]
        size = end - begin
        new_tensors[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + size],
        }
        offset += size

    new_header = dict(new_tensors)
    if metadata is not None:
        new_header["__metadata__"] = metadata
    hdr = json.dumps(new_header, separators=(",", ":")).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)  # 8 字节对齐

    tmp = args.dst + ".tmp"
    written = 0
    with open(args.src, "rb") as fin, open(tmp, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr)))
        fout.write(hdr)
        for name in order:
            begin, end = tensors[name]["data_offsets"]
            fin.seek(data_base + begin)
            left = end - begin
            while left:
                chunk = fin.read(min(left, 64 << 20))
                if not chunk:
                    raise SystemExit(f"unexpected EOF while copying {name}")
                fout.write(chunk)
                left -= len(chunk)
                written += len(chunk)
    os.replace(tmp, args.dst)

    total = os.path.getsize(args.dst)
    print(f"kept {len(order)} tensors, layers={sorted(keep_layers)} "
          f"embed={args.embed} norm={args.norm}")
    print(f"data bytes {written / 2**30:.2f} GiB, file {total / 2**30:.2f} GiB -> {args.dst}")


if __name__ == "__main__":
    sys.exit(main())

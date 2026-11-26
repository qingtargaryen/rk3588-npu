#!/usr/bin/env python3
"""把 HuggingFace 多分片 safetensors 合并成单个 model.safetensors。

worker 的加载器只认单文件 <model_dir>/model.safetensors，所以下载到的
model-0000x-of-0000y.safetensors 需要先合并。

用法：
    python3 merge_safetensors.py --index model.safetensors.index.json --out model.safetensors
    python3 merge_safetensors.py --inputs a.safetensors b.safetensors --out model.safetensors
"""
import argparse
import json
import os
import struct
import sys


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
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--index", help="model.safetensors.index.json 路径")
    src.add_argument("--inputs", nargs="+", help="直接给出分片文件列表")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 --out")
    args = ap.parse_args()

    if args.index:
        base = os.path.dirname(os.path.abspath(args.index))
        with open(args.index) as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted(set(weight_map.values()))
        files = [os.path.join(base, f) for f in files]
    else:
        files = args.inputs

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"dst exists: {args.out} (use --force)")

    entries = []  # (src_path, name, meta, data_base)
    metadata = None
    for path in files:
        md, tensors, data_base = read_header(path)
        if metadata is None:
            metadata = md
        for name, meta in tensors.items():
            entries.append((path, name, meta, data_base))
    # 按名字排序，输出稳定
    entries.sort(key=lambda e: e[1])

    new_tensors = {}
    offset = 0
    for path, name, meta, data_base in entries:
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

    tmp = args.out + ".tmp"
    handles = {}
    try:
        with open(tmp, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr)))
            fout.write(hdr)
            for path, name, meta, data_base in entries:
                fin = handles.get(path)
                if fin is None:
                    fin = handles[path] = open(path, "rb")
                begin, end = meta["data_offsets"]
                fin.seek(data_base + begin)
                left = end - begin
                while left:
                    chunk = fin.read(min(left, 64 << 20))
                    if not chunk:
                        raise SystemExit(f"unexpected EOF while copying {name} from {path}")
                    fout.write(chunk)
                    left -= len(chunk)
    finally:
        for fin in handles.values():
            fin.close()
    os.replace(tmp, args.out)

    total = os.path.getsize(args.out)
    print(f"merged {len(entries)} tensors from {len(files)} files")
    print(f"file {total / 2**30:.2f} GiB -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())

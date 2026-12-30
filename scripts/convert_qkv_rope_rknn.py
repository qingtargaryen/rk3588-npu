#!/usr/bin/env python3
"""把 Qwen2 单层的 QKV 投影 + bias + RoPE 导出成 ONNX 并用 RKNN-Toolkit2 编成 .rknn。

用途：验证“整图子图”能否把 qkv matmul + bias + RoPE 融进一次 NPU 图执行，
替代现有 rknn_matmul(qkv) + CPU(bias/RoPE) 路径。

子图（decode seq=1 静态形状）：
    x        [1, hidden]
    cos_row  [1, head_dim/2]
    sin_row  [1, head_dim/2]
      -> MatMul(x, W_qkv) + bias_qkv  -> [1, hidden + 2*kv_dim]
      -> split q / k / v
      -> q、k 做 RoPE（按 head_dim 前后半旋转）
    q_out [1, hidden], k_out [1, kv_dim], v_out [1, kv_dim]

用法（在板端 chroot 内，使用已安装 rknn-toolkit2 的 venv）：
    /opt/rknn-toolkit-venv/bin/python /root/convert_qkv_rope_rknn.py \
        --model-dir /root/matmul/worker_test/Qwen2.5-3B \
        --layer 0 \
        --out /root/matmul/worker_test/Qwen2.5-3B/rknn_qkv_rope/layer_0.rknn \
        [--keep-onnx]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise RuntimeError(f"bad safetensors: {path}")
        hdr_size = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(hdr_size))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return tensors, 8 + hdr_size


def read_tensor_f32(path: str, meta: dict, data_base: int) -> np.ndarray:
    dtype = meta["dtype"]
    shape = meta["shape"]
    begin, end = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_base + begin)
        raw = f.read(end - begin)
    n = int(np.prod(shape)) if shape else 1
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    else:
        raise RuntimeError(f"unsupported dtype {dtype}")
    return arr.reshape(shape)


def build_onnx(model_dir: str, layer: int, onnx_path: str,
               hidden: int, n_heads: int, n_kv_heads: int, head_dim: int) -> None:
    sf_path = os.path.join(model_dir, "model.safetensors")
    tensors, data_base = read_safetensors_header(sf_path)
    pfx = f"model.layers.{layer}."
    kv_dim = n_kv_heads * head_dim
    half = head_dim // 2

    def get(name: str) -> np.ndarray:
        return read_tensor_f32(sf_path, tensors[name], data_base)

    w_q = get(pfx + "self_attn.q_proj.weight")      # [hidden, hidden]
    w_k = get(pfx + "self_attn.k_proj.weight")      # [kv_dim, hidden]
    w_v = get(pfx + "self_attn.v_proj.weight")      # [kv_dim, hidden]
    b_q = get(pfx + "self_attn.q_proj.bias")        # [hidden]
    b_k = get(pfx + "self_attn.k_proj.bias")        # [kv_dim]
    b_v = get(pfx + "self_attn.v_proj.bias")        # [kv_dim]

    # PyTorch 权重 [out, in] -> [in, out] = [K, N]，按 q/k/v 顺序拼接
    w_qkv = np.concatenate([w_q.T, w_k.T, w_v.T], axis=1).astype(np.float32)
    b_qkv = np.concatenate([b_q, b_k, b_v], axis=0).astype(np.float32)
    qkv_dim = hidden + 2 * kv_dim
    assert w_qkv.shape == (hidden, qkv_dim), w_qkv.shape
    assert b_qkv.shape == (qkv_dim,), b_qkv.shape

    def init(name, arr):
        return numpy_helper.from_array(np.ascontiguousarray(arr), name=name)

    initializers = [
        init("W_qkv", w_qkv),
        init("b_qkv", b_qkv),
        init("starts_q", np.array([0], dtype=np.int64)),
        init("ends_q", np.array([hidden], dtype=np.int64)),
        init("starts_k", np.array([hidden], dtype=np.int64)),
        init("ends_k", np.array([hidden + kv_dim], dtype=np.int64)),
        init("starts_v", np.array([hidden + kv_dim], dtype=np.int64)),
        init("ends_v", np.array([qkv_dim], dtype=np.int64)),
        init("starts_kv_head", np.array([0], dtype=np.int64)),
        init("ends_kv_head", np.array([kv_dim], dtype=np.int64)),
        init("axes1", np.array([1], dtype=np.int64)),
        init("axes2", np.array([2], dtype=np.int64)),
        init("unsq_axes", np.array([1], dtype=np.int64)),
        init("starts_half0", np.array([0], dtype=np.int64)),
        init("ends_half0", np.array([half], dtype=np.int64)),
        init("starts_half1", np.array([half], dtype=np.int64)),
        init("ends_half1", np.array([head_dim], dtype=np.int64)),
        init("shape_q3", np.array([1, n_heads, head_dim], dtype=np.int64)),
        init("shape_k3", np.array([1, n_kv_heads, head_dim], dtype=np.int64)),
        init("shape_q2", np.array([1, hidden], dtype=np.int64)),
        init("shape_k2", np.array([1, kv_dim], dtype=np.int64)),
    ]

    nodes = [
        helper.make_node("MatMul", ["x", "W_qkv"], ["qkv_mm"], name="qkv_mm"),
        helper.make_node("Add", ["qkv_mm", "b_qkv"], ["qkv"], name="qkv_bias"),
        helper.make_node("Slice", ["qkv", "starts_q", "ends_q", "axes1"], ["q_flat"]),
        helper.make_node("Slice", ["qkv", "starts_k", "ends_k", "axes1"], ["k_flat"]),
        helper.make_node("Slice", ["qkv", "starts_v", "ends_v", "axes1"], ["v_out"]),
        helper.make_node("Reshape", ["q_flat", "shape_q3"], ["q3"]),
        helper.make_node("Reshape", ["k_flat", "shape_k3"], ["k3"]),
        # cos/sin: [1, half] -> [1, 1, half] 便于按 head 广播
        helper.make_node("Unsqueeze", ["cos_row", "unsq_axes"], ["cos3"]),
        helper.make_node("Unsqueeze", ["sin_row", "unsq_axes"], ["sin3"]),
    ]

    def add_rope(tag: str, inp3: str, shape2: str):
        nodes.extend([
            helper.make_node("Slice", [inp3, "starts_half0", "ends_half0", "axes2"], [f"{tag}_lo"]),
            helper.make_node("Slice", [inp3, "starts_half1", "ends_half1", "axes2"], [f"{tag}_hi"]),
            helper.make_node("Mul", [f"{tag}_lo", "cos3"], [f"{tag}_lo_cos"]),
            helper.make_node("Mul", [f"{tag}_hi", "sin3"], [f"{tag}_hi_sin"]),
            helper.make_node("Sub", [f"{tag}_lo_cos", f"{tag}_hi_sin"], [f"{tag}_rot_lo"]),
            helper.make_node("Mul", [f"{tag}_lo", "sin3"], [f"{tag}_lo_sin"]),
            helper.make_node("Mul", [f"{tag}_hi", "cos3"], [f"{tag}_hi_cos"]),
            helper.make_node("Add", [f"{tag}_lo_sin", f"{tag}_hi_cos"], [f"{tag}_rot_hi"]),
            helper.make_node("Concat", [f"{tag}_rot_lo", f"{tag}_rot_hi"], [f"{tag}_rot3"], axis=2),
            helper.make_node("Reshape", [f"{tag}_rot3", shape2], [f"{tag}_out"]),
        ])

    add_rope("q", "q3", "shape_q2")
    add_rope("k", "k3", "shape_k2")

    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info("cos_row", TensorProto.FLOAT, [1, half]),
        helper.make_tensor_value_info("sin_row", TensorProto.FLOAT, [1, half]),
    ]
    outputs = [
        helper.make_tensor_value_info("q_out", TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info("k_out", TensorProto.FLOAT, [1, kv_dim]),
        helper.make_tensor_value_info("v_out", TensorProto.FLOAT, [1, kv_dim]),
    ]
    graph = helper.make_graph(nodes, f"qwen2_layer{layer}_qkv_bias_rope",
                              inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    print(f"[convert] wrote ONNX: {onnx_path} ({os.path.getsize(onnx_path)/1e6:.2f} MB)")


def convert_rknn(onnx_path: str, out_path: str, target: str) -> None:
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    # 不量化：RK3588 上导出 FP16 图（工具链要求输入模型为 float32）
    ret = rknn.config(target_platform=target)
    if ret != 0:
        raise RuntimeError(f"rknn.config failed: {ret}")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed: {ret}")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"rknn.build failed: {ret}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ret = rknn.export_rknn(out_path)
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn failed: {ret}")
    rknn.release()
    print(f"[convert] wrote RKNN: {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--onnx-out", default=None,
                    help="ONNX 保存路径，默认与 --out 同名 .onnx")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--num-heads", type=int, default=16)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--keep-onnx", action="store_true")
    args = ap.parse_args()

    onnx_path = args.onnx_out or (args.out.rsplit(".", 1)[0] + ".onnx")
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    build_onnx(args.model_dir, args.layer, onnx_path,
               args.hidden, args.num_heads, args.num_kv_heads, args.head_dim)
    convert_rknn(onnx_path, args.out, args.target)
    if not args.keep_onnx:
        os.remove(onnx_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

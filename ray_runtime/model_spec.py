"""按模型目录下的文件决定运行时参数，模型不再写死在代码里。

两个文件（都可选，缺了就退回默认行为）：

  <model_dir>/config.json
      HuggingFace 标准配置。actor 启动时读它，把 hidden_size / 层数 /
      heads / intermediate / vocab / rope 参数传给引擎，所以同一份
      rk3588_engine.so 能加载 3B、1.5B 或其它 Qwen2 尺寸的模型。

  <model_dir>/rk3588_serve.json
      board 上自定义的切分方案，serve_worker.py 读它：
          {
            "head_end": 4,
            "stage_ranges": [[4, 24]],
            "tail_begin": 24,
            "max_position": 16384
          }
      没有这个文件时，serve_worker 用启发式规则切（见 serve_worker.py），
      也可以用命令行 --head-end / --tail-begin 覆盖。

环境变量：
  RK3588_MAX_POSITION   限制 KV cache 的最大位置数（默认 16384，省内存）。
"""
from __future__ import annotations

import json
import os

CONFIG_FILE = "config.json"
PLAN_FILE = "rk3588_serve.json"

# board 内存有限：config.json 里 max_position_embeddings 通常是 32768，
# KV cache 会翻倍，默认截到 16384。
DEFAULT_MAX_POSITION = 16384

_REQUIRED_FIELDS = ("hidden_size", "num_hidden_layers", "num_attention_heads")


def _read_json(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_serve_plan(model_dir: str) -> dict:
    """读 <model_dir>/rk3588_serve.json；不存在返回 {}。"""
    return _read_json(os.path.join(model_dir, PLAN_FILE))


def load_model_config(model_dir: str) -> dict:
    """把 config.json 转成引擎认识的字段；不完整时返回 {}（C++ 用默认值）。"""
    raw = _read_json(os.path.join(model_dir, CONFIG_FILE))
    if not raw:
        return {}
    config = normalize_model_config(raw)
    if not all(config.get(name, 0) > 0 for name in _REQUIRED_FIELDS):
        return {}

    # 切分方案可以覆盖 max_position（每个模型单独调内存占用）
    plan = load_serve_plan(model_dir)
    max_position = int(plan.get("max_position") or config["max_position"])
    limit = int(os.environ.get("RK3588_MAX_POSITION", DEFAULT_MAX_POSITION))
    config["max_position"] = max(1, min(max_position, limit))
    return config


def normalize_model_config(raw: dict) -> dict:
    """HuggingFace config.json -> 引擎字段（缺省项不填，交给 C++ 默认值）。"""
    hidden_size = int(raw.get("hidden_size") or 0)
    num_heads = int(raw.get("num_attention_heads") or 0)
    head_dim = raw.get("head_dim")
    if head_dim is None and hidden_size and num_heads:
        head_dim = hidden_size // num_heads
    max_position = raw.get("max_position_embeddings") or 16384

    config = {
        "hidden_size": hidden_size,
        "num_hidden_layers": int(raw.get("num_hidden_layers") or 0),
        "num_attention_heads": num_heads,
        "num_kv_heads": int(raw.get("num_key_value_heads") or num_heads or 0),
        "head_dim": int(head_dim or 0),
        "intermediate_size": int(raw.get("intermediate_size") or 0),
        "vocab_size": int(raw.get("vocab_size") or 0),
        "rms_norm_eps": float(raw.get("rms_norm_eps") or 1e-6),
        "rope_theta": float(raw.get("rope_theta") or 1000000.0),
        "max_position": int(max_position),
    }
    return {key: value for key, value in config.items() if value}


def num_hidden_layers(model_dir: str) -> int:
    return int(load_model_config(model_dir).get("num_hidden_layers") or 0)

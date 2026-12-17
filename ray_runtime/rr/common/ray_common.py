from __future__ import annotations

import argparse
import os

import ray


DEFAULT_NAMESPACE = "rk3588-npu"
DEFAULT_ACTOR_NAME = "full-model-worker"
DEFAULT_OBJECT_STORE_MEMORY_MB = 128


def add_runtime_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--ray-address", default=None, help="Ray address, e.g. auto or ray://host:10001")
    parser.add_argument("--ray-namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--actor-name", default=DEFAULT_ACTOR_NAME)
    parser.add_argument(
        "--object-store-memory-mb",
        type=int,
        default=DEFAULT_OBJECT_STORE_MEMORY_MB,
        help="Only used when starting a local Ray instance; reduces Ray plasma reservation for low-memory machines.",
    )
    parser.add_argument(
        "--gpu-fraction",
        type=float,
        default=1.0,
        help="GPU resource fraction requested by each GPU-backed Ray actor.",
    )
    parser.add_argument(
        "--head-resource",
        default=None,
        help="Custom Ray resource key required by the head actor, e.g. role_head.",
    )
    parser.add_argument(
        "--stage-resource",
        default=None,
        help="Custom Ray resource key required by each stage actor, e.g. role_stage.",
    )
    parser.add_argument(
        "--tail-resource",
        default=None,
        help="Custom Ray resource key required by the tail actor, e.g. role_tail.",
    )
    parser.add_argument(
        "--pipeline-resource",
        default=None,
        help="Custom Ray resource key required by the pipeline actor.",
    )
    return parser


def _rkllm_env_vars() -> dict[str, str]:
    """透传所有 RKLLM_* 开关给 driver/actor。

    三个性能优化点默认全关，由环境变量分别显式打开：
      RKLLM_ATTN_NPU=1              decode attention 走 NPU（默认 0）
      RKLLM_ROPE_NPU=1              decode RoPE 走 NPU（默认 0，实验）
      RKLLM_NPU_SHARD_QKV_OPROJ=1   qkv/o_proj 三核分片（阈值 4096->2048，默认 0）
    其余如 RKLLM_ATTN_NPU_MIN_LEN / RKLLM_ATTN_NPU_CAP / RKLLM_PROFILE /
    RKLLM_NPU_AUTOTUNE / RKLLM_NPU_SHARD_MIN_LARGE_DIM 等也一并透传。
    """
    return {key: value for key, value in os.environ.items()
            if key.startswith("RKLLM_") and value}


def init_ray(address: str | None, namespace: str,
             object_store_memory_mb: int = DEFAULT_OBJECT_STORE_MEMORY_MB,
             logging_level: int | None = None) -> None:
    runtime_env: dict = {}
    env_vars: dict[str, str] = {}
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
        value = os.environ.get(key)
        if value:
            env_vars[key] = value
    env_vars.update(_rkllm_env_vars())
    # 让 Ray worker 也能 import rr.*：驱动脚本所在目录不一定在 PYTHONPATH 里。
    rr_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    py_path = env_vars.get("PYTHONPATH", "")
    if rr_root not in py_path.split(os.pathsep):
        env_vars["PYTHONPATH"] = os.pathsep.join(p for p in (py_path, rr_root) if p)
    if env_vars:
        runtime_env["env_vars"] = env_vars

    kwargs = {
        "namespace": namespace,
        "log_to_driver": True,
        "runtime_env": runtime_env,
    }
    if logging_level is not None:
        # 客户端要干净输出时（比如连续对话只打印回答）把 Ray 的 INFO 压掉
        kwargs["logging_level"] = logging_level
    if address:
        kwargs["address"] = address
    else:
        kwargs["include_dashboard"] = False
        kwargs["object_store_memory"] = object_store_memory_mb * 1024 * 1024
    ray.init(**kwargs)


def build_actor_options(target: str, device: str, detached: bool = True, gpu_fraction: float = 1.0) -> dict:
    options: dict = {
        "name": DEFAULT_ACTOR_NAME,
        "max_restarts": 0,
    }
    if detached:
        options["lifetime"] = "detached"
    # actor 由 raylet 拉起，不会继承 driver 的环境变量，也不保证继承
    # ray.init 的 job runtime_env；RKLLM_* 开关必须显式放进 actor runtime_env，
    # 否则 engine 收不到 RKLLM_PROFILE / RKLLM_ATTN_NPU 等配置。
    rkllm_env = _rkllm_env_vars()
    if rkllm_env:
        options["runtime_env"] = {"env_vars": rkllm_env}
    # Only the pc target currently participates in Ray GPU resource scheduling.
    # rk3588 workers use the board-local NPU/CPU backend selection inside the engine
    # and should not request Ray GPU slots.
    if target == "pc" and device in {"gpu", "auto"}:
        options["num_gpus"] = gpu_fraction
    return options


def with_custom_resource(options: dict, resource_key: str | None) -> dict:
    updated = dict(options)
    if resource_key:
        updated["resources"] = {resource_key: 0.001}
    return updated

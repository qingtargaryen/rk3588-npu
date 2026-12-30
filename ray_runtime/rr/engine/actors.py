from __future__ import annotations

import os
import time

import ray

from runtime import create_engine

from rr.common.model_spec import load_model_config


_DMC_GOVERNOR_PATH = "/sys/class/devfreq/dmc/governor"


def _set_dmc_governor(governor: str) -> None:
    """把本节点 DMC 调频策略切到指定值；写失败只提示，不影响推理。"""
    try:
        with open(_DMC_GOVERNOR_PATH, "r") as handle:
            current = handle.read().strip()
        if current == governor:
            return
        with open(_DMC_GOVERNOR_PATH, "w") as handle:
            handle.write(governor + "\n")
        print(f"[ray/dmc] {_DMC_GOVERNOR_PATH}: {current} -> {governor}", flush=True)
    except OSError as exc:
        print(f"[ray/dmc] set governor={governor} failed: {exc}", flush=True)


def _enable_inference_dmc() -> None:
    """推理期间固定 DMC，避免 ondemand 在 head/tail 交替的空档掉到 528MHz。"""
    active = os.environ.get("RKLLM_DMC_GOVERNOR", "performance").strip()
    if active and active != "keep":
        _set_dmc_governor(active)


def _restore_idle_dmc() -> None:
    """actor 正常退出时恢复空闲调频策略；RKLLM_DMC_GOVERNOR=keep 可关闭。"""
    active = os.environ.get("RKLLM_DMC_GOVERNOR", "performance").strip()
    if not active or active == "keep":
        return
    idle = os.environ.get("RKLLM_DMC_IDLE_GOVERNOR", "dmc_ondemand").strip()
    if idle and idle != active:
        _set_dmc_governor(idle)


def _resolve_model_config(model_dir: str) -> dict | None:
    """model_dir/config.json -> 引擎结构参数；缺文件时返回 None 走 C++ 默认值。"""
    config = load_model_config(model_dir)
    if config:
        print(
            f"[ray/model_spec] model_dir={model_dir} "
            f"hidden={config.get('hidden_size')} layers={config.get('num_hidden_layers')} "
            f"heads={config.get('num_attention_heads')}/{config.get('num_kv_heads')} "
            f"head_dim={config.get('head_dim')} inter={config.get('intermediate_size')} "
            f"vocab={config.get('vocab_size')} max_pos={config.get('max_position')}",
            flush=True,
        )
    else:
        print(
            f"[ray/model_spec] {model_dir}/config.json 不存在，使用引擎默认结构参数",
            flush=True,
        )
    return config or None


def _default_request_id(pid: int, count: int) -> str:
    return f"req-{pid}-{count}"


def _common_prefix_len(lhs: list[int], rhs: list[int]) -> int:
    limit = min(len(lhs), len(rhs))
    index = 0
    while index < limit and lhs[index] == rhs[index]:
        index += 1
    return index


def _timed_ms(remote_call) -> tuple:
    started = time.perf_counter()
    value = ray.get(remote_call)
    return value, (time.perf_counter() - started) * 1000.0


def _sampling_params(temperature: float | None, top_k: int, top_p: float,
                     seed: int) -> dict | None:
    """temperature<=0 -> None（贪心，保持旧行为）；否则返回采样参数。"""
    if temperature is None or temperature <= 0:
        return None
    return {
        "temperature": float(temperature),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "seed": int(seed),
    }


def _timed_pair(remote_call) -> tuple:
    """执行一个返回 (value, compute_ms) 的 actor 调用。

    返回 (value, compute_ms, wall_ms, rpc_ms)：
      wall_ms = pipeline 侧观察到的整段耗时
      rpc_ms  = wall_ms - compute_ms（Ray 调度 + 序列化 + 板间网络）
    """
    started = time.perf_counter()
    value, compute_ms = ray.get(remote_call)
    wall_ms = (time.perf_counter() - started) * 1000.0
    return value, compute_ms, wall_ms, wall_ms - compute_ms


def _run_pipeline_step_local(head, stages: list, tail, current_input: list[int],
                             pos_base: int, sampling: dict | None = None) -> tuple:
    """跑一步流水线，返回 (token_id, timing)。

    timing 同时记录每段的 wall time（含传输）和 compute（actor 内引擎耗时），
    两者之差就是 Ray 调度 + 序列化 + 板间网络，随 generate 结果一起返回。
    """
    hidden, head_compute, head_ms, head_net = _timed_pair(
        head.tokens_to_hidden_profiled.remote(current_input))
    seq = len(current_input)
    stage_ms: list[float] = []
    stage_compute: list[float] = []
    stage_net: list[float] = []
    for stage in stages:
        hidden, compute_ms, ms, net_ms = _timed_pair(
            stage.hidden_forward_profiled.remote(hidden, seq, pos_base))
        stage_ms.append(ms)
        stage_compute.append(compute_ms)
        stage_net.append(net_ms)
    if sampling:
        token_id, tail_compute, tail_ms, tail_net = _timed_pair(
            tail.hidden_to_token_sampled_profiled.remote(
                hidden, seq, pos_base, **sampling))
    else:
        token_id, tail_compute, tail_ms, tail_net = _timed_pair(
            tail.hidden_to_token_profiled.remote(hidden, seq, pos_base))

    compute_total = head_compute + sum(stage_compute) + tail_compute
    total_ms = head_ms + tail_ms + sum(stage_ms)
    hop_ms = {
        "head": head_ms,
        "stages": stage_ms,
        "tail": tail_ms,
        "total": total_ms,
        "compute": {
            "head": head_compute,
            "stages": stage_compute,
            "tail": tail_compute,
            "total": compute_total,
        },
        "network": {
            "head": head_net,
            "stages": stage_net,
            "tail": tail_net,
            "total": total_ms - compute_total,
        },
    }
    return token_id, hop_ms


@ray.remote(max_concurrency=1)
class FullModelWorkerActor:
    def __init__(
        self,
        target: str,
        model_dir: str,
        device: str = "cpu",
        actor_name: str = "full-model-worker",
    ) -> None:
        self._target = target
        self._model_dir = model_dir
        self._device = device
        self._actor_name = actor_name
        self._pid = os.getpid()
        self._request_count = 0
        _enable_inference_dmc()
        self._engine = create_engine(target)
        self._model_config = _resolve_model_config(model_dir)
        self._engine.load(model_dir, device, config=self._model_config)
        self._active_session_id: str | None = None
        self._cached_tokens: list[int] = []
        self._session_caches: dict[str, dict] = {}
        print(
            f"[ray/FullModelWorkerActor] ready pid={self._pid} "
            f"name={self._actor_name} target={target} device={device}",
            flush=True,
        )

    def metadata(self) -> dict:
        return {
            "actor_name": self._actor_name,
            "pid": self._pid,
            "target": self._target,
            "device": self._device,
            "model_dir": self._model_dir,
            "request_count": self._request_count,
            "active_session_id": self._active_session_id,
            "cached_tokens": len(self._cached_tokens),
            "cached_sessions": len(self._session_caches),
        }

    def _reset_session_state(self) -> None:
        self._engine.reset()
        self._active_session_id = None
        self._cached_tokens = []

    def _prepare_prompt(self,
                        session_id: str | None,
                        input_ids: list[int],
                        reset_kv: bool) -> tuple[list[int], int, bool]:
        if reset_kv or not session_id:
            self._reset_session_state()
            if session_id:
                self._active_session_id = session_id
            return list(input_ids), 0, False

        if self._active_session_id != session_id:
            cached = self._session_caches.get(session_id)
            if cached is not None:
                self._engine.restore_kv_state(cached["kv_state"])
                self._active_session_id = session_id
                self._cached_tokens = list(cached["cached_tokens"])
            else:
                self._reset_session_state()
                self._active_session_id = session_id
                self._cached_tokens = []

        prefix_len = _common_prefix_len(self._cached_tokens, input_ids)
        if prefix_len == len(self._cached_tokens) and prefix_len < len(input_ids):
            delta = list(input_ids[prefix_len:])
            if delta:
                return delta, prefix_len, True

        self._reset_session_state()
        self._active_session_id = session_id
        return list(input_ids), 0, False

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int = 64,
        repetition_window: int = 6,
        stop_tokens: list[int] | None = None,
        reset_kv: bool = True,
        request_id: str | None = None,
        session_id: str | None = None,
        snapshot_kv: bool = True,
    ) -> dict:
        started = time.time()
        self._request_count += 1
        rid = request_id or _default_request_id(self._pid, self._request_count)
        effective_input_ids, reused_tokens, cache_reused = self._prepare_prompt(
            session_id,
            list(input_ids),
            reset_kv,
        )
        result = self._engine.generate(
            input_ids=effective_input_ids,
            max_new_tokens=max_new_tokens,
            repetition_window=repetition_window,
            stop_tokens=stop_tokens or [],
        )
        if session_id:
            self._active_session_id = session_id
            self._cached_tokens = list(input_ids) + list(result.output_ids)
            if snapshot_kv:
                self._session_caches[session_id] = {
                    "kv_state": self._engine.snapshot_kv_state(),
                    "cached_tokens": list(self._cached_tokens),
                }
            else:
                # 连续对话场景：KV 一直留在显存里，不需要整份快照
                # （3B 每份快照约 576MB），切换会话时会自动回退成全量 prefill。
                self._session_caches.pop(session_id, None)
        elif reset_kv:
            self._cached_tokens = []
        return {
            "request_id": rid,
            "output_ids": result.output_ids,
            "prefill_tokens": result.prefill_tokens,
            "decode_tokens": result.decode_tokens,
            "prefill_ms": result.prefill_ms,
            "decode_ms": result.decode_ms,
            "hit_stop": result.hit_stop,
            "hit_repetition": result.hit_repetition,
            "target": self._target,
            "device": self._device,
            "actor_name": self._actor_name,
            "elapsed_ms": (time.time() - started) * 1000.0,
            "request_count": self._request_count,
            "session_id": session_id or "",
            "cache_reused": cache_reused,
            "reused_tokens": reused_tokens,
            "effective_prefill_tokens": len(effective_input_ids),
        }

    def reset(self) -> None:
        self._reset_session_state()

    def clear_session(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._session_caches.clear()
            self._reset_session_state()
        elif session_id == self._active_session_id:
            self._session_caches.pop(session_id, None)
            self._reset_session_state()
        else:
            self._session_caches.pop(session_id, None)

    def shutdown(self) -> None:
        self._engine.destroy()
        _restore_idle_dmc()


@ray.remote(max_concurrency=1)
class HeadWorkerActor:
    def __init__(
        self,
        target: str,
        model_dir: str,
        device: str,
        actor_name: str,
        layer_begin: int = 0,
        layer_end: int = 4,
    ) -> None:
        self._target = target
        self._model_dir = model_dir
        self._device = device
        self._actor_name = actor_name
        self._pid = os.getpid()
        _enable_inference_dmc()
        self._engine = create_engine(target)
        self._model_config = _resolve_model_config(model_dir)
        self._engine.load(model_dir, device, layer_begin, layer_end, True, False,
                          config=self._model_config)
        self._active_session_id: str | None = None
        self._session_caches: dict[str, object] = {}
        print(f"[ray/HeadWorkerActor] ready pid={self._pid} name={actor_name}", flush=True)

    def tokens_to_hidden(self, input_ids: list[int]) -> list[int]:
        return self._engine.tokens_to_hidden(list(input_ids))

    def tokens_to_hidden_profiled(self, input_ids: list[int]) -> tuple[list[int], float]:
        """同 tokens_to_hidden，额外返回引擎内耗时（不含 Ray 传输/调度）。"""
        started = time.perf_counter()
        hidden = self._engine.tokens_to_hidden(list(input_ids))
        return hidden, (time.perf_counter() - started) * 1000.0

    def reset(self) -> None:
        self._engine.reset()
        self._active_session_id = None

    def activate_session(self, session_id: str) -> bool:
        if self._active_session_id == session_id:
            return True
        state = self._session_caches.get(session_id)
        if state is None:
            self._engine.reset()
            self._active_session_id = session_id
            return False
        self._engine.restore_kv_state(state)
        self._active_session_id = session_id
        return True

    def save_active_session(self, session_id: str) -> None:
        self._session_caches[session_id] = self._engine.snapshot_kv_state()
        self._active_session_id = session_id

    def clear_session(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._session_caches.clear()
            self.reset()
            return
        self._session_caches.pop(session_id, None)
        if session_id == self._active_session_id:
            self.reset()

    def metadata(self) -> dict:
        return {
            "actor_name": self._actor_name,
            "pid": self._pid,
            "role": "head",
            "active_session_id": self._active_session_id,
            "cached_sessions": len(self._session_caches),
        }

    def shutdown(self) -> None:
        self._engine.destroy()
        _restore_idle_dmc()


@ray.remote(max_concurrency=1)
class StageWorkerActor:
    def __init__(
        self,
        target: str,
        model_dir: str,
        device: str,
        actor_name: str,
        layer_begin: int = 4,
        layer_end: int = 8,
    ) -> None:
        self._target = target
        self._model_dir = model_dir
        self._device = device
        self._actor_name = actor_name
        self._pid = os.getpid()
        _enable_inference_dmc()
        self._engine = create_engine(target)
        self._model_config = _resolve_model_config(model_dir)
        self._engine.load(model_dir, device, layer_begin, layer_end, False, False,
                          config=self._model_config)
        self._active_session_id: str | None = None
        self._session_caches: dict[str, object] = {}
        print(f"[ray/StageWorkerActor] ready pid={self._pid} name={actor_name}", flush=True)

    def hidden_forward(self, input_f16: list[int], seq: int, pos_base: int) -> list[int]:
        return self._engine.hidden_forward(list(input_f16), seq, pos_base)

    def hidden_forward_profiled(self, input_f16: list[int], seq: int,
                                pos_base: int) -> tuple[list[int], float]:
        started = time.perf_counter()
        hidden = self._engine.hidden_forward(list(input_f16), seq, pos_base)
        return hidden, (time.perf_counter() - started) * 1000.0

    def reset(self) -> None:
        self._engine.reset()
        self._active_session_id = None

    def activate_session(self, session_id: str) -> bool:
        if self._active_session_id == session_id:
            return True
        state = self._session_caches.get(session_id)
        if state is None:
            self._engine.reset()
            self._active_session_id = session_id
            return False
        self._engine.restore_kv_state(state)
        self._active_session_id = session_id
        return True

    def save_active_session(self, session_id: str) -> None:
        self._session_caches[session_id] = self._engine.snapshot_kv_state()
        self._active_session_id = session_id

    def clear_session(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._session_caches.clear()
            self.reset()
            return
        self._session_caches.pop(session_id, None)
        if session_id == self._active_session_id:
            self.reset()

    def metadata(self) -> dict:
        return {
            "actor_name": self._actor_name,
            "pid": self._pid,
            "role": "stage",
            "active_session_id": self._active_session_id,
            "cached_sessions": len(self._session_caches),
        }

    def shutdown(self) -> None:
        self._engine.destroy()
        _restore_idle_dmc()


@ray.remote(max_concurrency=1)
class TailWorkerActor:
    def __init__(
        self,
        target: str,
        model_dir: str,
        device: str,
        actor_name: str,
        layer_begin: int = 12,
        layer_end: int = 28,
    ) -> None:
        self._target = target
        self._model_dir = model_dir
        self._device = device
        self._actor_name = actor_name
        self._pid = os.getpid()
        _enable_inference_dmc()
        self._engine = create_engine(target)
        self._model_config = _resolve_model_config(model_dir)
        self._engine.load(model_dir, device, layer_begin, layer_end, False, True,
                          config=self._model_config)
        self._active_session_id: str | None = None
        self._session_caches: dict[str, object] = {}
        print(f"[ray/TailWorkerActor] ready pid={self._pid} name={actor_name}", flush=True)

    def hidden_to_token(self, input_f16: list[int], seq: int, pos_base: int) -> int:
        return self._engine.hidden_to_token(list(input_f16), seq, pos_base)

    def hidden_to_token_profiled(self, input_f16: list[int], seq: int,
                                 pos_base: int) -> tuple[int, float]:
        started = time.perf_counter()
        token_id = self._engine.hidden_to_token(list(input_f16), seq, pos_base)
        return token_id, (time.perf_counter() - started) * 1000.0

    def hidden_to_token_sampled_profiled(self, input_f16: list[int], seq: int,
                                         pos_base: int, temperature: float = 1.0,
                                         top_k: int = 0, top_p: float = 1.0,
                                         seed: int = -1) -> tuple[int, float]:
        started = time.perf_counter()
        token_id = self._engine.hidden_to_token_sampled(
            list(input_f16), seq, pos_base, temperature, top_k, top_p, seed)
        return token_id, (time.perf_counter() - started) * 1000.0

    def reset(self) -> None:
        self._engine.reset()
        self._active_session_id = None

    def activate_session(self, session_id: str) -> bool:
        if self._active_session_id == session_id:
            return True
        state = self._session_caches.get(session_id)
        if state is None:
            self._engine.reset()
            self._active_session_id = session_id
            return False
        self._engine.restore_kv_state(state)
        self._active_session_id = session_id
        return True

    def save_active_session(self, session_id: str) -> None:
        self._session_caches[session_id] = self._engine.snapshot_kv_state()
        self._active_session_id = session_id

    def clear_session(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._session_caches.clear()
            self.reset()
            return
        self._session_caches.pop(session_id, None)
        if session_id == self._active_session_id:
            self.reset()

    def metadata(self) -> dict:
        return {
            "actor_name": self._actor_name,
            "pid": self._pid,
            "role": "tail",
            "active_session_id": self._active_session_id,
            "cached_sessions": len(self._session_caches),
        }

    def shutdown(self) -> None:
        self._engine.destroy()
        _restore_idle_dmc()


@ray.remote(max_concurrency=1)
class DistributedPipelineActor:
    def __init__(
        self,
        head,
        stages: list,
        tail,
        actor_name: str = "distributed-pipeline",
        pipeline_mode: str = "centralized",
        model_dir: str | None = None,
    ) -> None:
        self._head = head
        self._stages = stages
        self._tail = tail
        self._actor_name = actor_name
        self._pipeline_mode = pipeline_mode
        self._model_dir = model_dir
        self._pid = os.getpid()
        self._request_count = 0
        self._active_session_id: str | None = None
        self._cached_tokens: list[int] = []
        self._session_caches: dict[str, dict] = {}
        print(
            f"[ray/DistributedPipelineActor] ready pid={self._pid} "
            f"name={actor_name} mode={pipeline_mode}",
            flush=True,
        )

    def metadata(self) -> dict:
        return {
            "actor_name": self._actor_name,
            "pid": self._pid,
            "model_dir": self._model_dir,
            "request_count": self._request_count,
            "num_stages": len(self._stages),
            "pipeline_mode": self._pipeline_mode,
            "active_session_id": self._active_session_id,
            "cached_tokens": len(self._cached_tokens),
            "cached_sessions": len(self._session_caches),
        }

    def _reset_pipeline_state(self) -> None:
        ray.get(self._head.reset.remote())
        for stage in self._stages:
            ray.get(stage.reset.remote())
        ray.get(self._tail.reset.remote())
        self._active_session_id = None
        self._cached_tokens = []

    def reset(self) -> None:
        self._reset_pipeline_state()

    def clear_session(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._session_caches.clear()
            self._reset_pipeline_state()
        elif session_id == self._active_session_id:
            self._session_caches.pop(session_id, None)
            self._reset_pipeline_state()
        else:
            self._session_caches.pop(session_id, None)

    def _prepare_prompt(self,
                        session_id: str | None,
                        input_ids: list[int],
                        reset_kv: bool) -> tuple[list[int], int, bool]:
        if reset_kv or not session_id:
            self._reset_pipeline_state()
            if session_id:
                self._active_session_id = session_id
            return list(input_ids), 0, False

        if self._active_session_id != session_id:
            head_hit, *stage_hits, tail_hit = ray.get(
                [
                    self._head.activate_session.remote(session_id),
                    *[stage.activate_session.remote(session_id) for stage in self._stages],
                    self._tail.activate_session.remote(session_id),
                ]
            )
            cached = self._session_caches.get(session_id)
            self._active_session_id = session_id
            if cached is not None and head_hit and tail_hit and all(stage_hits):
                self._cached_tokens = list(cached["cached_tokens"])
            else:
                self._cached_tokens = []

        prefix_len = _common_prefix_len(self._cached_tokens, input_ids)
        if prefix_len == len(self._cached_tokens) and prefix_len < len(input_ids):
            delta = list(input_ids[prefix_len:])
            if delta:
                return delta, prefix_len, True

        self._reset_pipeline_state()
        self._active_session_id = session_id
        return list(input_ids), 0, False

    def _iter_generation(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        stop_set: set[int],
        pos_offset: int = 0,
        sampling: dict | None = None,
    ):
        """逐 token 产出 (token_id, hop_ms)，供批量/流式两种模式共用。"""
        generated_ids: list[int] = []
        current_input = list(input_ids)
        prompt_len = len(input_ids)

        # max_new_tokens <= 0：不限制生成长度，只靠 stop token 停止。
        step = 0
        while max_new_tokens <= 0 or step < max_new_tokens:
            # pos_offset 是已经在 KV cache 里的前缀长度（多轮续聊时非 0）：
            # head 侧用 kv_cache.cur_pos()，stage/tail 侧靠这个 pos_base 定位，
            # 两边必须一致，否则 RoPE 位置错位。
            pos_base = pos_offset + prompt_len + len(generated_ids) - len(current_input)
            token_id, hop_ms = _run_pipeline_step_local(
                self._head,
                self._stages,
                self._tail,
                current_input,
                pos_base,
                sampling,
            )
            generated_ids.append(token_id)
            yield token_id, hop_ms
            step += 1
            if token_id in stop_set:
                break
            current_input = [token_id]

    def _run_generation(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        stop_set: set[int],
        pos_offset: int = 0,
        sampling: dict | None = None,
    ) -> tuple[list[int], list[dict]]:
        generated_ids: list[int] = []
        steps: list[dict] = []
        for token_id, hop_ms in self._iter_generation(
                input_ids, max_new_tokens, stop_set, pos_offset, sampling):
            generated_ids.append(token_id)
            steps.append(hop_ms)
        return generated_ids, steps

    def _generate_centralized(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        stop_set: set[int],
        pos_offset: int = 0,
        sampling: dict | None = None,
    ) -> tuple[list[int], list[dict]]:
        return self._run_generation(
            input_ids, max_new_tokens, stop_set, pos_offset, sampling)

    def _generate_p2p(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        stop_set: set[int],
        pos_offset: int = 0,
        sampling: dict | None = None,
    ) -> tuple[list[int], list[dict]]:
        # Current P2P mode keeps the same actor graph but switches to stage-to-stage chaining
        # semantics in the control layer. The physical transport is still handled by Ray.
        return self._run_generation(
            input_ids, max_new_tokens, stop_set, pos_offset, sampling)

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int = 64,
        repetition_window: int = 6,
        stop_tokens: list[int] | None = None,
        reset_kv: bool = True,
        request_id: str | None = None,
        pipeline_mode: str | None = None,
        session_id: str | None = None,
        snapshot_kv: bool = True,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = -1,
    ) -> dict:
        started = time.time()
        self._request_count += 1
        rid = request_id or _default_request_id(self._pid, self._request_count)
        stop_set = set(stop_tokens or [151645, 151643])
        sampling = _sampling_params(temperature, top_k, top_p, seed)
        effective_input_ids, reused_tokens, cache_reused = self._prepare_prompt(
            session_id,
            list(input_ids),
            reset_kv,
        )
        active_mode = pipeline_mode or self._pipeline_mode
        if active_mode == "centralized":
            generated_ids, steps = self._generate_centralized(
                effective_input_ids, max_new_tokens, stop_set, reused_tokens, sampling)
        elif active_mode == "p2p":
            generated_ids, steps = self._generate_p2p(
                effective_input_ids, max_new_tokens, stop_set, reused_tokens, sampling)
        else:
            raise ValueError(f"unsupported pipeline_mode: {active_mode}")

        return self._build_result(
            rid=rid,
            input_ids=input_ids,
            effective_input_ids=effective_input_ids,
            generated_ids=generated_ids,
            steps=steps,
            reused_tokens=reused_tokens,
            cache_reused=cache_reused,
            active_mode=active_mode,
            session_id=session_id,
            stop_set=stop_set,
            reset_kv=reset_kv,
            snapshot_kv=snapshot_kv,
            started=started,
        )

    def _build_result(self, *, rid, input_ids, effective_input_ids, generated_ids,
                      steps, reused_tokens, cache_reused, active_mode,
                      session_id, stop_set, reset_kv, snapshot_kv, started) -> dict:
        prefill_ms = steps[0]["total"] if steps else 0.0
        prefill_compute_ms = steps[0]["compute"]["total"] if steps else 0.0
        prefill_network_ms = steps[0]["network"]["total"] if steps else 0.0
        decode_steps = steps[1:]
        decode_ms = sum(step["total"] for step in decode_steps)
        hop_ms: dict[str, float] = {"head": 0.0, "tail": 0.0}
        for index in range(len(self._stages)):
            hop_ms[f"stage_{index}"] = 0.0
        for hop in steps:
            hop_ms["head"] += hop["head"]
            hop_ms["tail"] += hop["tail"]
            for index, ms in enumerate(hop["stages"]):
                hop_ms[f"stage_{index}"] += ms

        # 每 token 平均：计算（actor 内引擎耗时）vs 网络/调度（wall - compute）。
        # 传进 JSON，客户端不用再跑 profiler 也能看到拆解。
        segment_names = ["head"] + [
            f"stage_{index}" for index in range(len(self._stages))] + ["tail"]
        decode_count = len(decode_steps)
        if decode_count:
            compute_avg_ms = sum(
                step["compute"]["total"] for step in decode_steps) / decode_count
            network_avg_ms = sum(
                step["network"]["total"] for step in decode_steps) / decode_count
            segment_avg_ms: dict[str, dict] = {}
            for name in segment_names:
                if name == "head":
                    wall = sum(step["head"] for step in decode_steps)
                    compute = sum(step["compute"]["head"] for step in decode_steps)
                elif name == "tail":
                    wall = sum(step["tail"] for step in decode_steps)
                    compute = sum(step["compute"]["tail"] for step in decode_steps)
                else:
                    index = int(name.split("_")[1])
                    wall = sum(step["stages"][index] for step in decode_steps)
                    compute = sum(
                        step["compute"]["stages"][index] for step in decode_steps)
                segment_avg_ms[name] = {
                    "total_ms": wall / decode_count,
                    "compute_ms": compute / decode_count,
                    "network_ms": (wall - compute) / decode_count,
                }
        else:
            compute_avg_ms = 0.0
            network_avg_ms = 0.0
            segment_avg_ms = {}

        if session_id:
            self._active_session_id = session_id
            self._cached_tokens = list(input_ids) + list(generated_ids)
            if snapshot_kv:
                ray.get(self._head.save_active_session.remote(session_id))
                for stage in self._stages:
                    ray.get(stage.save_active_session.remote(session_id))
                ray.get(self._tail.save_active_session.remote(session_id))
                self._session_caches[session_id] = {
                    "cached_tokens": list(self._cached_tokens),
                }
            else:
                # 连续对话：KV 保持在各 actor 里，每轮不复制整份快照。
                self._session_caches.pop(session_id, None)
        elif reset_kv:
            self._cached_tokens = []

        return {
            "request_id": rid,
            "output_ids": list(generated_ids),
            "prefill_tokens": len(input_ids),
            "decode_tokens": len(generated_ids),
            "prefill_ms": prefill_ms,
            "prefill_compute_ms": prefill_compute_ms,
            "prefill_network_ms": prefill_network_ms,
            "decode_ms": decode_ms,
            "decode_avg_ms": (decode_ms / len(decode_steps)) if decode_steps else 0.0,
            "compute_avg_ms": compute_avg_ms,
            "network_avg_ms": network_avg_ms,
            "segment_avg_ms": segment_avg_ms,
            "tokens_per_s": (len(decode_steps) * 1000.0 / decode_ms) if decode_ms > 0 else 0.0,
            "hop_ms": hop_ms,
            "steps": len(steps),
            "hit_stop": bool(generated_ids and generated_ids[-1] in stop_set),
            "hit_repetition": False,
            "actor_name": self._actor_name,
            "pipeline_mode": active_mode,
            "elapsed_ms": (time.time() - started) * 1000.0,
            "request_count": self._request_count,
            "session_id": session_id or "",
            "cache_reused": cache_reused,
            "reused_tokens": reused_tokens,
            "effective_prefill_tokens": len(effective_input_ids),
        }

    def generate_stream(
        self,
        input_ids: list[int],
        max_new_tokens: int = 64,
        repetition_window: int = 6,
        stop_tokens: list[int] | None = None,
        reset_kv: bool = True,
        request_id: str | None = None,
        pipeline_mode: str | None = None,
        session_id: str | None = None,
        snapshot_kv: bool = True,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = -1,
    ):
        """流式生成：先 yield 每个 token，最后 yield 一次完整 result。

        客户端通过 Ray 的 ObjectRefGenerator 逐块拿到：
            gen = actor.generate_stream.remote(...)
            while True:
                chunk = ray.get(next(gen))
        """
        started = time.time()
        self._request_count += 1
        rid = request_id or _default_request_id(self._pid, self._request_count)
        stop_set = set(stop_tokens or [151645, 151643])
        effective_input_ids, reused_tokens, cache_reused = self._prepare_prompt(
            session_id,
            list(input_ids),
            reset_kv,
        )
        active_mode = pipeline_mode or self._pipeline_mode
        if active_mode not in ("centralized", "p2p"):
            raise ValueError(f"unsupported pipeline_mode: {active_mode}")

        sampling = _sampling_params(temperature, top_k, top_p, seed)
        generated_ids: list[int] = []
        steps: list[dict] = []
        for token_id, hop_ms in self._iter_generation(
                effective_input_ids, max_new_tokens, stop_set, reused_tokens, sampling):
            generated_ids.append(token_id)
            steps.append(hop_ms)
            yield {
                "event": "token",
                "index": len(generated_ids) - 1,
                "token_id": token_id,
                "hop_ms": hop_ms.get("total", 0.0),
            }

        result = self._build_result(
            rid=rid,
            input_ids=input_ids,
            effective_input_ids=effective_input_ids,
            generated_ids=generated_ids,
            steps=steps,
            reused_tokens=reused_tokens,
            cache_reused=cache_reused,
            active_mode=active_mode,
            session_id=session_id,
            stop_set=stop_set,
            reset_kv=reset_kv,
            snapshot_kv=snapshot_kv,
            started=started,
        )
        yield {"event": "done", "result": result}

    def profile_run(
        self,
        input_ids: list[int],
        max_new_tokens: int = 16,
        stop_tokens: list[int] | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = -1,
    ) -> dict:
        """逐 token 拆解耗时：计算（actor 内部）vs 传输/调度（pipeline 侧差值）。

        和 generate() 的区别：
          - 不使用 session / KV 复用，先 reset 再跑；
          - 每个 step 记录每段的 compute_ms / wall_ms / rpc_ms；
          - 额外测一次空调用（metadata）作为 RPC 基线。
          - temperature<=0 为贪心（默认）；>0 时 tail 走
            hidden_to_token_sampled_profiled，支持 top_k/top_p/seed。
        """
        stop_set = set(stop_tokens or [151645, 151643])
        sampling = _sampling_params(temperature, top_k, top_p, seed)
        self._reset_pipeline_state()

        def rtt(actor) -> float:
            started = time.perf_counter()
            ray.get(actor.metadata.remote())
            return (time.perf_counter() - started) * 1000.0

        baseline = {
            "head": rtt(self._head),
            **{f"stage_{index}": rtt(stage) for index, stage in enumerate(self._stages)},
            "tail": rtt(self._tail),
        }

        generated_ids: list[int] = []
        steps: list[dict] = []
        current_input = list(input_ids)
        prompt_len = len(current_input)

        # max_new_tokens <= 0：不限制生成长度，只靠 stop token 停止。
        step = 0
        while max_new_tokens <= 0 or step < max_new_tokens:
            pos_base = prompt_len + len(generated_ids) - len(current_input)
            seq = len(current_input)
            record: dict = {"step": step, "input_tokens": seq, "pos_base": pos_base}

            hidden, compute_ms, wall_ms, rpc_ms = _timed_pair(
                self._head.tokens_to_hidden_profiled.remote(current_input))
            record["head"] = {"compute_ms": compute_ms, "wall_ms": wall_ms,
                              "rpc_ms": rpc_ms, "bytes": len(hidden) * 2}

            stage_records = []
            for index, stage in enumerate(self._stages):
                hidden, compute_ms, wall_ms, rpc_ms = _timed_pair(
                    stage.hidden_forward_profiled.remote(hidden, seq, pos_base))
                stage_records.append({"name": f"stage_{index}", "compute_ms": compute_ms,
                                      "wall_ms": wall_ms, "rpc_ms": rpc_ms,
                                      "bytes": len(hidden) * 2})
            record["stages"] = stage_records

            if sampling is None:
                token_id, compute_ms, wall_ms, rpc_ms = _timed_pair(
                    self._tail.hidden_to_token_profiled.remote(hidden, seq, pos_base))
            else:
                token_id, compute_ms, wall_ms, rpc_ms = _timed_pair(
                    self._tail.hidden_to_token_sampled_profiled.remote(
                        hidden, seq, pos_base, **sampling))
            record["tail"] = {"compute_ms": compute_ms, "wall_ms": wall_ms,
                              "rpc_ms": rpc_ms, "bytes": 8}
            record["token_id"] = token_id

            segment_total = record["head"]["wall_ms"] + record["tail"]["wall_ms"] + sum(
                stage["wall_ms"] for stage in stage_records)
            record["total_ms"] = segment_total
            record["compute_total_ms"] = record["head"]["compute_ms"] + record["tail"]["compute_ms"] + sum(
                stage["compute_ms"] for stage in stage_records)
            record["rpc_total_ms"] = segment_total - record["compute_total_ms"]
            steps.append(record)

            generated_ids.append(token_id)
            step += 1
            if token_id in stop_set:
                break
            current_input = [token_id]

        return {
            "output_ids": generated_ids,
            "steps": steps,
            "baseline_rtt_ms": baseline,
            "actor_name": self._actor_name,
            "num_stages": len(self._stages),
            "sampling": sampling,
        }

    def shutdown(self) -> None:
        ray.get(self._head.shutdown.remote())
        for stage in self._stages:
            ray.get(stage.shutdown.remote())
        ray.get(self._tail.shutdown.remote())

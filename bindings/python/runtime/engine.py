from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Sequence


@dataclass
class GenerateResult:
    output_ids: list[int]
    prefill_tokens: int
    decode_tokens: int
    prefill_ms: float
    decode_ms: float
    hit_stop: bool
    hit_repetition: bool


class _ModuleEngineAdapter:
    module_name: str = ""

    def __init__(self) -> None:
        module = importlib.import_module(self.module_name, package=__package__)
        self._engine = module.Engine()

    def load(
        self,
        model_dir: str,
        device: str = "cpu",
        layer_begin: int = 0,
        layer_end: int = -1,
        include_embedding: bool = True,
        include_final_norm_and_head: bool = True,
        config: dict | None = None,
    ) -> None:
        # config 来自 model_dir/config.json（见 ray_runtime/model_spec.py）：
        # hidden_size / num_hidden_layers / ... 由模型自己决定，不再写死在 C++ 里。
        self._engine.load(
            model_dir,
            device,
            layer_begin,
            layer_end,
            include_embedding,
            include_final_norm_and_head,
            config,
        )

    def reset(self) -> None:
        self._engine.reset()

    def destroy(self) -> None:
        self._engine.destroy()

    def snapshot_kv_state(self):
        return self._engine.snapshot_kv_state()

    def restore_kv_state(self, state) -> None:
        self._engine.restore_kv_state(state)

    def generate(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int = 10,
        repetition_window: int = 6,
        stop_tokens: Sequence[int] | None = None,
    ) -> GenerateResult:
        raw = self._engine.generate(
            list(input_ids),
            max_new_tokens,
            repetition_window,
            list(stop_tokens or []),
        )
        return GenerateResult(
            output_ids=list(raw.output_ids),
            prefill_tokens=raw.prefill_tokens,
            decode_tokens=raw.decode_tokens,
            prefill_ms=raw.prefill_ms,
            decode_ms=raw.decode_ms,
            hit_stop=raw.hit_stop,
            hit_repetition=raw.hit_repetition,
        )

    def tokens_to_hidden(self, input_ids: Sequence[int]):
        return list(self._engine.tokens_to_hidden(list(input_ids)))

    def hidden_forward(self, input_f16: Sequence[int], seq: int, pos_base: int):
        return list(self._engine.hidden_forward(list(input_f16), seq, pos_base))

    def hidden_to_token(self, input_f16: Sequence[int], seq: int, pos_base: int):
        return int(self._engine.hidden_to_token(list(input_f16), seq, pos_base))

    def hidden_to_token_sampled(
        self,
        input_f16: Sequence[int],
        seq: int,
        pos_base: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = -1,
    ):
        # temperature<=0 在 C++ 侧等价于 greedy；seed>=0 时同 seed 可复现
        return int(self._engine.hidden_to_token_sampled(
            list(input_f16), seq, pos_base, temperature, top_k, top_p, seed))

    def supports_partition_pipeline(self) -> bool:
        return all(
            hasattr(self._engine, name)
            for name in ("tokens_to_hidden", "hidden_forward", "hidden_to_token")
        )


class PcEngineAdapter(_ModuleEngineAdapter):
    module_name = ".pc_engine"


class Rk3588EngineAdapter(_ModuleEngineAdapter):
    module_name = ".rk3588_engine"


def create_engine(target: str = "pc"):
    normalized = target.strip().lower()
    if normalized == "pc":
        return PcEngineAdapter()
    if normalized in {"rk3588", "rk3588-board"}:
        return Rk3588EngineAdapter()
    raise ValueError(f"unsupported engine target: {target}")

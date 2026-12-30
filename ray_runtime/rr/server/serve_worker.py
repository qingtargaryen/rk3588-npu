from __future__ import annotations

import argparse
import signal
import time

import ray
from ray.exceptions import RayError

from rr.engine.actors import DistributedPipelineActor, FullModelWorkerActor, HeadWorkerActor, StageWorkerActor, TailWorkerActor
from rr.common.model_spec import load_model_config, load_serve_plan
from rr.common.ray_common import add_runtime_args, build_actor_options, init_ray, with_custom_resource


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("--target", default="pc", choices=["pc", "rk3588"])
    parser.add_argument("--device", default="auto",
                        help="pc target: cpu/gpu/auto; rk3588 target: cpu/npu/auto/single/sharded")
    parser.add_argument("--mode", default="full", choices=["full", "distributed"])
    parser.add_argument("--pipeline-mode", default="centralized", choices=["centralized", "p2p"])
    parser.add_argument("--num-stages", type=int, default=0,
                        help="中间 stage 数；0 = 两段式（head + tail，两板各一段）")
    parser.add_argument("--head-end", type=int, default=None,
                        help="覆盖切分：head 负责 [0, head_end) 层")
    parser.add_argument("--tail-begin", type=int, default=None,
                        help="覆盖切分：tail 负责 [tail_begin, num_layers) 层")
    parser.add_argument("--detach-only", action="store_true",
                        help="Create detached actor and exit without keeping the driver alive")
    add_runtime_args(parser)
    return parser.parse_args()


def plan_split(model_dir: str, num_stages: int,
               head_end_override: int | None = None,
               tail_begin_override: int | None = None
               ) -> tuple[int, list[tuple[int, int]], int, int]:
    """决定 head/stage/tail 的层区间。

    优先级：命令行 > <model_dir>/rk3588_serve.json > 按层数的启发式规则。
    返回 (head_end, stage_ranges, tail_begin, num_layers)；tail 负责
    [tail_begin, num_layers)。
    """
    config = load_model_config(model_dir)
    plan = load_serve_plan(model_dir)
    num_layers = int(config.get("num_hidden_layers") or plan.get("num_layers") or 0)
    if num_layers <= 0:
        raise SystemExit(
            f"{model_dir} 下没有可用的 config.json（num_hidden_layers 未知），"
            "无法决定切分；请补 config.json 或用 --head-end/--tail-begin 显式指定"
        )

    if num_stages == 0:
        # 两段式：head=[0, split)（含 embedding），tail=[split, num_layers)（含 final norm + lm_head）
        split = head_end_override
        if split is None:
            split = int(plan.get("split") or 0) or (num_layers // 2)
        if tail_begin_override is not None and tail_begin_override != split:
            raise SystemExit(
                f"两段式要求 head_end == tail_begin（当前 {split} != {tail_begin_override}）"
            )
        if not (0 < split < num_layers):
            raise SystemExit(f"切分不合法：split={split} num_layers={num_layers}")
        return split, [], split, num_layers

    head_end = head_end_override or int(plan.get("head_end") or 0)
    if head_end <= 0:
        # 默认 head 只做 embedding + 前 4 层：board1 还要放 embed/lm_head，
        # 层数少分一些，避免 8GB 内存吃紧。
        head_end = min(max(1, num_layers // 8), 4)

    tail_begin = tail_begin_override or int(plan.get("tail_begin") or 0)
    if tail_begin <= 0:
        # 默认 tail 拿最后 1/3 左右（board1: embed+lm_head 已经占了很多）
        tail_begin = max(head_end + 1, num_layers - max(1, num_layers // 3))

    if not (0 < head_end < tail_begin < num_layers):
        raise SystemExit(
            f"切分不合法：head_end={head_end} tail_begin={tail_begin} "
            f"num_layers={num_layers}"
        )

    stage_ranges = plan.get("stage_ranges")
    use_plan_ranges = (head_end_override is None and tail_begin_override is None)
    if (use_plan_ranges and isinstance(stage_ranges, list)
            and len(stage_ranges) == num_stages):
        ranges = [(int(a), int(b)) for a, b in stage_ranges]
    else:
        span = tail_begin - head_end
        if span < num_stages:
            raise SystemExit(f"--num-stages={num_stages} 太多：中间只有 {span} 层")
        ranges = []
        cursor = head_end
        for index in range(num_stages):
            end = head_end + span * (index + 1) // num_stages
            ranges.append((cursor, end))
            cursor = end
    if ranges[0][0] != head_end or ranges[-1][1] != tail_begin:
        raise SystemExit(
            f"rk3588_serve.json 的 stage_ranges 与 head_end/tail_begin 不接续：{ranges}"
        )
    return head_end, ranges, tail_begin, num_layers


def main():
    args = parse_args()
    init_ray(args.ray_address, args.ray_namespace, args.object_store_memory_mb)

    actor_options = build_actor_options(args.target, args.device, detached=True, gpu_fraction=args.gpu_fraction)

    # Detached actors outlive the driver, so every actor this process creates must be
    # tracked here and killed explicitly on shutdown; otherwise the next launch fails
    # with ActorAlreadyExistsError.
    owned_actors: list = []

    if args.mode == "full":
        full_actor_options = dict(actor_options)
        full_actor_options["name"] = args.actor_name
        actor = FullModelWorkerActor.options(**full_actor_options).remote(
            args.target,
            args.model_dir,
            args.device,
            args.actor_name,
        )
        metadata = ray.get(actor.metadata.remote())
        owned_actors.append(actor)
        print(f"[ray/serve_worker] actor ready: {metadata}", flush=True)
    else:
        # 切分不再写死：由 <model_dir>/rk3588_serve.json 或 --head-end/--tail-begin
        # 决定，层数来自 config.json。板端典型配置（board1 跑 Ray head + 层数少）：
        #   Qwen2.5-3B : head [0,4)  stage [4,24)   tail [24,36)
        #   Qwen2-1.5B : head [0,4)  stage [4,12)   tail [12,28)
        head_end, stage_ranges, tail_begin, num_layers = plan_split(
            args.model_dir, args.num_stages, args.head_end, args.tail_begin)
        print(
            f"[ray/serve_worker] split head=[0,{head_end}) "
            f"stages={stage_ranges} tail=[{tail_begin},{num_layers})",
            flush=True,
        )

        head_actor_options = with_custom_resource(actor_options, args.head_resource)
        head_actor_options["name"] = args.actor_name + "-head"
        head = HeadWorkerActor.options(**head_actor_options).remote(
            args.target,
            args.model_dir,
            args.device,
            args.actor_name + "-head",
            0,
            head_end,
        )
        ray.get(head.metadata.remote())
        stages = [
            None
            for _ in range(args.num_stages)
        ]
        for i in range(args.num_stages):
            stage_actor_options = with_custom_resource(actor_options, args.stage_resource)
            stage_actor_options["name"] = f"{args.actor_name}-stage-{i}"
            stages[i] = StageWorkerActor.options(**stage_actor_options).remote(
                args.target,
                args.model_dir,
                args.device,
                f"{args.actor_name}-stage-{i}",
                stage_ranges[i][0],
                stage_ranges[i][1],
            )
            ray.get(stages[i].metadata.remote())
        # 两段式（num_stages=0）时 tail 放到 board2 的 role_stage 资源上；
        # 三段式保持原先 tail 在 board1（role_tail）的布局。
        tail_resource = args.tail_resource
        if args.num_stages == 0 and tail_resource in (None, "", "role_tail"):
            tail_resource = args.stage_resource or tail_resource
        tail_actor_options = with_custom_resource(actor_options, tail_resource)
        tail_actor_options["name"] = args.actor_name + "-tail"
        tail = TailWorkerActor.options(**tail_actor_options).remote(
            args.target,
            args.model_dir,
            args.device,
            args.actor_name + "-tail",
            tail_begin,
            num_layers,
        )
        ray.get(tail.metadata.remote())
        pipeline_actor_options = with_custom_resource({
            "name": args.actor_name,
            "max_restarts": 0,
        }, args.pipeline_resource)
        if actor_options.get("lifetime") == "detached":
            pipeline_actor_options["lifetime"] = "detached"
        actor = DistributedPipelineActor.options(**pipeline_actor_options).remote(
            head,
            stages,
            tail,
            args.actor_name,
            args.pipeline_mode,
            args.model_dir,
        )
        metadata = ray.get(actor.metadata.remote())
        owned_actors.extend([head, *stages, tail, actor])
        print(f"[ray/serve_worker] distributed actor ready: {metadata}", flush=True)

    if args.detach_only:
        print("[ray/serve_worker] detach-only mode, exiting launcher", flush=True)
        ray.shutdown()
        return

    stop = {"value": False}

    def handle_signal(_signum, _frame):
        stop["value"] = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    print("[ray/serve_worker] service running, press Ctrl+C to stop", flush=True)
    try:
        while not stop["value"]:
            time.sleep(5.0)
            try:
                ray.get(actor.metadata.remote())
            except RayError:
                print("[ray/serve_worker] actor is no longer alive, exiting", flush=True)
                stop["value"] = True
    finally:
        try:
            ray.get(actor.shutdown.remote())
        except (RayError, ValueError):
            pass
        finally:
            for owned in owned_actors:
                try:
                    ray.kill(owned, no_restart=True)
                except (RayError, ValueError):
                    pass
            ray.shutdown()
            print("[ray/serve_worker] service stopped", flush=True)


if __name__ == "__main__":
    main()

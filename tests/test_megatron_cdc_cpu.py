"""CPU-only acceptance tests for the refactored cross_DC_runtime runtime."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


REPO_ROOT = Path(__file__).resolve().parents[1]
MEGATRON_ROOT = REPO_ROOT / "cross_DC_runtime"
for _path in (str(REPO_ROOT), str(MEGATRON_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from megatron.core import ModelParallelConfig, parallel_state
from megatron.core.enums import ModelType
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.pipeline_parallel.cdc_scheduler import (
    comm_dependency as comm_dep_mod,
    pp_scheduler as pp_scheduler_mod,
)
from megatron.core.pipeline_parallel.cdc_scheduler.comm_dependency import (
    CommDependencyController,
    _DeferredRecvWork,
)
from megatron.core.pipeline_parallel.cdc_scheduler.custom_schedule import (
    CommOpId,
    load_custom_schedule,
)
from megatron.core.pipeline_parallel.cdc_scheduler.delay_config import (
    validate_custom_delay_configuration,
)
from megatron.core.pipeline_parallel.cdc_scheduler.execution_planner import (
    CommEvent,
    CommEventType,
    ExecutionPlanner,
)
from megatron.core.pipeline_parallel.cdc_scheduler.pp_generator.pipeline import (
    get_custom_static_schedule,
)
from megatron.core.pipeline_parallel.cdc_scheduler.pp_scheduler import (
    get_cdc_pp_scheduler,
)
from megatron.training import arguments as megatron_args
from megatron.training import global_vars


FIXTURES_DIR = MEGATRON_ROOT / "tests" / "unit_tests" / "pipeline_parallel" / "fixtures"
PP4_SCHEDULE_FIXTURE = FIXTURES_DIR / "replay_order_pp4_n4.json"
PP4_DEPS_FIXTURE = FIXTURES_DIR / "notification_deps_pp4_n4.json"


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_and_validate_megatron_args(
    cli_args: Sequence[str],
    *,
    rank: int,
    world_size: int,
):
    env_patch = {
        "RANK": str(rank),
        "WORLD_SIZE": str(world_size),
        "LOCAL_RANK": str(rank),
    }
    with patch.dict(os.environ, env_patch, clear=False):
        with patch.object(sys, "argv", ["pytest-megatron", *cli_args]):
            args = megatron_args.parse_args()
    return megatron_args.validate_args(args)


def _spawn_with_timeout(fn, args: tuple, nprocs: int, timeout_s: float = 45.0) -> None:
    ctx = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout_s
    while not ctx.join(timeout=0.5):
        if time.monotonic() >= deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in ctx.processes:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
            raise TimeoutError(
                f"mp.spawn worker group (nprocs={nprocs}) timed out after {timeout_s}s"
            )


class _ToyStageModel(torch.nn.Module):
    """Minimal CPU pipeline-stage module compatible with CDCPPScheduler."""

    def __init__(
        self,
        hidden_size: int,
        num_stage_layers: int,
        config: ModelParallelConfig,
        observed_forwards: List[Dict[str, Any]],
    ) -> None:
        super().__init__()
        self.model_type = ModelType.encoder_or_decoder
        self.config = config
        self.linear = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        # Provide decoder.layers so _get_stage_num_layers() sees the stage layer count.
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(num_stage_layers)]
        )
        self.input_tensor: Optional[torch.Tensor] = None
        self.observed_forwards = observed_forwards

    def set_input_tensor(self, input_tensor) -> None:
        if isinstance(input_tensor, list):
            self.input_tensor = input_tensor[0]
        else:
            self.input_tensor = input_tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = self.input_tensor if self.input_tensor is not None else x
        return self.linear(inp)


def _distributed_worker(
    rank: int,
    world_size: int,
    port: int,
    cli_args: List[str],
    tp_size: int,
    pp_size: int,
    num_microbatches: int,
    seq_len: int,
    micro_batch_size: int,
    hidden_size: int,
    num_stage_layers: int,
    record_dir: Optional[str],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    for _path in (str(REPO_ROOT), str(MEGATRON_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    scheduler = None
    try:
        args = _parse_and_validate_megatron_args(
            cli_args, rank=rank, world_size=world_size
        )
        args.curr_iteration = 0
        global_vars.set_args(args)
        init_num_microbatches_calculator(
            args.rank,
            args.rampup_batch_size,
            args.global_batch_size,
            args.micro_batch_size,
            args.data_parallel_size,
            args.decrease_batch_size_if_needed,
        )

        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=30),
        )
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            distributed_timeout_minutes=1,
        )

        # Verify generalized parallel_state extra groups & embedding ranks
        assert len(parallel_state.get_pipeline_extra_groups()) == 2 * pp_size
        pp_group_ranks = parallel_state._PIPELINE_GLOBAL_RANKS
        expected_emb = [pp_group_ranks[0], pp_group_ranks[-1]]
        assert parallel_state.default_embedding_ranks(pp_group_ranks) == expected_emb
        emb_ranks = parallel_state._EMBEDDING_GLOBAL_RANKS
        if parallel_state.is_pipeline_first_stage(ignore_virtual=True) or parallel_state.is_pipeline_last_stage(ignore_virtual=True):
            assert emb_ranks == expected_emb
        else:
            assert emb_ranks is None

        scheduler = get_cdc_pp_scheduler()
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            sequence_parallel=False,
            pipeline_dtype=torch.float32,
        )
        config.hidden_size = hidden_size
        config.deallocate_pipeline_outputs = False

        observed_forwards: List[Dict[str, Any]] = []
        model = _ToyStageModel(
            hidden_size=hidden_size,
            num_stage_layers=num_stage_layers,
            config=config,
            observed_forwards=observed_forwards,
        )

        def forward_step_func(
            data_iterator,
            stage_model,
            checkpoint_activations_microbatch=None,
        ):
            mb_idx = next(data_iterator)
            stage_model.observed_forwards.append(
                {
                    "microbatch": mb_idx,
                    "checkpoint_activations_microbatch": checkpoint_activations_microbatch,
                    "recompute_granularity": getattr(
                        stage_model.config, "recompute_granularity", None
                    ),
                    "recompute_method": getattr(
                        stage_model.config, "recompute_method", None
                    ),
                    "recompute_num_layers": getattr(
                        stage_model.config, "recompute_num_layers", None
                    ),
                }
            )
            dummy_x = torch.ones(
                seq_len,
                micro_batch_size,
                hidden_size,
                dtype=torch.float32,
                requires_grad=True,
            )
            out = stage_model(dummy_x)

            def loss_func(output_tensor):
                loss = output_tensor.sum()
                return loss, {"loss": loss.detach()}

            return out, loss_func

        losses = scheduler.forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=iter(range(num_microbatches)),
            model=model,
            num_microbatches=num_microbatches,
            seq_length=seq_len,
            micro_batch_size=micro_batch_size,
            forward_only=False,
        )
        if parallel_state.is_pipeline_last_stage():
            assert len(losses) == num_microbatches

        if scheduler.custom_schedule_trace is not None:
            scheduler.custom_schedule_trace.close()

        if record_dir is not None:
            _write_json(
                Path(record_dir) / f"observed_rank_{rank}.json",
                {
                    "rank": rank,
                    "pp_rank": parallel_state.get_pipeline_model_parallel_rank(),
                    "tp_rank": parallel_state.get_tensor_model_parallel_rank(),
                    "dp_rank": parallel_state.get_data_parallel_rank(),
                    "embedding_ranks": emb_ranks,
                    "observed_forwards": observed_forwards,
                },
            )
        dist.barrier()
    finally:
        if scheduler is not None and scheduler.comm_dependency_controller is not None:
            scheduler.comm_dependency_controller.close()
        pp_scheduler_mod._CDC_PP_SCHEDULER = None
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        destroy_num_microbatches_calculator()
        global_vars.destroy_global_vars()
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 1. Arguments & Delay Config Generalization
# ---------------------------------------------------------------------------


def test_arguments_generalized_pp_tp_dp_vpp_and_recompute(tmp_path: Path) -> None:
    schedule_path = _write_json(
        tmp_path / "order_pp3.json",
        {
            "version": 1,
            "compute": {
                "stage_0": ["F_0_0", "F_1_0", "B_0_0", "B_1_0"],
                "stage_1": ["F_0_1", "F_1_1", "B_0_1", "B_1_1"],
                "stage_2": ["F_0_2", "B_0_2", "F_1_2", "B_1_2"],
            },
            "comm": {
                "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1"],
                "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0"],
                "F_1_2": ["Comm_F_0_1_2", "Comm_F_1_1_2"],
                "B_2_1": ["Comm_B_0_2_1", "Comm_B_1_2_1"],
            },
        },
    )
    recompute_path = _write_json(
        tmp_path / "recompute_pp3.json",
        {
            "version": 1,
            "pp_size": 3,
            "num_microbatches": 2,
            "stage2dc": [0, 1, 2],
            "recompute_mode": "auto",
            "stages": {
                f"stage_{s}": {
                    "r_save": 1.0 if s == 0 else 0.5,
                    "recompute_ratio": 0.0 if s == 0 else 0.5,
                    "num_layers": 4,
                    "recompute_granularity": None if s == 0 else "full",
                    "recompute_method": None if s == 0 else "block",
                    "recompute_num_layers": 0 if s == 0 else 2,
                    "checkpoint_microbatches": [] if s == 0 else [0],
                }
                for s in range(3)
            },
        },
    )

    # Odd PP=3 with virtual_pipeline_model_parallel_size=None + --custom-recompute-config
    args_pp3 = _parse_and_validate_megatron_args(
        [
            "--num-layers",
            "12",
            "--hidden-size",
            "8",
            "--num-attention-heads",
            "2",
            "--max-position-embeddings",
            "16",
            "--seq-length",
            "8",
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            "2",
            "--train-iters",
            "1",
            "--lr",
            "0.001",
            "--distributed-backend",
            "gloo",
            "--pipeline-model-parallel-size",
            "3",
            "--custom-pipeline-schedule",
            str(schedule_path),
            "--custom-recompute-config",
            str(recompute_path),
        ],
        rank=0,
        world_size=3,
    )
    assert args_pp3.enable_cdcpp_scheduler is True
    assert args_pp3.virtual_pipeline_model_parallel_size is None
    assert args_pp3.custom_recompute_config == str(recompute_path)

    # TP=2, DP=2, PP=2 (world_size=8) + standard recompute flags + VPP=1
    args_tp_dp = _parse_and_validate_megatron_args(
        [
            "--num-layers",
            "8",
            "--hidden-size",
            "8",
            "--num-attention-heads",
            "2",
            "--max-position-embeddings",
            "16",
            "--seq-length",
            "8",
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            "4",
            "--train-iters",
            "1",
            "--lr",
            "0.001",
            "--distributed-backend",
            "gloo",
            "--tensor-model-parallel-size",
            "2",
            "--pipeline-model-parallel-size",
            "2",
            "--num-layers-per-virtual-pipeline-stage",
            "4",
            "--recompute-granularity",
            "full",
            "--recompute-method",
            "block",
            "--recompute-num-layers",
            "2",
            "--custom-pipeline-schedule",
            str(schedule_path),
        ],
        rank=0,
        world_size=8,
    )
    assert args_tp_dp.data_parallel_size == 2
    assert args_tp_dp.virtual_pipeline_model_parallel_size == 1
    assert args_tp_dp.recompute_granularity == "full"

    # --custom-recompute-config without --custom-pipeline-schedule must fail
    with pytest.raises(ValueError, match="custom-recompute-config"):
        _parse_and_validate_megatron_args(
            [
                "--num-layers",
                "8",
                "--hidden-size",
                "8",
                "--num-attention-heads",
                "2",
                "--max-position-embeddings",
                "16",
                "--seq-length",
                "8",
                "--micro-batch-size",
                "1",
                "--global-batch-size",
                "2",
                "--train-iters",
                "1",
                "--lr",
                "0.001",
                "--pipeline-model-parallel-size",
                "2",
                "--custom-recompute-config",
                str(recompute_path),
            ],
            rank=0,
            world_size=2,
        )


def test_delay_config_generalized_odd_pp_and_rejections() -> None:
    # Odd PP=3 across 3 DCs with transfer delay succeeds
    validate_custom_delay_configuration(
        pp_size=3,
        num_dc=3,
        pp_stages_per_dc=[1, 1, 1],
        delay_pairs=[(0.0, 0.5)],
    )
    # Empty pp_stages_per_dc auto-splits for PP=3, num_dc=2
    validate_custom_delay_configuration(
        pp_size=3,
        num_dc=2,
        pp_stages_per_dc=[],
        delay_pairs=[(0.0, 0.25)],
    )
    # Preserved rejections
    with pytest.raises(ValueError, match="num_dc=4"):
        validate_custom_delay_configuration(
            pp_size=3,
            num_dc=1,
            pp_stages_per_dc=[],
            delay_pairs=[(0.0, 0.5)],
        )
    with pytest.raises(ValueError, match="non-negative"):
        validate_custom_delay_configuration(
            pp_size=3,
            num_dc=3,
            pp_stages_per_dc=[1, 1, 1],
            delay_pairs=[(0.0, -0.1)],
        )
    with pytest.raises(ValueError, match="transfer-delay"):
        validate_custom_delay_configuration(
            pp_size=3,
            num_dc=3,
            pp_stages_per_dc=[1, 1, 1],
            delay_pairs=[(0.1, 0.5)],
        )


# ---------------------------------------------------------------------------
# 2. CommDependencyController: Pre-posted irecvs & ThreadPoolExecutor sizing
# ---------------------------------------------------------------------------


class _DummyWork:
    def __init__(self) -> None:
        self.wait_count = 0

    def is_completed(self) -> bool:
        return True

    def wait(self, timeout=None):
        self.wait_count += 1
        return True


def test_comm_dependency_controller_prepost_pool_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a PP=4, N=6 schedule where stage 0 has 6 distinct outgoing remote triggers
    # and stage 3 has incoming remote dependencies.
    n = 6
    order = {
        "version": 1,
        "compute": {
            f"stage_{s}": (
                [f"F_{m}_{s}" for m in range(n)] + [f"B_{m}_{s}" for m in range(n)]
            )
            for s in range(4)
        },
        "comm": {
            "F_0_1": [f"Comm_F_{m}_0_1" for m in range(n)],
            "B_1_0": [f"Comm_B_{m}_1_0" for m in range(n)],
            "F_1_2": [f"Comm_F_{m}_1_2" for m in range(n)],
            "B_2_1": [f"Comm_B_{m}_2_1" for m in range(n)],
            "F_2_3": [f"Comm_F_{m}_2_3" for m in range(n)],
            "B_3_2": [f"Comm_B_{m}_3_2" for m in range(n)],
        },
    }
    deps = {
        "edge_count": n,
        "edges": [
            {
                "from_op": f"Comm_F_{m}_0_1",
                "to_op": f"Comm_B_{m}_3_2",
                "directed_link": "dcdir_0_1",
                "reason": "test_multi_trigger",
            }
            for m in range(n)
        ],
    }
    order_path = _write_json(tmp_path / "order.json", order)
    deps_path = _write_json(tmp_path / "deps.json", deps)
    spec = load_custom_schedule(str(order_path), str(deps_path), pp_size=4, num_microbatches=n)

    irecv_calls: List[int] = []
    preposted_works: Dict[int, _DummyWork] = {}

    def fake_irecv(payload, src, group, tag):
        dep_id = tag - comm_dep_mod._SIGNAL_TAG_BASE
        payload.fill_(dep_id)
        work = _DummyWork()
        preposted_works[dep_id] = work
        irecv_calls.append(dep_id)
        return work

    monkeypatch.setattr(comm_dep_mod.dist, "irecv", fake_irecv)

    receiver_ctrl = CommDependencyController(
        spec,
        pipeline_stage=3,
        control_group="gloo",
        pipeline_global_ranks=[0, 1, 2, 3],
        poll_work_completion=False,
    )
    receiver_ctrl.prepare_iteration(forward_only=False)
    assert len(irecv_calls) == n
    assert len(receiver_ctrl._preposted_recvs) == n

    # before_send should consume pre-posted handles without calling dist.irecv again
    for m in range(n):
        op = CommOpId("B", m, 3, 2)
        receiver_ctrl.before_send(op, forward_only=False)
        receiver_ctrl.register_send(op, _DummyWork(), forward_only=False)
    assert len(irecv_calls) == n
    assert len(receiver_ctrl._preposted_recvs) == 0
    assert all(w.wait_count == 1 for w in preposted_works.values())
    receiver_ctrl.finish_iteration()
    receiver_ctrl.close()
    assert receiver_ctrl._executor is None

    # Test sender ThreadPoolExecutor handles > 4 concurrent outgoing triggers without deadlock
    barrier = threading.Barrier(n)
    sent_ids: List[int] = []
    sent_lock = threading.Lock()

    class _BarrierWork:
        def wait(self, timeout=None):
            barrier.wait(timeout=5.0)
            return True

    def fake_isend(payload, dst, group, tag):
        with sent_lock:
            sent_ids.append(int(payload.item()))
        return _DummyWork()

    monkeypatch.setattr(comm_dep_mod.dist, "isend", fake_isend)

    sender_ctrl = CommDependencyController(
        spec,
        pipeline_stage=0,
        control_group="gloo",
        pipeline_global_ranks=[0, 1, 2, 3],
        poll_work_completion=False,
    )
    assert sender_ctrl._executor._max_workers >= n
    for m in range(n):
        sender_ctrl.register_send(
            CommOpId("F", m, 0, 1),
            _BarrierWork(),
            forward_only=False,
        )
    sender_ctrl.finish_iteration(timeout_seconds=10.0)
    assert sorted(sent_ids) == list(range(n))
    assert sender_ctrl._futures == []
    assert sender_ctrl._work_by_op == {}
    sender_ctrl.close()
    assert sender_ctrl._executor is None


# ---------------------------------------------------------------------------
# 3. ExecutionPlanner: Shared-receiver topological hoisting
# ---------------------------------------------------------------------------


def test_execution_planner_shared_receiver_topological_hoisting(tmp_path: Path) -> None:
    # Stage 2 receives both:
    # - trigger: Comm_F_1_1_2 (consumed at F_1_2, index 2 on stage 2)
    # - target:  Comm_B_0_3_2 (consumed at B_0_2, index 1 on stage 2 -> BEFORE F_1_2!)
    # Without hoisting trigger's POST_RECV earlier to <= index 1, POST_RECV(trigger)
    # would land after POST_RECV(target) / WAIT_RECV(target).
    order = {
        "version": 1,
        "compute": {
            "stage_0": ["F_0_0", "F_1_0", "B_0_0", "B_1_0"],
            "stage_1": ["F_0_1", "F_1_1", "B_0_1", "B_1_1"],
            "stage_2": ["F_0_2", "B_0_2", "F_1_2", "B_1_2"],
            "stage_3": ["F_0_3", "B_0_3", "F_1_3", "B_1_3"],
        },
        "comm": {
            "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1"],
            "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0"],
            "F_1_2": ["Comm_F_0_1_2", "Comm_F_1_1_2"],
            "B_2_1": ["Comm_B_0_2_1", "Comm_B_1_2_1"],
            "F_2_3": ["Comm_F_0_2_3", "Comm_F_1_2_3"],
            "B_3_2": ["Comm_B_0_3_2", "Comm_B_1_3_2"],
        },
    }
    #Wait: make sure the dependency graph itself is acyclic:
    # F_0_0 -> F_0_1 -> F_0_2 -> F_0_3 -> B_0_3 -> Comm_B_0_3_2 -> B_0_2 -> F_1_2!
    # Wait: if Comm_F_0_1_2 -> Comm_B_0_3_2 (trigger=Comm_F_0_1_2, target=Comm_B_0_3_2)
    # OR Comm_F_1_1_2 cannot precede Comm_B_0_3_2 if B_0_2 precedes F_1_2!
    # So use trigger=Comm_F_0_1_2 and target=Comm_B_0_3_2, while placing
    # F_0_2 at index 0, and making Comm_F_0_1_2's default desired_index later?
    # Even better: use 2 microbatches where stage 2 order is [F_0_2, B_0_2, F_1_2, B_1_2]
    # and trigger=Comm_F_0_1_2 -> target=Comm_B_0_3_2, OR 3 microbatches:
    # stage 1: [F_0_1, F_1_1, B_0_1, F_2_1, B_1_1, B_2_1]
    # stage 2: [F_0_2, B_0_2, F_1_2, B_1_2, F_2_2, B_2_2]
    # Note: with trigger=Comm_F_0_1_2 and target=Comm_B_0_3_2, both arrive at stage 2.
    # Let's also test PP4_SCHEDULE_FIXTURE + PP4_DEPS_FIXTURE where stage 2 is shared receiver for Comm_F_3_1_2 -> Comm_B_0_3_2!
    spec = load_custom_schedule(
        str(PP4_SCHEDULE_FIXTURE),
        str(PP4_DEPS_FIXTURE),
        pp_size=4,
        num_microbatches=4,
    )
    planner = ExecutionPlanner(get_custom_static_schedule(spec))
    planner.generate_execution_plan()

    stage2_events: List[tuple[int, CommEvent]] = [
        (task_idx, ev)
        for task_idx, task in enumerate(planner.execution_plan[2])
        for ev in task.pre_events
        if isinstance(ev, CommEvent)
    ]

    def _find_pos(ev_type: CommEventType, direction: str, mb_id: int) -> tuple[int, int]:
        for order_pos, (task_idx, ev) in enumerate(stage2_events):
            if ev.type == ev_type and ev.task_type == direction and ev.mb_id == mb_id:
                return task_idx, order_pos
        raise AssertionError(f"Missing {ev_type} {direction}_{mb_id}")

    trig_task, trig_pos = _find_pos(CommEventType.POST_RECV_PREV, "F", 3)
    targ_post_task, targ_post_pos = _find_pos(CommEventType.POST_RECV_NEXT, "B", 0)
    targ_wait_task, targ_wait_pos = _find_pos(CommEventType.WAIT_RECV_NEXT, "B", 0)

    assert trig_task <= targ_post_task
    assert trig_pos < targ_wait_pos
    assert targ_post_pos < targ_wait_pos


# ---------------------------------------------------------------------------
# 4. Multi-process CPU/Gloo Distributed Simulations
# ---------------------------------------------------------------------------


def test_gloo_pp4_custom_schedule_and_dependencies(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace_pp4"
    record_dir = tmp_path / "records_pp4"
    port = _find_free_port()

    cli_args = [
        "--num-layers",
        "16",
        "--hidden-size",
        "8",
        "--num-attention-heads",
        "2",
        "--max-position-embeddings",
        "16",
        "--seq-length",
        "4",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        "4",
        "--train-iters",
        "1",
        "--lr",
        "0.001",
        "--distributed-backend",
        "gloo",
        "--pipeline-model-parallel-size",
        "4",
        "--no-align-grad-reduce",
        "--no-gradient-accumulation-fusion",
        "--custom-pipeline-schedule",
        str(PP4_SCHEDULE_FIXTURE),
        "--custom-comm-dependency",
        str(PP4_DEPS_FIXTURE),
        "--custom-schedule-trace-dir",
        str(trace_dir),
    ]

    _spawn_with_timeout(
        _distributed_worker,
        args=(
            4,
            port,
            cli_args,
            1,
            4,
            4,
            4,
            1,
            8,
            4,
            str(record_dir),
        ),
        nprocs=4,
        timeout_s=45.0,
    )

    expected_order = json.loads(PP4_SCHEDULE_FIXTURE.read_text(encoding="utf-8"))["compute"]
    seen_signals_sent = 0
    seen_signals_recv = 0
    for stage in range(4):
        events = [
            json.loads(line)
            for line in (trace_dir / f"rank_{stage}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        compute_ops = [e["operation"] for e in events if e["event"] == "compute_start"]
        assert compute_ops == expected_order[f"stage_{stage}"]
        seen_signals_sent += sum(1 for e in events if e["event"] == "signal_send_end")
        seen_signals_recv += sum(1 for e in events if e["event"] == "signal_recv")

    assert seen_signals_sent >= 1
    assert seen_signals_recv >= 1


def test_gloo_odd_pp3_custom_recompute_and_clamping(tmp_path: Path) -> None:
    # Odd PP=3, N=4 non-1F1B schedule
    order_path = _write_json(
        tmp_path / "order_pp3.json",
        {
            "version": 1,
            "compute": {
                "stage_0": ["F_0_0", "F_1_0", "F_2_0", "F_3_0", "B_0_0", "B_1_0", "B_2_0", "B_3_0"],
                "stage_1": ["F_0_1", "F_1_1", "B_0_1", "F_2_1", "B_1_1", "F_3_1", "B_2_1", "B_3_1"],
                "stage_2": ["F_0_2", "B_0_2", "F_1_2", "B_1_2", "F_2_2", "B_2_2", "F_3_2", "B_3_2"],
            },
            "comm": {
                "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1", "Comm_F_2_0_1", "Comm_F_3_0_1"],
                "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0", "Comm_B_2_1_0", "Comm_B_3_1_0"],
                "F_1_2": ["Comm_F_0_1_2", "Comm_F_1_1_2", "Comm_F_2_1_2", "Comm_F_3_1_2"],
                "B_2_1": ["Comm_B_0_2_1", "Comm_B_1_2_1", "Comm_B_2_2_1", "Comm_B_3_2_1"],
            },
        },
    )
    # Test all three policy paths on the 3 stages:
    # stage_0: r_save=1.0 -> recompute disabled
    # stage_1: r_save=0.5, num_layers=4, recompute_num_layers=99 -> layer-mode clamped to stage_num_layers=4
    # stage_2: r_save=0.75, num_layers=None, checkpoint_microbatches=[1] -> auto/microbatch fallback (only mb 1 recomputed)
    recompute_path = _write_json(
        tmp_path / "recompute_pp3.json",
        {
            "version": 1,
            "pp_size": 3,
            "num_microbatches": 4,
            "stage2dc": [0, 1, 2],
            "recompute_mode": "auto",
            "stages": {
                "stage_0": {
                    "r_save": 1.0,
                    "recompute_ratio": 0.0,
                    "num_layers": 4,
                    "recompute_granularity": None,
                    "recompute_method": None,
                    "recompute_num_layers": 0,
                    "checkpoint_microbatches": [],
                },
                "stage_1": {
                    "r_save": 0.5,
                    "recompute_ratio": 0.5,
                    "num_layers": 4,
                    "recompute_granularity": "full",
                    "recompute_method": "block",
                    "recompute_num_layers": 99,
                    "checkpoint_microbatches": [0, 1],
                },
                "stage_2": {
                    "r_save": 0.75,
                    "recompute_ratio": 0.25,
                    "num_layers": None,
                    "recompute_granularity": "full",
                    "recompute_method": "block",
                    "recompute_num_layers": 1,
                    "checkpoint_microbatches": [1],
                },
            },
        },
    )
    trace_dir = tmp_path / "trace_pp3"
    record_dir = tmp_path / "records_pp3"
    port = _find_free_port()

    cli_args = [
        "--num-layers",
        "12",
        "--hidden-size",
        "8",
        "--num-attention-heads",
        "2",
        "--max-position-embeddings",
        "16",
        "--seq-length",
        "4",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        "4",
        "--train-iters",
        "1",
        "--lr",
        "0.001",
        "--distributed-backend",
        "gloo",
        "--pipeline-model-parallel-size",
        "3",
        "--no-align-grad-reduce",
        "--no-gradient-accumulation-fusion",
        "--custom-pipeline-schedule",
        str(order_path),
        "--custom-recompute-config",
        str(recompute_path),
        "--custom-schedule-trace-dir",
        str(trace_dir),
    ]

    _spawn_with_timeout(
        _distributed_worker,
        args=(
            3,
            port,
            cli_args,
            1,
            3,
            4,
            4,
            1,
            8,
            4,
            str(record_dir),
        ),
        nprocs=3,
        timeout_s=45.0,
    )

    # Check stage 0: r_save=1.0 -> all False / None
    obs0 = json.loads((record_dir / "observed_rank_0.json").read_text())["observed_forwards"]
    assert all(entry["checkpoint_activations_microbatch"] is False for entry in obs0)
    assert all(entry["recompute_granularity"] is None for entry in obs0)

    # Check stage 1: layer mode, clamped from 99 to 4 (stage_num_layers)
    obs1 = json.loads((record_dir / "observed_rank_1.json").read_text())["observed_forwards"]
    assert all(entry["checkpoint_activations_microbatch"] is True for entry in obs1)
    assert all(entry["recompute_granularity"] == "full" for entry in obs1)
    assert all(entry["recompute_method"] == "block" for entry in obs1)
    assert all(entry["recompute_num_layers"] == 4 for entry in obs1)

    # Check stage 2: microbatch fallback -> only microbatch 1 has recompute enabled
    obs2 = json.loads((record_dir / "observed_rank_2.json").read_text())["observed_forwards"]
    by_mb2 = {e["microbatch"]: e for e in obs2}
    assert by_mb2[1]["checkpoint_activations_microbatch"] is True
    assert by_mb2[1]["recompute_granularity"] == "full"
    assert by_mb2[0]["checkpoint_activations_microbatch"] is False
    assert by_mb2[0]["recompute_granularity"] is None

    # Check CustomScheduleTrace recompute metadata matches
    for rank, expected_true_mbs in ((0, set()), (1, {0, 1, 2, 3}), (2, {1})):
        events = [
            json.loads(line)
            for line in (trace_dir / f"rank_{rank}.jsonl").read_text().splitlines()
            if line.strip()
        ]
        compute_starts = [e for e in events if e["event"] == "compute_start"]
        assert len(compute_starts) == 8
        for ev in compute_starts:
            assert ev["recompute"] is (ev["microbatch"] in expected_true_mbs)


@pytest.mark.parametrize("tp_size,dp_size", [(2, 1), (1, 2)])
def test_gloo_tp_and_dp_with_pp2(tmp_path: Path, tp_size: int, dp_size: int) -> None:
    order_path = _write_json(
        tmp_path / "order_pp2.json",
        {
            "version": 1,
            "compute": {
                "stage_0": ["F_0_0", "F_1_0", "B_0_0", "B_1_0"],
                "stage_1": ["F_0_1", "B_0_1", "F_1_1", "B_1_1"],
            },
            "comm": {
                "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1"],
                "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0"],
            },
        },
    )
    world_size = tp_size * dp_size * 2
    assert world_size == 4
    record_dir = tmp_path / f"records_tp{tp_size}_dp{dp_size}"
    port = _find_free_port()

    cli_args = [
        "--num-layers",
        "8",
        "--hidden-size",
        "8",
        "--num-attention-heads",
        "2",
        "--max-position-embeddings",
        "16",
        "--seq-length",
        "4",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        str(2 * dp_size),
        "--train-iters",
        "1",
        "--lr",
        "0.001",
        "--distributed-backend",
        "gloo",
        "--tensor-model-parallel-size",
        str(tp_size),
        "--pipeline-model-parallel-size",
        "2",
        "--no-align-grad-reduce",
        "--no-gradient-accumulation-fusion",
        "--custom-pipeline-schedule",
        str(order_path),
    ]

    _spawn_with_timeout(
        _distributed_worker,
        args=(
            world_size,
            port,
            cli_args,
            tp_size,
            2,
            2,
            4,
            1,
            8,
            4,
            str(record_dir),
        ),
        nprocs=world_size,
        timeout_s=45.0,
    )

    records = [
        json.loads((record_dir / f"observed_rank_{r}.json").read_text())
        for r in range(world_size)
    ]
    assert {r["pp_rank"] for r in records} == {0, 1}
    assert {r["tp_rank"] for r in records} == set(range(tp_size))
    assert {r["dp_rank"] for r in records} == set(range(dp_size))
    for r in records:
        assert len(r["embedding_ranks"]) == 2
        assert r["rank"] in r["embedding_ranks"]


# ---------------------------------------------------------------------------
# 5. Gate 2 Regressions
# ---------------------------------------------------------------------------


def _preposted_irecv_early_exit_worker(
    rank: int,
    world_size: int,
    port: int,
    order_path: str,
    deps_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    for _path in (str(REPO_ROOT), str(MEGATRON_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    ctrl = None
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=30),
        )
        control_group = dist.new_group([0, 1, 2], backend="gloo")
        spec = load_custom_schedule(order_path, deps_path, pp_size=3, num_microbatches=2)
        ctrl = CommDependencyController(
            spec,
            pipeline_stage=rank,
            control_group=control_group,
            pipeline_global_ranks=[0, 1, 2],
            timeout_seconds=15.0,
            poll_work_completion=False,
        )

        # Iteration 1: forward_only=True pre-posts irecv on rank 1 for Comm_F_0_0_1 -> Comm_F_1_1_2,
        # then finishes without consuming it (early exit).
        ctrl.prepare_iteration(forward_only=True)
        if rank == 1:
            assert len(ctrl._preposted_recvs) == 1
        ctrl.finish_iteration()
        if rank == 1:
            # Unconsumed irecv must stay tracked until consumed (never cleared/destroyed early).
            assert len(ctrl._preposted_recvs) == 1

        # Iteration 2: forward_only=False reuses pre-posted irecv, then executes trigger -> target.
        ctrl.prepare_iteration(forward_only=False)
        if rank == 1:
            assert len(ctrl._preposted_recvs) == 1
        if rank == 0:
            ctrl.register_send(CommOpId("F", 0, 0, 1), _DummyWork(), forward_only=False)
        elif rank == 1:
            ctrl.before_send(CommOpId("F", 0, 1, 2), forward_only=False)
            ctrl.register_send(CommOpId("F", 0, 1, 2), _DummyWork(), forward_only=False)
            ctrl.before_send(CommOpId("F", 1, 1, 2), forward_only=False)
            ctrl.register_send(CommOpId("F", 1, 1, 2), _DummyWork(), forward_only=False)
            assert len(ctrl._preposted_recvs) == 0
        ctrl.finish_iteration()
        dist.barrier()
    finally:
        if ctrl is not None:
            ctrl.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_deferred_recv_work_wait_with_lat_delay_error() -> None:
    deferred = _DeferredRecvWork(lambda: _DummyWork())
    with pytest.raises(RuntimeError, match="lat_bw_inject_2410"):
        deferred.wait_with_lat_delay_in_ms(timedelta(milliseconds=10))


def test_gloo_preposted_irecv_survives_early_exit_forward_only_to_forward_backward(
    tmp_path: Path,
) -> None:
    order_path = _write_json(
        tmp_path / "order_pp3_n2.json",
        {
            "version": 1,
            "compute": {
                "stage_0": ["F_0_0", "F_1_0", "B_0_0", "B_1_0"],
                "stage_1": ["F_0_1", "F_1_1", "B_0_1", "B_1_1"],
                "stage_2": ["F_0_2", "B_0_2", "F_1_2", "B_1_2"],
            },
            "comm": {
                "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1"],
                "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0"],
                "F_1_2": ["Comm_F_0_1_2", "Comm_F_1_1_2"],
                "B_2_1": ["Comm_B_0_2_1", "Comm_B_1_2_1"],
            },
        },
    )
    deps_path = _write_json(
        tmp_path / "deps_pp3_n2.json",
        {
            "edge_count": 1,
            "edges": [
                {
                    "from_op": "Comm_F_0_0_1",
                    "to_op": "Comm_F_1_1_2",
                    "directed_link": "dcdir_0_1",
                    "reason": "test_early_exit_prepost",
                }
            ],
        },
    )
    port = _find_free_port()
    _spawn_with_timeout(
        _preposted_irecv_early_exit_worker,
        args=(3, port, str(order_path), str(deps_path)),
        nprocs=3,
        timeout_s=30.0,
    )


def test_recompute_microbatch_mode_null_num_layers_and_raw_config_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_path = _write_json(
        tmp_path / "order_pp2.json",
        {
            "version": 1,
            "compute": {
                "stage_0": ["F_0_0", "F_1_0", "B_0_0", "B_1_0"],
                "stage_1": ["F_0_1", "B_0_1", "F_1_1", "B_1_1"],
            },
            "comm": {
                "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1"],
                "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0"],
            },
        },
    )
    recompute_path = _write_json(
        tmp_path / "recompute_microbatch_null_layers.json",
        {
            "version": 1,
            "pp_size": 2,
            "num_microbatches": 2,
            "stage2dc": [0, 1],
            "recompute_mode": "microbatch",
            "stages": {
                "stage_0": {
                    "r_save": 0.5,
                    "recompute_ratio": 0.5,
                    "num_layers": None,
                    "recompute_granularity": "full",
                    "recompute_method": "block",
                    "recompute_num_layers": 1,
                    "checkpoint_microbatches": [0],
                },
                "stage_1": {
                    "r_save": 1.0,
                    "recompute_ratio": 0.0,
                    "num_layers": None,
                    "recompute_granularity": None,
                    "recompute_method": None,
                    "recompute_num_layers": 0,
                    "checkpoint_microbatches": [],
                },
            },
        },
    )

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(parallel_state, "get_pipeline_control_group", lambda: object())
    monkeypatch.setattr(parallel_state, "get_pipeline_control_global_ranks", lambda: [0, 1])

    try:
        # Part A: microbatch mode with num_layers=null must use stage_num_layers (4), not 1
        args_a = _parse_and_validate_megatron_args(
            [
                "--num-layers",
                "8",
                "--hidden-size",
                "8",
                "--num-attention-heads",
                "2",
                "--max-position-embeddings",
                "16",
                "--seq-length",
                "4",
                "--micro-batch-size",
                "1",
                "--global-batch-size",
                "2",
                "--train-iters",
                "1",
                "--lr",
                "0.001",
                "--pipeline-model-parallel-size",
                "2",
                "--no-align-grad-reduce",
                "--no-gradient-accumulation-fusion",
                "--custom-pipeline-schedule",
                str(order_path),
                "--custom-recompute-config",
                str(recompute_path),
            ],
            rank=0,
            world_size=2,
        )
        init_num_microbatches_calculator(0, None, 2, 1, 1, False)
        sched_a = pp_scheduler_mod.CDCPPScheduler(args_a)
        raw_cfg_a = ModelParallelConfig(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
        sched_a.update_args_and_config(args_a, raw_cfg_a)
        assert sched_a._stage_recompute_num_layers == 4
        assert raw_cfg_a.recompute_granularity == "full"
        assert raw_cfg_a.recompute_method == "block"
        assert raw_cfg_a.recompute_num_layers == 4
        assert sched_a._resolve_microbatch_recompute(0, raw_cfg_a) == (True, True)
        assert sched_a._resolve_microbatch_recompute(1, raw_cfg_a) == (False, False)
        sched_a.comm_dependency_controller.close()

        destroy_num_microbatches_calculator()

        # Part B: CLI recompute flags without --custom-recompute-config set fields on raw ModelParallelConfig
        args_b = _parse_and_validate_megatron_args(
            [
                "--num-layers",
                "8",
                "--hidden-size",
                "8",
                "--num-attention-heads",
                "2",
                "--max-position-embeddings",
                "16",
                "--seq-length",
                "4",
                "--micro-batch-size",
                "1",
                "--global-batch-size",
                "2",
                "--train-iters",
                "1",
                "--lr",
                "0.001",
                "--pipeline-model-parallel-size",
                "2",
                "--no-align-grad-reduce",
                "--no-gradient-accumulation-fusion",
                "--recompute-granularity",
                "full",
                "--recompute-method",
                "block",
                "--recompute-num-layers",
                "1",
                "--custom-pipeline-schedule",
                str(order_path),
            ],
            rank=0,
            world_size=2,
        )
        init_num_microbatches_calculator(0, None, 2, 1, 1, False)
        sched_b = pp_scheduler_mod.CDCPPScheduler(args_b)
        raw_cfg_b = ModelParallelConfig(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
        sched_b.update_args_and_config(args_b, raw_cfg_b)
        assert raw_cfg_b.recompute_granularity == "full"
        assert raw_cfg_b.recompute_method == "block"
        assert raw_cfg_b.recompute_num_layers == 1
        assert sched_b._resolve_microbatch_recompute(0, raw_cfg_b) == (None, True)
        sched_b.comm_dependency_controller.close()
    finally:
        destroy_num_microbatches_calculator()


def test_execution_planner_and_gloo_pp4_n6_deadlock_resolution(tmp_path: Path) -> None:
    n = 6
    order = {
        "version": 1,
        "compute": {
            "stage_0": [f"F_{m}_0" for m in range(n)] + [f"B_{m}_0" for m in range(n)],
            "stage_1": [f"F_{m}_1" for m in range(n)] + [f"B_{m}_1" for m in range(n)],
            "stage_2": [
                "F_0_2", "F_1_2", "F_2_2", "F_3_2", "F_4_2",
                "B_0_2", "F_5_2",
                "B_1_2", "B_2_2", "B_3_2", "B_4_2", "B_5_2",
            ],
            "stage_3": [
                "F_0_3", "B_0_3",
                "F_1_3", "F_2_3", "F_3_3", "F_4_3", "F_5_3",
                "B_1_3", "B_2_3", "B_3_3", "B_4_3", "B_5_3",
            ],
        },
        "comm": {
            "F_0_1": [f"Comm_F_{m}_0_1" for m in range(n)],
            "B_1_0": [f"Comm_B_{m}_1_0" for m in range(n)],
            "F_1_2": [f"Comm_F_{m}_1_2" for m in range(n)],
            "B_2_1": [f"Comm_B_{m}_2_1" for m in range(n)],
            "F_2_3": [f"Comm_F_{m}_2_3" for m in range(n)],
            "B_3_2": [f"Comm_B_{m}_3_2" for m in range(n)],
        },
    }
    deps = {
        "edge_count": 1,
        "edges": [
            {
                "from_op": "Comm_F_5_1_2",
                "to_op": "Comm_B_0_3_2",
                "directed_link": "dcdir_1_2",
                "reason": "test_deadlock_resolution",
            }
        ],
    }
    order_path = _write_json(tmp_path / "order_pp4_n6.json", order)
    deps_path = _write_json(tmp_path / "deps_pp4_n6.json", deps)

    spec = load_custom_schedule(str(order_path), str(deps_path), pp_size=4, num_microbatches=n)
    planner = ExecutionPlanner(get_custom_static_schedule(spec))
    planner.generate_execution_plan()

    trace_dir = tmp_path / "trace_pp4_n6"
    record_dir = tmp_path / "records_pp4_n6"
    port = _find_free_port()
    cli_args = [
        "--num-layers",
        "16",
        "--hidden-size",
        "8",
        "--num-attention-heads",
        "2",
        "--max-position-embeddings",
        "16",
        "--seq-length",
        "4",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        str(n),
        "--train-iters",
        "1",
        "--lr",
        "0.001",
        "--distributed-backend",
        "gloo",
        "--pipeline-model-parallel-size",
        "4",
        "--no-align-grad-reduce",
        "--no-gradient-accumulation-fusion",
        "--custom-pipeline-schedule",
        str(order_path),
        "--custom-comm-dependency",
        str(deps_path),
        "--custom-schedule-trace-dir",
        str(trace_dir),
    ]

    _spawn_with_timeout(
        _distributed_worker,
        args=(4, port, cli_args, 1, 4, n, 4, 1, 8, 4, str(record_dir)),
        nprocs=4,
        timeout_s=45.0,
    )

    for stage in range(4):
        events = [
            json.loads(line)
            for line in (trace_dir / f"rank_{stage}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        compute_ops = [e["operation"] for e in events if e["event"] == "compute_start"]
        assert compute_ops == order["compute"][f"stage_{stage}"]


class _IdentityGradStageModel(torch.nn.Module):
    """Pass-through stage module that preserves exact upstream gradient values."""

    def __init__(self, config: ModelParallelConfig) -> None:
        super().__init__()
        self.model_type = ModelType.encoder_or_decoder
        self.config = config
        self.scale_bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.input_tensor: Optional[torch.Tensor] = None

    def set_input_tensor(self, input_tensor) -> None:
        if isinstance(input_tensor, list):
            self.input_tensor = input_tensor[0]
        else:
            self.input_tensor = input_tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = self.input_tensor if self.input_tensor is not None else x
        return inp + 0.0 * self.scale_bias


def _deferred_recv_chaining_worker(
    rank: int,
    world_size: int,
    port: int,
    order_path: str,
    deps_path: str,
    record_dir: str,
    num_microbatches: int,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    for _path in (str(REPO_ROOT), str(MEGATRON_ROOT)):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    hidden_size = 8
    seq_len = 4
    micro_batch_size = 1
    cli_args = [
        "--num-layers",
        "16",
        "--hidden-size",
        str(hidden_size),
        "--num-attention-heads",
        "2",
        "--max-position-embeddings",
        "16",
        "--seq-length",
        str(seq_len),
        "--micro-batch-size",
        str(micro_batch_size),
        "--global-batch-size",
        str(num_microbatches),
        "--train-iters",
        "1",
        "--lr",
        "0.001",
        "--distributed-backend",
        "gloo",
        "--pipeline-model-parallel-size",
        str(world_size),
        "--no-align-grad-reduce",
        "--no-gradient-accumulation-fusion",
        "--custom-pipeline-schedule",
        order_path,
        "--custom-comm-dependency",
        deps_path,
    ]

    scheduler = None
    try:
        args = _parse_and_validate_megatron_args(
            cli_args, rank=rank, world_size=world_size
        )
        args.curr_iteration = 0
        global_vars.set_args(args)
        init_num_microbatches_calculator(
            args.rank,
            args.rampup_batch_size,
            args.global_batch_size,
            args.micro_batch_size,
            args.data_parallel_size,
            args.decrease_batch_size_if_needed,
        )

        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=30),
        )
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=world_size,
            distributed_timeout_minutes=1,
        )

        scheduler = get_cdc_pp_scheduler()
        config = ModelParallelConfig(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=world_size,
            sequence_parallel=False,
            pipeline_dtype=torch.float32,
        )
        config.hidden_size = hidden_size
        config.deallocate_pipeline_outputs = False

        model = _IdentityGradStageModel(config=config)
        observed_backward_grads: List[Dict[str, Any]] = []

        def forward_step_func(data_iterator, stage_model):
            mb_idx = next(data_iterator)
            dummy_x = torch.ones(
                seq_len,
                micro_batch_size,
                hidden_size,
                dtype=torch.float32,
                requires_grad=True,
            )
            out = stage_model(dummy_x)
            if parallel_state.get_pipeline_model_parallel_rank() == 2:
                out.register_hook(
                    lambda grad, m=mb_idx: observed_backward_grads.append(
                        {
                            "microbatch": m,
                            "grad_min": float(grad.min().item()),
                            "grad_max": float(grad.max().item()),
                        }
                    )
                )

            def loss_func(output_tensor):
                loss = float(mb_idx + 1) * float(num_microbatches) * output_tensor.sum()
                return loss, {"loss": loss.detach()}

            return out, loss_func

        losses = scheduler.forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=iter(range(num_microbatches)),
            model=model,
            num_microbatches=num_microbatches,
            seq_length=seq_len,
            micro_batch_size=micro_batch_size,
            forward_only=False,
        )
        if parallel_state.is_pipeline_last_stage():
            assert len(losses) == num_microbatches

        if parallel_state.get_pipeline_model_parallel_rank() == 2:
            _write_json(
                Path(record_dir) / "stage2_grads.json",
                {"observed_backward_grads": observed_backward_grads},
            )
        dist.barrier()
    finally:
        if scheduler is not None and scheduler.comm_dependency_controller is not None:
            scheduler.comm_dependency_controller.close()
        pp_scheduler_mod._CDC_PP_SCHEDULER = None
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        destroy_num_microbatches_calculator()
        global_vars.destroy_global_vars()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_deferred_recv_channel_chaining_preserves_microbatch_gradient_order(
    tmp_path: Path,
) -> None:
    n = 9
    order = {
        "version": 1,
        "compute": {
            "stage_0": [f"F_{m}_0" for m in range(n)] + [f"B_{m}_0" for m in range(n)],
            "stage_1": [f"F_{m}_1" for m in range(n)] + [f"B_{m}_1" for m in range(n)],
            "stage_2": (
                [f"F_{m}_2" for m in range(8)]
                + ["B_0_2", "B_1_2", "F_8_2"]
                + [f"B_{m}_2" for m in range(2, n)]
            ),
            "stage_3": (
                ["F_0_3", "B_0_3", "F_1_3", "B_1_3"]
                + [f"F_{m}_3" for m in range(2, n)]
                + [f"B_{m}_3" for m in range(2, n)]
            ),
        },
        "comm": {
            "F_0_1": [f"Comm_F_{m}_0_1" for m in range(n)],
            "B_1_0": [f"Comm_B_{m}_1_0" for m in range(n)],
            "F_1_2": [f"Comm_F_{m}_1_2" for m in range(n)],
            "B_2_1": [f"Comm_B_{m}_2_1" for m in range(n)],
            "F_2_3": [f"Comm_F_{m}_2_3" for m in range(n)],
            "B_3_2": [f"Comm_B_{m}_3_2" for m in range(n)],
        },
    }
    deps = {
        "edge_count": 1,
        "edges": [
            {
                "from_op": "Comm_F_8_1_2",
                "to_op": "Comm_B_0_3_2",
                "directed_link": "dcdir_1_2",
                "reason": "test_deferred_recv_chaining",
            }
        ],
    }
    order_path = _write_json(tmp_path / "order_pp4_n9.json", order)
    deps_path = _write_json(tmp_path / "deps_pp4_n9.json", deps)
    record_dir = tmp_path / "records_pp4_n9"
    port = _find_free_port()

    _spawn_with_timeout(
        _deferred_recv_chaining_worker,
        args=(4, port, str(order_path), str(deps_path), str(record_dir), n),
        nprocs=4,
        timeout_s=45.0,
    )

    grads = json.loads((record_dir / "stage2_grads.json").read_text(encoding="utf-8"))[
        "observed_backward_grads"
    ]
    assert [g["microbatch"] for g in grads] == list(range(n))
    assert [g["grad_min"] for g in grads] == [float(m + 1) for m in range(n)]
    assert [g["grad_max"] for g in grads] == [float(m + 1) for m in range(n)]

"""CPU-only tests for early-notify chunked sends and heterogeneous per-channel delays."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.pipeline_parallel.cdc_scheduler import comm_dependency, pp_scheduler as pp_scheduler_mod
from megatron.core.pipeline_parallel.cdc_scheduler.comm_dependency import (
    CommDependencyController,
    _ChunkedWork,
    _DelayedWork,
)
from megatron.core.pipeline_parallel.cdc_scheduler.custom_schedule import (
    CommOpId,
    load_custom_schedule,
)
from megatron.core.pipeline_parallel.cdc_scheduler.delay_config import (
    load_custom_link_delay_config,
)
from megatron.core.pipeline_parallel.cdc_scheduler.pp_scheduler import get_cdc_pp_scheduler
from megatron.training import global_vars
from megatron.training.arguments import parse_args, validate_args


REPO_ROOT = Path(__file__).resolve().parents[1]
MEGATRON_ROOT = REPO_ROOT / "cross_DC_runtime"
FIXTURES_DIR = (
    MEGATRON_ROOT / "tests" / "unit_tests" / "pipeline_parallel" / "fixtures"
)
SCHEDULE_PP4_N4 = FIXTURES_DIR / "replay_order_pp4_n4.json"
DEPS_PP4_N4 = FIXTURES_DIR / "notification_deps_pp4_n4.json"


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_sample_link_delay_json(path: Path, *, ratio_f3: float = 0.25) -> Path:
    return _write_json(
        path,
        {
            "version": 1,
            "pp_size": 4,
            "stage2dc": [0, 1, 2, 2],
            "comm_bytes": 1024,
            "path_policy": "widest",
            "delay_backend": "host",
            "channels": {
                "F_0_1": {
                    "src_stage": 0,
                    "dst_stage": 1,
                    "src_dc": 0,
                    "dst_dc": 1,
                    "is_inter_dc": True,
                    "latency_ms": 5.0,
                    "bandwidth_gbps": 100.0,
                    "tx_ms": 25.0,
                    "directed_links": ["dcdir_0_1"],
                },
                "B_1_0": {
                    "src_stage": 1,
                    "dst_stage": 0,
                    "src_dc": 1,
                    "dst_dc": 0,
                    "is_inter_dc": True,
                    "latency_ms": 5.0,
                    "bandwidth_gbps": 100.0,
                    "tx_ms": 25.0,
                    "directed_links": ["dcdir_1_0"],
                },
                "F_1_2": {
                    "src_stage": 1,
                    "dst_stage": 2,
                    "src_dc": 1,
                    "dst_dc": 2,
                    "is_inter_dc": True,
                    "latency_ms": 5.0,
                    "bandwidth_gbps": 100.0,
                    "tx_ms": 40.0,
                    "directed_links": ["dcdir_1_2"],
                },
                "B_2_1": {
                    "src_stage": 2,
                    "dst_stage": 1,
                    "src_dc": 2,
                    "dst_dc": 1,
                    "is_inter_dc": True,
                    "latency_ms": 5.0,
                    "bandwidth_gbps": 100.0,
                    "tx_ms": 40.0,
                    "directed_links": ["dcdir_2_1"],
                },
                "F_2_3": {
                    "src_stage": 2,
                    "dst_stage": 3,
                    "src_dc": 2,
                    "dst_dc": 2,
                    "is_inter_dc": False,
                    "latency_ms": 0.0,
                    "bandwidth_gbps": None,
                    "tx_ms": 0.0,
                    "directed_links": [],
                },
                "B_3_2": {
                    "src_stage": 3,
                    "dst_stage": 2,
                    "src_dc": 2,
                    "dst_dc": 2,
                    "is_inter_dc": False,
                    "latency_ms": 0.0,
                    "bandwidth_gbps": None,
                    "tx_ms": 0.0,
                    "directed_links": [],
                },
            },
            "control_rtt_ms": {"1->3": 10.0},
            "early_notify_ratios": {"Comm_F_3_1_2": ratio_f3},
        },
    )


def test_link_delay_config_loader_and_cli_validation(tmp_path: Path) -> None:
    cfg_path = _make_sample_link_delay_json(tmp_path / "link_delay_config.json")
    spec = load_custom_link_delay_config(str(cfg_path), pp_size=4)
    assert spec.channel_delay_ms("F_0_1") == (5.0, 25.0)
    assert spec.channel_delay_ms("F_2_3") == (0.0, 0.0)
    assert spec.early_notify_ratio_for("Comm_F_3_1_2") == pytest.approx(0.25)

    # Rejection cases
    bad_ver = _write_json(tmp_path / "bad_ver.json", {"version": 2, "pp_size": 4, "channels": {}})
    with pytest.raises(ValueError, match="version"):
        load_custom_link_delay_config(str(bad_ver), pp_size=4)

    bad_pp = _write_json(tmp_path / "bad_pp.json", {"version": 1, "pp_size": 3, "channels": {}})
    with pytest.raises(ValueError, match="pp_size"):
        load_custom_link_delay_config(str(bad_pp), pp_size=4)

    bad_ratio = _write_json(
        tmp_path / "bad_ratio.json",
        {
            "version": 1,
            "pp_size": 4,
            "channels": {},
            "early_notify_ratios": {"Comm_F_0_0_1": 1.2},
        },
    )
    with pytest.raises(ValueError, match="early_notify_ratios"):
        load_custom_link_delay_config(str(bad_ratio), pp_size=4)

    # CLI flag validation
    def _parse(extra: List[str]):
        old_argv = sys.argv
        try:
            sys.argv = [
                "prog",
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
                "--pipeline-model-parallel-size",
                "4",
                *extra,
            ]
            args = parse_args(ignore_unknown_args=False)
            args.rank = 0
            args.world_size = 4
            return validate_args(args)
        finally:
            sys.argv = old_argv

    with pytest.raises(ValueError, match="custom-link-delay-config"):
        _parse(["--custom-link-delay-config", str(cfg_path)])

    with pytest.raises(ValueError, match="custom-early-notify-ratio"):
        _parse(["--custom-pipeline-schedule", str(SCHEDULE_PP4_N4), "--custom-early-notify-ratio", "1.5"])

    parsed = _parse(
        [
            "--custom-pipeline-schedule",
            str(SCHEDULE_PP4_N4),
            "--custom-link-delay-config",
            str(cfg_path),
            "--custom-delay-backend",
            "host",
            "--enable-early-notify",
            "--custom-early-notify-ratio",
            "0.3",
        ]
    )
    assert parsed.custom_link_delay_config == str(cfg_path)
    assert parsed.custom_delay_backend == "host"
    assert parsed.enable_early_notify is True
    assert parsed.custom_early_notify_ratio == pytest.approx(0.3)


class _DummyWork:
    def __init__(self) -> None:
        self.wait_calls = 0

    def wait(self) -> bool:
        self.wait_calls += 1
        return True

    def is_completed(self) -> bool:
        return True


def test_delayed_chunked_work_and_early_notify_controller(monkeypatch) -> None:
    # _DelayedWork honors monotonic deadline
    base = _DummyWork()
    delayed = _DelayedWork(base, 0.03)
    assert delayed.is_completed() is False
    t0 = time.monotonic()
    delayed.wait()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.025
    assert base.wait_calls == 1
    assert delayed.is_completed() is True

    # _ChunkedWork waits on head then tail
    h = _DummyWork()
    t = _DummyWork()
    chunked = _ChunkedWork(h, t)
    assert chunked.is_completed() is True
    chunked.wait()
    assert h.wait_calls == 1 and t.wait_calls == 1

    # Early-notify triggers Gloo send when head_work completes, while tail_work is still delayed
    spec = load_custom_schedule(
        str(SCHEDULE_PP4_N4),
        str(DEPS_PP4_N4),
        pp_size=4,
        num_microbatches=4,
    )
    sent_times: List[float] = []

    def fake_isend(payload, dst, group, tag):
        sent_times.append(time.monotonic())
        return _DummyWork()

    monkeypatch.setattr(comm_dependency.dist, "isend", fake_isend)
    controller = CommDependencyController(
        spec,
        pipeline_stage=1,
        control_group="gloo",
        pipeline_global_ranks=[0, 1, 2, 3],
        poll_work_completion=False,
    )
    trigger = CommOpId("F", 3, 1, 2)
    assert controller.has_active_remote_outgoing(trigger, forward_only=False) is True
    assert controller.early_notify_split_numel(trigger, 100, forward_only=False, ratio=0.25) == 25
    assert controller.early_notify_split_numel(CommOpId("F", 0, 1, 2), 100, forward_only=False, ratio=0.25) is None

    submit_t = time.monotonic()
    head_w = _DelayedWork(_DummyWork(), 0.015, deadline_monotonic=submit_t + 0.015)
    tail_w = _DelayedWork(_DummyWork(), 0.070, deadline_monotonic=submit_t + 0.070)
    full_w = _ChunkedWork(head_w, tail_w)

    controller.register_send(trigger, full_w, forward_only=False, notify_work=head_w)
    controller.finish_iteration()
    assert len(sent_times) == 1
    # Signal was dispatched well before tail_w's 70ms deadline!
    assert (sent_times[0] - submit_t) < 0.055
    full_w.wait()
    assert (time.monotonic() - submit_t) >= 0.065
    controller.close()


class _DeterministicStageModel(nn.Module):
    def __init__(self, hidden_size: int, stage_id: int, config: ModelParallelConfig) -> None:
        super().__init__()
        torch.manual_seed(100 + stage_id)
        self.config = config
        self.model_type = ModelType.encoder_or_decoder
        self.linear = nn.Linear(hidden_size, hidden_size, bias=True)
        self.input_tensor = None

    def set_input_tensor(self, input_tensor) -> None:
        if isinstance(input_tensor, list):
            self.input_tensor = input_tensor[0]
        else:
            self.input_tensor = input_tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = self.input_tensor if self.input_tensor is not None else x
        return self.linear(inp)


def _gloo_early_notify_worker(
    rank: int,
    port: int,
    link_delay_path: Optional[str],
    enable_early_notify: bool,
    trace_dir: Optional[str],
    out_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "4"
    os.environ["LOCAL_RANK"] = str(rank)
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    for p in (str(REPO_ROOT), str(MEGATRON_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    scheduler = None
    try:
        argv = [
            "prog",
            "--num-layers",
            "8",
            "--hidden-size",
            "16",
            "--num-attention-heads",
            "2",
            "--max-position-embeddings",
            "16",
            "--seq-length",
            "4",
            "--micro-batch-size",
            "2",
            "--global-batch-size",
            "8",
            "--train-iters",
            "1",
            "--lr",
            "0.001",
            "--distributed-backend",
            "gloo",
            "--no-align-grad-reduce",
            "--no-gradient-accumulation-fusion",
            "--no-async-tensor-model-parallel-allreduce",
            "--pipeline-model-parallel-size",
            "4",
            "--custom-pipeline-schedule",
            str(SCHEDULE_PP4_N4),
            "--custom-comm-dependency",
            str(DEPS_PP4_N4),
        ]
        if link_delay_path is not None:
            argv.extend(["--custom-link-delay-config", link_delay_path, "--custom-delay-backend", "host"])
        if enable_early_notify:
            argv.append("--enable-early-notify")
        if trace_dir is not None:
            argv.extend(["--custom-schedule-trace-dir", trace_dir])

        old_argv = sys.argv
        try:
            sys.argv = argv
            args = parse_args(ignore_unknown_args=False)
        finally:
            sys.argv = old_argv
        args.rank = rank
        args.world_size = 4
        args.curr_iteration = 0
        args = validate_args(args)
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
            world_size=4,
            timeout=timedelta(seconds=30),
        )
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            distributed_timeout_minutes=1,
        )

        scheduler = get_cdc_pp_scheduler()
        config = ModelParallelConfig(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=4,
            sequence_parallel=False,
            pipeline_dtype=torch.float32,
        )
        config.hidden_size = 16
        config.deallocate_pipeline_outputs = False
        model = _DeterministicStageModel(16, rank, config)

        def forward_step_func(data_iterator, stage_model):
            mb_idx = next(data_iterator)
            torch.manual_seed(500 + mb_idx)
            dummy_x = torch.randn(4, 2, 16, dtype=torch.float32, requires_grad=True)
            out = stage_model(dummy_x)

            def loss_func(output_tensor):
                loss = (output_tensor ** 2).mean()
                return loss, {"loss": loss.detach()}

            return out, loss_func

        losses = scheduler.forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=iter(range(4)),
            model=model,
            num_microbatches=4,
            seq_length=4,
            micro_batch_size=2,
            forward_only=False,
        )
        if scheduler.custom_schedule_trace is not None:
            scheduler.custom_schedule_trace.close()

        grad_norm = float(model.linear.weight.grad.norm().item())
        loss_vals = [float(item["loss"].item()) for item in losses] if rank == 3 else []
        _write_json(
            Path(out_dir) / f"result_rank_{rank}.json",
            {
                "grad_weight": model.linear.weight.grad.detach().tolist(),
                "grad_norm": grad_norm,
                "losses": loss_vals,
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


def test_gloo_pp4_early_notify_and_heterogeneous_delay_equivalence(tmp_path: Path) -> None:
    link_delay_path = _make_sample_link_delay_json(tmp_path / "link_delay_config.json", ratio_f3=0.25)

    # 1. Baseline unsplit run
    base_dir = tmp_path / "baseline"
    mp.spawn(
        _gloo_early_notify_worker,
        args=(_free_port(), None, False, None, str(base_dir)),
        nprocs=4,
        join=True,
    )

    # 2. Early-notify + heterogeneous host delay run
    en_dir = tmp_path / "early_notify"
    trace_dir = en_dir / "traces"
    mp.spawn(
        _gloo_early_notify_worker,
        args=(_free_port(), str(link_delay_path), True, str(trace_dir), str(en_dir)),
        nprocs=4,
        join=True,
    )

    # Numerical equivalence across all 4 stages & losses
    for r in range(4):
        b = json.loads((base_dir / f"result_rank_{r}.json").read_text(encoding="utf-8"))
        e = json.loads((en_dir / f"result_rank_{r}.json").read_text(encoding="utf-8"))
        assert torch.allclose(torch.tensor(b["grad_weight"]), torch.tensor(e["grad_weight"]), atol=1e-5)
        if r == 3:
            assert b["losses"] == pytest.approx(e["losses"], abs=1e-5)

    # Trace verification: Comm_F_3_1_2 segmented on sender (rank 1) & receiver (rank 2),
    # and early_notify=True on signal_send_start.
    rank1_events = [
        json.loads(line)
        for line in (trace_dir / "rank_1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rank2_events = [
        json.loads(line)
        for line in (trace_dir / "rank_2.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rank3_events = [
        json.loads(line)
        for line in (trace_dir / "rank_3.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    send_post_f3 = next(
        ev
        for ev in rank1_events
        if ev["event"] == "comm_post" and ev["operation"] == "Comm_F_3_1_2" and ev["comm_kind"] == "send"
    )
    assert send_post_f3["segmented"] is True
    assert send_post_f3["head_numel"] == 32  # 0.25 * (4*2*16 = 128)

    recv_post_f3 = next(
        ev
        for ev in rank2_events
        if ev["event"] == "comm_post" and ev["operation"] == "Comm_F_3_1_2" and ev["comm_kind"] == "recv"
    )
    assert recv_post_f3["segmented"] is True
    assert recv_post_f3["head_numel"] == 32

    sig_send = next(
        ev
        for ev in rank1_events
        if ev["event"] == "signal_send_start" and ev["trigger"] == "Comm_F_3_1_2"
    )
    assert sig_send["early_notify"] is True

    # Non-remote-trigger op Comm_F_0_1_2 must NOT be segmented
    send_post_f0 = next(
        ev
        for ev in rank1_events
        if ev["event"] == "comm_post" and ev["operation"] == "Comm_F_0_1_2" and ev["comm_kind"] == "send"
    )
    assert send_post_f0["segmented"] is False

    # Verify target_submit on rank 3 happened after signal_recv
    sig_recv_idx = next(
        idx
        for idx, ev in enumerate(rank3_events)
        if ev["event"] == "signal_recv" and ev["trigger"] == "Comm_F_3_1_2"
    )
    target_submit_idx = next(
        idx
        for idx, ev in enumerate(rank3_events)
        if ev["event"] == "target_submit" and ev["operation"] == "Comm_B_0_3_2"
    )
    assert sig_recv_idx < target_submit_idx

    # Heterogeneous channel delay check: slow F_0_1 (tx=25ms + lat=5ms) vs fast intra-DC F_2_3 (0ms)
    f01_post = next(
        ev["timestamp_ns"]
        for ev in rank1_events
        if ev["event"] == "comm_post" and ev["operation"] == "Comm_F_0_0_1" and ev["comm_kind"] == "recv"
    )
    f01_end = next(
        ev["timestamp_ns"]
        for ev in rank1_events
        if ev["event"] == "comm_wait_end" and ev["operation"] == "Comm_F_0_0_1" and ev["comm_kind"] == "recv"
    )
    assert (f01_end - f01_post) / 1e6 >= 20.0

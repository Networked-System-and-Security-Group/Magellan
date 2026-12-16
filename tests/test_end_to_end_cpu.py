"""Full CPU-only end-to-end acceptance test: Solver -> Bridge -> Megatron Gloo."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


REPO_ROOT = Path(__file__).resolve().parents[1]
MEGATRON_ROOT = REPO_ROOT / "cross_DC_runtime"
for _path in (str(REPO_ROOT), str(MEGATRON_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from bridge import export_schedule
from megatron.core import ModelParallelConfig, parallel_state
from megatron.core.enums import ModelType
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.pipeline_parallel.cdc_scheduler import (
    pp_scheduler as pp_scheduler_mod,
)
from megatron.core.pipeline_parallel.cdc_scheduler.pp_scheduler import (
    get_cdc_pp_scheduler,
)
from megatron.training import arguments as megatron_args
from megatron.training import global_vars


DEMO_TOPOLOGY_TXT = (
    REPO_ROOT
    / "magellan_solver"
    / "topologies"
    / "demo"
    / "RAND_N4_E3_demo"
    / "topo_0000"
    / "bw_300Gbps_lat_0.01s"
    / "topology.txt"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ToyEndToEndModel(torch.nn.Module):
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


def _e2e_worker(
    rank: int,
    world_size: int,
    port: int,
    order_path: str,
    dep_path: str,
    recompute_path: str,
    trace_dir: str,
    record_dir: str,
    num_microbatches: int,
    total_layers: int,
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
    num_stage_layers = total_layers // world_size

    cli_args = [
        "--num-layers",
        str(total_layers),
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
        str(num_microbatches * micro_batch_size),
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
        dep_path,
        "--custom-recompute-config",
        recompute_path,
        "--custom-schedule-trace-dir",
        trace_dir,
    ]

    scheduler = None
    try:
        with patch.dict(
            os.environ,
            {
                "RANK": str(rank),
                "WORLD_SIZE": str(world_size),
                "LOCAL_RANK": str(rank),
            },
            clear=False,
        ):
            with patch.object(sys, "argv", ["pytest-e2e", *cli_args]):
                args = megatron_args.parse_args()
        args = megatron_args.validate_args(args)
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

        observed_forwards: List[Dict[str, Any]] = []
        model = _ToyEndToEndModel(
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

        rec_path = Path(record_dir) / f"observed_rank_{rank}.json"
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(
            json.dumps({"observed_forwards": observed_forwards}, indent=2),
            encoding="utf-8",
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


def test_end_to_end_solver_to_bridge_to_megatron_gloo_cpu(tmp_path: Path) -> None:
    solver_out = tmp_path / "solver_out"
    bridge_out = tmp_path / "bridge_out"
    trace_dir = tmp_path / "trace_out"
    record_dir = tmp_path / "record_out"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    # 1. Run MAGELLAN solver on CPU
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "magellan_solver.placement.search",
            "--topology-txt",
            str(DEMO_TOPOLOGY_TXT),
            "--stages",
            "4",
            "--microbatches",
            "4",
            "--comm-bytes",
            "75000000",
            "--mem",
            "2",
            "--time-limit",
            "30",
            "--t-fwd-s",
            "0.01",
            "--dc-stage-capacities",
            "1,1,1,1",
            "--k",
            "1",
            "--no-render-html",
            "--out-dir",
            str(solver_out),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Solver failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Run Bridge to export Megatron-consumable inputs
    total_layers = 16
    manifest = export_schedule(
        search_dir=solver_out,
        out_dir=bridge_out,
        total_layers=total_layers,
        recompute_mode="auto",
    )
    assert manifest["pp_size"] == 4
    assert manifest["num_microbatches"] == 4

    order_path = bridge_out / "replay.order.json"
    dep_path = bridge_out / "comm_dependency.json"
    recompute_path = bridge_out / "recompute_config.json"

    bridged_order = json.loads(order_path.read_text(encoding="utf-8"))
    bridged_deps = json.loads(dep_path.read_text(encoding="utf-8"))
    bridged_recompute = json.loads(recompute_path.read_text(encoding="utf-8"))

    # 3. Execute bridged schedule & recompute config in 4-process CPU/Gloo Megatron runtime
    port = _find_free_port()
    ctx = mp.spawn(
        _e2e_worker,
        args=(
            4,
            port,
            str(order_path),
            str(dep_path),
            str(recompute_path),
            str(trace_dir),
            str(record_dir),
            4,
            total_layers,
        ),
        nprocs=4,
        join=False,
    )
    deadline = time.monotonic() + 45.0
    while not ctx.join(timeout=0.5):
        if time.monotonic() >= deadline:
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            raise TimeoutError("End-to-end Gloo simulation timed out after 45s")

    # 4. Verify exact compute order, dependency execution, and recomputation controls
    total_target_submits = 0
    for stage in range(4):
        events = [
            json.loads(line)
            for line in (trace_dir / f"rank_{stage}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        compute_starts = [e for e in events if e["event"] == "compute_start"]
        assert [e["operation"] for e in compute_starts] == bridged_order["compute"][f"stage_{stage}"]

        stage_cfg = bridged_recompute["stages"][f"stage_{stage}"]
        observed = json.loads((record_dir / f"observed_rank_{stage}.json").read_text())["observed_forwards"]

        if stage_cfg["r_save"] >= 1.0:
            assert all(not e["recompute"] for e in compute_starts)
            assert all(o["checkpoint_activations_microbatch"] is False for o in observed)
            assert all(o["recompute_granularity"] is None for o in observed)
        else:
            expected_num_layers = stage_cfg["recompute_num_layers"]
            if expected_num_layers > 0:
                assert all(e["recompute"] for e in compute_starts)
                assert all(o["checkpoint_activations_microbatch"] is True for o in observed)
                assert all(o["recompute_granularity"] == stage_cfg["recompute_granularity"] for o in observed)
                assert all(o["recompute_num_layers"] == expected_num_layers for o in observed)
            else:
                ckpt_mbs = set(stage_cfg["checkpoint_microbatches"])
                for e in compute_starts:
                    assert e["recompute"] is (e["microbatch"] in ckpt_mbs)

        total_target_submits += sum(1 for e in events if e["event"] == "target_submit")

    # Every stage issues 3 forward/backward sends across adjacent channels (6 channels * 4 mbs = 24)
    assert total_target_submits == 24
    # If remote dependencies exist in bridged comm_dependency.json, verify signals fired
    remote_edge_count = sum(
        1
        for edge in bridged_deps["edges"]
        if int(edge["from_op"].split("_")[3]) != int(edge["to_op"].split("_")[3])
    )
    if remote_edge_count > 0:
        signal_recvs = sum(
            1
            for stage in range(4)
            for line in (trace_dir / f"rank_{stage}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["event"] == "signal_recv"
        )
        assert signal_recvs >= remote_edge_count

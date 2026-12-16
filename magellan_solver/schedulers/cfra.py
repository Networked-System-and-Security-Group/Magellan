#!/usr/bin/env python3
"""Contention-free pipeline runner with rate allocation (Step1/2/3/4).

This script is a Solver-side variant inspired by:
- magellan_solver/Methods/link-no-contention-related/three_step_fixed_rate_pipeline.py

Key differences:
- Memory semantics are replaced everywhere (Step1/2/3/4) with GB inputs + normalization:
  - Inputs (GB, floats): --mem, --per-microbatch-act-mem, --per-stage-para-mem
    - Normalize by per_microbatch_act_mem_gb so that per-microbatch activation == 1.0 unit.
    - Quantize normalized values to 0.001 and discretize with mem_scale=1000.
  - Static parameter memory (para) is always occupied per stage.
  - Activation memory demand per microbatch is (act_norm * r_save) during
    [end(F), start(B)+eps) (strict peak semantics).
- Step1 solves with optimize_r_save=on (r_save is a decision variable) and replays.
- Path policy is fixed to widest.
- Step2 heuristic is implemented in this file (do not call the old script),
  and its memory feasibility check uses the same new memory semantics.
- Step3 fixed-rate CP-SAT defaults optimize_r_save=on.
- Step4 rate boost is enabled by default.

Outputs:
  magellan_solver/Solver/result/<tag>/{
    step1_baseline/, step2_heuristic/, step3_fixed_rate/, step4_rate_boost/
  }

"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
import contextlib
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@contextlib.contextmanager
def _suppress_stdio():
    with open(os.devnull, "w", encoding="utf-8") as dn:
        with redirect_stdout(dn), redirect_stderr(dn):
            yield


# Ensure repo root importable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


try:
    from ortools.sat.python import cp_model
except Exception as e:  # pragma: no cover
    raise RuntimeError("ortools is required: pip install ortools") from e

from magellan_solver.core.pipeline_model import (
    CP_SAT_SCALE,
    MEM_EPS_TICKS,
    R_SAVE_SCALE,
    Instance,
    OpId,
    PhysicalTopology,
    ScheduledOp,
    build_ops_and_deps,
    write_visual_log,
    _load_physical_topology,
)

from magellan_solver.core.cp_sat_replay import (
    _build_order_from_schedule,
    _read_json,
    _replay_on_simulator,
)

from magellan_solver.core.visualizer import parse_log_file, visualize_log


# ------------------------- small utils -------------------------

def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _round_0p1(x: float) -> float:
    return round(float(x) + 1e-12, 1)


def _format_rate_suffix_gbps(rate_gbps: float) -> str:
    return f"{float(rate_gbps):.1f}Gbps"


def _decorate_visual_log_with_rate_suffix(
    *,
    in_log: Path,
    out_log: Path,
    comm_rate_gbps_by_name: Dict[str, float],
) -> None:
    def fmt(rate_gbps: float) -> str:
        return f"{float(rate_gbps):.1f}Gbps"

    out_lines: List[str] = []
    for raw in in_log.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            out_lines.append(line)
            continue
        evt, name, ts = parts[0], parts[1], parts[2]

        rate = 0.0
        if evt.startswith("COMM_"):
            base = str(name).split("__", 1)[0]
            rate = float(comm_rate_gbps_by_name.get(str(base), 0.0))

        decorated = f"{name}__{fmt(rate)}"
        out_lines.append(" ".join([evt, decorated, ts] + parts[3:]))

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _build_pair_paths_widest(
    *,
    topo: Any,
    stage2dc: Sequence[int],
    stages: int,
) -> Dict[Tuple[int, int], List[int]]:
    """Build stage-pair routing paths as lists of DC-node ids.

    The simulator expects pair_paths[(src_stage,dst_stage)] = [dc0, dc1, ...].
    """

    out: Dict[Tuple[int, int], List[int]] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            dc_src = int(stage2dc[int(src)])
            dc_dst = int(stage2dc[int(dst)])
            if dc_src == dc_dst:
                out[(int(src), int(dst))] = [int(dc_src)]
                continue
            try:
                path = topo.get_path_by_policy(int(dc_src), int(dc_dst), policy="widest")
            except Exception:
                path = None
            if not path:
                out[(int(src), int(dst))] = []
            else:
                out[(int(src), int(dst))] = list(map(int, list(path)))
    return out


def _stage2dc_dict_to_list(stage2dc: Dict[int, int], *, stages: int) -> List[int]:
    if not isinstance(stage2dc, dict):
        raise TypeError("stage2dc must be a dict {stage:int -> dc:int}")
    out: List[int] = []
    expected = list(range(int(stages)))
    keys = sorted([int(k) for k in stage2dc.keys()])
    if keys != expected:
        raise ValueError(f"stage2dc keys must be exactly {expected}, got {keys}")
    for s in expected:
        out.append(int(stage2dc[int(s)]))
    return list(map(int, out))


# ------------------------- memory normalization -------------------------

@dataclass(frozen=True)
class MemModel:
    # Normalized units (per-microbatch activation == 1.0).
    per_stage_para_mem_gb: float
    per_microbatch_act_mem_gb: float
    mem_caps_gb: List[float]

    # Quantized normalized values (precision = 1/mem_scale).
    para_norm: float
    act_norm: float
    caps_norm: List[float]

    # Discretized ints in (1/mem_scale) units.
    mem_scale: int
    para_int: int
    act_int: int
    caps_int: List[int]


def _build_mem_model(
    *,
    stages: int,
    mem_caps_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
) -> MemModel:
    if float(per_microbatch_act_mem_gb) <= 0.0:
        raise ValueError("--per-microbatch-act-mem must be positive (GB)")
    if float(per_stage_para_mem_gb) < 0.0:
        raise ValueError("--per-stage-para-mem must be >= 0 (GB)")

    caps = list(map(float, list(mem_caps_gb)))
    if len(caps) == 1:
        caps = [float(caps[0]) for _ in range(int(stages))]
    if len(caps) != int(stages):
        raise ValueError("--mem must provide 1 value or exactly --stages values")
    for x in caps:
        if float(x) <= 0.0:
            raise ValueError("--mem values must be positive (GB)")

    # Use higher precision so small param/act ratios don't quantize to 0.
    mem_scale = 1000  # 0.001

    act_int = int(mem_scale)  # act_norm == 1.0
    para_int = int(round((float(per_stage_para_mem_gb) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))

    act_norm = float(act_int) / float(mem_scale)
    para_norm = float(para_int) / float(mem_scale)

    caps_norm: List[float] = []
    caps_int: List[int] = []
    for c in caps:
        ci = int(round((float(c) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))
        caps_int.append(int(ci))
        caps_norm.append(float(ci) / float(mem_scale))

    # quick infeasibility check: para alone exceeds cap.
    for s in range(int(stages)):
        if int(para_int) > int(caps_int[int(s)]):
            raise ValueError(
                "infeasible memory: per_stage_para_mem exceeds --mem after normalization by per_microbatch_act_mem "
                f"(stage={s}, para={para_norm:.3f}, cap={caps_norm[int(s)]:.3f})"
            )

    return MemModel(
        per_stage_para_mem_gb=float(per_stage_para_mem_gb),
        per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
        mem_caps_gb=list(map(float, caps)),
        para_norm=float(para_norm),
        act_norm=float(act_norm),
        caps_norm=list(map(float, caps_norm)),
        mem_scale=int(mem_scale),
        para_int=int(para_int),
        act_int=int(act_int),
        caps_int=list(map(int, caps_int)),
    )


def _write_topology_txt_from_physical(path: str, phy: Any) -> None:
    """Materialize a topology.txt (undirected) from a PhysicalTopology.

    The downstream loader builds a bidirectional Topology from undirected `link u v ...` lines.
    """

    bw_by_rid = dict(getattr(phy, "link_bandwidth_bps"))
    delay_by_rid = dict(getattr(phy, "link_delay_s"))
    undirected: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for rid, bw in bw_by_rid.items():
        s = str(rid)
        if not s.startswith("dcdir_"):
            continue
        try:
            _p, a, b = s.split("_", 2)
            u = int(a)
            v = int(b)
        except Exception:
            continue
        key = (min(u, v), max(u, v))
        if key in undirected:
            continue
        rid_uv = f"dcdir_{key[0]}_{key[1]}"
        rid_vu = f"dcdir_{key[1]}_{key[0]}"
        bw0 = float(bw_by_rid.get(rid_uv, bw_by_rid.get(rid_vu, bw)))
        d0 = float(delay_by_rid.get(rid_uv, delay_by_rid.get(rid_vu, 0.0)))
        undirected[key] = (float(bw0), float(d0))

    lines = ["seed: 0"]
    for (u, v), (bw0, d0) in sorted(undirected.items()):
        bw_int = int(round(float(bw0)))
        lines.append(f"link {int(u)} {int(v)} bandwidth={bw_int} delay={float(d0)}")
    with open(str(path), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _run_pipeline(
    *,
    topo_folder: Path,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_model: MemModel,
    seed: int,
    workers: int,
    step1_time_limit: float,
    step3_time_limit: float,
    step3_optimize_r_save: bool,
    step3_r_save: Sequence[float],
    step3_enable_replay: bool,
    max_iters_per_stage: int,
    max_total_iters: int,
    enable_step4: bool,
    out_root: Path,
    tag: str,
    replay_rate_mode: str = "fixed",
) -> Dict[str, Any]:
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    step1_root = out_root / "step1_baseline"
    step2_root = out_root / "step2_heuristic"
    step3_root = out_root / "step3_fixed_rate"

    step1_root.mkdir(parents=True, exist_ok=True)
    step2_root.mkdir(parents=True, exist_ok=True)
    step3_root.mkdir(parents=True, exist_ok=True)

    # Step1: contention-free CP-SAT (optimize r_save) + replay
    t0 = time.perf_counter()
    sched_units, ms_units, r_save_scaled = _baseline_cp_sat_solve_with_mem(
        topo_folder=topo_folder,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_bytes=float(comm_bytes),
        t_fwd_s=float(t_fwd_s),
        time_limit_s=float(step1_time_limit),
        seed=int(seed),
        workers=int(workers),
        mem=mem_model,
    )
    t1 = time.perf_counter()

    _write_json(
        step1_root / "debug.sat_solution.json",
        {
            "phase": "step1_baseline",
            "makespan_units": float(ms_units),
            "makespan_s": float(ms_units) * float(t_fwd_s),
            "t_fwd_s": float(t_fwd_s),
            "solver": {"wall_time_s": float(t1 - t0)},
            "r_save_scaled": list(map(int, r_save_scaled)),
            "r_save": [float(v) / float(R_SAVE_SCALE) for v in r_save_scaled],
            "mem_model": {
                "unit": "GB",
                "normalize_by_per_microbatch_act_mem_gb": float(mem_model.per_microbatch_act_mem_gb),
                "per_stage_para_mem_gb": float(mem_model.per_stage_para_mem_gb),
                "per_microbatch_act_mem_gb": float(mem_model.per_microbatch_act_mem_gb),
                "mem_caps_gb": list(map(float, mem_model.mem_caps_gb)),
                "para_norm": float(mem_model.para_norm),
                "act_norm": float(mem_model.act_norm),
                "caps_norm": list(map(float, mem_model.caps_norm)),
                "precision": float(1.0) / float(mem_model.mem_scale),
                "para_mem_norm": float(mem_model.para_norm),
                "mem_limit_norm": list(map(float, mem_model.caps_norm)),
            },
        },
    )

    # Persist schedule + sat log.
    _write_json(step1_root / "schedule.units.json", [{"op": x.op.name, "start": x.start, "end": x.end} for x in sched_units])
    sched_s = [ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s)) for o in sched_units]
    write_visual_log(str(step1_root / "sat.visual.log"), list(sched_s))

    try:
        with _suppress_stdio():
            visualize_log(str(step1_root / "sat.visual.log"), str(step1_root / "sat.pipeline.html"))
    except Exception:
        pass

    # Step1: order spec + replay log.
    order_out = _build_order_from_schedule(sched_units, stages=int(stages), microbatches=int(microbatches), comm_split_k=1)
    _write_json(step1_root / "replay.order.json", order_out)

    _write_json(step1_root / "debug.comm_overrides.input.meta.json", {"comm_bytes": float(comm_bytes), "t_fwd_s": float(t_fwd_s)})

    # Replay on simulator using the derived order.
    from magellan_solver.core.cp_sat_replay import _read_topology_txt

    topo = _read_topology_txt(str(topo_folder / "topology.txt"))
    stage2dc = _read_stage2dc_from_placement(topo_folder / "placement.txt")[: int(stages)]
    physical = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy="widest")
    pair_paths: Dict[Tuple[int, int], List[int]] = _build_pair_paths_widest(
        topo=topo,
        stage2dc=stage2dc,
        stages=int(stages),
    )

    t0_replay = time.perf_counter()
    with _suppress_stdio():
        replay_ms = float(
            _replay_on_simulator(
            topo,
            stage2dc=list(map(int, list(stage2dc))),
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd_s=float(t_fwd_s),
            r_save_scaled=list(map(int, list(r_save_scaled))),
            ls=None,
            total_layers=None,
            comm_bytes=float(comm_bytes),
            pair_paths=dict(pair_paths),
            sat_schedule=list(sched_units),
            out_visual_log=str(step1_root / "replay.simulator.visual.log"),
            order_override=dict(order_out),
            include_delay_ops=True,
            enable_notifications=False,
            validate_complete=True,
            enforce_compute_order_deps=True,
            use_compute_order_as_priority=True,
            delay_time_s_by_pair=None,
            path_policy="widest",
            comm_split_k=1,
            )
        )
    t1_replay = time.perf_counter()
    try:
        dbg = _read_json(step1_root / "debug.sat_solution.json")
        if isinstance(dbg, dict):
            dbg["replay_makespan_s"] = float(replay_ms)
            dbg["replay_wall_time_s"] = float(t1_replay - t0_replay)
            _write_json(step1_root / "debug.sat_solution.json", dbg)
    except Exception:
        pass

    # Step2: heuristic + rate file
    rate_file, rate_file_adjusted = _run_step2_heuristic_new(
        exp_dir=step1_root,
        topo_folder=topo_folder,
        out_dir=step2_root,
        rate_file_out=(step2_root / "comm_rates.txt"),
        max_iters_per_stage=int(max_iters_per_stage),
        max_total_iters=int(max_total_iters),
        mem=mem_model,
        r_save_scaled=r_save_scaled,
    )
    rate_file_for_step3 = rate_file_adjusted if rate_file_adjusted is not None and rate_file_adjusted.exists() else rate_file

    # Step3: fixed-rate CP-SAT
    order_json = step2_root / "replay.order.auto.json"
    _fixed_rate_cp_sat_solve_with_mem(
        topo_folder=topo_folder,
        stages=int(stages),
        microbatches=int(microbatches),
        mem=mem_model,
        t_fwd_s=float(t_fwd_s),
        rate_file=Path(rate_file_for_step3),
        out_dir=step3_root,
        time_limit_s=float(step3_time_limit),
        seed=int(seed),
        workers=int(workers),
        optimize_r_save=bool(step3_optimize_r_save),
        r_save_fixed=(None if bool(step3_optimize_r_save) else _normalize_r_save_fixed(step3_r_save, stages=int(stages))),
        order_json=(order_json if order_json.exists() else None),
        enable_replay=bool(step3_enable_replay),
        enable_step4=bool(enable_step4),
        replay_rate_mode=str(replay_rate_mode),
    )

    # Try to extract Step3/Step4 makespan from their debug payloads if present.
    step3_makespan_s: Optional[float] = None
    step4_makespan_s: Optional[float] = None
    try:
        debug_payload = _read_json(step3_root / "debug.sat_solution.json")
        if debug_payload.get("makespan_s") is not None:
            step3_makespan_s = float(debug_payload.get("makespan_s"))
        elif debug_payload.get("makespan_units") is not None:
            step3_makespan_s = float(debug_payload.get("makespan_units")) * float(t_fwd_s)
    except Exception:
        step3_makespan_s = None

    step4_root = step3_root.parent / "step4_rate_boost"
    if bool(enable_step4) and step4_root.exists():
        try:
            debug_payload4 = _read_json(step4_root / "debug.sat_solution.json")
            if debug_payload4.get("makespan_s") is not None:
                step4_makespan_s = float(debug_payload4.get("makespan_s"))
            elif debug_payload4.get("makespan_units") is not None:
                step4_makespan_s = float(debug_payload4.get("makespan_units")) * float(t_fwd_s)
        except Exception:
            step4_makespan_s = None

    meta = {
        "out_dir": str(out_root),
        "tag": str(tag),
        "topo_folder": str(topo_folder),
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_model.mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(mem_model.per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(mem_model.per_stage_para_mem_gb),
        "memory_normalization": {
            "unit": "GB",
            "normalize_by_per_microbatch_act_mem_gb": float(mem_model.per_microbatch_act_mem_gb),
            "per_microbatch_act_mem_norm": float(1.0),
            "per_stage_para_mem_norm": float(mem_model.para_norm),
            "para_mem_norm": float(mem_model.para_norm),
            "mem_limit_norm": list(map(float, mem_model.caps_norm)),
            "precision": float(1.0) / float(mem_model.mem_scale),
        },
        "para_mem_norm": float(mem_model.para_norm),
        "mem_limit_norm": list(map(float, mem_model.caps_norm)),
        "step1": {
            "out_dir": os.path.relpath(str(step1_root), str(out_root)),
            "makespan_units": float(ms_units),
            "makespan_s": float(ms_units) * float(t_fwd_s),
        },
        "step2": {
            "out_dir": os.path.relpath(str(step2_root), str(out_root)),
            "rate_file": os.path.relpath(str(rate_file), str(out_root)),
            "rate_file_adjusted": (None if rate_file_for_step3 == rate_file else os.path.relpath(str(rate_file_for_step3), str(out_root))),
        },
        "step3": {
            "out_dir": os.path.relpath(str(step3_root), str(out_root)),
            "makespan_s": (None if step3_makespan_s is None else float(step3_makespan_s)),
            "enable_step4": bool(enable_step4),
        },
        "step4": (
            None
            if not bool(enable_step4)
            else {
                "out_dir": os.path.relpath(str(step4_root), str(out_root)),
                "makespan_s": (None if step4_makespan_s is None else float(step4_makespan_s)),
            }
        ),
        "files": {
            "pipeline_meta": "pipeline.meta.json",
            "summary": "summary.json",
        },
    }

    _write_json(
        out_root / "pipeline.meta.json",
        {
            "topo_folder": str(topo_folder),
            "stages": int(stages),
            "microbatches": int(microbatches),
            "comm_bytes": float(comm_bytes),
            "t_fwd_s": float(t_fwd_s),
            "mem_gb": list(map(float, mem_model.mem_caps_gb)),
            "per_microbatch_act_mem_gb": float(mem_model.per_microbatch_act_mem_gb),
            "per_stage_para_mem_gb": float(mem_model.per_stage_para_mem_gb),
            "tag": str(tag),
            "para_mem_norm": float(mem_model.para_norm),
            "mem_limit_norm": list(map(float, mem_model.caps_norm)),
        },
    )
    _write_json(out_root / "summary.json", dict(meta))

    return dict(meta)


def run_contention_free_with_rate_allocation(
    *,
    physical_topology: PhysicalTopology,
    stage2dc: Dict[int, int],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    seed: int = 0,
    workers: int = 8,
    step1_time_limit_s: float = 60.0,
    step3_time_limit_s: float = 60.0,
    step3_optimize_r_save: bool = True,
    step3_r_save: Optional[Sequence[float]] = None,
    step3_enable_replay: bool = False,
    max_iters_per_stage: int = 200,
    max_total_iters: int = 2000,
    enable_step4: bool = True,
    out_dir: Optional[str] = None,
    out_root: str = os.path.join(_REPO_ROOT, "magellan_solver", "outputs", "cfra"),
    experiment_folder: str = "rate_alloc",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full Step1/2/3/4 pipeline in-process.

    - topology is provided as a precomputed PhysicalTopology
    - placement is provided as a contiguous dict {stage -> dc}
    - outputs default under: <out_root>/<experiment_folder>/<run_id>/
    """

    stage2dc_list = _stage2dc_dict_to_list(dict(stage2dc), stages=int(stages))
    caps_gb = list(map(float, list(mem_gb)))
    if len(caps_gb) == 1:
        caps_gb = [float(caps_gb[0]) for _ in range(int(stages))]

    mem_model = _build_mem_model(
        stages=int(stages),
        mem_caps_gb=list(map(float, list(caps_gb))),
        per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
        per_stage_para_mem_gb=float(per_stage_para_mem_gb),
    )

    if out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uniq = int(time.time() * 1_000_000) % 1_000_000
        rid = run_id or f"run_{ts}_S{int(stages)}_N{int(microbatches)}_seed{int(seed)}_{uniq:06d}"
        out_dir = os.path.join(str(out_root), str(experiment_folder), str(rid))
    out_root_path = Path(str(out_dir)).resolve()
    out_root_path.mkdir(parents=True, exist_ok=True)

    inputs_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "api": "run_contention_free_with_rate_allocation",
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "seed": int(seed),
        "workers": int(workers),
        "step1_time_limit_s": float(step1_time_limit_s),
        "step3_time_limit_s": float(step3_time_limit_s),
        "step3_optimize_r_save": bool(step3_optimize_r_save),
        "step3_r_save": (None if step3_r_save is None else list(map(float, list(step3_r_save)))),
        "step3_enable_replay": bool(step3_enable_replay),
        "max_iters_per_stage": int(max_iters_per_stage),
        "max_total_iters": int(max_total_iters),
        "enable_step4": bool(enable_step4),
        "stage2dc": list(map(int, stage2dc_list)),
    }
    _write_json(out_root_path / "inputs.json", dict(inputs_payload))

    tag = str(run_id) if run_id is not None else str(out_root_path.name)

    # Keep behavior identical to the CLI runner by delegating to the existing folder-based implementation.
    # We materialize an ephemeral topo folder (topology.txt + placement.txt) from the provided PhysicalTopology
    # and stage2dc mapping.
    with tempfile.TemporaryDirectory(prefix="cfr_rate_alloc_api_") as td:
        topo_folder = Path(td)
        _write_topology_txt_from_physical(str(topo_folder / "topology.txt"), physical_topology)
        (topo_folder / "placement.txt").write_text(f"stage2dc: {list(map(int, stage2dc_list))}\n", encoding="utf-8")

        return _run_pipeline(
            topo_folder=Path(topo_folder),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_bytes=float(comm_bytes),
            t_fwd_s=float(t_fwd_s),
            mem_model=mem_model,
            seed=int(seed),
            workers=int(workers),
            step1_time_limit=float(step1_time_limit_s),
            step3_time_limit=float(step3_time_limit_s),
            step3_optimize_r_save=bool(step3_optimize_r_save),
            step3_r_save=(list(map(float, list(step3_r_save))) if step3_r_save is not None else [1.0]),
            step3_enable_replay=bool(step3_enable_replay),
            max_iters_per_stage=int(max_iters_per_stage),
            max_total_iters=int(max_total_iters),
            enable_step4=bool(enable_step4),
            out_root=Path(out_root_path),
            tag=str(tag),
            replay_rate_mode="fixed",
        )


# ------------------------- step1 solver (contention-free) -------------------------

_COMM_RE = re.compile(r"^Comm_([FB])_(\d+)_(\d+)_(\d+)(?:__.*)?$")


def _read_stage2dc_from_placement(placement_path: Path) -> List[int]:
    raw = placement_path.read_text(encoding="utf-8").strip()
    if "stage2dc" not in raw:
        raise ValueError(f"invalid placement.txt (missing stage2dc): {placement_path}")
    _k, _v = raw.split(":", 1)
    arr = json.loads(_v.strip())
    return [int(x) for x in arr]


def _parse_comm_name_to_stagepair(op_name: str) -> Optional[Tuple[int, int]]:
    m = _COMM_RE.match(str(op_name))
    if not m:
        return None
    src = int(m.group(3))
    dst = int(m.group(4))
    return int(src), int(dst)


def _compute_link_overlaps(intervals: List[Tuple[float, float, str]]) -> List[Dict[str, Any]]:
    xs = sorted([(float(st), float(en), str(name)) for st, en, name in intervals], key=lambda t: (t[0], t[1], t[2]))
    out: List[Dict[str, Any]] = []
    for i in range(len(xs)):
        st_i, en_i, name_i = xs[i]
        for j in range(i + 1, len(xs)):
            st_j, en_j, name_j = xs[j]
            if float(st_j) >= float(en_i):
                break
            st = max(float(st_i), float(st_j))
            en = min(float(en_i), float(en_j))
            if float(en) > float(st):
                out.append(
                    {
                        "a": str(name_i),
                        "b": str(name_j),
                        "overlap_start": float(st),
                        "overlap_end": float(en),
                        "overlap_dur": float(en) - float(st),
                    }
                )
    return out


def _render_link_timeline_html(
    *,
    out_path: Path,
    title: str,
    link_ids: Sequence[str],
    intervals_by_link: Dict[str, List[Tuple[float, float, str]]],
    overlap_total: int,
) -> None:
    payload = {
        "title": str(title),
        "link_ids": list(map(str, link_ids)),
        "intervals_by_link": {
            str(rid): [(float(st), float(en), str(name)) for st, en, name in intervals_by_link.get(str(rid), [])]
            for rid in list(map(str, link_ids))
        },
        "overlap_total": int(overlap_total),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        (
            """<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <title>%(title)s</title>
  <style>
    body { font-family: sans-serif; margin: 16px; }
    #meta { margin-bottom: 8px; color: #333; }
    canvas { border: 1px solid #ddd; }
    .hint { color: #666; font-size: 12px; margin-top: 8px; }
  </style>
</head>
<body>
  <div id=\"meta\"></div>
  <canvas id=\"c\" width=\"1600\" height=\"900\"></canvas>
  <div class=\"hint\">Hover a bar to see the op name and time range.</div>
  <script>
    const DATA = %(data)s;
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    const meta = document.getElementById('meta');

    const linkIds = DATA.link_ids;
    const byLink = DATA.intervals_by_link;

    let gMin = Infinity, gMax = -Infinity;
    for (const rid of linkIds) {
      for (const itv of (byLink[rid] || [])) {
        gMin = Math.min(gMin, itv[0]);
        gMax = Math.max(gMax, itv[1]);
      }
    }
    if (!isFinite(gMin)) { gMin = 0; gMax = 1; }
    const span = Math.max(1e-9, gMax - gMin);

    meta.textContent = `${DATA.title} | links=${linkIds.length} | overlaps=${DATA.overlap_total} | time=[${gMin.toFixed(3)}, ${gMax.toFixed(3)}]s`;

    const padL = 220;
    const padT = 20;
    const rowH = 18;
    const gap = 6;
    const usableW = canvas.width - padL - 20;

    const bars = [];
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle = '#fff';
    ctx.fillRect(0,0,canvas.width,canvas.height);

    ctx.font = '12px sans-serif';
    ctx.textBaseline = 'middle';
    for (let i=0; i<linkIds.length; i++) {
      const rid = linkIds[i];
      const y = padT + i*(rowH+gap);
      ctx.fillStyle = '#111';
      ctx.fillText(rid, 10, y + rowH/2);
      const itvs = byLink[rid] || [];
      for (const itv of itvs) {
        const st = itv[0], en = itv[1], name = itv[2];
        const x0 = padL + (st - gMin) / span * usableW;
        const x1 = padL + (en - gMin) / span * usableW;
        const w = Math.max(1, x1 - x0);
        ctx.fillStyle = '#3b82f6';
        ctx.globalAlpha = 0.65;
        ctx.fillRect(x0, y, w, rowH);
        ctx.globalAlpha = 1.0;
        bars.push({x:x0, y:y, w:w, h:rowH, name:name, st:st, en:en});
      }
    }

    const tip = document.createElement('div');
    tip.style.position = 'fixed';
    tip.style.background = 'rgba(0,0,0,0.8)';
    tip.style.color = 'white';
    tip.style.padding = '6px 8px';
    tip.style.borderRadius = '4px';
    tip.style.fontSize = '12px';
    tip.style.display = 'none';
    document.body.appendChild(tip);

    canvas.addEventListener('mousemove', (ev) => {
      const r = canvas.getBoundingClientRect();
      const x = ev.clientX - r.left;
      const y = ev.clientY - r.top;
      let hit = null;
      for (const b of bars) {
        if (x>=b.x && x<=b.x+b.w && y>=b.y && y<=b.y+b.h) { hit = b; break; }
      }
      if (!hit) { tip.style.display = 'none'; return; }
      tip.style.display = 'block';
      tip.style.left = (ev.clientX + 12) + 'px';
      tip.style.top = (ev.clientY + 12) + 'px';
      tip.textContent = `${hit.name} [${hit.st.toFixed(6)}, ${hit.en.toFixed(6)}]`;
    });
    canvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
  </script>
</body>
</html>"""
            % {"title": str(title), "data": json.dumps(payload)}
        ),
        encoding="utf-8",
    )


def _baseline_cp_sat_solve_with_mem(
    *,
    topo_folder: Path,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    time_limit_s: float,
    seed: int,
    workers: int,
    mem: MemModel,
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Solve contention-free schedule with optimize-r-save and new memory semantics."""

    topo: PhysicalTopology = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy="widest")

    stage2dc = _read_stage2dc_from_placement(topo_folder / "placement.txt")
    if len(stage2dc) < int(stages):
        raise ValueError(f"placement stage2dc length {len(stage2dc)} < stages {stages}")
    stage2dc = stage2dc[: int(stages)]

    # Build comm duration overrides from bytes/bottleneck.
    bits = float(comm_bytes) * 8.0
    pair_comm_units: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_comm_units[(int(src), int(dst))] = 0.0
                continue
            bn = float(topo.stage_path_bottleneck_bps.get((int(src), int(dst)), 0.0))
            if bn <= 0.0:
                raise ValueError(f"missing/invalid bottleneck for stage pair {src}->{dst}")
            t_s = float(bits) / float(bn)
            u = float(t_s) / float(t_fwd_s)
            pair_comm_units[(int(src), int(dst))] = float(round(u, 3))

    pair_delay_units: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_delay_units[(int(src), int(dst))] = 0.0
                continue
            delay_s = float(topo.stage_path_delay_s.get((int(src), int(dst)), 0.0))
            pair_delay_units[(int(src), int(dst))] = float(delay_s) / float(t_fwd_s)

    duration_overrides: Dict[OpId, float] = {}
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            cf = OpId(kind="comm", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=None)
            cb = OpId(kind="comm", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=None)
            duration_overrides[cf] = float(pair_comm_units[(int(s), int(s + 1))])
            duration_overrides[cb] = float(pair_comm_units[(int(s + 1), int(s))])

            df = OpId(kind="delay", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=None)
            db = OpId(kind="delay", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=None)
            duration_overrides[df] = float(pair_delay_units[(int(s), int(s + 1))])
            duration_overrides[db] = float(pair_delay_units[(int(s + 1), int(s))])

    inst = Instance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=0.0,
        mem_caps=[0 for _ in range(int(stages))],
        comm_bidirectional_shared=False,
        comm_occupy_stage=False,
        enforce_microbatch_order=True,
        comm_competition_pairs=(),
        comm_send_recv_stream=False,
        comm_send_recv_split_streams=False,
        comm_fairshare_bin_ticks=None,
        topo_folder=str(topo_folder),
        comm_bytes=int(round(float(comm_bytes))),
        physical_topology=topo,
        t_fwd_s=float(t_fwd_s),
        duration_overrides=duration_overrides,
        horizon_ticks_ub=None,
        include_delay_ops=True,
    )

    durations, deps = build_ops_and_deps(inst, duration_overrides=duration_overrides)

    scale = int(CP_SAT_SCALE)
    r_scale = int(R_SAVE_SCALE)
    if scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")
    r_to_time = scale // r_scale

    def to_int(x: float) -> int:
        return int(round(float(x) * float(scale)))

    # Horizon upper bound.
    max_comm = 0.0
    for op, dur_u in durations.items():
        if op.kind == "comm":
            max_comm = max(float(max_comm), float(dur_u))
    horizon = to_int(int(microbatches) * (int(stages) * (1.0 + 3.0) + 2 * (int(stages) - 1) * max_comm) + 10.0) + int(MEM_EPS_TICKS)

    model = cp_model.CpModel()

    # Step1: optimize r_save (per stage). r_save affects backward compute duration and activation memory.
    r_save_scaled: List[cp_model.IntVar] = [model.NewIntVar(0, int(r_scale), f"r_save_scaled_{s}") for s in range(int(stages))]
    model.AddDecisionStrategy(r_save_scaled, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)

    start: Dict[OpId, cp_model.IntVar] = {}
    end: Dict[OpId, cp_model.IntVar] = {}
    interval: Dict[OpId, cp_model.IntervalVar] = {}

    for op, dur_u in durations.items():
        s_var = model.NewIntVar(0, int(horizon), f"s_{op.name}")
        e_var = model.NewIntVar(0, int(horizon), f"e_{op.name}")

        if op.kind == "comp" and op.phase == "B":
            dur_ticks = model.NewIntVar(to_int(2.0), to_int(3.0), f"d_{op.name}")
            model.Add(dur_ticks == to_int(3.0) - r_save_scaled[int(op.stage)] * int(r_to_time))
            model.Add(e_var == s_var + dur_ticks)
            itv = model.NewIntervalVar(s_var, dur_ticks, e_var, f"itv_{op.name}")
        else:
            d = to_int(float(dur_u))
            model.Add(e_var == s_var + int(d))
            itv = model.NewIntervalVar(s_var, int(d), e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    # Dependencies.
    for op, preds in deps.items():
        for p in preds:
            model.Add(start[op] >= end[p])

    # Built-in microbatch order semantics.
    S = int(stages)
    N = int(microbatches)
    if bool(inst.enforce_microbatch_order):
        for s in range(S):
            for m in range(1, N):
                f_prev = OpId(kind="comp", phase="F", microbatch=int(m - 1), stage=int(s))
                f_cur = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
                b_prev = OpId(kind="comp", phase="B", microbatch=int(m - 1), stage=int(s))
                b_cur = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        def comm_id(ph: str, m: int, src: int, dst: int) -> OpId:
            return OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)

        for s in range(S - 1):
            for m in range(1, N):
                model.Add(start[comm_id("F", m, s, s + 1)] >= end[comm_id("F", m - 1, s, s + 1)])
                model.Add(start[comm_id("B", m, s + 1, s)] >= end[comm_id("B", m - 1, s + 1, s)])

    # Stage compute serialization + directed physical link exclusivity.
    res_to_itvs: Dict[str, List[cp_model.IntervalVar]] = {}
    from magellan_solver.core.pipeline_model import _resources_for_op

    for op in durations.keys():
        for rid in _resources_for_op(inst, op):
            res_to_itvs.setdefault(str(rid), []).append(interval[op])
    for _rid, itvs in res_to_itvs.items():
        model.AddNoOverlap(itvs)

    # Memory constraints (new semantics).
    mem_eps = int(MEM_EPS_TICKS)
    for s in range(S):
        itvs: List[cp_model.IntervalVar] = []
        demands: List[cp_model.IntVar] = []

        # para mem always-on
        z0 = model.NewIntVar(0, 0, f"mem_zero_s{s}")
        hz = model.NewIntVar(int(horizon), int(horizon), f"mem_hz_s{s}")
        sz = model.NewIntVar(int(horizon), int(horizon), f"mem_size_s{s}")
        model.Add(sz == hz - z0)
        itvs.append(model.NewIntervalVar(z0, sz, hz, f"para_mem_s{s}"))
        para_dem = model.NewIntVar(0, int(mem.para_int) * int(r_scale), f"para_dem_s{s}")
        model.Add(para_dem == int(mem.para_int) * int(r_scale))
        demands.append(para_dem)

        for m in range(N):
            f = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
            b = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
            act_start = end[f]
            act_end = model.NewIntVar(0, int(horizon), f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps)
            size = model.NewIntVar(0, int(horizon), f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itvs.append(model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}"))

            dem = model.NewIntVar(0, int(mem.act_int) * int(r_scale), f"act_dem_s{s}_m{m}")
            model.Add(dem == int(mem.act_int) * r_save_scaled[int(s)])
            demands.append(dem)

        cap = int(mem.caps_int[int(s)]) * int(r_scale)
        model.AddCumulative(itvs, demands, int(cap))

    makespan = model.NewIntVar(0, int(horizon), "makespan")
    model.AddMaxEquality(makespan, [end[OpId(kind="comp", phase="B", microbatch=int(m), stage=0)] for m in range(N)])
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = int(max(1, workers))

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"step1: no feasible schedule found (status={solver.StatusName(status)})")

    sched_units: List[ScheduledOp] = []
    for op in durations.keys():
        st = float(solver.Value(start[op])) / float(scale)
        en = float(solver.Value(end[op])) / float(scale)
        sched_units.append(ScheduledOp(op=op, start=float(st), end=float(en)))

    ms_units = float(solver.Value(makespan)) / float(scale)
    r_scaled = [int(solver.Value(v)) for v in r_save_scaled]
    return sched_units, float(ms_units), list(map(int, r_scaled))


# ------------------------- step2 heuristic (new, with new mem check) -------------------------

_F_RE = re.compile(r"^F_(\d+)_(\d+)$")
_B_RE = re.compile(r"^B_(\d+)_(\d+)$")
_COMM_NAME_RE = re.compile(r"^Comm_([FB])_(\d+)_(\d+)_(\d+)$")


def _comm_base_name(name: str) -> str:
    return str(name).split("__", 1)[0]


def _infer_stages(order_spec: Dict[str, Any]) -> int:
    comp = order_spec.get("compute")
    if not isinstance(comp, dict):
        raise ValueError("invalid replay.order.json: missing 'compute' dict")
    stages = 0
    for k in comp.keys():
        m = re.match(r"^stage_(\d+)$", str(k))
        if m:
            stages = max(stages, int(m.group(1)) + 1)
    if stages <= 0:
        raise ValueError("failed to infer stages")
    return int(stages)


def _infer_microbatches(order_spec: Dict[str, Any], *, stage: int) -> int:
    seq = _get_stage_compute_sequence(order_spec, stage=int(stage))
    mmax = -1
    for n in seq:
        m1 = _F_RE.match(str(n))
        m2 = _B_RE.match(str(n))
        if m1:
            mmax = max(mmax, int(m1.group(1)))
        if m2:
            mmax = max(mmax, int(m2.group(1)))
    return int(mmax + 1)


def _get_stage_compute_sequence(order_spec: Dict[str, Any], *, stage: int) -> List[str]:
    compute = order_spec.get("compute")
    if not isinstance(compute, dict):
        raise ValueError("order_spec missing compute")
    seq = compute.get(f"stage_{int(stage)}")
    if not isinstance(seq, list) or not all(isinstance(x, str) for x in seq):
        raise ValueError(f"order_spec.compute.stage_{stage} must be list[str]")
    return list(map(str, seq))


def _set_stage_compute_sequence(order_spec: Dict[str, Any], *, stage: int, seq: Sequence[str]) -> None:
    compute = order_spec.setdefault("compute", {})
    if not isinstance(compute, dict):
        raise ValueError("order_spec.compute must be dict")
    compute[f"stage_{int(stage)}"] = list(map(str, list(seq)))


def _stage_peak_activation_count(seq: Sequence[str]) -> int:
    active: set[int] = set()
    peak = 0
    for name in seq:
        m1 = _F_RE.match(str(name))
        if m1:
            mb = int(m1.group(1))
            active.add(mb)
            peak = max(int(peak), int(len(active)))
            continue
        m2 = _B_RE.match(str(name))
        if m2:
            mb = int(m2.group(1))
            active.discard(mb)
            continue
    return int(peak)


def _stage_peak_mem_int_from_sequence(seq: Sequence[str], *, mem: MemModel, r_save_scaled_int: int) -> int:
    peak_cnt = _stage_peak_activation_count(seq)
    # demand units are in mem_scale (1/mem_scale). para always-on plus activation peak.
    # For Step2 baseline r_save=1 so r_save_scaled_int==R_SAVE_SCALE.
    # We scale everything by R_SAVE_SCALE to match CP-SAT semantics.
    return int(mem.para_int) * int(R_SAVE_SCALE) + int(mem.act_int) * int(peak_cnt) * int(r_save_scaled_int)


def _stage_cap_int_scaled(stage: int, *, mem: MemModel) -> int:
    return int(mem.caps_int[int(stage)]) * int(R_SAVE_SCALE)


def _stage_seq_respects_intrinsic_deps(stage_seq: Sequence[str], *, stage: int) -> bool:
    """Same as heuristic_forward_reorder: avoid immediate cycles from compute-order-as-deps."""
    # Minimal conservative check: ensure for each microbatch on this stage, F comes before B.
    seen_f: set[int] = set()
    for name in stage_seq:
        m1 = _F_RE.match(str(name))
        if m1:
            seen_f.add(int(m1.group(1)))
            continue
        m2 = _B_RE.match(str(name))
        if m2:
            mb = int(m2.group(1))
            if mb not in seen_f:
                return False
    return True


@dataclass
class ReplaySnapshot:
    makespan_s: float
    wall_s: float
    comp_ops: Dict[str, Dict[str, Any]]
    comm_ops: Dict[str, Dict[str, Any]]


def _replay_once(
    *,
    topo: Any,
    stage2dc: Sequence[int],
    stages: int,
    microbatches: int,
    t_fwd_s: float,
    comm_bytes: float,
    r_save_scaled: Sequence[int],
    pair_paths: Dict[Tuple[int, int], List[int]],
    order_spec: Dict[str, Any],
) -> ReplaySnapshot:
    with tempfile.TemporaryDirectory(prefix="cfr_ratealloc_replay_") as tmp_dir:
        log_path = Path(tmp_dir) / "replay.simulator.visual.log"
        t0 = time.perf_counter()
        ms = float(
            _replay_on_simulator(
                topo,
                stage2dc=list(map(int, list(stage2dc))),
                stages=int(stages),
                microbatches=int(microbatches),
                t_fwd_s=float(t_fwd_s),
                r_save_scaled=list(map(int, list(r_save_scaled))),
                ls=None,
                total_layers=None,
                comm_bytes=float(comm_bytes),
                pair_paths=dict(pair_paths),
                sat_schedule=[],
                out_visual_log=str(log_path),
                order_override=dict(order_spec),
                include_delay_ops=True,
                enable_notifications=False,
                validate_complete=True,
                enforce_compute_order_deps=True,
                use_compute_order_as_priority=True,
                delay_time_s_by_pair=None,
                path_policy="widest",
                comm_split_k=1,
            )
        )
        wall = time.perf_counter() - t0
        log_content = log_path.read_text(encoding="utf-8")
        comp_ops, comm_ops, _delay_ops, _stages_sorted = parse_log_file(log_content)
        return ReplaySnapshot(makespan_s=float(ms), wall_s=float(wall), comp_ops=dict(comp_ops), comm_ops=dict(comm_ops))


def _comp_interval(snapshot: ReplaySnapshot, op_name: str) -> Tuple[float, float]:
    meta = snapshot.comp_ops.get(str(op_name), {})
    st = meta.get("start")
    en = meta.get("finish")
    if st is None or en is None:
        raise RuntimeError(f"missing start/finish for compute op {op_name}")
    return float(st), float(en)


def _dep_ready_time(comm_ops: Dict[str, Dict[str, Any]], *, m: int, s: int) -> float:
    if int(s) <= 0:
        return 0.0
    name = f"Comm_F_{int(m)}_{int(s-1)}_{int(s)}"
    meta = comm_ops.get(name)
    if not meta:
        return 0.0
    fin = meta.get("finish")
    if fin is None:
        return 0.0
    return float(fin)


def _dep_ready_time_bwd(comm_ops: Dict[str, Dict[str, Any]], *, m: int, s: int, stages: int) -> float:
    s = int(s)
    if s >= int(stages) - 1:
        return 0.0
    name = f"Comm_B_{int(m)}_{int(s+1)}_{int(s)}"
    meta = comm_ops.get(name)
    if not meta:
        return 0.0
    fin = meta.get("finish")
    if fin is None:
        return 0.0
    return float(fin)


def _move_op_before(seq: Sequence[str], *, op: str, before: Optional[str]) -> List[str]:
    seq0 = list(map(str, list(seq)))
    if op not in seq0:
        return seq0
    old_idx = seq0.index(op)
    seq0.remove(op)
    if before is None:
        out = [op] + seq0
    else:
        if before not in seq0:
            return list(map(str, list(seq)))
        idx = seq0.index(before)
        out = seq0[:idx] + [op] + seq0[idx:]
    if out.index(op) >= old_idx:
        return list(map(str, list(seq)))
    return out


def _time_sorted_stage_ops(*, stage_seq: Sequence[str], snapshot: ReplaySnapshot) -> List[str]:
    items: List[Tuple[float, str]] = []
    for name in stage_seq:
        st, _en = _comp_interval(snapshot, str(name))
        items.append((float(st), str(name)))
    items.sort(key=lambda x: x[0])
    return [n for _t, n in items]


def _try_move_one_forward_on_stage(
    *,
    stage: int,
    microbatches: int,
    order_spec: Dict[str, Any],
    snapshot: ReplaySnapshot,
    mem: MemModel,
    r_save_scaled_int: int,
) -> Optional[Tuple[str, List[str]]]:
    stage = int(stage)
    seq = _get_stage_compute_sequence(order_spec, stage=stage)
    time_ops = _time_sorted_stage_ops(stage_seq=seq, snapshot=snapshot)

    intervals: List[Tuple[str, float, float]] = []
    for n in time_ops:
        st, en = _comp_interval(snapshot, n)
        intervals.append((str(n), float(st), float(en)))

    cap_scaled = _stage_cap_int_scaled(stage, mem=mem)

    for m in range(int(microbatches)):
        op = f"F_{int(m)}_{int(stage)}"
        if op not in seq:
            continue

        curr_st, curr_en = _comp_interval(snapshot, op)
        dur = float(curr_en) - float(curr_st)
        if dur <= 0:
            continue

        t_dep = _dep_ready_time(snapshot.comm_ops, m=int(m), s=int(stage))

        prev_finish = 0.0
        for (next_name, next_st, next_en) in intervals:
            gap_start = float(prev_finish)
            gap_end = float(next_st)
            prev_finish = float(next_en)

            if gap_start >= float(curr_st):
                break

            start_t = max(float(t_dep), float(gap_start))
            if start_t + float(dur) > float(gap_end):
                continue
            if start_t >= float(curr_st):
                continue
            if next_name == op:
                continue

            candidate_seq = _move_op_before(seq, op=op, before=next_name)
            if candidate_seq == seq:
                continue
            if not _stage_seq_respects_intrinsic_deps(candidate_seq, stage=int(stage)):
                continue

            peak_scaled = _stage_peak_mem_int_from_sequence(candidate_seq, mem=mem, r_save_scaled_int=int(r_save_scaled_int))
            if int(peak_scaled) > int(cap_scaled):
                continue

            return op, candidate_seq

    return None


def _try_move_one_backward_on_stage(
    *,
    stage: int,
    stages: int,
    microbatches: int,
    order_spec: Dict[str, Any],
    snapshot: ReplaySnapshot,
    mem: MemModel,
    r_save_scaled_int: int,
) -> Optional[Tuple[str, List[str]]]:
    stage = int(stage)
    stages = int(stages)
    seq = _get_stage_compute_sequence(order_spec, stage=stage)
    time_ops = _time_sorted_stage_ops(stage_seq=seq, snapshot=snapshot)

    intervals: List[Tuple[str, float, float]] = []
    for n in time_ops:
        st, en = _comp_interval(snapshot, n)
        intervals.append((str(n), float(st), float(en)))

    cap_scaled = _stage_cap_int_scaled(stage, mem=mem)

    for m in range(int(microbatches)):
        op = f"B_{int(m)}_{int(stage)}"
        if op not in seq:
            continue

        curr_st, curr_en = _comp_interval(snapshot, op)
        dur = float(curr_en) - float(curr_st)
        if dur <= 0:
            continue

        t_dep = _dep_ready_time_bwd(snapshot.comm_ops, m=int(m), s=int(stage), stages=int(stages))

        prev_finish = 0.0
        for (next_name, next_st, next_en) in intervals:
            gap_start = float(prev_finish)
            gap_end = float(next_st)
            prev_finish = float(next_en)

            if gap_start >= float(curr_st):
                break

            start_t = max(float(t_dep), float(gap_start))
            if start_t + float(dur) > float(gap_end):
                continue
            if start_t >= float(curr_st):
                continue
            if next_name == op:
                continue

            candidate_seq = _move_op_before(seq, op=op, before=next_name)
            if candidate_seq == seq:
                continue
            if not _stage_seq_respects_intrinsic_deps(candidate_seq, stage=int(stage)):
                continue

            peak_scaled = _stage_peak_mem_int_from_sequence(candidate_seq, mem=mem, r_save_scaled_int=int(r_save_scaled_int))
            if int(peak_scaled) > int(cap_scaled):
                continue

            return op, candidate_seq

    return None


def _render_iteration_plot_svg(
    *,
    out_svg: Path,
    it_wall_s: Sequence[float],
    stage_switch_iters: Sequence[int],
    title: str,
) -> None:
    xs = list(range(1, len(it_wall_s) + 1))
    ys = list(map(float, it_wall_s))
    if not xs:
        return

    width, height = 960, 480
    margin_l, margin_r, margin_t, margin_b = 70, 20, 40, 55
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    x_min, x_max = 1.0, float(max(xs))
    y_min, y_max = float(min(ys)), float(max(ys))
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    y_pad = 0.05 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    def x_px(x: float) -> float:
        if x_max <= x_min:
            return float(margin_l)
        return float(margin_l) + (float(x) - x_min) / (x_max - x_min) * float(plot_w)

    def y_px(y: float) -> float:
        if y_max <= y_min:
            return float(margin_t + plot_h)
        return float(margin_t) + (y_max - float(y)) / (y_max - y_min) * float(plot_h)

    pts = " ".join(f"{x_px(x):.2f},{y_px(y):.2f}" for x, y in zip(xs, ys))

    ticks = 5
    tick_lines: List[str] = []
    tick_labels: List[str] = []
    for i in range(ticks + 1):
        yy = y_min + (y_max - y_min) * i / ticks
        py = y_px(yy)
        tick_lines.append(
            f'<line x1="{margin_l}" y1="{py:.2f}" x2="{width - margin_r}" y2="{py:.2f}" '
            'stroke="#ddd" stroke-width="1" />'
        )
        tick_labels.append(
            f'<text x="{margin_l - 10}" y="{py + 4:.2f}" text-anchor="end" font-size="12" fill="#444">{yy:.3g}</text>'
        )

    vlines: List[str] = []
    for x in stage_switch_iters:
        if x <= 1 or x > len(xs):
            continue
        px = x_px(float(x))
        vlines.append(
            f'<line x1="{px:.2f}" y1="{margin_t}" x2="{px:.2f}" y2="{margin_t + plot_h}" '
            'stroke="#888" stroke-width="1" stroke-dasharray="6,4" opacity="0.8" />'
        )

    circles = "\n".join(
        f'<circle cx="{x_px(x):.2f}" cy="{y_px(y):.2f}" r="3.0" fill="#1f77b4" />' for x, y in zip(xs, ys)
    )

    grid_lines = "\n  ".join(tick_lines)
    y_labels = "\n  ".join(tick_labels)
    stage_lines = "\n  ".join(vlines)

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
    <rect x="0" y="0" width="{width}" height="{height}" fill="white" />
    <text x="{width/2:.2f}" y="{margin_t-12}" text-anchor="middle" font-size="16" fill="#111">{title}</text>

    <!-- grid -->
    {grid_lines}

  <!-- axes -->
  <line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#333" stroke-width="1.5" />
  <line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#333" stroke-width="1.5" />

  <!-- labels -->
  <text x="{margin_l + plot_w/2:.2f}" y="{height - 18}" text-anchor="middle" font-size="13" fill="#111">Iteration</text>
  <text x="18" y="{margin_t + plot_h/2:.2f}" text-anchor="middle" font-size="13" fill="#111" transform="rotate(-90 18 {margin_t + plot_h/2:.2f})">Replay wall time (s)</text>

    <!-- y tick labels -->
    {y_labels}

    <!-- stage switch lines -->
    {stage_lines}

  <!-- line -->
  <polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="2" />
  {circles}
</svg>
'''

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")


def _active_set_windows(intervals: Sequence[Tuple[float, float, str]]) -> List[Dict[str, Any]]:
    events: List[Tuple[float, int, str]] = []
    for st, en, name in list(intervals):
        st_f = float(st)
        en_f = float(en)
        if not (en_f > st_f):
            continue
        nm = str(name)
        events.append((st_f, 1, nm))
        events.append((en_f, 0, nm))
    events.sort(key=lambda x: (float(x[0]), int(x[1]), str(x[2])))

    out: List[Dict[str, Any]] = []
    active: set[str] = set()
    prev_t: Optional[float] = None
    i = 0
    while i < len(events):
        t = float(events[i][0])
        if prev_t is not None and float(t) > float(prev_t) and active:
            out.append({"start": float(prev_t), "end": float(t), "dur": float(t) - float(prev_t), "active_ops": sorted(active)})
        while i < len(events) and float(events[i][0]) == float(t):
            _t, typ, nm = events[i]
            if int(typ) == 0:
                active.discard(str(nm))
            else:
                active.add(str(nm))
            i += 1
        prev_t = float(t)
    return out


def _run_step2_heuristic_new(
    *,
    exp_dir: Path,
    topo_folder: Path,
    out_dir: Path,
    rate_file_out: Optional[Path],
    max_iters_per_stage: int,
    max_total_iters: int,
    mem: MemModel,
    r_save_scaled: Sequence[int],
) -> Tuple[Path, Optional[Path]]:
    """Return (rate_file, adjusted_rate_file_or_None)."""

    out_dir.mkdir(parents=True, exist_ok=True)

    order_spec = _read_json(exp_dir / "replay.order.json")
    if not isinstance(order_spec, dict):
        raise RuntimeError("step2: replay.order.json must be a JSON object")

    stages = _infer_stages(order_spec)
    microbatches = _infer_microbatches(order_spec, stage=0)

    meta = _read_json(exp_dir / "debug.comm_overrides.input.meta.json")
    if not isinstance(meta, dict):
        raise RuntimeError("step2: invalid debug.comm_overrides.input.meta.json")
    t_fwd_s = float(meta.get("t_fwd_s"))
    comm_bytes = float(meta.get("comm_bytes"))

    # Load topology for simulator.
    topo_txt = topo_folder / "topology.txt"
    placement_txt = topo_folder / "placement.txt"
    if not topo_txt.exists() or not placement_txt.exists():
        raise RuntimeError(f"step2: topo-folder must contain topology.txt + placement.txt: {topo_folder}")

    # Simulator topology object.
    from magellan_solver.core.cp_sat_replay import _read_topology_txt

    topo = _read_topology_txt(str(topo_txt))
    stage2dc = _read_stage2dc_from_placement(placement_txt)
    stage2dc = stage2dc[: int(stages)]

    # Load physical topology for bottleneck clamping and stage-pair routing links.
    physical: PhysicalTopology = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy="widest")

    # Heuristic replay needs pair_paths as DC-node paths.
    pair_paths: Dict[Tuple[int, int], List[int]] = _build_pair_paths_widest(
        topo=topo,
        stage2dc=stage2dc,
        stages=int(stages),
    )

    # Initial replay snapshot.
    snap = _replay_once(
        topo=topo,
        stage2dc=stage2dc,
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd_s=float(t_fwd_s),
        comm_bytes=float(comm_bytes),
        r_save_scaled=r_save_scaled,
        pair_paths=pair_paths,
        order_spec=order_spec,
    )

    it_wall_s: List[float] = [float(snap.wall_s)]
    it_makespan_s: List[float] = [float(snap.makespan_s)]
    it_stage: List[int] = [-1]
    stage_switch_iters: List[int] = []

    total_iters = 1

    # For step1 baseline r_save is 1.0; keep the interface generic per stage.
    # If the loaded r_save differs per stage, we conservatively use that stage's r_save.

    # Phase 1: forward moves
    for s in range(int(stages)):
        stage_switch_iters.append(len(it_wall_s) + 1)
        stage_iters = 0
        while True:
            if total_iters >= int(max_total_iters) or stage_iters >= int(max_iters_per_stage):
                break

            rs_int = int(r_save_scaled[int(s)]) if len(r_save_scaled) > int(s) else int(R_SAVE_SCALE)
            res = _try_move_one_forward_on_stage(
                stage=int(s),
                microbatches=int(microbatches),
                order_spec=order_spec,
                snapshot=snap,
                mem=mem,
                r_save_scaled_int=int(rs_int),
            )
            if res is None:
                break
            _moved_op, new_seq = res
            _set_stage_compute_sequence(order_spec, stage=int(s), seq=new_seq)

            snap = _replay_once(
                topo=topo,
                stage2dc=stage2dc,
                stages=int(stages),
                microbatches=int(microbatches),
                t_fwd_s=float(t_fwd_s),
                comm_bytes=float(comm_bytes),
                r_save_scaled=r_save_scaled,
                pair_paths=pair_paths,
                order_spec=order_spec,
            )

            it_wall_s.append(float(snap.wall_s))
            it_makespan_s.append(float(snap.makespan_s))
            it_stage.append(int(s))
            total_iters += 1
            stage_iters += 1

        if total_iters >= int(max_total_iters):
            break

    # Phase 2: backward moves
    if total_iters < int(max_total_iters):
        for s in reversed(range(int(stages))):
            stage_switch_iters.append(len(it_wall_s) + 1)
            stage_iters = 0
            while True:
                if total_iters >= int(max_total_iters) or stage_iters >= int(max_iters_per_stage):
                    break

                rs_int = int(r_save_scaled[int(s)]) if len(r_save_scaled) > int(s) else int(R_SAVE_SCALE)
                res = _try_move_one_backward_on_stage(
                    stage=int(s),
                    stages=int(stages),
                    microbatches=int(microbatches),
                    order_spec=order_spec,
                    snapshot=snap,
                    mem=mem,
                    r_save_scaled_int=int(rs_int),
                )
                if res is None:
                    break
                _moved_op, new_seq = res
                _set_stage_compute_sequence(order_spec, stage=int(s), seq=new_seq)

                snap = _replay_once(
                    topo=topo,
                    stage2dc=stage2dc,
                    stages=int(stages),
                    microbatches=int(microbatches),
                    t_fwd_s=float(t_fwd_s),
                    comm_bytes=float(comm_bytes),
                    r_save_scaled=r_save_scaled,
                    pair_paths=pair_paths,
                    order_spec=order_spec,
                )

                it_wall_s.append(float(snap.wall_s))
                it_makespan_s.append(float(snap.makespan_s))
                it_stage.append(int(s))
                total_iters += 1
                stage_iters += 1

    # Write order output.
    _write_json(out_dir / "replay.order.auto.json", order_spec)

    csv_path = out_dir / "heuristic_forward.iterations.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "stage", "wall_s", "makespan_s"])
        w.writeheader()
        for i, (stg, wall, ms) in enumerate(zip(it_stage, it_wall_s, it_makespan_s), start=1):
            w.writerow({"iter": i, "stage": stg, "wall_s": float(wall), "makespan_s": float(ms)})

    svg_path = out_dir / "heuristic_forward.iterations.svg"
    _render_iteration_plot_svg(
        out_svg=svg_path,
        it_wall_s=it_wall_s,
        stage_switch_iters=stage_switch_iters,
        title=f"Heuristic-forward replay wall time (S={stages}, N={microbatches})",
    )

    # Final replay with persisted log + HTML.
    final_log = out_dir / "replay.simulator.visual.log"
    final_ms = float(
        _replay_on_simulator(
            topo,
            stage2dc=list(map(int, list(stage2dc))),
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd_s=float(t_fwd_s),
            r_save_scaled=list(map(int, list(r_save_scaled))),
            ls=None,
            total_layers=None,
            comm_bytes=float(comm_bytes),
            pair_paths=dict(pair_paths),
            sat_schedule=[],
            out_visual_log=str(final_log),
            order_override=dict(order_spec),
            include_delay_ops=True,
            enable_notifications=False,
            validate_complete=True,
            enforce_compute_order_deps=True,
            use_compute_order_as_priority=True,
            delay_time_s_by_pair=None,
            path_policy="widest",
            comm_split_k=1,
        )
    )

    # Decorate pipeline HTML with comm rate suffix from final replay.
    pipeline_html = out_dir / "competition.pipeline.html"
    comm_rate_gbps: Dict[str, float] = {}
    try:
        log_content = final_log.read_text(encoding="utf-8")
        _comp_ops2, comm_ops2, _delay_ops2, _stages_sorted2 = parse_log_file(log_content)
        comm_bytes_i = int(round(float(comm_bytes)))
        for name in sorted(comm_ops2.keys()):
            meta2 = comm_ops2.get(str(name), {})
            st2 = meta2.get("start")
            en2 = meta2.get("finish")
            if st2 is None or en2 is None:
                continue
            dur2 = float(en2) - float(st2)
            if dur2 <= 0:
                continue
            comm_rate_gbps[str(name)] = float(comm_bytes_i) * 8.0 / float(dur2) / 1e9
    except Exception:
        comm_rate_gbps = {}

    rate_log = out_dir / "replay.simulator.visual.rate.log"
    try:
        _decorate_visual_log_with_rate_suffix(
            in_log=final_log,
            out_log=rate_log,
            comm_rate_gbps_by_name=comm_rate_gbps,
        )
        with _suppress_stdio():
            visualize_log(str(rate_log), str(pipeline_html))
    except Exception:
        try:
            with _suppress_stdio():
                visualize_log(str(final_log), str(pipeline_html))
        except Exception:
            pass

    # Write rate file for Step3.
    rate_path = (out_dir / "comm_rates.txt") if rate_file_out is None else Path(rate_file_out).resolve()
    rate_path.parent.mkdir(parents=True, exist_ok=True)

    log_content = final_log.read_text(encoding="utf-8")
    _comp_ops2, comm_ops2, _delay_ops2, _stages_sorted2 = parse_log_file(log_content)

    comm_bytes_i = int(round(float(comm_bytes)))
    lines: List[str] = []
    lines.append(f"# source_log={final_log}")
    lines.append(f"# comm_bytes={comm_bytes_i}")
    lines.append("# columns: comm_name bytes duration_s")

    # For rate adjustment.
    dur_out_s_by_comm: Dict[str, float] = {}
    bytes_by_comm: Dict[str, int] = {}
    init_rate_gbps_by_comm: Dict[str, float] = {}

    # Clamp to physical min duration so rate <= bottleneck.
    def _bottleneck_bandwidth_bps(path_links: Sequence[int]) -> float:
        bn = float("inf")
        for rid in path_links:
            bw = float(physical.link_bandwidth_bps.get(str(rid), 0.0))
            if bw > 0.0:
                bn = min(float(bn), float(bw))
        return float(bn)

    for name in sorted(comm_ops2.keys()):
        meta2 = comm_ops2.get(str(name), {})
        st2 = meta2.get("start")
        en2 = meta2.get("finish")
        if st2 is None or en2 is None:
            continue
        dur2 = float(en2) - float(st2)
        if dur2 < 0:
            continue

        min_dur = 0.0
        m = re.match(r"^Comm_[FB]_\d+_(\d+)_(\d+)", str(name))
        if m is not None:
            try:
                src = int(m.group(1))
                dst = int(m.group(2))
                links = list(physical.stage_path_links.get((int(src), int(dst)), []))
                if links:
                    bn = float(_bottleneck_bandwidth_bps(links))
                    if bn > 0 and bn != float("inf"):
                        min_dur = float(comm_bytes_i) * 8.0 / float(bn)
            except Exception:
                min_dur = 0.0

        dur_out = float(dur2)
        if float(min_dur) > float(dur_out):
            dur_out = float(min_dur)

        base_name = _comm_base_name(str(name))
        dur_out_s_by_comm[str(base_name)] = float(dur_out)
        bytes_by_comm[str(base_name)] = int(comm_bytes_i)
        if float(dur_out) > 0.0 and int(comm_bytes_i) > 0:
            init_rate_gbps_by_comm[str(base_name)] = float(comm_bytes_i) * 8.0 / float(dur_out) / 1e9
        else:
            init_rate_gbps_by_comm[str(base_name)] = 0.0
        lines.append(f"{str(base_name)} {comm_bytes_i} {repr(float(dur_out))}")

    rate_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    adjusted_path: Optional[Path] = None
    try:
        # Rate adjustment pass: single pass over directed physical links.
        intervals_by_link: Dict[str, List[Tuple[float, float, str]]] = {}
        for comm_name_raw, meta2 in comm_ops2.items():
            st2 = meta2.get("start")
            en2 = meta2.get("finish")
            if st2 is None or en2 is None:
                continue
            st_f = float(st2)
            en_f = float(en2)
            if not (en_f > st_f):
                continue
            base_name = _comm_base_name(str(comm_name_raw))
            sd = _parse_comm_name_to_stagepair(str(base_name))
            if sd is None:
                continue
            src, dst = sd
            links = list(physical.stage_path_links.get((int(src), int(dst)), []))
            if not links:
                continue
            for rid in links:
                intervals_by_link.setdefault(str(rid), []).append((st_f, en_f, str(base_name)))

        curr_rate: Dict[str, float] = dict(init_rate_gbps_by_comm)
        orig_rate: Dict[str, float] = dict(init_rate_gbps_by_comm)

        link_ids = sorted([rid for rid in intervals_by_link.keys() if str(rid).startswith("dcdir_")])
        report: Dict[str, Any] = {
            "scope": "directed_physical_link",
            "source_log": str(final_log),
            "rate_file": str(rate_path),
            "link_pass_order": list(map(str, link_ids)),
            "links": [],
            "final_rates_gbps": {},
        }

        for rid in link_ids:
            bw_bps = float(physical.link_bandwidth_bps.get(str(rid), 0))
            cap_gbps = float(bw_bps) / 1e9 if bw_bps > 0 else 0.0
            windows = _active_set_windows(intervals_by_link.get(str(rid), []))
            link_entry: Dict[str, Any] = {"rid": str(rid), "cap_gbps": float(cap_gbps), "window_count": int(len(windows)), "windows": []}

            for w in windows:
                active_ops = list(map(str, w.get("active_ops", [])))
                rates_before = {op: float(curr_rate.get(str(op), 0.0)) for op in active_ops}
                sum_before = float(sum(rates_before.values()))

                factor = 1.0
                if float(cap_gbps) > 0.0 and float(sum_before) > float(cap_gbps) and active_ops:
                    factor = float(cap_gbps) / float(sum_before)
                    for op in active_ops:
                        curr_rate[str(op)] = float(curr_rate.get(str(op), 0.0)) * float(factor)

                rates_after = {op: float(curr_rate.get(str(op), 0.0)) for op in active_ops}
                sum_after = float(sum(rates_after.values()))

                link_entry["windows"].append(
                    {
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                        "dur": float(w["dur"]),
                        "active_ops": active_ops,
                        "sum_rate_before_gbps": float(sum_before),
                        "sum_rate_after_gbps": float(sum_after),
                        "scale_factor": float(factor),
                        "flows": [
                            {
                                "op": str(op),
                                "rate_orig_gbps": float(orig_rate.get(str(op), 0.0)),
                                "rate_before_gbps": float(rates_before.get(str(op), 0.0)),
                                "rate_after_gbps": float(rates_after.get(str(op), 0.0)),
                            }
                            for op in active_ops
                        ],
                    }
                )

            report["links"].append(link_entry)

        adjusted_path = rate_path.with_name(rate_path.stem + ".adjusted" + rate_path.suffix)
        adj_lines: List[str] = []
        adj_lines.append(f"# source_log={final_log}")
        adj_lines.append(f"# base_rate_file={rate_path}")
        adj_lines.append(f"# comm_bytes={comm_bytes_i}")
        adj_lines.append("# columns: comm_name bytes duration_s")

        for comm_name in sorted(dur_out_s_by_comm.keys()):
            b = int(bytes_by_comm.get(str(comm_name), int(comm_bytes_i)))
            r = float(curr_rate.get(str(comm_name), float(init_rate_gbps_by_comm.get(str(comm_name), 0.0))))
            if float(r) <= 0.0 or int(b) <= 0:
                dur_adj = float(dur_out_s_by_comm[str(comm_name)])
            else:
                dur_adj = float(b) * 8.0 / (float(r) * 1e9)
            adj_lines.append(f"{str(comm_name)} {int(b)} {repr(float(dur_adj))}")

        adjusted_path.write_text("\n".join(adj_lines) + "\n", encoding="utf-8")

        report["final_rates_gbps"] = {k: float(v) for k, v in sorted(curr_rate.items())}
        _write_json(out_dir / "comm_rates.adjustment.link_windows.json", report)

    except Exception:
        adjusted_path = None

    return rate_path, adjusted_path


# ------------------------- step3 fixed-rate CP-SAT (with new memory) -------------------------

@dataclass
class RateRow:
    name: str
    bytes: int
    duration_s: float


def _read_rate_file(path: Path) -> Dict[str, RateRow]:
    txt = path.read_text(encoding="utf-8")
    out: Dict[str, RateRow] = {}
    for raw in txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        name = str(parts[0])
        b = int(float(parts[1]))
        dur = float(parts[2])
        out[str(name)] = RateRow(name=str(name), bytes=int(b), duration_s=float(dur))
    if not out:
        raise ValueError(f"empty rate file: {path}")
    return out


def _normalize_r_save_fixed(vals: Sequence[float], *, stages: int) -> List[float]:
    xs = list(map(float, list(vals)))
    if len(xs) == 1:
        xs = [float(xs[0]) for _ in range(int(stages))]
    if len(xs) != int(stages):
        raise ValueError("--step3-r-save must provide 1 value or exactly --stages values")
    for v in xs:
        if not (0.0 <= float(v) <= 1.0):
            raise ValueError("r_save must be in [0,1]")
    return list(map(float, xs))


def _fixed_rate_cp_sat_solve_with_mem(
    *,
    topo_folder: Path,
    stages: int,
    microbatches: int,
    mem: MemModel,
    t_fwd_s: float,
    rate_file: Path,
    out_dir: Path,
    time_limit_s: float,
    seed: int,
    workers: int,
    optimize_r_save: bool,
    r_save_fixed: Optional[Sequence[float]],
    order_json: Optional[Path],
    enable_replay: bool,
    enable_step4: bool,
    replay_rate_mode: str = "fixed",
    replay_extra_deps_mode: Optional[str] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    rate_rows = _read_rate_file(Path(rate_file))

    physical: PhysicalTopology = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy="widest")

    # Build durations (units, where F=1.0) from rate file for comm ops.
    comm_duration_overrides: Dict[OpId, float] = {}
    comm_rate_gbps: Dict[str, float] = {}
    comm_bytes_ref: Optional[float] = None

    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            for (ph, src, dst) in (("F", s, s + 1), ("B", s + 1, s)):
                name = f"Comm_{str(ph)}_{int(m)}_{int(src)}_{int(dst)}"
                row = rate_rows.get(str(name))
                if row is None:
                    raise ValueError(f"missing comm in rate file: {name}")
                comm_bytes_ref = float(row.bytes)
                dur_s = float(row.duration_s)
                dur_u = float(dur_s) / float(t_fwd_s)
                op = OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)
                comm_duration_overrides[op] = float(dur_u)

                rate_g = 0.0
                if float(dur_s) > 0.0 and float(row.bytes) > 0.0:
                    rate_g = float(row.bytes) * 8.0 / float(dur_s) / 1e9
                comm_rate_gbps[str(name)] = float(rate_g)

    if comm_bytes_ref is None:
        raise ValueError("rate file has no comm rows")

    inst = Instance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=0.0,
        mem_caps=[0 for _ in range(int(stages))],
        comm_bidirectional_shared=False,
        comm_occupy_stage=False,
        enforce_microbatch_order=True,
        comm_competition_pairs=(),
        comm_send_recv_stream=False,
        comm_send_recv_split_streams=False,
        comm_fairshare_bin_ticks=None,
        topo_folder=str(topo_folder),
        comm_bytes=int(round(float(comm_bytes_ref))),
        physical_topology=physical,
        t_fwd_s=float(t_fwd_s),
        duration_overrides=comm_duration_overrides,
        horizon_ticks_ub=None,
        include_delay_ops=True,
    )

    # Duration overrides: fixed comm durations from rate file + (optional) propagation delay ops.
    # Note: build_ops_and_deps() creates delay ops with default duration 0.0, so if we want the
    # solver to actually account for delay, we must override delay durations here.
    duration_overrides_all: Dict[OpId, float] = dict(comm_duration_overrides)
    if bool(inst.include_delay_ops) and inst.physical_topology is not None:
        try:
            t_unit_s = float(inst.t_fwd_s or 0.0)
            if t_unit_s > 0.0:
                for m in range(int(microbatches)):
                    for s in range(int(stages) - 1):
                        for (ph, src, dst) in (("F", s, s + 1), ("B", s + 1, s)):
                            key = (int(src), int(dst))
                            delay_s = float(inst.physical_topology.stage_path_delay_s.get(key, 0.0))
                            delay_u = float(delay_s) / float(t_unit_s)
                            op = OpId(kind="delay", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)
                            duration_overrides_all[op] = float(delay_u)
        except Exception:
            # Best-effort: if anything goes wrong, keep delay duration as 0.
            pass

    durations, deps = build_ops_and_deps(inst, duration_overrides=duration_overrides_all)

    order_spec: Optional[Dict[str, Any]] = None
    if order_json is not None and bool(enable_replay) and order_json.exists():
        obj = _read_json(order_json)
        if isinstance(obj, dict):
            order_spec = obj

    base_scale = int(CP_SAT_SCALE)
    r_scale = int(R_SAVE_SCALE)
    if base_scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")
    scale = int(base_scale)
    r_to_time = scale // r_scale

    def to_int(x: float) -> int:
        return int(round(float(x) * float(scale)))

    S = int(stages)
    N = int(microbatches)

    max_comm = 0.0
    for op, dur_u in durations.items():
        if op.kind == "comm":
            max_comm = max(float(max_comm), float(dur_u))
    horizon = to_int(N * (S * (1.0 + 3.0) + 2 * (S - 1) * max_comm) + 10.0) + int(MEM_EPS_TICKS)

    model = cp_model.CpModel()

    # r_save vars
    if bool(optimize_r_save):
        r_save_scaled: List[cp_model.IntVar] = [model.NewIntVar(0, int(r_scale), f"r_save_scaled_{s}") for s in range(S)]
        model.AddDecisionStrategy(r_save_scaled, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
        r_save_fixed_scaled_int = None
    else:
        fixed = _normalize_r_save_fixed(list(r_save_fixed or [1.0]), stages=int(stages))
        r_save_fixed_scaled_int = [int(round(float(v) * float(r_scale))) for v in fixed]
        r_save_scaled = [model.NewConstant(int(v)) for v in r_save_fixed_scaled_int]

    # Time vars
    start: Dict[OpId, cp_model.IntVar] = {}
    end: Dict[OpId, cp_model.IntVar] = {}
    interval: Dict[OpId, cp_model.IntervalVar] = {}

    for op, dur_u in durations.items():
        s_var = model.NewIntVar(0, int(horizon), f"s_{op.name}")
        e_var = model.NewIntVar(0, int(horizon), f"e_{op.name}")

        if op.kind == "comp" and op.phase == "B":
            dur_ticks = model.NewIntVar(to_int(2.0), to_int(3.0), f"d_{op.name}")
            model.Add(dur_ticks == to_int(3.0) - r_save_scaled[int(op.stage)] * int(r_to_time))
            model.Add(e_var == s_var + dur_ticks)
            itv = model.NewIntervalVar(s_var, dur_ticks, e_var, f"itv_{op.name}")
        else:
            d = to_int(float(dur_u))
            model.Add(e_var == s_var + int(d))
            itv = model.NewIntervalVar(s_var, int(d), e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    for op, preds in deps.items():
        for p in preds:
            model.Add(start[op] >= end[p])

    # Microbatch order constraints.
    if bool(inst.enforce_microbatch_order):
        for s in range(S):
            for m in range(1, N):
                f_prev = OpId(kind="comp", phase="F", microbatch=int(m - 1), stage=int(s))
                f_cur = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
                b_prev = OpId(kind="comp", phase="B", microbatch=int(m - 1), stage=int(s))
                b_cur = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        def comm_id(ph: str, m: int, src: int, dst: int) -> OpId:
            return OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)

        for s in range(S - 1):
            for m in range(1, N):
                model.Add(start[comm_id("F", m, s, s + 1)] >= end[comm_id("F", m - 1, s, s + 1)])
                model.Add(start[comm_id("B", m, s + 1, s)] >= end[comm_id("B", m - 1, s + 1, s)])

    # Resources (match three_step_fixed_rate_pipeline semantics):
    # - Serialize compute per stage.
    # - DO NOT serialize comm on physical links; link contention is modeled via
    #   per-link AddCumulative(sum(active_rates) <= cap) below.
    for s in range(S):
        itvs = [
            interval[OpId(kind="comp", phase=ph, microbatch=m, stage=s)]
            for m in range(N)
            for ph in ("F", "B")
        ]
        model.AddNoOverlap(itvs)

    # Memory (new semantics)
    mem_eps = int(MEM_EPS_TICKS)
    for s in range(S):
        itvs: List[cp_model.IntervalVar] = []
        demands: List[cp_model.IntVar] = []

        z0 = model.NewIntVar(0, 0, f"mem_zero_s{s}")
        hz = model.NewIntVar(int(horizon), int(horizon), f"mem_hz_s{s}")
        sz = model.NewIntVar(int(horizon), int(horizon), f"mem_size_s{s}")
        model.Add(sz == hz - z0)
        itvs.append(model.NewIntervalVar(z0, sz, hz, f"para_mem_s{s}"))
        para_dem = model.NewIntVar(0, int(mem.para_int) * int(r_scale), f"para_dem_s{s}")
        model.Add(para_dem == int(mem.para_int) * int(r_scale))
        demands.append(para_dem)

        for m in range(N):
            f = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
            b = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
            act_start = end[f]
            act_end = model.NewIntVar(0, int(horizon), f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps)
            size = model.NewIntVar(0, int(horizon), f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itvs.append(model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}"))

            dem = model.NewIntVar(0, int(mem.act_int) * int(r_scale), f"act_dem_s{s}_m{m}")
            model.Add(dem == int(mem.act_int) * r_save_scaled[int(s)])
            demands.append(dem)

        cap = int(mem.caps_int[int(s)]) * int(r_scale)
        model.AddCumulative(itvs, demands, int(cap))

    # Link bandwidth constraints (fixed-rate): sum(active_comm_rates) <= bw
    RATE_SCALE = 1000  # 0.001 Gbps

    by_link: Dict[str, List[OpId]] = {str(rid): [] for rid in physical.link_bandwidth_bps.keys()}
    for m in range(N):
        for s in range(S - 1):
            for (ph, src, dst) in (("F", s, s + 1), ("B", s + 1, s)):
                op = OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)
                links = list(physical.stage_path_links.get((int(src), int(dst)), []))
                for rid in links:
                    by_link.setdefault(str(rid), []).append(op)

    for rid, ops in by_link.items():
        if not str(rid).startswith("dcdir_"):
            continue
        bw_bps = float(physical.link_bandwidth_bps.get(str(rid), 0.0))
        cap = int(round((float(bw_bps) / 1e9) * float(RATE_SCALE)))
        if cap <= 0:
            continue

        # For each time tick region, CP-SAT style: use cumulative-like linearization via AddCumulative is hard.
        # Here the original implementation uses optional interval demands with AddCumulative? No.
        # We keep the original approach: Sum of demands in any time point, but CP-SAT can't express directly.
        # Therefore we replicate the original pattern from three_step_fixed_rate_pipeline:
        # - for each comm op on this link, create an optional interval with constant demand.
        # - AddCumulative with capacity=cap.
        # It is equivalent for constant-rate sum constraint.
        itvs_l: List[cp_model.IntervalVar] = []
        demands_l: List[int] = []
        for op in ops:
            name = f"Comm_{op.phase}_{int(op.microbatch)}_{int(op.src)}_{int(op.dst)}"
            rate_g = float(comm_rate_gbps.get(str(name), 0.0))
            dem = int(round(rate_g * float(RATE_SCALE)))
            if dem <= 0:
                continue
            itvs_l.append(interval[op])
            demands_l.append(int(dem))
        if itvs_l:
            model.AddCumulative(itvs_l, demands_l, int(cap))

    makespan = model.NewIntVar(0, int(horizon), "makespan")
    model.AddMaxEquality(makespan, [end[o] for o in end.keys()])
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = int(max(1, workers))

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"step3: no feasible schedule found (status={solver.StatusName(status)})")

    sched_units: List[ScheduledOp] = []
    for op in durations.keys():
        st = float(solver.Value(start[op])) / float(scale)
        en = float(solver.Value(end[op])) / float(scale)
        sched_units.append(ScheduledOp(op=op, start=float(st), end=float(en)))

    rate_gbps_by_op: Dict[OpId, float] = {}
    for op in durations.keys():
        if op.kind != "comm" or op.src is None or op.dst is None:
            rate_gbps_by_op[op] = 0.0
            continue
        name = f"Comm_{op.phase}_{int(op.microbatch)}_{int(op.src)}_{int(op.dst)}"
        rate_gbps_by_op[op] = float(comm_rate_gbps.get(str(name), 0.0))

    sat_summary: Dict[str, Any] = {
        "phase": "cp_sat_fixed_rate",
        "makespan_units": float(solver.Value(makespan)) / float(scale),
        "t_fwd_s": float(t_fwd_s),
        "makespan_s": (float(solver.Value(makespan)) / float(scale)) * float(t_fwd_s),
        "rate_file": str(Path(rate_file).resolve()),
        "solver": {
            "status": int(status),
            "wall_time_s": float(solver.WallTime()),
            "branches": int(solver.NumBranches()),
            "conflicts": int(solver.NumConflicts()),
        },
        "r_save_scaled": [int(solver.Value(x)) for x in r_save_scaled],
        "r_save": [float(solver.Value(x)) / float(r_scale) for x in r_save_scaled],
        "mem_model": {
            "unit": "GB",
            "normalize_by_per_microbatch_act_mem_gb": float(mem.per_microbatch_act_mem_gb),
            "per_stage_para_mem_gb": float(mem.per_stage_para_mem_gb),
            "per_microbatch_act_mem_gb": float(mem.per_microbatch_act_mem_gb),
            "mem_caps_gb": list(map(float, mem.mem_caps_gb)),
            "para_norm": float(mem.para_norm),
            "act_norm": float(mem.act_norm),
            "caps_norm": list(map(float, mem.caps_norm)),
            "precision": float(1.0) / float(mem.mem_scale),
        },
    }
    # Write a baseline debug payload early; may be overwritten later with replay metrics.
    _write_json(out_dir / "debug.sat_solution.json", sat_summary)

    sched_s = [ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s)) for o in sched_units]
    write_visual_log(str(out_dir / "sat.visual.log"), list(sched_s))

    visual_rate_log = out_dir / "sat.visual.rate.log"
    lines: List[str] = []
    schedule_sorted = sorted(sched_s, key=lambda x: (x.start, x.op.kind, x.op.name))
    for s in schedule_sorted:
        if s.op.kind == "comm":
            rate = float(rate_gbps_by_op.get(s.op, 0.0))
            name = f"{s.op.name}__{_format_rate_suffix_gbps(rate)}"
            lines.append(f"COMM_START {name} {s.start:.6f}")
            lines.append(f"COMM_FINISH {name} {s.end:.6f}")
        elif s.op.kind == "comp":
            evt0 = "COMP_START"
            evt1 = "COMP_FINISH"
            lines.append(f"{evt0} {s.op.name} {s.start:.6f}")
            lines.append(f"{evt1} {s.op.name} {s.end:.6f}")
        elif s.op.kind == "delay":
            lines.append(f"DELAY_START {s.op.name} {s.start:.6f}")
            lines.append(f"DELAY_FINISH {s.op.name} {s.end:.6f}")
    visual_rate_log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        with _suppress_stdio():
            visualize_log(str(visual_rate_log), str(out_dir / "sat.pipeline.html"))
    except Exception:
        try:
            with _suppress_stdio():
                visualize_log(str(out_dir / "sat.visual.log"), str(out_dir / "sat.pipeline.html"))
        except Exception:
            pass

    # Link view HTML + window debug + optional Step4 (rate boost)
    try:
        physical2 = inst.physical_topology
        if physical2 is not None:
            link_ids = sorted([str(k) for k in physical2.link_bandwidth_bps.keys() if str(k).startswith("dcdir_")])
            intervals_by_link: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}
            intervals_by_link_base: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}
            for item in sched_s:
                if item.op.kind != "comm" or item.op.src is None or item.op.dst is None:
                    continue
                links = list(physical2.stage_path_links.get((int(item.op.src), int(item.op.dst)), []))
                rate = float(rate_gbps_by_op.get(item.op, 0.0))
                label = f"{item.op.name}__{_format_rate_suffix_gbps(rate)}"
                for rid in links:
                    intervals_by_link.setdefault(str(rid), []).append((float(item.start), float(item.end), str(label)))
                    intervals_by_link_base.setdefault(str(rid), []).append((float(item.start), float(item.end), str(item.op.name)))

            report: Dict[str, Any] = {"scope": "directed_physical_link", "links": [], "total_overlap_count": 0}
            total_ov = 0
            for rid in link_ids:
                intervals = intervals_by_link.get(str(rid), [])
                ovs = _compute_link_overlaps(intervals)
                total_ov += int(len(ovs))
                report["links"].append({"rid": str(rid), "op_count": int(len(intervals)), "overlap_count": int(len(ovs)), "overlaps": list(ovs)[:50]})
            report["total_overlap_count"] = int(total_ov)
            _write_json(out_dir / "sat.link_view.overlap_report.json", report)
            _render_link_timeline_html(
                out_path=out_dir / "sat.link_view.links.html",
                title="SAT Link View",
                link_ids=link_ids,
                intervals_by_link=intervals_by_link,
                overlap_total=int(total_ov),
            )

            # windows for step4 boost
            comm_rate_by_name = {str(k): float(v) for k, v in comm_rate_gbps.items()}
            win_report: Dict[str, Any] = {"scope": "directed_physical_link", "source": "step3_fixed_rate", "links": []}
            any_over_1pct = False
            for rid in link_ids:
                bw_bps = float(physical2.link_bandwidth_bps.get(str(rid), 0))
                cap_gbps = float(bw_bps) / 1e9 if bw_bps > 0 else 0.0
                windows = _active_set_windows(intervals_by_link_base.get(str(rid), []))
                link_entry: Dict[str, Any] = {"rid": str(rid), "cap_gbps": float(cap_gbps), "window_count": int(len(windows)), "windows": []}
                link_over_1pct = False
                for w in windows:
                    active_ops = list(map(str, w.get("active_ops", [])))
                    rates_in_window = {op: float(comm_rate_by_name.get(str(op), 0.0)) for op in active_ops}
                    sum_rate = float(sum(rates_in_window.values()))
                    if float(cap_gbps) > 0.0 and float(sum_rate) > float(cap_gbps) * 1.01:
                        link_over_1pct = True
                    link_entry["windows"].append(
                        {
                            "start": float(w["start"]),
                            "end": float(w["end"]),
                            "dur": float(w["dur"]),
                            "active_ops": active_ops,
                            "sum_rate_gbps": float(sum_rate),
                            "flows": [{"op": str(op), "rate_gbps": float(rates_in_window.get(str(op), 0.0))} for op in active_ops],
                        }
                    )
                link_entry["over_cap_1pct"] = bool(link_over_1pct)
                if bool(link_over_1pct):
                    any_over_1pct = True
                win_report["links"].append(link_entry)
            win_report["any_link_over_cap_1pct"] = bool(any_over_1pct)
            _write_json(out_dir / "sat.link_view.windows.json", win_report)

            if bool(enable_step4):
                # reuse original step4 logic to generate boosted rate file and re-run solver.
                eps = 1e-12
                # IMPORTANT: include ALL comm ops (including intra-DC comm with 0 duration) so the
                # boosted rate file remains complete and CP-SAT re-run succeeds.
                all_flows: set[str] = set(map(str, comm_rate_by_name.keys()))

                max_inc: Dict[str, float] = {f: float("inf") for f in sorted(all_flows)}
                for lk in win_report.get("links", []):
                    cap = float(lk.get("cap_gbps", 0.0))
                    for w in lk.get("windows", []):
                        active = list(map(str, w.get("active_ops", [])))
                        if not active:
                            continue
                        sum_rate = float(w.get("sum_rate_gbps", 0.0))
                        slack = float(cap) - float(sum_rate)
                        if float(slack) < 0.0:
                            slack = 0.0
                        share = float(slack) / float(len(active))
                        for f in active:
                            prev = float(max_inc.get(str(f), float("inf")))
                            if float(share) < float(prev):
                                max_inc[str(f)] = float(share)

                for f, v in list(max_inc.items()):
                    if v == float("inf") or not (float(v) >= 0.0):
                        max_inc[str(f)] = 0.0

                increasable = sorted([f for f, v in max_inc.items() if float(v) > eps])
                remaining = {f: float(max_inc.get(f, 0.0)) for f in increasable}
                rate_init = {f: float(comm_rate_by_name.get(str(f), 0.0)) for f in sorted(all_flows)}
                rate_final = dict(rate_init)
                while True:
                    positives = [float(v) for v in remaining.values() if float(v) > eps]
                    if not positives:
                        break
                    delta = float(min(positives))
                    if float(delta) <= eps:
                        break
                    for f in list(remaining.keys()):
                        if float(remaining[f]) > eps:
                            rate_final[f] = float(rate_final.get(f, 0.0)) + float(delta)
                            remaining[f] = float(remaining[f]) - float(delta)
                            if float(remaining[f]) < eps:
                                remaining[f] = 0.0

                step4_dir = (out_dir.parent / "step4_rate_boost").resolve()
                step4_dir.mkdir(parents=True, exist_ok=True)

                lines1: List[str] = []
                lines1.append("# columns: flow_name max_increase_gbps rate_init_gbps rate_final_gbps")
                for f in increasable:
                    lines1.append(
                        f"{str(f)} {repr(float(max_inc.get(str(f), 0.0)))} {repr(float(rate_init.get(str(f), 0.0)))} {repr(float(rate_final.get(str(f), float(rate_init.get(str(f), 0.0)))))}"
                    )
                (step4_dir / "increasable_flows.txt").write_text("\n".join(lines1) + "\n", encoding="utf-8")

                lines2: List[str] = []
                lines2.append("# columns: flow_name rate_final_gbps")
                for f in sorted(all_flows):
                    lines2.append(f"{str(f)} {repr(float(rate_final.get(str(f), 0.0)))}")
                (step4_dir / "final_rates_all.txt").write_text("\n".join(lines2) + "\n", encoding="utf-8")

                comm_bytes_i = int(round(float(comm_bytes_ref)))

                def _bottleneck_bps_for_pair(src: int, dst: int) -> float:
                    links = list(physical2.stage_path_links.get((int(src), int(dst)), []))
                    bn = float("inf")
                    for rid in links:
                        bw = float(physical2.link_bandwidth_bps.get(str(rid), 0.0))
                        if bw > 0.0:
                            bn = min(float(bn), float(bw))
                    return float(bn)

                COMM_RE2 = re.compile(r"^Comm_[FB]_(\d+)_(\d+)_(\d+)$")

                rate_file_step4 = step4_dir / "comm_rates.step4_boost.txt"
                lines3: List[str] = []
                lines3.append(f"# base_rate_file={Path(rate_file).resolve()}")
                lines3.append("# derived_from=step4 progressive filling")
                lines3.append(f"# comm_bytes={comm_bytes_i}")
                lines3.append("# columns: comm_name bytes duration_s")

                for name in sorted(all_flows):
                    r = float(rate_final.get(str(name), float(rate_init.get(str(name), 0.0))))
                    row = rate_rows.get(str(name))
                    dur_orig = float(row.duration_s) if row is not None else 0.0
                    dur = float(dur_orig)
                    if float(r) > 0.0 and int(comm_bytes_i) > 0:
                        dur = float(comm_bytes_i) * 8.0 / (float(r) * 1e9)

                    m = COMM_RE2.match(str(name))
                    if m is not None:
                        src = int(m.group(2))
                        dst = int(m.group(3))
                        bn = float(_bottleneck_bps_for_pair(int(src), int(dst)))
                        if bn > 0.0 and bn != float("inf"):
                            min_dur = float(comm_bytes_i) * 8.0 / float(bn)
                            if float(min_dur) > float(dur):
                                dur = float(min_dur)

                    if float(dur) < 0.0:
                        dur = 0.0
                    lines3.append(f"{str(name)} {int(comm_bytes_i)} {repr(float(dur))}")

                rate_file_step4.write_text("\n".join(lines3) + "\n", encoding="utf-8")

                _fixed_rate_cp_sat_solve_with_mem(
                    topo_folder=Path(topo_folder),
                    stages=int(stages),
                    microbatches=int(microbatches),
                    mem=mem,
                    t_fwd_s=float(t_fwd_s),
                    rate_file=Path(rate_file_step4),
                    out_dir=Path(step4_dir),
                    time_limit_s=float(time_limit_s),
                    seed=int(seed),
                    workers=int(workers),
                    optimize_r_save=bool(optimize_r_save),
                    r_save_fixed=(None if bool(optimize_r_save) else list(map(float, list(r_save_fixed or [])))),
                    order_json=None,
                    enable_replay=True,
                    enable_step4=False,
                    replay_rate_mode=str(replay_rate_mode),
                    replay_extra_deps_mode="latest_end_in_window",
                )

    except Exception:
        pass

    # Write order spec from schedule for replay usage
    order_out = _build_order_from_schedule(sched_units, stages=int(stages), microbatches=int(microbatches), comm_split_k=1)
    _write_json(out_dir / "replay.order.json", order_out)
    if order_spec is not None:
        _write_json(out_dir / "replay.order.override.json", order_spec)

    if bool(enable_replay):
        topo_txt = topo_folder / "topology.txt"
        placement_txt = topo_folder / "placement.txt"
        from magellan_solver.core.cp_sat_replay import _read_topology_txt

        topo = _read_topology_txt(str(topo_txt))
        stage2dc = _read_stage2dc_from_placement(placement_txt)[: int(stages)]

        pair_paths: Dict[Tuple[int, int], List[int]] = _build_pair_paths_widest(
            topo=topo,
            stage2dc=stage2dc,
            stages=int(stages),
        )

        replay_log = out_dir / "replay.simulator.visual.log"

        mode_rate = str(replay_rate_mode or "fixed").strip().lower()
        if mode_rate not in ("fixed", "dynamic"):
            raise ValueError(f"invalid replay_rate_mode: {replay_rate_mode!r} (expected 'fixed' or 'dynamic')")

        comm_rate_overrides_bps: Optional[Dict[str, float]] = None
        if mode_rate == "fixed":
            tmp: Dict[str, float] = {}
            for name, rate_gbps in comm_rate_gbps.items():
                rr = float(rate_gbps)
                if rr <= 0.0:
                    continue
                tmp[str(name)] = float(rr) * 1e9
            comm_rate_overrides_bps = tmp

        # Optional: add extra comm dependencies for replay.
        added_edges: List[Tuple[str, str]] = []
        added_edges_for_log: List[Tuple[str, str]] = []
        if replay_extra_deps_mode is not None:
            mode = str(replay_extra_deps_mode)
        else:
            mode = ""

        if mode == "latest_end_in_window":
            # For each comm op C, let pred be the compute op it *originally* depends on.
            # Consider comm ops whose end time falls in (end(pred), start(C)] on any directed link hop along C's path.
            # Choose the one with latest end time (tie: lex by name), then add X -> C.
            COMM_RE = re.compile(r"^Comm_([FB])_(\d+)_(\d+)_(\d+)$")
            times: Dict[str, Tuple[float, float]] = {}
            for it in list(sched_units):
                times[str(it.op.name)] = (float(it.start), float(it.end))

            # comm_name -> (phase, m, src_stage, dst_stage)
            comm_meta: Dict[str, Tuple[str, int, int, int]] = {}
            for name in list(times.keys()):
                m0 = COMM_RE.match(str(name))
                if m0 is None:
                    continue
                comm_meta[str(name)] = (str(m0.group(1)), int(m0.group(2)), int(m0.group(3)), int(m0.group(4)))

            # directed link rid -> comm ops using it
            by_link: Dict[str, List[str]] = {}
            for cname, (_ph, _m, src, dst) in list(comm_meta.items()):
                links = list(physical.stage_path_links.get((int(src), int(dst)), []))
                for rid in links:
                    by_link.setdefault(str(rid), []).append(str(cname))

            def _stagepair_key(cname: str) -> Optional[Tuple[str, int, int]]:
                meta = comm_meta.get(str(cname))
                if meta is None:
                    return None
                ph, _m, src, dst = meta
                return (str(ph), int(src), int(dst))

            for cname, (ph, m, src, dst) in list(comm_meta.items()):
                # predecessor compute op name
                pred = f"{str(ph)}_{int(m)}_{int(src)}"
                pred_itv = times.get(str(pred))
                comm_itv = times.get(str(cname))
                if pred_itv is None or comm_itv is None:
                    continue
                pred_end = float(pred_itv[1])
                comm_start = float(comm_itv[0])

                if not (float(comm_start) >= float(pred_end)):
                    continue

                links = list(physical.stage_path_links.get((int(src), int(dst)), []))
                best: Optional[Tuple[float, str]] = None

                for rid in links:
                    for other in by_link.get(str(rid), []):
                        if str(other) == str(cname):
                            continue
                        other_itv = times.get(str(other))
                        if other_itv is None:
                            continue
                        other_end = float(other_itv[1])
                        if not (float(pred_end) < float(other_end) <= float(comm_start)):
                            continue
                        cand = (float(other_end), str(other))
                        if best is None:
                            best = cand
                        else:
                            if float(cand[0]) > float(best[0]):
                                best = cand
                            elif float(cand[0]) == float(best[0]) and str(cand[1]) < str(best[1]):
                                best = cand

                if best is None:
                    continue

                other_name = str(best[1])
                edge = (str(other_name), str(cname))
                added_edges.append(edge)

                # Do not log same-stage-pair edges (these are typically covered by the stage-pair comm order).
                if _stagepair_key(str(other_name)) == _stagepair_key(str(cname)):
                    continue
                added_edges_for_log.append(edge)

        # Deduplicate edges (stable) and write log (header + "A B" lines).
        def _dedup(xs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
            seen: set[Tuple[str, str]] = set()
            out: List[Tuple[str, str]] = []
            for a, b in xs:
                key = (str(a), str(b))
                if key in seen:
                    continue
                seen.add(key)
                out.append(key)
            return out

        added_edges = _dedup(list(added_edges))
        added_edges_for_log = _dedup(list(added_edges_for_log))
        if mode == "latest_end_in_window":
            lines_added: List[str] = []
            lines_added.append("# Added replay dependencies (format: A B means B executes after A)")
            for a, b in list(added_edges_for_log):
                lines_added.append(f"{str(a)} {str(b)}")
            (out_dir / "replay.added_deps.txt").write_text("\n".join(lines_added) + "\n", encoding="utf-8")

        t0_replay = time.perf_counter()
        with _suppress_stdio():
            replay_ms = float(
                _replay_on_simulator(
                topo,
                stage2dc=list(map(int, list(stage2dc))),
                stages=int(stages),
                microbatches=int(microbatches),
                t_fwd_s=float(t_fwd_s),
                r_save_scaled=[int(solver.Value(x)) for x in r_save_scaled],
                ls=None,
                total_layers=None,
                comm_bytes=float(comm_bytes_ref),
                pair_paths=dict(pair_paths),
                sat_schedule=list(sched_units),
                out_visual_log=str(replay_log),
                order_override=(dict(order_spec) if order_spec is not None else None),
                comm_rate_overrides_bps=(dict(comm_rate_overrides_bps) if comm_rate_overrides_bps is not None else None),
                extra_dependency_edges=(list(added_edges) if added_edges else None),
                include_delay_ops=True,
                enable_notifications=False,
                validate_complete=True,
                enforce_compute_order_deps=True,
                use_compute_order_as_priority=True,
                delay_time_s_by_pair=None,
                path_policy="widest",
                comm_split_k=1,
                )
            )
        t1_replay = time.perf_counter()

        # Append replay metrics close to makespan for easy inspection.
        try:
            sat_summary["replay_makespan_s"] = float(replay_ms)
            sat_summary["replay_wall_time_s"] = float(t1_replay - t0_replay)
            if mode == "latest_end_in_window":
                sat_summary["replay_added_deps_file"] = "replay.added_deps.txt"
                sat_summary["replay_added_deps_count"] = int(len(added_edges_for_log))
            _write_json(out_dir / "debug.sat_solution.json", sat_summary)
        except Exception:
            pass

        # Render replay-time pipeline and link-view HTMLs (best-effort).
        try:
            if replay_log.exists():
                with _suppress_stdio():
                    visualize_log(str(replay_log), str(out_dir / "replay.pipeline.html"))
        except Exception:
            pass

        try:
            if replay_log.exists():
                # Parse Comm_* intervals from replay visual log.
                starts: Dict[str, float] = {}
                ends: Dict[str, float] = {}
                for raw in replay_log.read_text(encoding="utf-8").splitlines():
                    parts = raw.strip().split()
                    if len(parts) < 3:
                        continue
                    evt, name = parts[0], parts[1]
                    if not str(name).startswith("Comm_"):
                        continue
                    try:
                        ts = float(parts[2])
                    except Exception:
                        continue
                    if evt == "COMM_START":
                        starts[str(name)] = float(ts)
                    elif evt == "COMM_FINISH":
                        ends[str(name)] = float(ts)

                comm_itv: Dict[str, Tuple[float, float]] = {}
                for name, st in starts.items():
                    en = ends.get(str(name))
                    if en is None:
                        continue
                    if float(en) < float(st):
                        continue
                    comm_itv[str(name)] = (float(st), float(en))

                link_ids = sorted([str(k) for k in physical.link_bandwidth_bps.keys() if str(k).startswith("dcdir_")])
                intervals_by_link: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}
                for name, (st, en) in comm_itv.items():
                    pair = _parse_comm_name_to_stagepair(str(name))
                    if pair is None:
                        continue
                    links = list(physical.stage_path_links.get((int(pair[0]), int(pair[1])), []))
                    for rid in links:
                        intervals_by_link.setdefault(str(rid), []).append((float(st), float(en), str(name)))

                report: Dict[str, Any] = {"scope": "directed_physical_link", "source": "replay", "links": [], "total_overlap_count": 0}
                total_ov = 0
                for rid in link_ids:
                    intervals = intervals_by_link.get(str(rid), [])
                    ovs = _compute_link_overlaps(intervals)
                    total_ov += int(len(ovs))
                    report["links"].append({"rid": str(rid), "op_count": int(len(intervals)), "overlap_count": int(len(ovs)), "overlaps": list(ovs)[:50]})
                report["total_overlap_count"] = int(total_ov)
                _write_json(out_dir / "replay.link_view.overlap_report.json", report)
                _render_link_timeline_html(
                    out_path=out_dir / "replay.link_view.links.html",
                    title="Replay Link View",
                    link_ids=link_ids,
                    intervals_by_link=intervals_by_link,
                    overlap_total=int(total_ov),
                )

                # Windowed bandwidth validation for replay (rate may change over time).
                try:
                    # Build per-comm constant-rate segments from replay visual log.
                    # Segment schema: (start_s, end_s, comm_name, rate_gbps)
                    segs_by_comm: Dict[str, List[Tuple[float, float, float]]] = {}
                    start_by_comm: Dict[str, float] = {}
                    last_t_by_comm: Dict[str, float] = {}
                    cur_rate_gbps_by_comm: Dict[str, float] = {}

                    for raw in replay_log.read_text(encoding="utf-8").splitlines():
                        parts = raw.strip().split()
                        if len(parts) < 3:
                            continue
                        evt, name = parts[0], parts[1]
                        if not str(name).startswith("Comm_"):
                            continue
                        try:
                            ts = float(parts[2])
                        except Exception:
                            continue

                        if evt == "COMM_START":
                            start_by_comm[str(name)] = float(ts)
                            last_t_by_comm[str(name)] = float(ts)
                            # rate will be set by COMM_RATE_CHANGE
                            continue

                        if evt == "COMM_RATE_CHANGE":
                            if len(parts) < 4:
                                continue
                            if str(name) not in last_t_by_comm:
                                continue
                            try:
                                rate_bps = float(parts[3])
                            except Exception:
                                continue
                            prev_t = float(last_t_by_comm[str(name)])
                            prev_rate = cur_rate_gbps_by_comm.get(str(name))
                            if prev_rate is not None and float(ts) > float(prev_t):
                                segs_by_comm.setdefault(str(name), []).append((float(prev_t), float(ts), float(prev_rate)))
                            last_t_by_comm[str(name)] = float(ts)
                            cur_rate_gbps_by_comm[str(name)] = float(rate_bps) / 1e9
                            continue

                        if evt == "COMM_FINISH":
                            if str(name) not in last_t_by_comm:
                                continue
                            prev_t = float(last_t_by_comm[str(name)])
                            prev_rate = cur_rate_gbps_by_comm.get(str(name))
                            if prev_rate is None:
                                prev_rate = 0.0
                            if float(ts) > float(prev_t):
                                segs_by_comm.setdefault(str(name), []).append((float(prev_t), float(ts), float(prev_rate)))
                            # cleanup
                            last_t_by_comm.pop(str(name), None)
                            cur_rate_gbps_by_comm.pop(str(name), None)
                            continue

                    # Convert to per-link segments (each comm occupies all links on its path).
                    segs_by_link: Dict[str, List[Tuple[float, float, str, float]]] = {rid: [] for rid in link_ids}
                    for comm_name, segs in segs_by_comm.items():
                        pair = _parse_comm_name_to_stagepair(str(comm_name))
                        if pair is None:
                            continue
                        links = list(physical.stage_path_links.get((int(pair[0]), int(pair[1])), []))
                        if not links:
                            continue
                        for st, en, rate_gbps in list(segs):
                            if not (float(en) > float(st)):
                                continue
                            for rid in links:
                                segs_by_link.setdefault(str(rid), []).append((float(st), float(en), str(comm_name), float(rate_gbps)))

                    # Build windows per link using all segment boundaries.
                    win_report: Dict[str, Any] = {"scope": "directed_physical_link", "source": "replay", "links": []}
                    any_over_1pct = False
                    eps = 1e-12

                    for rid in link_ids:
                        bw_bps = float(physical.link_bandwidth_bps.get(str(rid), 0.0))
                        cap_gbps = float(bw_bps) / 1e9 if bw_bps > 0 else 0.0
                        segs = list(segs_by_link.get(str(rid), []))

                        # collect boundaries
                        bounds: List[float] = []
                        for st, en, _nm, _rg in segs:
                            if float(en) > float(st) + eps:
                                bounds.append(float(st))
                                bounds.append(float(en))
                        bounds = sorted(set(bounds))

                        link_entry: Dict[str, Any] = {"rid": str(rid), "cap_gbps": float(cap_gbps), "window_count": 0, "windows": []}
                        link_over_1pct = False

                        for i in range(len(bounds) - 1):
                            wst = float(bounds[i])
                            wen = float(bounds[i + 1])
                            if not (float(wen) > float(wst) + eps):
                                continue
                            # active segments that fully cover this window
                            active: Dict[str, float] = {}
                            for st, en, nm, rg in segs:
                                if float(st) <= float(wst) + eps and float(en) >= float(wen) - eps:
                                    active[str(nm)] = float(rg)
                            if not active:
                                continue
                            sum_rate = float(sum(active.values()))
                            over = bool(float(cap_gbps) > 0.0 and float(sum_rate) > float(cap_gbps) * 1.01)
                            if over:
                                link_over_1pct = True
                            link_entry["windows"].append(
                                {
                                    "start": float(wst),
                                    "end": float(wen),
                                    "dur": float(wen) - float(wst),
                                    "active_ops": sorted(active.keys()),
                                    "sum_rate_gbps": float(sum_rate),
                                    "flows": [{"op": str(k), "rate_gbps": float(v)} for k, v in sorted(active.items())],
                                    "over_cap_1pct": bool(over),
                                }
                            )

                        link_entry["window_count"] = int(len(link_entry["windows"]))
                        link_entry["over_cap_1pct"] = bool(link_over_1pct)
                        if bool(link_over_1pct):
                            any_over_1pct = True
                        win_report["links"].append(link_entry)

                    win_report["any_link_over_cap_1pct"] = bool(any_over_1pct)
                    _write_json(out_dir / "replay.link_view.windows.json", win_report)
                except Exception:
                    pass
        except Exception:
            pass


# ------------------------- runner main -------------------------


def _build_tag(
    *,
    topo_folder: Path,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    mem: MemModel,
) -> str:
    topo_tag = os.path.basename(os.path.normpath(str(topo_folder)))
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    rnd = secrets.token_hex(3)

    mem_tag = f"memGB{mem.mem_caps_gb[0]:g}" if len(set(mem.mem_caps_gb)) == 1 else "memGBmix"
    act_tag = f"act{mem.per_microbatch_act_mem_gb:g}GB"
    para_tag = f"para{mem.per_stage_para_mem_gb:g}GB"
    comm_tag = f"bytes{int(comm_bytes)}"
    return f"cfr_{topo_tag}_S{int(stages)}_N{int(microbatches)}_{comm_tag}_{mem_tag}_{act_tag}_{para_tag}_t{ts}_{rnd}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo-folder", type=str, required=True)
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--comm-bytes", type=float, required=True)
    ap.add_argument("--t-fwd-s", type=float, required=True)

    ap.add_argument("--mem", type=float, nargs="+", required=True, help="per-stage memory cap in GB (float), 1 value broadcasts")
    ap.add_argument("--per-microbatch-act-mem", type=float, required=True, help="activation memory per microbatch in GB (scalar)")
    ap.add_argument("--per-stage-para-mem", type=float, required=True, help="static parameter memory per stage in GB (scalar)")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)

    ap.add_argument("--step1-time-limit", type=float, required=True)
    ap.add_argument("--step3-time-limit", type=float, required=True)

    ap.add_argument("--step3-optimize-r-save", action="store_true", default=True, help="default on")
    ap.add_argument("--no-step3-optimize-r-save", dest="step3_optimize_r_save", action="store_false")
    ap.add_argument("--step3-r-save", type=float, nargs="+", default=[1.0])
    ap.add_argument("--step3-enable-replay", action="store_true", default=False)

    ap.add_argument("--max-iters-per-stage", type=int, default=200)
    ap.add_argument("--max-total-iters", type=int, default=2000)

    ap.add_argument("--enable-step4", action="store_true", default=True)
    ap.add_argument("--disable-step4", dest="enable_step4", action="store_false")

    ap.add_argument(
        "--replay-rate-mode",
        type=str,
        default="fixed",
        choices=("fixed", "dynamic"),
        help="step3/step4 replay comm rate model: fixed=use SAT input rates; dynamic=bandwidth competition",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to magellan_solver/outputs/cfra/<tag>)",
    )

    args = ap.parse_args()

    topo_folder = Path(args.topo_folder).resolve()
    if not (topo_folder / "topology.txt").exists() or not (topo_folder / "placement.txt").exists():
        raise SystemExit(f"topo-folder must contain topology.txt + placement.txt: {topo_folder}")

    stages = int(args.stages)
    microbatches = int(args.microbatches)
    comm_bytes = float(args.comm_bytes)
    t_fwd_s = float(args.t_fwd_s)

    mem_model = _build_mem_model(
        stages=int(stages),
        mem_caps_gb=list(map(float, list(args.mem))),
        per_microbatch_act_mem_gb=float(args.per_microbatch_act_mem),
        per_stage_para_mem_gb=float(args.per_stage_para_mem),
    )

    # Output root (respect explicit --out-dir, otherwise write under magellan_solver/outputs/cfra/<tag>).
    tag = _build_tag(
        topo_folder=topo_folder,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_bytes=float(comm_bytes),
        mem=mem_model,
    )
    if args.out_dir:
        out_root = Path(args.out_dir).resolve()
    else:
        result_root = Path(_REPO_ROOT) / "magellan_solver" / "outputs" / "cfra"
        out_root = (result_root / tag).resolve()

    meta = _run_pipeline(
        topo_folder=topo_folder,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_bytes=float(comm_bytes),
        t_fwd_s=float(t_fwd_s),
        mem_model=mem_model,
        seed=int(args.seed),
        workers=int(args.workers),
        step1_time_limit=float(args.step1_time_limit),
        step3_time_limit=float(args.step3_time_limit),
        step3_optimize_r_save=bool(args.step3_optimize_r_save),
        step3_r_save=list(map(float, list(args.step3_r_save))),
        step3_enable_replay=bool(args.step3_enable_replay),
        max_iters_per_stage=int(args.max_iters_per_stage),
        max_total_iters=int(args.max_total_iters),
        enable_step4=bool(args.enable_step4),
        out_root=Path(out_root),
        tag=str(tag),
        replay_rate_mode=str(args.replay_rate_mode),
    )

    def _read_wall_time_s(p: Path) -> Optional[float]:
        try:
            obj = _read_json(p)
            if not isinstance(obj, dict):
                return None
            solver = obj.get("solver")
            if not isinstance(solver, dict):
                return None
            v = solver.get("wall_time_s")
            if v is None:
                return None
            return float(v)
        except Exception:
            return None

    out_root_p = Path(str(meta.get("out_dir", out_root))).resolve() if isinstance(meta, dict) else Path(out_root).resolve()
    t1 = _read_wall_time_s(out_root_p / "step1_baseline" / "debug.sat_solution.json")
    if t1 is not None:
        print(f"step1_baseline solve_time_s={float(t1):.6f}")

    t3 = _read_wall_time_s(out_root_p / "step3_fixed_rate" / "debug.sat_solution.json")
    if t3 is not None:
        print(f"step3_fixed_rate solve_time_s={float(t3):.6f}")

    t4 = _read_wall_time_s(out_root_p / "step4_rate_boost" / "debug.sat_solution.json")
    if t4 is not None:
        print(f"step4_rate_boost solve_time_s={float(t4):.6f}")

    print(f"out_dir={str(out_root_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CrossPipe solver (CP-SAT without per-link exclusivity + topology replay).

User requirements implemented:
- CP-SAT model similar to `contention_free_schedule`, but without per-link NoOverlap.
  (Only per-stage compute exclusivity is enforced.)
- r_save is fixed to 1.0.
- Comm model is selectable (applies to BOTH CP-SAT durations and replay behavior):
        - fullspeed: CP-SAT uses physical bottleneck; replay uses dynamic fair-share competition.
        - conservative: CP-SAT uses conservative stage-pair effective bandwidth (same formula as conservative_contention);
            replay uses fixed-rate overrides derived from the same conservative formula.
- Replay on topology to get the "real" makespan.
- Replay keeps memory constraints disabled (existing behavior) but records per-stage peak memory.
- Outputs: replay pipeline HTML + replay link-view HTML + summary time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Ensure the repository root (containing the `magellan_solver/` package directory) is importable.
# This file lives at magellan_solver/baselines/*.py (2 levels below repo root).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from magellan_solver.core.topology import Topology
from magellan_solver.core.pipeline_model import (
    CP_SAT_SCALE,
    MEM_EPS_TICKS,
    R_SAVE_SCALE,
    Instance as PipelineInstance,
    OpId,
    ScheduledOp,
    _load_physical_topology,
    build_ops_and_deps,
    write_visual_log,
)
from magellan_solver.core.cp_sat_replay import (
    _compute_link_overlaps,
    _parse_comm_name_to_stagepair,
    _read_comm_intervals_from_visual_log,
    _render_link_timeline_html,
    _replay_on_simulator,
)
from magellan_solver.schedulers.cfs import (
    _make_comm_overrides_from_pair,
    _make_delay_overrides_from_pair,
    _round_0p1,
)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def _read_stage2dc_from_placement_txt(placement_path: str) -> List[int]:
    if not os.path.exists(str(placement_path)):
        raise FileNotFoundError(f"placement.txt not found: {placement_path}")
    with open(str(placement_path), "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line.startswith("stage2dc:"):
                continue
            payload = line.split(":", 1)[1].strip()
            if payload.startswith("["):
                import ast

                return list(map(int, ast.literal_eval(payload)))
            return [int(x.strip()) for x in payload.split(",") if x.strip()]
    raise ValueError(f"stage2dc not found in {placement_path}")


def _read_stage2dc_list(topo_folder: str, *, stages: int) -> List[int]:
    placement_path = os.path.join(str(topo_folder), "placement.txt")
    stage2dc = _read_stage2dc_from_placement_txt(str(placement_path))
    if len(stage2dc) < int(stages):
        raise ValueError(f"placement stage2dc length {len(stage2dc)} < stages {stages}")
    return list(map(int, stage2dc[: int(stages)]))


def _read_dc_topology(topo_folder: str) -> Topology:
    topo_path = os.path.join(str(topo_folder), "topology.txt")
    topo = Topology()
    with open(str(topo_path), "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("seed:") or line.startswith("#"):
                continue
            if not line.startswith("link"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            a = int(parts[1])
            b = int(parts[2])
            bw = float(parts[3].split("=", 1)[1])
            delay = float(parts[4].split("=", 1)[1])
            topo.add_node(int(a), 0)
            topo.add_node(int(b), 0)
            topo.add_link(int(a), int(b), float(bw), float(delay))
    return topo


def _build_pair_paths(
    *,
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    path_policy: str,
) -> Dict[Tuple[int, int], List[int]]:
    pair_paths: Dict[Tuple[int, int], List[int]] = {}
    for s in range(int(stages) - 1):
        for src, dst in ((s, s + 1), (s + 1, s)):
            dc_src = int(stage2dc[int(src)])
            dc_dst = int(stage2dc[int(dst)])
            if dc_src == dc_dst:
                pair_paths[(int(src), int(dst))] = [int(dc_src)]
                continue
            path = topo.get_path_by_policy(int(dc_src), int(dc_dst), policy=str(path_policy))
            if not path:
                raise ValueError(f"no path from DC {dc_src} to DC {dc_dst} under policy={path_policy}")
            pair_paths[(int(src), int(dst))] = list(map(int, path))
    return pair_paths


def _count_adjacent_stagepair_flows_on_links(
    *,
    physical: Any,
    stage2dc: Sequence[int],
    stages: int,
) -> Dict[str, int]:
    """Count directed adjacent stage-pair flows per directed physical link.

    Matches conservative_contention: each directed adjacent stage-pair is one flow.
    """
    counts: Dict[str, int] = {}
    stage_path_links: Dict[Tuple[int, int], List[str]] = getattr(physical, "stage_path_links", {})
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                continue
            links = list(stage_path_links.get((int(src), int(dst)), []))
            if not links:
                raise ValueError(f"missing stage_path_links for stage pair {src}->{dst}")
            for rid in links:
                counts[str(rid)] = int(counts.get(str(rid), 0)) + 1
    return counts


def _conservative_pair_bottleneck_bps(
    *,
    physical: Any,
    stage2dc: Sequence[int],
    stages: int,
) -> Tuple[Dict[Tuple[int, int], float], Dict[str, int]]:
    """Return (pair_bn_bps, flow_count_by_link) for directed adjacent stage-pairs."""
    link_bw: Dict[str, float] = {str(k): float(v) for k, v in getattr(physical, "link_bandwidth_bps", {}).items()}
    stage_path_links: Dict[Tuple[int, int], List[str]] = getattr(physical, "stage_path_links", {})

    flow_count_by_link = _count_adjacent_stagepair_flows_on_links(
        physical=physical,
        stage2dc=stage2dc,
        stages=int(stages),
    )

    pair_bn_bps: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_bn_bps[(int(src), int(dst))] = float("inf")
                continue
            links = list(stage_path_links.get((int(src), int(dst)), []))
            if not links:
                raise ValueError(f"missing stage_path_links for stage pair {src}->{dst}")
            bn = float("inf")
            for rid in links:
                bw = float(link_bw.get(str(rid), 0.0))
                if bw <= 0.0:
                    raise ValueError(f"missing/invalid bandwidth for link {rid}")
                k = int(flow_count_by_link.get(str(rid), 1))
                if k <= 0:
                    k = 1
                eff = float(bw) / float(k)
                bn = min(float(bn), float(eff))
            if not (bn > 0.0 and bn < float("inf")):
                raise ValueError(f"invalid conservative bottleneck for stage pair {src}->{dst} (bn={bn})")
            pair_bn_bps[(int(src), int(dst))] = float(bn)

    return pair_bn_bps, flow_count_by_link


def _build_conservative_rate_overrides_bps(
    *,
    stages: int,
    microbatches: int,
    comm_split_k: int,
    stage2dc: Sequence[int],
    physical: Any,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    pair_bn_bps, flow_count_by_link = _conservative_pair_bottleneck_bps(
        physical=physical,
        stage2dc=stage2dc,
        stages=int(stages),
    )

    out: Dict[str, float] = {}
    k = int(comm_split_k)
    for s in range(int(stages) - 1):
        for m in range(int(microbatches)):
            for (ph, src, dst) in (("F", s, s + 1), ("B", s + 1, s)):
                if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                    continue
                rr = float(pair_bn_bps[(int(src), int(dst))])
                if k <= 1:
                    out[OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None).name] = float(rr)
                else:
                    for seg in range(int(k)):
                        out[
                            OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=int(seg)).name
                        ] = float(rr)
    return out, {str(k): int(v) for k, v in flow_count_by_link.items()}


def _render_replay_link_view(
    *,
    out_dir: str,
    physical: Any,
    replay_log: str,
) -> None:
    link_ids = sorted([str(k) for k in physical.link_bandwidth_bps.keys() if str(k).startswith("dcdir_")])

    comm_itv = _read_comm_intervals_from_visual_log(str(replay_log))
    intervals_by_link: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}

    for name, (st, en) in comm_itv.items():
        pair = _parse_comm_name_to_stagepair(str(name))
        if pair is None:
            continue
        links = list(physical.stage_path_links.get((int(pair[0]), int(pair[1])), []))
        for rid in links:
            intervals_by_link.setdefault(str(rid), []).append((float(st), float(en), str(name)))

    report: Dict[str, Any] = {"scope": "directed_physical_link", "links": [], "total_overlap_count": 0}
    total_ov = 0
    for rid in link_ids:
        intervals = intervals_by_link.get(str(rid), [])
        ovs = _compute_link_overlaps(intervals)
        total_ov += int(len(ovs))
        report["links"].append(
            {
                "rid": str(rid),
                "op_count": int(len(intervals)),
                "overlap_count": int(len(ovs)),
                "overlaps": list(ovs)[:50],
            }
        )
    report["total_overlap_count"] = int(total_ov)

    _write_json(os.path.join(str(out_dir), "competition.link_view.overlap_report.json"), report)
    _render_link_timeline_html(
        out_path=Path(out_dir) / "competition.link_view.links.html",
        title="Replay Link View (competition)",
        link_ids=link_ids,
        intervals_by_link=intervals_by_link,
        overlap_total=int(total_ov),
    )


def solve_cross_pipe(
    *,
    topo_folder: str,
    stages: int,
    microbatches: int,
    mem_caps_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    comm_bytes: float,
    t_fwd_s: float,
    time_limit_s: float,
    seed: int,
    workers: int,
    path_policy: str,
    comm_round_decimals: int,
    comm_model: str,
) -> Tuple[List[ScheduledOp], float, Dict[str, Any]]:
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    if int(stages) <= 0:
        raise ValueError("stages must be positive")
    if int(microbatches) <= 0:
        raise ValueError("microbatches must be positive")
    if float(t_fwd_s) <= 0:
        raise ValueError("t_fwd_s must be positive")
    if float(per_microbatch_act_mem_gb) <= 0.0:
        raise ValueError("per_microbatch_act_mem must be positive (GB)")
    if float(per_stage_para_mem_gb) < 0.0:
        raise ValueError("per_stage_para_mem must be >= 0 (GB)")

    stage2dc = _read_stage2dc_list(str(topo_folder), stages=int(stages))
    physical = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy=str(path_policy))

    bits = float(comm_bytes) * 8.0

    pair_bn_bps_conservative: Optional[Dict[Tuple[int, int], float]] = None
    flow_count_by_link: Optional[Dict[str, int]] = None
    if str(comm_model) == "conservative":
        pair_bn_bps_conservative, flow_count_by_link = _conservative_pair_bottleneck_bps(
            physical=physical,
            stage2dc=stage2dc,
            stages=int(stages),
        )
        flow_count_by_link = {str(k): int(v) for k, v in (flow_count_by_link or {}).items()}
    elif str(comm_model) == "fullspeed":
        pair_bn_bps_conservative = None
        flow_count_by_link = None
    else:
        raise ValueError("comm_model must be one of: fullspeed, conservative")

    pair_comm_units_base: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_comm_units_base[(int(src), int(dst))] = 0.0
                continue
            if str(comm_model) == "conservative":
                bn_eff = float((pair_bn_bps_conservative or {}).get((int(src), int(dst)), 0.0))
                if bn_eff <= 0.0:
                    raise ValueError(f"missing/invalid conservative bottleneck for stage pair {src}->{dst}")
                t_s = float(bits) / float(bn_eff)
            else:
                bn = float(physical.stage_path_bottleneck_bps.get((int(src), int(dst)), 0.0))
                if bn <= 0.0:
                    raise ValueError(f"missing/invalid bottleneck for stage pair {src}->{dst}")
                t_s = float(bits) / float(bn)
            u = float(t_s) / float(t_fwd_s)
            if int(comm_round_decimals) >= 0:
                u = round(float(u), int(comm_round_decimals))
            pair_comm_units_base[(int(src), int(dst))] = float(u)

    pair_comm_units = dict(pair_comm_units_base)

    # Note: conservative model is already applied by using per-link flow_count and
    # taking the bottleneck effective bandwidth. No extra scaling here.

    pair_delay_units: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_delay_units[(int(src), int(dst))] = 0.0
                continue
            delay_s = float(physical.stage_path_delay_s.get((int(src), int(dst)), 0.0))
            pair_delay_units[(int(src), int(dst))] = float(delay_s) / float(t_fwd_s)

    duration_overrides: Dict[OpId, float] = {}
    duration_overrides.update(
        _make_comm_overrides_from_pair(
            stages=int(stages),
            microbatches=int(microbatches),
            pair_comm_time_units=pair_comm_units,
        )
    )
    duration_overrides.update(
        _make_delay_overrides_from_pair(
            stages=int(stages),
            microbatches=int(microbatches),
            pair_delay_time_units=pair_delay_units,
        )
    )

    inst = PipelineInstance(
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
        topo_folder=str(topo_folder),
        comm_bytes=int(comm_bytes),
        physical_topology=physical,
        t_fwd_s=float(t_fwd_s),
        include_delay_ops=True,
    )

    durations, deps = build_ops_and_deps(inst, duration_overrides=duration_overrides)

    tick_scale = int(CP_SAT_SCALE)
    r_scale = int(R_SAVE_SCALE)

    def to_int(x: float) -> int:
        return int(round(float(x) * float(tick_scale)))

    max_d = 0.0
    for _op, d in durations.items():
        max_d = max(float(max_d), float(d))
    horizon = to_int(float(microbatches) * float(stages) * (1.0 + 3.0 + 2.0 * max_d) + 10.0) + int(MEM_EPS_TICKS)

    model = cp_model.CpModel()

    # Fixed r_save=1.0 for all stages.
    r_save_vars = [model.NewIntVar(r_scale, r_scale, f"r_save_s{s}") for s in range(int(stages))]

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if op.kind == "comp" and op.phase == "B":
            # With r_save==1, dur_B == 2 (in t_fwd units).
            d = int(2 * tick_scale)
            model.Add(e_var == s_var + int(d))
            itv = model.NewIntervalVar(s_var, int(d), e_var, f"itv_{op.name}")
        else:
            d = to_int(float(dur))
            model.Add(e_var == s_var + int(d))
            itv = model.NewIntervalVar(s_var, int(d), e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    for op, preds in deps.items():
        for p in preds:
            model.Add(start[op] >= end[p])

    # Strict microbatch order (same semantics as contention_free_schedule).
    for s in range(int(stages)):
        for m in range(1, int(microbatches)):
            f_prev = OpId(kind="comp", phase="F", microbatch=int(m - 1), stage=int(s))
            f_cur = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
            b_prev = OpId(kind="comp", phase="B", microbatch=int(m - 1), stage=int(s))
            b_cur = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
            model.Add(start[f_cur] >= end[f_prev])
            model.Add(start[b_cur] >= end[b_prev])

    def comm_id(ph: str, m: int, src: int, dst: int) -> OpId:
        return OpId(kind="comm", phase=str(ph), microbatch=int(m), stage=-1, src=int(src), dst=int(dst), seg=None)

    for s in range(int(stages) - 1):
        for m in range(1, int(microbatches)):
            model.Add(start[comm_id("F", m, s, s + 1)] >= end[comm_id("F", m - 1, s, s + 1)])
            model.Add(start[comm_id("B", m, s + 1, s)] >= end[comm_id("B", m - 1, s + 1, s)])

    # CrossPipe: only per-stage compute exclusivity, NO per-link NoOverlap.
    for s in range(int(stages)):
        itvs = []
        for m in range(int(microbatches)):
            itvs.append(interval[OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))])
            itvs.append(interval[OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))])
        model.AddNoOverlap(list(itvs))

    # Memory model (same as contention_free_schedule; normalized by per_microbatch_act_mem; r_save fixed to 1).
    # Use higher precision so small param/act ratios don't round to 0.
    mem_scale = 1000

    act_int = int(mem_scale)  # act_norm == 1.0
    para_int = int(round((float(per_stage_para_mem_gb) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))
    act_norm = float(act_int) / float(mem_scale)
    para_norm = float(para_int) / float(mem_scale)

    mem_caps_int: List[int] = []
    mem_caps_norm: List[float] = []
    mem_caps_gb_list = list(map(float, list(mem_caps_gb)))
    if len(mem_caps_gb_list) == 1:
        mem_caps_gb_list = [float(mem_caps_gb_list[0]) for _ in range(int(stages))]
    if len(mem_caps_gb_list) != int(stages):
        raise ValueError("mem_caps_gb must have length 1 or stages")

    for x in mem_caps_gb_list:
        if float(x) <= 0.0:
            raise ValueError("mem caps must be positive (GB)")
        xi = int(round((float(x) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))
        mem_caps_int.append(int(xi))
        mem_caps_norm.append(float(xi) / float(mem_scale))

    mem_eps_ticks = int(MEM_EPS_TICKS)
    for s in range(int(stages)):
        act_itvs: List["cp_model.IntervalVar"] = []
        demands: List["cp_model.IntVar"] = []

        z0 = model.NewIntVar(0, 0, f"mem_zero_s{s}")
        hz = model.NewIntVar(horizon, horizon, f"mem_hz_s{s}")
        sz = model.NewIntVar(horizon, horizon, f"mem_size_s{s}")
        model.Add(sz == hz - z0)
        para_itv = model.NewIntervalVar(z0, sz, hz, f"para_mem_s{s}")
        para_dem = model.NewIntVar(0, para_int * r_scale, f"para_dem_s{s}")
        model.Add(para_dem == int(para_int) * int(r_scale))
        act_itvs.append(para_itv)
        demands.append(para_dem)

        for m in range(int(microbatches)):
            f = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
            b = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)

            dem = model.NewIntVar(0, act_int * r_scale, f"act_dem_s{s}_m{m}")
            model.Add(dem == int(act_int) * r_save_vars[int(s)])
            demands.append(dem)

        cap = int(mem_caps_int[int(s)]) * int(r_scale)
        if int(para_int) > int(mem_caps_int[int(s)]):
            raise ValueError(
                "infeasible memory: per_stage_para_mem exceeds --mem after normalization by per_microbatch_act_mem "
                f"(stage={s}, para={para_norm:.1f}, cap={mem_caps_norm[int(s)]:.1f})"
            )
        model.AddCumulative(act_itvs, demands, int(cap))

    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=int(m), stage=0)] for m in range(int(microbatches))]
    model.AddMaxEquality(makespan, end_b0)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no feasible schedule found (status={solver.StatusName(status)})")

    sched: List[ScheduledOp] = []
    for op in durations:
        st = float(solver.Value(start[op])) / float(tick_scale)
        en = float(solver.Value(end[op])) / float(tick_scale)
        sched.append(ScheduledOp(op=op, start=float(st), end=float(en)))

    ms = float(solver.Value(makespan)) / float(tick_scale)

    mem_meta = {
        "unit": "GB",
        "normalize_by_per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "normalized_precision": float(1.0) / float(mem_scale),
        "per_stage_para_mem_norm": float(para_norm),
        "per_microbatch_act_mem_norm": float(act_norm),
        "mem_caps_norm": list(map(float, mem_caps_norm)),
        "mem_scale": int(mem_scale),
        "r_scale": int(r_scale),
    }

    if flow_count_by_link is not None:
        mem_meta["conservative_flow_count_by_link"] = dict(flow_count_by_link)

    return sched, ms, mem_meta


def run_cross_pipe(
    *,
    topo_folder: str,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    comm_model: str = "fullspeed",
    time_limit_s: float = 60.0,
    seed: int = 0,
    workers: int = 8,
    comm_round_decimals: int = 2,
    path_policy: str = "widest",
    render_html: bool = True,
    out_dir: Optional[str] = None,
    out_root: str = os.path.join(_REPO_ROOT, "magellan_solver", "outputs", "cross_pipe"),
    experiment_folder: str = "cross_pipe",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")

    topo_folder = str(Path(topo_folder).resolve())

    if out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uniq = int(time.time() * 1_000_000) % 1_000_000
        rid = run_id or f"run_{ts}_S{int(stages)}_N{int(microbatches)}_seed{int(seed)}_{uniq:06d}"
        out_dir = os.path.join(str(out_root), str(experiment_folder), str(rid))
    os.makedirs(str(out_dir), exist_ok=True)

    # Persist basic inputs + copy topology/placement for each run (best-effort).
    try:
        topo_txt = os.path.join(str(topo_folder), "topology.txt")
        placement_txt = os.path.join(str(topo_folder), "placement.txt")
        if os.path.exists(topo_txt):
            shutil.copy2(topo_txt, os.path.join(str(out_dir), "topology.txt"))
        if os.path.exists(placement_txt):
            shutil.copy2(placement_txt, os.path.join(str(out_dir), "placement.txt"))
    except Exception:
        pass

    stage2dc = _read_stage2dc_list(str(topo_folder), stages=int(stages))
    topo = _read_dc_topology(str(topo_folder))
    pair_paths = _build_pair_paths(topo=topo, stage2dc=stage2dc, stages=int(stages), path_policy=str(path_policy))
    physical = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy=str(path_policy))

    mem_caps_gb = list(map(float, list(mem_gb)))

    inputs_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "api": "run_cross_pipe",
        "topo_folder": str(topo_folder),
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "comm_model": str(comm_model),
        "time_limit_s": float(time_limit_s),
        "seed": int(seed),
        "workers": int(workers),
        "comm_round_decimals": int(comm_round_decimals),
        "path_policy": str(path_policy),
        "render_html": bool(render_html),
        "stage2dc": list(map(int, stage2dc)),
    }
    _write_json(os.path.join(str(out_dir), "inputs.json"), inputs_payload)

    sched_units, ms_units, mem_meta = solve_cross_pipe(
        topo_folder=str(topo_folder),
        stages=int(stages),
        microbatches=int(microbatches),
        mem_caps_gb=list(mem_caps_gb),
        per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
        per_stage_para_mem_gb=float(per_stage_para_mem_gb),
        comm_bytes=float(comm_bytes),
        t_fwd_s=float(t_fwd_s),
        time_limit_s=float(time_limit_s),
        seed=int(seed),
        workers=int(workers),
        path_policy=str(path_policy),
        comm_round_decimals=int(comm_round_decimals),
        comm_model=str(comm_model),
    )

    sched_path = os.path.join(str(out_dir), "schedule.json")
    _write_json(
        str(sched_path),
        [{"op": x.op.name, "start": float(x.start), "end": float(x.end)} for x in sched_units],
    )

    sat_log = os.path.join(str(out_dir), "sat.visual.log")
    sched_s = [ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s)) for o in sched_units]
    write_visual_log(str(sat_log), list(sched_s))

    comm_rate_overrides_bps: Optional[Dict[str, float]] = None
    flow_count_by_link: Optional[Dict[str, int]] = None
    if str(comm_model) == "conservative":
        comm_rate_overrides_bps, flow_count_by_link = _build_conservative_rate_overrides_bps(
            stages=int(stages),
            microbatches=int(microbatches),
            comm_split_k=1,
            stage2dc=list(map(int, stage2dc)),
            physical=physical,
        )

    replay_log = os.path.join(str(out_dir), "replay.simulator.visual.log")
    r_save_scaled = [int(R_SAVE_SCALE) for _ in range(int(stages))]

    replay_ms_s = float(
        _replay_on_simulator(
            topo,
            stage2dc=list(map(int, stage2dc)),
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd_s=float(t_fwd_s),
            r_save_scaled=r_save_scaled,
            ls=None,
            total_layers=None,
            comm_bytes=float(comm_bytes),
            pair_paths=dict(pair_paths),
            sat_schedule=list(sched_units),
            out_visual_log=str(replay_log),
            order_override=None,
            comm_rate_overrides_bps=(None if comm_rate_overrides_bps is None else dict(comm_rate_overrides_bps)),
            include_delay_ops=True,
            enable_notifications=False,
            validate_complete=False,
            enforce_compute_order_deps=True,
            use_compute_order_as_priority=True,
            delay_time_s_by_pair=None,
            path_policy=str(path_policy),
            comm_split_k=1,
        )
    )

    files: Dict[str, Any] = {
        "inputs": "inputs.json",
        "schedule": os.path.relpath(str(sched_path), str(out_dir)),
        "sat_visual_log": os.path.relpath(str(sat_log), str(out_dir)),
        "replay_visual_log": os.path.relpath(str(replay_log), str(out_dir)),
        "replay_peak_mem": "replay.peak_mem.json",
        "competition_pipeline_html": None,
        "competition_link_view_html": None,
    }

    if bool(render_html):
        try:
            from magellan_solver.core.visualizer import visualize_log

            out_html = os.path.join(str(out_dir), "competition.pipeline.html")
            visualize_log(str(replay_log), str(out_html))
            files["competition_pipeline_html"] = os.path.relpath(str(out_html), str(out_dir))
        except Exception:
            pass

        try:
            _render_replay_link_view(out_dir=str(out_dir), physical=physical, replay_log=str(replay_log))
            files["competition_link_view_html"] = "competition.link_view.links.html"
        except Exception:
            pass

    meta = {
        "out_dir": str(out_dir),
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "comm_model": str(comm_model),
        "path_policy": str(path_policy),
        "memory_normalization": dict(mem_meta),
        "r_save": [1.0 for _ in range(int(stages))],
        "sat_makespan_units": float(ms_units),
        "sat_makespan_s": float(ms_units) * float(t_fwd_s),
        "replay_makespan_s": float(replay_ms_s),
        "files": dict(files),
    }
    if flow_count_by_link is not None:
        meta["conservative_flow_count_by_link"] = dict(flow_count_by_link)
    _write_json(os.path.join(str(out_dir), "summary.json"), meta)

    return dict(meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo-folder", type=str, required=True, help="folder containing topology.txt and placement.txt")
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--comm-bytes", type=float, required=True)
    ap.add_argument("--t-fwd-s", type=float, default=1.0)

    ap.add_argument(
        "--mem",
        type=float,
        nargs="+",
        required=True,
        help="per-stage memory capacity in GB (float). Provide 1 value to broadcast to all stages.",
    )
    ap.add_argument("--per-microbatch-act-mem", type=float, required=True)
    ap.add_argument("--per-stage-para-mem", type=float, required=True)

    ap.add_argument(
        "--comm-model",
        type=str,
        choices=["fullspeed", "conservative"],
        default="fullspeed",
        help="comm duration model used in CP-SAT",
    )

    # Note: comm_model controls BOTH CP-SAT comm durations and replay comm behavior.
    # - fullspeed: CP-SAT uses physical bottleneck; replay uses dynamic fair-share competition.
    # - conservative: CP-SAT uses conservative stage-pair effective bandwidth; replay uses fixed-rate overrides
    #   derived from the same conservative formula.

    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--comm-round-decimals", type=int, default=2)
    ap.add_argument("--path-policy", type=str, choices=["widest", "shortest_hop"], default="widest")

    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument(
        "--render-html",
        action="store_true",
        default=True,
        help="render competition pipeline HTML and link-view HTML (default: enabled)",
    )
    ap.add_argument("--no-render-html", dest="render_html", action="store_false")

    args = ap.parse_args()

    res = run_cross_pipe(
        topo_folder=str(args.topo_folder),
        stages=int(args.stages),
        microbatches=int(args.microbatches),
        comm_bytes=float(args.comm_bytes),
        t_fwd_s=float(args.t_fwd_s),
        mem_gb=list(map(float, list(args.mem))),
        per_microbatch_act_mem_gb=float(args.per_microbatch_act_mem),
        per_stage_para_mem_gb=float(args.per_stage_para_mem),
        comm_model=str(args.comm_model),
        time_limit_s=float(args.time_limit),
        seed=int(args.seed),
        workers=int(args.workers),
        comm_round_decimals=int(args.comm_round_decimals),
        path_policy=str(args.path_policy),
        render_html=bool(args.render_html),
        out_dir=(None if args.out_dir is None else str(args.out_dir)),
    )

    print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

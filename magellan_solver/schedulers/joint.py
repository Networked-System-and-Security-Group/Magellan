"""Placement search + schedule evaluation (Solver-side).

This module migrates the placement enumeration / estimator / pruning logic from
`magellan_solver/placement/search.py`, while replacing the
subprocess replay step with in-process function calls to Evaluation solvers.

Key constraints (user request):
- Must not import or use any legacy prototype code.
- Must keep estimator formulas + pruning/stop behavior identical to search.py.
- For each replay candidate placement, run BOTH schedulers and record both results.

Outputs are written under a single output directory. The layout intentionally
matches the original placement_search tool where practical:
- estimator_formulas.md
- search_inputs.json
- placement_artifacts.json
- placement_results.jsonl / placement_results.csv
- placement_scatter.png
- replay_inputs/<placement_id>/{topology.txt, placement.txt}
- replay_runs/<placement_id>/{schedule/, rate_allocation/}

"""

from __future__ import annotations

import os
import sys
import time
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from magellan_solver.placement.enumeration import enumerate_contiguous_placements
from magellan_solver.placement.estimators import estimate_for_placement
from magellan_solver.placement.estimators import evaluation_to_row as _evaluation_to_row
from magellan_solver.placement.lp_feasibility import stage_pair_flows_feasible_within_t_with_stats
from magellan_solver.placement.io_utils import (
    ensure_dir,
    read_topology_txt,
    write_json,
    write_jsonl,
    write_summary_csv,
    write_placement_txt,
)
from magellan_solver.placement.models import PlacementEvaluation
from magellan_solver.placement.plotting import plot_search_results

from magellan_solver.schedulers.cfs import run_contention_free_schedule
from magellan_solver.schedulers.cfra import run_contention_free_with_rate_allocation
from magellan_solver.core.pipeline_model import (
    build_physical_topology_from_topology_and_stage2dc,
)


def _req(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise KeyError(f"missing required key: {key}")
    return mapping[key]


def _write_formula_note(out_dir: str) -> None:
    # Keep text identical to magellan_solver/Methods/placement_search/search_placements.py
    formula_text = """# Estimator Formulas

## 1. Stage-pair Aggregate Competition Estimator

For each communication op, earliest start and finish tail are computed only from a SINGLE microbatch's dependency chain.
No other microbatch contributes to these two quantities.

- earliest_start(op) = total time of the same microbatch prefix before op starts
- finish_tail(op) = total time of the same microbatch suffix after op finishes

For a forward communication Comm_F_s,s+1:

- prefix includes forward compute/comm/delay needed to reach stage s
- suffix includes this link's propagation delay, later forward path, then backward path of the same microbatch

For a backward communication Comm_B_s,s-1:

- prefix includes the same microbatch forward path up to stage s, then later-stage backward path up to stage s
- suffix includes this link's propagation delay and the remaining backward path of the same microbatch

For each adjacent stage-pair aggregate flow g = (direction, src_stage, dst_stage):

- total_bytes(g) = microbatch_count_on_pair * comm_bytes
- start_time(g) = earliest_start(first microbatch comm on this stage-pair)
- finish_tail(g) = finish_tail(last microbatch comm on this stage-pair)

During aggregate-flow competition replay on the topology:

- active_count(e, t) = number of active aggregate flows using directed link e at time t
- share_bw(e, g, t) = bw(e) / active_count(e, t)
- send_rate(g, t) = min over all links e on path(g) of share_bw(e, g, t)

The simulator advances in events and integrates bytes over time until all aggregate flows finish sending.

- finish_send(g) = time when aggregate flow g has transmitted all total_bytes(g)
- estimate_end(g) = finish_send(g) + finish_tail(g)

Overall stage-pair estimate:

- stage_pair_estimate = max over aggregate flows g of estimate_end(g)

## 1.5 Compute-Limit Lower Bound

For each stage s:

- stage_first_start(s) = earliest_start(F_s) for the single-microbatch prefix model
- stage_last_tail(s) = finish_tail(B_s) for the single-microbatch suffix model
- stage_total_compute(s) = sum over all microbatches m of [ duration(F_m_s) + duration(B_m_s) ]
- stage_compute_limit(s) = stage_first_start(s) + stage_total_compute(s) + stage_last_tail(s)

Overall compute-limit bound:

- compute_limit_estimate = max over stages s of stage_compute_limit(s)

Final reported values:

- reported_stage_pair_estimate = max(stage_pair_estimate, compute_limit_estimate)
- reported_link_level_estimate = max(link_level_estimate, compute_limit_estimate)

## 2. Link-level Estimator

For each directed physical link L:

- total_bytes(L) = sum of bytes of all communication ops whose route uses L
- earliest_start(L) = min earliest_start(op) over all comm ops using L
- shortest_tail(L) = min finish_tail(op) over all comm ops using L
- transport_time(L) = total_bytes(L) * 8 / bandwidth(L)
- estimate_end(L) = earliest_start(L) + transport_time(L) + shortest_tail(L)

Overall link-level estimate:

- link_level_estimate = max over links L of estimate_end(L)

## Durations Used in the Single-microbatch Chain

- forward compute duration = t_fwd_s
- backward compute duration = 2 * t_fwd_s
- comm send duration(stage pair) = comm_bytes * 8 / route_bottleneck_bandwidth_bps
- delay duration(stage pair) = sum of propagation delays on the route
"""
    with open(os.path.join(out_dir, "estimator_formulas.md"), "w", encoding="utf-8") as handle:
        handle.write(formula_text)


def _write_flow_breakdown_report(out_dir: str, artifacts_payload: Dict[str, Dict[str, object]]) -> None:
    # Keep behavior aligned with magellan_solver/Methods/placement_search/search_placements.py
    lines: List[str] = [
        "# Flow Prefix and Tail Breakdown",
        "",
        "This report lists, for each placement and each flow, the prefix components contributing to earliest_start and the suffix components contributing to finish_tail.",
        "",
    ]

    for placement_id in sorted(artifacts_payload.keys()):
        payload = artifacts_payload[placement_id]
        stage2dc = payload.get("stage2dc", [])
        lines.append(f"## {placement_id}")
        lines.append("")
        lines.append(f"stage2dc: {stage2dc}")
        lines.append("")

        flow_breakdown_debug = payload.get("flow_breakdown_debug", {})
        if not isinstance(flow_breakdown_debug, dict):
            continue

        def _sort_key(flow_id: str) -> Tuple[int, int, int]:
            parts = str(flow_id).split("_")
            direction_rank = 0 if parts[0] == "F" else 1
            src_stage = int(parts[1].replace("s", ""))
            dst_stage = int(parts[3].replace("s", ""))
            return (direction_rank, src_stage, dst_stage)

        for flow_id in sorted(flow_breakdown_debug.keys(), key=_sort_key):
            flow_payload = flow_breakdown_debug[flow_id]
            prefix_components = flow_payload.get("prefix_components", [])
            tail_components = flow_payload.get("tail_components", [])
            lines.append(f"### {flow_id}")
            lines.append("")
            lines.append(f"microbatch_count: {int(flow_payload.get('microbatch_count', 0))}")
            lines.append(f"earliest_start_s: {flow_payload.get('earliest_start_s', 0.0):.12f}")
            lines.append(f"finish_tail_s: {flow_payload.get('finish_tail_s', 0.0):.12f}")
            lines.append("")
            lines.append("Prefix components:")
            lines.append("")
            lines.append("| item | seconds |")
            lines.append("| --- | ---: |")
            for item in prefix_components:
                lines.append(f"| {item['label']} | {float(item['seconds']):.12f} |")
            lines.append(f"| Total | {float(flow_payload.get('prefix_total_s', 0.0)):.12f} |")
            lines.append("")
            lines.append("Tail components:")
            lines.append("")
            lines.append("| item | seconds |")
            lines.append("| --- | ---: |")
            for item in tail_components:
                lines.append(f"| {item['label']} | {float(item['seconds']):.12f} |")
            lines.append(f"| Total | {float(flow_payload.get('tail_total_s', 0.0)):.12f} |")
            lines.append("")

    write_json(
        os.path.join(out_dir, "flow_breakdown_index.json"),
        {
            "placements": sorted(artifacts_payload.keys()),
            "report_file": "flow_prefix_tail_breakdown.md",
        },
    )
    with open(os.path.join(out_dir, "flow_prefix_tail_breakdown.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _write_bottleneck_breakdown_logs(
    out_dir: str,
    *,
    artifacts_payload: Dict[str, Dict[str, object]],
    evaluations: Sequence[PlacementEvaluation],
) -> None:
    """Write detailed estimator breakdown per placement.

    Output layout:
      bottleneck_breakdown/<placement_id>.json
      bottleneck_breakdown_index.json

    This is intended for programmatic inspection and plotting.
    """

    eval_by_id: Dict[str, Dict[str, object]] = {}
    for ev in evaluations:
        eval_by_id[str(ev.placement_id)] = {
            "placement_id": str(ev.placement_id),
            "stage2dc": list(map(int, ev.stage2dc)),
            "dc_pair_estimate_s": float(ev.dc_pair_estimate_s),
            "link_level_estimate_s": float(ev.link_level_estimate_s),
            "compute_limit_estimate_s": float(ev.compute_limit_estimate_s),
            "dc_pair_bottleneck_key": str(ev.dc_pair_bottleneck_key),
            "link_level_bottleneck_key": str(ev.link_level_bottleneck_key),
            "compute_limit_bottleneck_key": str(ev.compute_limit_bottleneck_key),
        }

    out_folder = os.path.join(str(out_dir), "bottleneck_breakdown")
    ensure_dir(str(out_folder))

    index: Dict[str, object] = {
        "placements": [],
        "folder": "bottleneck_breakdown",
        "schema": {
            "dc_pair": "per stage-pair aggregate-flow estimator",
            "link_level": "per directed-link link-level estimator",
        },
    }

    def _as_dict(obj: object) -> Dict[str, object]:
        if isinstance(obj, dict):
            return obj
        return {}

    for placement_id in sorted(artifacts_payload.keys()):
        payload = _as_dict(artifacts_payload[placement_id])
        stage2dc = payload.get("stage2dc", [])

        flow_breakdown = _as_dict(payload.get("flow_breakdown_debug", {}))
        routes = _as_dict(payload.get("routes", {}))
        dc_pair_debug = _as_dict(payload.get("dc_pair_debug", {}))
        link_level_debug = _as_dict(payload.get("link_level_debug", {}))

        # ---- dc_pair breakdown (by adjacent stage-pair aggregate flow) ----
        dc_pairs: List[Dict[str, object]] = []
        for key, dbg_obj in dc_pair_debug.items():
            dbg = _as_dict(dbg_obj)
            flow_id = str(key)  # matches FlowTemplate.flow_id (e.g., F_s0_to_s1)
            fb = _as_dict(flow_breakdown.get(flow_id, {}))

            src_stage = int(dbg.get("src_stage", fb.get("src_stage", -1)))
            dst_stage = int(dbg.get("dst_stage", fb.get("dst_stage", -1)))
            direction = "F" if str(flow_id).startswith("F_") else ("B" if str(flow_id).startswith("B_") else str(fb.get("direction", "")))

            # Stage-pair route (for convenience; path in dc_pair_debug is already present).
            route_key = f"{src_stage}->{dst_stage}"
            route_dbg = _as_dict(routes.get(route_key, {}))

            prefix_components = fb.get("prefix_components", [])
            tail_components = fb.get("tail_components", [])

            dc_pairs.append(
                {
                    "aggregate_id": str(key),
                    "flow_id": str(flow_id),
                    "direction": str(direction),
                    "src_stage": int(src_stage),
                    "dst_stage": int(dst_stage),
                    "src_dc": int(dbg.get("src_dc", -1)),
                    "dst_dc": int(dbg.get("dst_dc", -1)),
                    "path": dbg.get("path", route_dbg.get("path", [])),
                    "path_bandwidths_bps": dbg.get("path_bandwidths_bps", []),
                    "route_bottleneck_bandwidth_bps": float(dbg.get("route_bottleneck_bandwidth_bps", route_dbg.get("bottleneck_bandwidth_bps", 0.0))),
                    "start_time_s": float(dbg.get("start_time_s", 0.0)),
                    "send_duration_s": float(dbg.get("send_duration_s", 0.0)),
                    "finish_send_s": float(dbg.get("finish_send_s", 0.0)),
                    "finish_tail_s": float(dbg.get("finish_tail_s", 0.0)),
                    "estimate_end_s": float(dbg.get("estimate_end_s", dbg.get("estimate_s", 0.0))),
                    "prefix_total_s": float(fb.get("prefix_total_s", 0.0)),
                    "tail_total_s": float(fb.get("tail_total_s", 0.0)),
                    "prefix_components": prefix_components,
                    "tail_components": tail_components,
                    # Helpful decomposition: start + send + tail
                    "decomposition_s": {
                        "start_time_s": float(dbg.get("start_time_s", 0.0)),
                        "send_duration_s": float(dbg.get("send_duration_s", 0.0)),
                        "finish_tail_s": float(dbg.get("finish_tail_s", 0.0)),
                        "sum": float(dbg.get("start_time_s", 0.0)) + float(dbg.get("send_duration_s", 0.0)) + float(dbg.get("finish_tail_s", 0.0)),
                    },
                }
            )

        dc_pairs.sort(key=lambda it: float(it.get("estimate_end_s", 0.0)), reverse=True)

        # ---- link_level breakdown (by directed physical link) ----
        links: List[Dict[str, object]] = []
        for link_key, agg_obj in link_level_debug.items():
            agg = _as_dict(agg_obj)
            contrib_ids = agg.get("contributing_flow_ids", [])
            flow_list: List[Dict[str, object]] = []
            if isinstance(contrib_ids, list):
                for fid in contrib_ids:
                    fb = _as_dict(flow_breakdown.get(str(fid), {}))
                    flow_list.append(
                        {
                            "flow_id": str(fid),
                            "direction": str(fb.get("direction", "")),
                            "src_stage": int(fb.get("src_stage", -1)),
                            "dst_stage": int(fb.get("dst_stage", -1)),
                            "microbatch": int(fb.get("microbatch", -1)),
                            "microbatch_count": int(fb.get("microbatch_count", 0)),
                            "earliest_start_s": float(fb.get("earliest_start_s", 0.0)),
                            "finish_tail_s": float(fb.get("finish_tail_s", 0.0)),
                            "prefix_total_s": float(fb.get("prefix_total_s", 0.0)),
                            "tail_total_s": float(fb.get("tail_total_s", 0.0)),
                            "prefix_components": fb.get("prefix_components", []),
                            "tail_components": fb.get("tail_components", []),
                        }
                    )

            links.append(
                {
                    "link_key": str(link_key),
                    "path": agg.get("path", []),
                    "bandwidth_bps": float(agg.get("bandwidth_bps", 0.0)),
                    "total_bytes": float(agg.get("total_bytes", 0.0)),
                    "earliest_start_s": float(agg.get("earliest_start_s", 0.0)),
                    "transport_s": float(agg.get("transport_s", 0.0)),
                    "finish_send_s": float(agg.get("finish_send_s", 0.0)),
                    "shortest_tail_s": float(agg.get("shortest_tail_s", 0.0)),
                    "estimate_end_s": float(agg.get("estimate_end_s", agg.get("estimate_s", 0.0))),
                    "contributing_flow_ids": list(contrib_ids) if isinstance(contrib_ids, list) else [],
                    "contributing_stage_pairs": agg.get("contributing_stage_pairs", []),
                    "flows": flow_list,
                    "decomposition_s": {
                        "earliest_start_s": float(agg.get("earliest_start_s", 0.0)),
                        "transport_s": float(agg.get("transport_s", 0.0)),
                        "shortest_tail_s": float(agg.get("shortest_tail_s", 0.0)),
                        "sum": float(agg.get("earliest_start_s", 0.0)) + float(agg.get("transport_s", 0.0)) + float(agg.get("shortest_tail_s", 0.0)),
                    },
                }
            )

        links.sort(key=lambda it: float(it.get("estimate_end_s", 0.0)), reverse=True)

        out_path = os.path.join(out_folder, f"{placement_id}.json")
        write_json(
            str(out_path),
            {
                "placement_id": str(placement_id),
                "stage2dc": stage2dc,
                "evaluation": eval_by_id.get(str(placement_id), {}),
                "dc_pair": {
                    "bottleneck_key": str(eval_by_id.get(str(placement_id), {}).get("dc_pair_bottleneck_key", "")),
                    "items": dc_pairs,
                },
                "link_level": {
                    "bottleneck_key": str(eval_by_id.get(str(placement_id), {}).get("link_level_bottleneck_key", "")),
                    "items": links,
                },
            },
        )

        index["placements"].append(
            {
                "placement_id": str(placement_id),
                "stage2dc": stage2dc,
                "file": os.path.join("bottleneck_breakdown", f"{placement_id}.json"),
            }
        )

    write_json(os.path.join(str(out_dir), "bottleneck_breakdown_index.json"), index)


def _assign_ranks(evaluations: Sequence[PlacementEvaluation]) -> List[PlacementEvaluation]:
    by_id: Dict[str, PlacementEvaluation] = {item.placement_id: item for item in evaluations}

    for rank, item in enumerate(sorted(evaluations, key=lambda row: row.dc_pair_estimate_s), start=1):
        by_id[item.placement_id] = replace(by_id[item.placement_id], dc_pair_rank=int(rank))
    for rank, item in enumerate(sorted(evaluations, key=lambda row: row.link_level_estimate_s), start=1):
        by_id[item.placement_id] = replace(by_id[item.placement_id], link_level_rank=int(rank))
    return list(by_id.values())


def _top_k_union(evaluations: Sequence[PlacementEvaluation], k: int) -> List[PlacementEvaluation]:
    dc_best = sorted(evaluations, key=lambda row: row.dc_pair_estimate_s)[: int(k)]
    link_best = sorted(evaluations, key=lambda row: row.link_level_estimate_s)[: int(k)]
    merged: Dict[str, PlacementEvaluation] = {}
    for rank, item in enumerate(dc_best, start=1):
        labels = list(merged.get(item.placement_id, item).selected_by)
        labels.append(f"stage_pair#{rank}")
        merged[item.placement_id] = replace(item, selected_by=tuple(labels))
    for rank, item in enumerate(link_best, start=1):
        base = merged.get(item.placement_id, item)
        labels = list(base.selected_by)
        labels.append(f"link_level#{rank}")
        merged[item.placement_id] = replace(base, selected_by=tuple(labels))
    return list(merged.values())


def _default_out_dir(*, out_root: str, experiment_folder: str, run_id: Optional[str], stages: int, microbatches: int) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    uniq = int(time.time() * 1_000_000) % 1_000_000
    rid = run_id or f"run_{ts}_S{int(stages)}_N{int(microbatches)}_{uniq:06d}"
    return str(Path(out_root) / experiment_folder / rid)


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def _magellan_best_makespan_s(
    *,
    schedule_makespan_s: Optional[float],
    rate_step4_makespan_s: Optional[float],
) -> Tuple[Optional[float], Optional[str]]:
    """Best makespan per user spec.

    - If both exist: take min
    - If only one exists: take the existing one
    - If neither exists: invalid (None)
    Returns (best_makespan_s, best_method) where best_method in {"schedule", "step4"}.
    """

    a = _safe_float(schedule_makespan_s)
    b = _safe_float(rate_step4_makespan_s)
    if a is None and b is None:
        return None, None
    if a is None:
        return float(b), "step4"
    if b is None:
        return float(a), "schedule"
    if float(a) <= float(b):
        return float(a), "schedule"
    return float(b), "step4"


def _run_solvers_for_candidate(
    *,
    out_dir: str,
    topology_txt: str,
    topo_obj: Any,
    stage2dc: Tuple[int, ...],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    seed: int,
    workers: int,
    schedule_time_limit_s: float,
    rate_step1_time_limit_s: float,
    rate_step3_time_limit_s: float,
    step3_optimize_r_save: bool,
    enable_step4: bool,
    path_policy: str,
) -> Dict[str, Any]:
    placement_id = "p_" + "-".join(str(int(dc)) for dc in stage2dc)

    # Persist inputs for reproducibility (matching original tool layout).
    input_dir = Path(out_dir) / "replay_inputs" / placement_id
    ensure_dir(str(input_dir))
    topo_dst = input_dir / "topology.txt"
    if not topo_dst.exists():
        topo_dst.write_text(Path(topology_txt).read_text(encoding="utf-8"), encoding="utf-8")
    write_placement_txt(str(input_dir / "placement.txt"), stage2dc)

    runs_root = Path(out_dir) / "replay_runs" / placement_id
    ensure_dir(str(runs_root))

    # Build PhysicalTopology for this placement.
    stage2dc_dict = {int(i): int(stage2dc[int(i)]) for i in range(int(stages))}
    physical = build_physical_topology_from_topology_and_stage2dc(
        topo=topo_obj,
        stages=int(stages),
        stage2dc=dict(stage2dc_dict),
        path_policy=str(path_policy),
    )

    results: Dict[str, Any] = {
        "placement_id": placement_id,
        "schedule": None,
        "rate_allocation": None,
        "magellan": {
            "schedule_makespan_s": None,
            "rate_step4_makespan_s": None,
            "best_makespan_s": None,
            "best_method": None,
        },
    }

    # Solver A: contention-free schedule (single CP-SAT)
    sched_out = runs_root / "schedule"
    try:
        sched_meta = run_contention_free_schedule(
            physical_topology=physical,
            stage2dc=dict(stage2dc_dict),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_bytes=float(comm_bytes),
            t_fwd_s=float(t_fwd_s),
            mem_gb=list(map(float, list(mem_gb))),
            per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
            per_stage_para_mem_gb=float(per_stage_para_mem_gb),
            time_limit_s=float(schedule_time_limit_s),
            seed=int(seed),
            workers=int(workers),
            path_policy=str(path_policy),
            optimize_r_save=True,
            render_html=True,
            out_dir=str(sched_out),
            experiment_folder="",
            run_id=None,
        )
        results["schedule"] = dict(sched_meta)
    except Exception as exc:
        write_json(str(sched_out / "error.json"), {"error": str(exc)})
        results["schedule"] = {"error": str(exc), "out_dir": str(sched_out)}

    # Solver B: contention-free with rate allocation (Step1/2/3/4)
    rate_out = runs_root / "rate_allocation"
    try:
        rate_meta = run_contention_free_with_rate_allocation(
            physical_topology=physical,
            stage2dc=dict(stage2dc_dict),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_bytes=float(comm_bytes),
            t_fwd_s=float(t_fwd_s),
            mem_gb=list(map(float, list(mem_gb))),
            per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
            per_stage_para_mem_gb=float(per_stage_para_mem_gb),
            seed=int(seed),
            workers=int(workers),
            step1_time_limit_s=float(rate_step1_time_limit_s),
            step3_time_limit_s=float(rate_step3_time_limit_s),
            step3_optimize_r_save=bool(step3_optimize_r_save),
            step3_enable_replay=False,
            enable_step4=bool(enable_step4),
            out_dir=str(rate_out),
            experiment_folder="",
            run_id=None,
        )
        results["rate_allocation"] = dict(rate_meta)
    except Exception as exc:
        write_json(str(rate_out / "error.json"), {"error": str(exc)})
        results["rate_allocation"] = {"error": str(exc), "out_dir": str(rate_out)}

    # Summarize best makespan per spec.
    schedule_makespan_s = None
    sched_payload = results.get("schedule")
    if isinstance(sched_payload, dict):
        schedule_makespan_s = _safe_float(sched_payload.get("makespan_s"))

    step4_makespan_s = None
    rate_payload = results.get("rate_allocation")
    if isinstance(rate_payload, dict):
        step4 = rate_payload.get("step4")
        if isinstance(step4, dict):
            step4_makespan_s = _safe_float(step4.get("makespan_s"))

    best_ms, best_method = _magellan_best_makespan_s(
        schedule_makespan_s=schedule_makespan_s,
        rate_step4_makespan_s=step4_makespan_s,
    )
    mag = results.get("magellan")
    if isinstance(mag, dict):
        mag["schedule_makespan_s"] = schedule_makespan_s
        mag["rate_step4_makespan_s"] = step4_makespan_s
        mag["best_makespan_s"] = best_ms
        mag["best_method"] = best_method

    write_json(str(runs_root / "solver_results.json"), results)
    return results


def run_placement_schedule_search(
    *,
    topology_txt: str,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    dc_stage_capacities: Optional[Sequence[int]] = None,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    schedule_time_limit_s: float = 60.0,
    rate_step1_time_limit_s: float = 60.0,
    rate_step3_time_limit_s: float = 60.0,
    seed: int = 0,
    workers: int = 8,
    k: int = 5,
    path_policy: str = "widest",
    skip_cp_sat_when_lp_infeasible: bool = False,
    write_flow_breakdown_md: bool = False,
    step3_optimize_r_save: bool = True,
    enable_step4: bool = True,
    out_dir: Optional[str] = None,
    out_root: str = str(Path("magellan_solver") / "outputs" / "joint"),
    experiment_folder: str = "placement_search",
    run_id: Optional[str] = None,
) -> str:
    out_dir = out_dir or _default_out_dir(
        out_root=str(out_root),
        experiment_folder=str(experiment_folder),
        run_id=run_id,
        stages=int(stages),
        microbatches=int(microbatches),
    )
    ensure_dir(str(out_dir))
    _write_formula_note(str(out_dir))

    # Load capacities from Topos/<name>/capacities.txt by default.
    from magellan_solver.core.capacities import (  # type: ignore
        load_and_validate_dc_stage_capacities,
        parse_dc_nodes_from_topology_txt,
        validate_dc_ids_contiguous,
    )

    if dc_stage_capacities is None:
        topo_folder = str(Path(str(topology_txt)).resolve().parent)
        dc_stage_capacities = load_and_validate_dc_stage_capacities(topo_folder=str(topo_folder), stages=int(stages))
        capacities_source = os.path.join(str(topo_folder), "capacities.txt")
    else:
        # Validate provided capacities match the topology DC ids and stage count.
        dc_nodes = parse_dc_nodes_from_topology_txt(str(topology_txt))
        dc_count = validate_dc_ids_contiguous(set(dc_nodes))
        caps_list = list(map(int, list(dc_stage_capacities)))
        if len(caps_list) != int(dc_count):
            raise ValueError(
                "dc_stage_capacities length must match topology DC count: "
                f"len(caps)={len(caps_list)} dc_count={dc_count}"
            )
        if sum(int(x) for x in caps_list) != int(stages):
            raise ValueError(
                "sum(dc_stage_capacities) must equal number of stages (PP): "
                f"sum={sum(int(x) for x in caps_list)} stages={int(stages)}"
            )
        dc_stage_capacities = caps_list
        capacities_source = "<provided>"

    topo = read_topology_txt(str(topology_txt), list(map(int, list(dc_stage_capacities))))
    placements = enumerate_contiguous_placements(int(stages), list(map(int, list(dc_stage_capacities))))

    evaluations: List[PlacementEvaluation] = []
    artifacts_payload: Dict[str, Dict[str, object]] = {}
    artifacts_by_id: Dict[str, object] = {}

    for stage2dc in placements:
        evaluation, artifacts = estimate_for_placement(
            stage2dc=stage2dc,
            topo=topo,
            stages=int(stages),
            microbatches=int(microbatches),
            comm_bytes=float(comm_bytes),
            t_fwd_s=float(t_fwd_s),
            path_policy=str(path_policy),
        )
        evaluations.append(evaluation)
        artifacts_by_id[evaluation.placement_id] = artifacts
        artifacts_payload[evaluation.placement_id] = {
            "stage2dc": list(map(int, stage2dc)),
            "flows": [flow.__dict__ for flow in artifacts.flows],
            "aggregate_flows": [asdict(flow) for flow in artifacts.aggregate_flows],
            "flow_breakdown_debug": artifacts.flow_breakdown_debug,
            "dc_pair_debug": artifacts.dc_pair_debug,
            "link_level_debug": artifacts.link_level_debug,
            "compute_limit_debug": artifacts.compute_limit_debug,
            "routes": {
                f"{src}->{dst}": {
                    "src_stage": int(route.src_stage),
                    "dst_stage": int(route.dst_stage),
                    "src_dc": int(route.src_dc),
                    "dst_dc": int(route.dst_dc),
                    "path": list(map(int, route.path)),
                    "bottleneck_bandwidth_bps": float(route.bottleneck_bandwidth_bps),
                }
                for (src, dst), route in artifacts.routed_stage_pairs.items()
            },
        }

    evaluations = _assign_ranks(evaluations)
    replay_candidates = _top_k_union(evaluations, int(k))

    replay_updates: Dict[str, PlacementEvaluation] = {}
    solver_artifacts: Dict[str, Dict[str, Any]] = {}

    best_prior_magellan_t_s: Optional[float] = None

    for candidate in replay_candidates:
        candidate_to_run = candidate
        if best_prior_magellan_t_s is not None:
            lp_feasible, lp_solve_time_s = stage_pair_flows_feasible_within_t_with_stats(
                T=float(best_prior_magellan_t_s),
                topology=topo,
                aggregate_flows=artifacts_by_id[candidate.placement_id].aggregate_flows,
            )
            candidate_to_run = replace(
                candidate_to_run,
                lp_bound_t_s=float(best_prior_magellan_t_s),
                lp_feasible_at_bound=bool(lp_feasible),
                lp_solve_time_s=float(lp_solve_time_s),
            )
            if bool(skip_cp_sat_when_lp_infeasible) and (not bool(lp_feasible)):
                replay_updates[candidate.placement_id] = replace(candidate_to_run, cp_sat_skipped_by_lp=True)
                continue

        # Run both solvers for this placement.
        solver_result = _run_solvers_for_candidate(
            out_dir=str(out_dir),
            topology_txt=str(topology_txt),
            topo_obj=topo,
            stage2dc=tuple(map(int, candidate.stage2dc)),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_bytes=float(comm_bytes),
            t_fwd_s=float(t_fwd_s),
            mem_gb=list(map(float, list(mem_gb))),
            per_microbatch_act_mem_gb=float(per_microbatch_act_mem_gb),
            per_stage_para_mem_gb=float(per_stage_para_mem_gb),
            seed=int(seed),
            workers=int(workers),
            schedule_time_limit_s=float(schedule_time_limit_s),
            rate_step1_time_limit_s=float(rate_step1_time_limit_s),
            rate_step3_time_limit_s=float(rate_step3_time_limit_s),
            step3_optimize_r_save=bool(step3_optimize_r_save),
            enable_step4=bool(enable_step4),
            path_policy=str(path_policy),
        )
        solver_artifacts[candidate.placement_id] = dict(solver_result)

        schedule_makespan_s = None
        step4_makespan_s = None
        best_makespan_s = None
        best_method = None

        if isinstance(solver_result, dict):
            sched_meta = solver_result.get("schedule")
            if isinstance(sched_meta, dict):
                schedule_makespan_s = _safe_float(sched_meta.get("makespan_s"))

            rate_meta = solver_result.get("rate_allocation")
            if isinstance(rate_meta, dict):
                step4 = rate_meta.get("step4")
                if isinstance(step4, dict):
                    step4_makespan_s = _safe_float(step4.get("makespan_s"))

            mag = solver_result.get("magellan")
            if isinstance(mag, dict):
                best_makespan_s = _safe_float(mag.get("best_makespan_s"))
                best_method = (str(mag.get("best_method")) if mag.get("best_method") is not None else None)

        if best_makespan_s is None:
            best_makespan_s, best_method = _magellan_best_makespan_s(
                schedule_makespan_s=schedule_makespan_s,
                rate_step4_makespan_s=step4_makespan_s,
            )

        if best_makespan_s is not None:
            best_prior_magellan_t_s = (
                float(best_makespan_s)
                if best_prior_magellan_t_s is None
                else min(float(best_prior_magellan_t_s), float(best_makespan_s))
            )

        # Update evaluation (keep legacy columns + add new ones via solver_artifacts files).
        replay_updates[candidate.placement_id] = replace(
            candidate_to_run,
            sat_makespan_s=schedule_makespan_s,
            replay_makespan_s=best_makespan_s,
            replay_exit_code=(0 if best_makespan_s is not None else 1),
            replay_out_dir=str(Path(str(out_dir)) / "replay_runs" / candidate.placement_id),
        )

    merged_evaluations: List[PlacementEvaluation] = []
    for item in evaluations:
        merged_evaluations.append(replay_updates.get(item.placement_id, item))

    # Write primary outputs.
    write_json(
        os.path.join(str(out_dir), "search_inputs.json"),
        {
            "topology_txt": str(Path(topology_txt).resolve()),
            "stages": int(stages),
            "microbatches": int(microbatches),
            "comm_bytes": float(comm_bytes),
            "t_fwd_s": float(t_fwd_s),
            "dc_stage_capacities": list(map(int, list(dc_stage_capacities))),
            "dc_stage_capacities_source": str(capacities_source),
            "mem_gb": list(map(float, list(mem_gb))),
            "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
            "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
            "schedule_time_limit_s": float(schedule_time_limit_s),
            "rate_step1_time_limit_s": float(rate_step1_time_limit_s),
            "rate_step3_time_limit_s": float(rate_step3_time_limit_s),
            "k": int(k),
            "path_policy": str(path_policy),
            "write_flow_breakdown_md": bool(write_flow_breakdown_md),
            "skip_cp_sat_when_lp_infeasible": bool(skip_cp_sat_when_lp_infeasible),
            "step3_optimize_r_save": bool(step3_optimize_r_save),
            "enable_step4": bool(enable_step4),
        },
    )
    write_json(os.path.join(str(out_dir), "placement_artifacts.json"), artifacts_payload)
    write_json(os.path.join(str(out_dir), "solver_artifacts.json"), solver_artifacts)

    rows: List[Dict[str, Any]] = []
    for item in merged_evaluations:
        row = _evaluation_to_row(item)

        # Disambiguate "sat_makespan_s" in placement-search outputs:
        # here it refers to the contention-free CP-SAT schedule makespan.
        if "sat_makespan_s" in row and "contention-free-schedule_sat_makespan_s" not in row:
            row["contention-free-schedule_sat_makespan_s"] = row.pop("sat_makespan_s")
        solver = solver_artifacts.get(item.placement_id, {})
        if isinstance(solver, dict):
            # Contention-free schedule makespan.
            sched_meta = solver.get("schedule")
            schedule_makespan_s = _safe_float(sched_meta.get("makespan_s")) if isinstance(sched_meta, dict) else None

            rate_meta = solver.get("rate_allocation")
            if isinstance(rate_meta, dict):
                step1 = rate_meta.get("step1")
                step3 = rate_meta.get("step3")
                step4 = rate_meta.get("step4")
                row["rate_step1_makespan_s"] = _safe_float(step1.get("makespan_s")) if isinstance(step1, dict) else None
                row["rate_step3_makespan_s"] = _safe_float(step3.get("makespan_s")) if isinstance(step3, dict) else None
                row["rate_step4_makespan_s"] = _safe_float(step4.get("makespan_s")) if isinstance(step4, dict) else None
                row["rate_out_dir"] = str(rate_meta.get("out_dir"))

                best_ms, best_method = _magellan_best_makespan_s(
                    schedule_makespan_s=schedule_makespan_s,
                    rate_step4_makespan_s=row.get("rate_step4_makespan_s"),
                )
                row["schedule_makespan_s"] = schedule_makespan_s
                row["magellan_best_makespan_s"] = best_ms
                row["magellan_best_method"] = best_method
        rows.append(row)

    write_jsonl(os.path.join(str(out_dir), "placement_results.jsonl"), rows)
    write_summary_csv(os.path.join(str(out_dir), "placement_results.csv"), rows)

    try:
        plot_search_results(
            evaluations=sorted(merged_evaluations, key=lambda it: it.dc_pair_rank or 10**9),
            out_png=os.path.join(str(out_dir), "placement_scatter.png"),
            title="Placement search: stage-pair aggregate vs link-level vs CP-SAT",
        )
    except BaseException as exc:
        write_json(
            os.path.join(str(out_dir), "plot_warning.json"),
            {
                "warning": "failed to render placement_scatter.png",
                "error": str(exc),
            },
        )

    if bool(write_flow_breakdown_md):
        _write_flow_breakdown_report(str(out_dir), artifacts_payload)
        _write_bottleneck_breakdown_logs(str(out_dir), artifacts_payload=artifacts_payload, evaluations=merged_evaluations)

    # Write best placement by Magellan rule: min(schedule, step4) with fallback.
    best: Optional[Dict[str, Any]] = None
    for row in rows:
        pid = row.get("placement_id")
        if not isinstance(pid, str):
            continue
        best_ms = _safe_float(row.get("magellan_best_makespan_s"))
        if best_ms is None:
            # Might happen if rate_meta missing (e.g., solver error). Try fallback from replay_makespan_s.
            best_ms = _safe_float(row.get("replay_makespan_s"))
        if best_ms is None:
            continue
        if best is None or float(best_ms) < float(best.get("magellan_best_makespan_s", float("inf"))):
            best = {
                "placement_id": str(pid),
                "stage2dc": row.get("stage2dc", []),
                "schedule_makespan_s": _safe_float(row.get("schedule_makespan_s")),
                "rate_step4_makespan_s": _safe_float(row.get("rate_step4_makespan_s")),
                "magellan_best_makespan_s": float(best_ms),
                "magellan_best_method": row.get("magellan_best_method"),
                "replay_out_dir": row.get("replay_out_dir"),
                "rule": {
                    "description": "best = min(schedule_makespan_s, rate_step4_makespan_s), fallback to existing when missing; invalid if both missing",
                    "tie_break": "schedule when equal",
                },
            }

    write_json(
        os.path.join(str(out_dir), "final_best_by_magellan.json"),
        {
            "best": best,
            "valid_best_found": (best is not None),
        },
    )

    return str(out_dir)


def _parse_float_seq(raw: str) -> List[float]:
    return [float(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_int_seq(raw: str) -> List[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def build_arg_parser():
    import argparse

    ap = argparse.ArgumentParser(
        description="Joint placement search + CFS (§III-B) and CFRA (§III-C) solver."
    )
    ap.add_argument("--topology-txt", type=str, required=True)
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--comm-bytes", type=float, required=True)
    ap.add_argument("--t-fwd-s", type=float, required=True)
    ap.add_argument(
        "--dc-stage-capacities",
        type=str,
        default=None,
        help="Optional comma-separated per-DC capacities (defaults to capacities.txt next to topology.txt)",
    )
    ap.add_argument(
        "--mem-gb",
        type=str,
        required=True,
        help="Memory budget in GB (single float or comma-separated per-stage floats)",
    )
    ap.add_argument("--per-microbatch-act-mem-gb", type=float, required=True)
    ap.add_argument("--per-stage-para-mem-gb", type=float, required=True)
    ap.add_argument("--schedule-time-limit-s", type=float, default=60.0)
    ap.add_argument("--rate-step1-time-limit-s", type=float, default=60.0)
    ap.add_argument("--rate-step3-time-limit-s", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--path-policy", type=str, default="widest", choices=["widest", "shortest_hop"])
    ap.add_argument("--skip-cp-sat-when-lp-infeasible", action="store_true")
    ap.add_argument("--write-flow-breakdown-md", action="store_true")
    ap.add_argument("--no-step3-optimize-r-save", dest="step3_optimize_r_save", action="store_false")
    ap.set_defaults(step3_optimize_r_save=True)
    ap.add_argument("--no-step4", dest="enable_step4", action="store_false")
    ap.set_defaults(enable_step4=True)
    ap.add_argument("--out-dir", type=str, default=None)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    out = run_placement_schedule_search(
        topology_txt=args.topology_txt,
        stages=args.stages,
        microbatches=args.microbatches,
        comm_bytes=args.comm_bytes,
        t_fwd_s=args.t_fwd_s,
        dc_stage_capacities=(
            None if args.dc_stage_capacities is None else _parse_int_seq(args.dc_stage_capacities)
        ),
        mem_gb=_parse_float_seq(args.mem_gb),
        per_microbatch_act_mem_gb=args.per_microbatch_act_mem_gb,
        per_stage_para_mem_gb=args.per_stage_para_mem_gb,
        schedule_time_limit_s=args.schedule_time_limit_s,
        rate_step1_time_limit_s=args.rate_step1_time_limit_s,
        rate_step3_time_limit_s=args.rate_step3_time_limit_s,
        seed=args.seed,
        workers=args.workers,
        k=args.k,
        path_policy=args.path_policy,
        skip_cp_sat_when_lp_infeasible=args.skip_cp_sat_when_lp_infeasible,
        write_flow_breakdown_md=args.write_flow_breakdown_md,
        step3_optimize_r_save=args.step3_optimize_r_save,
        enable_step4=args.enable_step4,
        out_dir=args.out_dir,
    )
    print(f"out_dir={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

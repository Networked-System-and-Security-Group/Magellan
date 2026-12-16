from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from magellan_solver.placement.enumeration import enumerate_contiguous_placements
from magellan_solver.placement.estimators import estimate_for_placement, evaluation_to_row
from magellan_solver.placement.lp_feasibility import stage_pair_flows_feasible_within_t_with_stats
from magellan_solver.placement.io_utils import ensure_dir, read_topology_txt, write_json, write_jsonl, write_summary_csv
from magellan_solver.placement.models import PlacementEvaluation, SearchInputs
from magellan_solver.placement.plotting import plot_search_results
from magellan_solver.placement.replay_runner import run_replay_for_placement


def _parse_dc_caps(raw: str) -> Tuple[int, ...]:
    values = [int(piece.strip()) for piece in str(raw).split(",") if piece.strip()]
    if not values:
        raise ValueError("--dc-stage-capacities must not be empty")
    return tuple(values)


def _default_out_dir(stages: int, microbatches: int) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return str(Path("magellan_solver") / "outputs" / "placement" / f"S{stages}_N{microbatches}_{stamp}")


def _write_formula_note(out_dir: str) -> None:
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

    write_json(os.path.join(out_dir, "flow_breakdown_index.json"), {
        "placements": sorted(artifacts_payload.keys()),
        "report_file": "flow_prefix_tail_breakdown.md",
    })
    with open(os.path.join(out_dir, "flow_prefix_tail_breakdown.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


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


def run_search(search_inputs: SearchInputs) -> str:
    out_dir = search_inputs.out_dir or _default_out_dir(search_inputs.stages, search_inputs.microbatches)
    ensure_dir(out_dir)
    _write_formula_note(out_dir)

    topo = read_topology_txt(search_inputs.topology_txt, search_inputs.dc_stage_capacities)
    placements = enumerate_contiguous_placements(search_inputs.stages, search_inputs.dc_stage_capacities)

    evaluations: List[PlacementEvaluation] = []
    artifacts_payload: Dict[str, Dict[str, object]] = {}
    artifacts_by_id: Dict[str, object] = {}
    for stage2dc in placements:
        evaluation, artifacts = estimate_for_placement(
            stage2dc=stage2dc,
            topo=topo,
            stages=search_inputs.stages,
            microbatches=search_inputs.microbatches,
            comm_bytes=search_inputs.comm_bytes,
            t_fwd_s=search_inputs.t_fwd_s,
            path_policy=search_inputs.path_policy,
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
    replay_candidates = _top_k_union(evaluations, search_inputs.k)
    replay_updates: Dict[str, PlacementEvaluation] = {}
    best_prior_replay_t_s = None
    for candidate in replay_candidates:
        candidate_to_run = candidate
        if best_prior_replay_t_s is not None:
            lp_feasible, lp_solve_time_s = stage_pair_flows_feasible_within_t_with_stats(
                T=float(best_prior_replay_t_s),
                topology=topo,
                aggregate_flows=artifacts_by_id[candidate.placement_id].aggregate_flows,
            )
            candidate_to_run = replace(
                candidate_to_run,
                lp_bound_t_s=float(best_prior_replay_t_s),
                lp_feasible_at_bound=bool(lp_feasible),
                lp_solve_time_s=float(lp_solve_time_s),
            )
            if bool(search_inputs.skip_cp_sat_when_lp_infeasible) and (not bool(lp_feasible)):
                replay_updates[candidate.placement_id] = replace(
                    candidate_to_run,
                    cp_sat_skipped_by_lp=True,
                )
                continue
        replay_updates[candidate.placement_id] = run_replay_for_placement(
            search_inputs=search_inputs,
            topology_txt=search_inputs.topology_txt,
            base_out_dir=out_dir,
            evaluation=candidate_to_run,
        )
        replay_value = replay_updates[candidate.placement_id].replay_makespan_s
        if replay_value is not None:
            best_prior_replay_t_s = float(replay_value) if best_prior_replay_t_s is None else min(float(best_prior_replay_t_s), float(replay_value))

    merged_evaluations: List[PlacementEvaluation] = []
    for item in evaluations:
        merged_evaluations.append(replay_updates.get(item.placement_id, item))

    rows = [evaluation_to_row(item) for item in merged_evaluations]
    write_json(os.path.join(out_dir, "search_inputs.json"), {
        "topology_txt": search_inputs.topology_txt,
        "stages": int(search_inputs.stages),
        "microbatches": int(search_inputs.microbatches),
        "comm_bytes": float(search_inputs.comm_bytes),
        "t_fwd_s": float(search_inputs.t_fwd_s),
        "dc_stage_capacities": list(map(int, search_inputs.dc_stage_capacities)),
        "mem": int(search_inputs.mem),
        "time_limit": float(search_inputs.time_limit),
        "k": int(search_inputs.k),
        "path_policy": search_inputs.path_policy,
        "experiments": search_inputs.experiments,
        "write_flow_breakdown_md": bool(search_inputs.write_flow_breakdown_md),
        "skip_cp_sat_when_lp_infeasible": bool(search_inputs.skip_cp_sat_when_lp_infeasible),
        "optimize_r_save": bool(search_inputs.optimize_r_save),
        "render_html": bool(search_inputs.render_html),
        "sat_link_exclusive": bool(search_inputs.sat_link_exclusive),
    })
    write_json(os.path.join(out_dir, "placement_artifacts.json"), artifacts_payload)
    if bool(search_inputs.write_flow_breakdown_md):
        _write_flow_breakdown_report(out_dir, artifacts_payload)
    write_jsonl(os.path.join(out_dir, "placement_results.jsonl"), rows)
    write_summary_csv(os.path.join(out_dir, "placement_results.csv"), rows)
    try:
        plot_search_results(
            evaluations=sorted(merged_evaluations, key=lambda item: item.dc_pair_rank or 10**9),
            out_png=os.path.join(out_dir, "placement_scatter.png"),
            title="Placement search: stage-pair aggregate vs link-level vs CP-SAT",
        )
    except Exception as exc:
        write_json(
            os.path.join(out_dir, "plot_warning.json"),
            {
                "warning": "failed to render placement_scatter.png",
                "error": str(exc),
            },
        )
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Enumerate contiguous placements and compare two placement estimators.")
    ap.add_argument("--topology-txt", type=str, required=True)
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--comm-bytes", type=float, required=True)
    ap.add_argument("--t-fwd-s", type=float, required=True)
    ap.add_argument("--dc-stage-capacities", type=str, required=True, help="comma-separated capacities, e.g. 2,3,2,3")
    ap.add_argument("--mem", type=int, required=True)
    ap.add_argument("--time-limit", type=float, default=2400.0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--path-policy", type=str, default="widest", choices=["widest", "shortest_hop"])
    ap.add_argument("--experiments", type=str, default="opt_sim")
    ap.add_argument("--write-flow-breakdown-md", dest="write_flow_breakdown_md", action="store_true")
    ap.add_argument("--skip-cp-sat-when-lp-infeasible", dest="skip_cp_sat_when_lp_infeasible", action="store_true")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--replay-script", type=str, default=None)
    ap.add_argument("--python-executable", type=str, default=None)
    ap.add_argument("--no-optimize-r-save", dest="optimize_r_save", action="store_false")
    ap.add_argument("--optimize-r-save", dest="optimize_r_save", action="store_true", default=True)
    ap.add_argument("--no-render-html", dest="render_html", action="store_false")
    ap.add_argument("--render-html", dest="render_html", action="store_true", default=True)
    ap.add_argument("--no-sat-link-exclusive", dest="sat_link_exclusive", action="store_false")
    ap.add_argument("--sat-link-exclusive", dest="sat_link_exclusive", action="store_true", default=True)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    search_inputs = SearchInputs(
        topology_txt=str(Path(args.topology_txt).resolve()),
        stages=int(args.stages),
        microbatches=int(args.microbatches),
        comm_bytes=float(args.comm_bytes),
        t_fwd_s=float(args.t_fwd_s),
        dc_stage_capacities=_parse_dc_caps(args.dc_stage_capacities),
        mem=int(args.mem),
        time_limit=float(args.time_limit),
        k=int(args.k),
        path_policy=str(args.path_policy),
        optimize_r_save=bool(args.optimize_r_save),
        render_html=bool(args.render_html),
        sat_link_exclusive=bool(args.sat_link_exclusive),
        experiments=str(args.experiments),
        write_flow_breakdown_md=bool(args.write_flow_breakdown_md),
        skip_cp_sat_when_lp_infeasible=bool(args.skip_cp_sat_when_lp_infeasible),
        replay_script=None if args.replay_script is None else str(Path(args.replay_script).resolve()),
        out_dir=None if args.out_dir is None else str(Path(args.out_dir).resolve()),
        python_executable=args.python_executable,
    )
    out_dir = run_search(search_inputs)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
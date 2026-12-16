"""1F1B solver (fixed compute/comm order + topology replay).

User requirements implemented:
- Compute order is fixed by `_build_1f1b_compute_queues`.
- Comm order is strict microbatch order per adjacent stage-pair (F and B).
- Replay keeps memory constraints disabled (as in existing replay), but records per-stage peak memory.
- Comm model is selectable:
    - fullspeed: replay uses dynamic fair-share to compute actual competition.
    - conservative: replay uses conservative stage-pair effective rates (same formula as conservative_contention).
- Outputs: replay pipeline HTML + replay link-view HTML + summary time.

This module is designed to be usable both as a CLI (`main`) and as an in-process API (`run_one_f_one_b`).
"""

from __future__ import annotations

import argparse
import math
import json
import os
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
    OpId,
    PhysicalTopology,
    R_SAVE_SCALE,
    _load_physical_topology,
    Instance as PipelineInstance,
    _build_1f1b_compute_queues,
)
from magellan_solver.core.cp_sat_replay import (
    _compute_link_overlaps,
    _parse_comm_name_to_stagepair,
    _read_comm_intervals_from_visual_log,
    _render_link_timeline_html,
    _replay_on_simulator,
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


def _build_1f1b_order_spec(*, stages: int, microbatches: int, comm_split_k: int = 1) -> Dict[str, Any]:
    inst = PipelineInstance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=0.0,
        mem_caps=[10**9 for _ in range(int(stages))],
        comm_bidirectional_shared=False,
        comm_occupy_stage=False,
        enforce_microbatch_order=True,
        comm_competition_pairs=(),
        topo_folder="",
        comm_bytes=0,
        physical_topology=None,
        t_fwd_s=1.0,
        include_delay_ops=True,
    )

    compute_queues = _build_1f1b_compute_queues(inst)
    compute: Dict[str, List[str]] = {}
    for s in range(int(stages)):
        seq = compute_queues.get(int(s), [])
        compute[f"stage_{int(s)}"] = [op.name for op in seq]

    comm: Dict[str, List[str]] = {}
    k = int(comm_split_k)
    for s in range(int(stages) - 1):
        f_seq: List[str] = []
        b_seq: List[str] = []
        for m in range(int(microbatches)):
            if k <= 1:
                f_seq.append(OpId(kind="comm", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=None).name)
                b_seq.append(OpId(kind="comm", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=None).name)
            else:
                for seg in range(int(k)):
                    f_seq.append(
                        OpId(kind="comm", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=int(seg)).name
                    )
                    b_seq.append(
                        OpId(kind="comm", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=int(seg)).name
                    )
        comm[f"F_{int(s)}_{int(s+1)}"] = f_seq
        comm[f"B_{int(s+1)}_{int(s)}"] = b_seq

    return {"version": 1, "compute": compute, "comm": comm}


def _count_adjacent_stagepair_flows_on_links(
    *,
    physical: PhysicalTopology,
    stage2dc: Sequence[int],
    stages: int,
) -> Dict[str, int]:
    """Count directed adjacent stage-pair flows per directed physical link.

    This matches `conservative_contention_schedule.py`: each directed adjacent stage-pair
    (s->s+1 and s+1->s) is one flow, aggregating all microbatches.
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
    physical: PhysicalTopology,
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
    physical: PhysicalTopology,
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
    physical: PhysicalTopology,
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


def run_one_f_one_b(
    *,
    topo_folder: str,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    path_policy: str = "widest",
    comm_split_k: int = 1,
    comm_model: str = "fullspeed",
    render_html: bool = True,
    out_dir: Optional[str] = None,
    out_root: str = os.path.join(_REPO_ROOT, "magellan_solver", "outputs", "one_f_one_b"),
    experiment_folder: str = "one_f_one_b",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    if int(stages) <= 0 or int(microbatches) <= 0:
        raise ValueError("stages and microbatches must be positive")
    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")

    mem_caps_gb = list(map(float, list(mem_gb)))
    if len(mem_caps_gb) == 1:
        mem_caps_gb = [float(mem_caps_gb[0]) for _ in range(int(stages))]
    if len(mem_caps_gb) != int(stages):
        raise ValueError("mem_gb must provide 1 value or exactly stages values")
    if any(float(x) <= 0.0 for x in mem_caps_gb):
        raise ValueError("mem_gb values must be positive (GB)")
    if float(per_microbatch_act_mem_gb) <= 0.0:
        raise ValueError("per_microbatch_act_mem_gb must be positive (GB)")
    if float(per_stage_para_mem_gb) < 0.0:
        raise ValueError("per_stage_para_mem_gb must be >= 0 (GB)")

    topo_folder = str(Path(topo_folder).resolve())

    if out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uniq = int(time.time() * 1_000_000) % 1_000_000
        rid = run_id or f"run_{ts}_S{int(stages)}_N{int(microbatches)}_{uniq:06d}"
        out_dir = os.path.join(str(out_root), str(experiment_folder), str(rid))
    os.makedirs(str(out_dir), exist_ok=True)

    stage2dc = _read_stage2dc_list(str(topo_folder), stages=int(stages))
    topo = _read_dc_topology(str(topo_folder))
    pair_paths = _build_pair_paths(topo=topo, stage2dc=stage2dc, stages=int(stages), path_policy=str(path_policy))

    physical = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy=str(path_policy))

    order_spec = _build_1f1b_order_spec(stages=int(stages), microbatches=int(microbatches), comm_split_k=int(comm_split_k))

    comm_rate_overrides_bps: Optional[Dict[str, float]] = None
    flow_count_by_link: Optional[Dict[str, int]] = None
    if str(comm_model) == "conservative":
        comm_rate_overrides_bps, flow_count_by_link = _build_conservative_rate_overrides_bps(
            stages=int(stages),
            microbatches=int(microbatches),
            comm_split_k=int(comm_split_k),
            stage2dc=list(map(int, stage2dc)),
            physical=physical,
        )
    elif str(comm_model) == "fullspeed":
        comm_rate_overrides_bps = None
    else:
        raise ValueError("comm_model must be one of: fullspeed, conservative")

    inputs_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "api": "run_one_f_one_b",
        "topo_folder": str(topo_folder),
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "path_policy": str(path_policy),
        "comm_split_k": int(comm_split_k),
        "comm_model": str(comm_model),
        "render_html": bool(render_html),
        "stage2dc": list(map(int, stage2dc)),
    }
    if flow_count_by_link is not None:
        inputs_payload["conservative_flow_count_by_link"] = dict(flow_count_by_link)
    _write_json(os.path.join(str(out_dir), "inputs.json"), inputs_payload)

    # Memory feasibility precheck (strict semantics; alloc-before-release on ties).
    # We compute peak activation *count* per stage under the 1F1B compute-order constraints,
    # then convert to GB including static parameter memory.
    from magellan_solver.core.pipeline_model import (  # type: ignore
        Instance,
        _peak_activation_memory_from_schedule,
        schedule_1f1b,
    )

    # Simulate 1F1B with an effectively infinite activation cap so we can measure the true peak.
    inst = Instance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=float(t_fwd_s),
        t_bwd=float(2.0) * float(t_fwd_s),
        t_comm=float(t_fwd_s),
        mem_caps=[10**9 for _ in range(int(stages))],
    )
    sched_1f, _ms_1f, _mem_tl = schedule_1f1b(inst)
    peak_act_count = _peak_activation_memory_from_schedule(inst, sched_1f, alloc_before_release_on_ties=True)

    cap_act_count: List[int] = []
    peak_mem_gb_by_stage: List[float] = []
    infeasible_stages: List[Dict[str, Any]] = []
    for s in range(int(stages)):
        cap_act_gb = float(mem_caps_gb[int(s)]) - float(per_stage_para_mem_gb)
        if cap_act_gb < 0.0:
            cap_cnt = -1
        else:
            cap_cnt = int(math.floor((cap_act_gb / float(per_microbatch_act_mem_gb)) + 1e-12))
        cap_act_count.append(int(cap_cnt))
        peak_mem_gb = float(per_stage_para_mem_gb) + float(peak_act_count[int(s)]) * float(per_microbatch_act_mem_gb)
        peak_mem_gb_by_stage.append(float(peak_mem_gb))
        if int(peak_act_count[int(s)]) > int(cap_cnt):
            infeasible_stages.append(
                {
                    "stage": int(s),
                    "peak_act_count": int(peak_act_count[int(s)]),
                    "cap_act_count": int(cap_cnt),
                    "peak_mem_gb": float(peak_mem_gb),
                    "mem_limit_gb": float(mem_caps_gb[int(s)]),
                    "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
                    "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
                }
            )

    if infeasible_stages:
        meta = {
            "out_dir": str(out_dir),
            "stages": int(stages),
            "microbatches": int(microbatches),
            "comm_bytes": float(comm_bytes),
            "t_fwd_s": float(t_fwd_s),
            "path_policy": str(path_policy),
            "comm_split_k": int(comm_split_k),
            "stage2dc": list(map(int, stage2dc)),
            "comm_model": str(comm_model),
            "r_save": [1.0 for _ in range(int(stages))],
            "feasible": False,
            "infeasible_reason": "memory cap violated by 1F1B precheck (strict alloc-before-release semantics)",
            "mem": {
                "mem_limit_gb_by_stage": list(map(float, mem_caps_gb)),
                "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
                "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
                "peak_act_count_by_stage": list(map(int, peak_act_count)),
                "cap_act_count_by_stage": list(map(int, cap_act_count)),
                "peak_mem_gb_by_stage": list(map(float, peak_mem_gb_by_stage)),
                "violations": list(infeasible_stages),
            },
            "replay_makespan_s": None,
            "files": {
                "inputs": "inputs.json",
                "replay_visual_log": None,
                "replay_peak_mem": None,
                "competition_pipeline_html": None,
                "competition_link_view_html": None,
            },
        }
        _write_json(os.path.join(str(out_dir), "summary.json"), meta)
        _write_json(os.path.join(str(out_dir), "replay.order.1f1b.json"), order_spec)
        return dict(meta)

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
            sat_schedule=[],
            out_visual_log=str(replay_log),
            order_override=dict(order_spec),
            comm_rate_overrides_bps=(None if comm_rate_overrides_bps is None else dict(comm_rate_overrides_bps)),
            include_delay_ops=True,
            enable_notifications=False,
            validate_complete=True,
            enforce_compute_order_deps=True,
            use_compute_order_as_priority=True,
            delay_time_s_by_pair=None,
            path_policy=str(path_policy),
            comm_split_k=int(comm_split_k),
        )
    )

    files: Dict[str, Any] = {
        "inputs": "inputs.json",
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
        "feasible": True,
        "path_policy": str(path_policy),
        "comm_split_k": int(comm_split_k),
        "stage2dc": list(map(int, stage2dc)),
        "comm_model": str(comm_model),
        "r_save": [1.0 for _ in range(int(stages))],
        "replay_makespan_s": float(replay_ms_s),
        "mem_precheck": {
            "peak_act_count_by_stage": list(map(int, peak_act_count)),
            "cap_act_count_by_stage": list(map(int, cap_act_count)),
            "peak_mem_gb_by_stage": list(map(float, peak_mem_gb_by_stage)),
        },
        "files": dict(files),
    }
    if flow_count_by_link is not None:
        meta["conservative_flow_count_by_link"] = dict(flow_count_by_link)
    _write_json(os.path.join(str(out_dir), "summary.json"), meta)

    # Persist the exact order used (useful for debugging / reproduction).
    _write_json(os.path.join(str(out_dir), "replay.order.1f1b.json"), order_spec)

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
    ap.add_argument(
        "--per-microbatch-act-mem",
        type=float,
        required=True,
        help="activation memory per microbatch in GB (scalar, same for all stages).",
    )
    ap.add_argument(
        "--per-stage-para-mem",
        type=float,
        required=True,
        help="static parameter memory per stage in GB (scalar, same for all stages); always occupied.",
    )
    ap.add_argument("--path-policy", type=str, choices=["widest", "shortest_hop"], default="widest")
    ap.add_argument("--comm-split-k", type=int, default=1)

    ap.add_argument(
        "--comm-model",
        type=str,
        choices=["fullspeed", "conservative"],
        default="fullspeed",
        help=(
            "fullspeed: replay uses dynamic fair-share to compute actual competition; "
            "conservative: replay uses conservative stage-pair effective rates (same formula as conservative_contention)"
        ),
    )

    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument(
        "--render-html",
        action="store_true",
        default=True,
        help="render pipeline HTML and link-view HTML (default: enabled)",
    )
    ap.add_argument("--no-render-html", dest="render_html", action="store_false")

    args = ap.parse_args()

    res = run_one_f_one_b(
        topo_folder=str(args.topo_folder),
        stages=int(args.stages),
        microbatches=int(args.microbatches),
        comm_bytes=float(args.comm_bytes),
        t_fwd_s=float(args.t_fwd_s),
        mem_gb=list(map(float, list(args.mem))),
        per_microbatch_act_mem_gb=float(args.per_microbatch_act_mem),
        per_stage_para_mem_gb=float(args.per_stage_para_mem),
        path_policy=str(args.path_policy),
        comm_split_k=int(args.comm_split_k),
        comm_model=str(args.comm_model),
        render_html=bool(args.render_html),
        out_dir=(None if args.out_dir is None else str(args.out_dir)),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

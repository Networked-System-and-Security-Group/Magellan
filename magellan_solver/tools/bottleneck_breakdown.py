#!/usr/bin/env python3
"""Post-process placement search outputs to generate bottleneck breakdown logs.

This reads an existing placement-search output directory that already contains:
- placement_artifacts.json
- placement_results.jsonl

and writes:
- bottleneck_breakdown_index.json
- bottleneck_breakdown/<placement_id>.json

It is useful for retroactively generating detailed logs without re-running solvers.

Usage:
  python -m magellan_solver.tools.bottleneck_breakdown \
    --out-dir <placement_run_dir>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)


def _as_dict(obj: object) -> Dict[str, object]:
    if isinstance(obj, dict):
        return obj
    return {}


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            v = json.loads(line)
            if isinstance(v, dict):
                rows.append(v)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True, help="Existing placement-search output directory")
    args = ap.parse_args()

    out_dir = os.path.abspath(str(args.out_dir))
    artifacts_path = os.path.join(out_dir, "placement_artifacts.json")
    results_path = os.path.join(out_dir, "placement_results.jsonl")

    if not os.path.exists(artifacts_path):
        raise SystemExit(f"missing {artifacts_path}")
    if not os.path.exists(results_path):
        raise SystemExit(f"missing {results_path}")

    artifacts_payload = _read_json(artifacts_path)
    if not isinstance(artifacts_payload, dict):
        raise SystemExit("placement_artifacts.json must be a JSON object")

    rows = _read_jsonl(results_path)
    eval_by_id: Dict[str, Dict[str, object]] = {}
    for r in rows:
        pid = r.get("placement_id")
        if not isinstance(pid, str):
            continue
        eval_by_id[pid] = {
            "placement_id": pid,
            "stage2dc": r.get("stage2dc", []),
            "dc_pair_estimate_s": r.get("dc_pair_estimate_s"),
            "link_level_estimate_s": r.get("link_level_estimate_s"),
            "compute_limit_estimate_s": r.get("compute_limit_estimate_s"),
            "dc_pair_bottleneck_key": r.get("dc_pair_bottleneck_key"),
            "link_level_bottleneck_key": r.get("link_level_bottleneck_key"),
            "compute_limit_bottleneck_key": r.get("compute_limit_bottleneck_key"),
        }

    out_folder = os.path.join(out_dir, "bottleneck_breakdown")
    Path(out_folder).mkdir(parents=True, exist_ok=True)

    index: Dict[str, object] = {
        "placements": [],
        "folder": "bottleneck_breakdown",
        "source": {
            "placement_artifacts": "placement_artifacts.json",
            "placement_results": "placement_results.jsonl",
        },
    }

    for placement_id in sorted(artifacts_payload.keys()):
        payload = _as_dict(artifacts_payload[placement_id])
        stage2dc = payload.get("stage2dc", [])

        flow_breakdown = _as_dict(payload.get("flow_breakdown_debug", {}))
        routes = _as_dict(payload.get("routes", {}))
        dc_pair_debug = _as_dict(payload.get("dc_pair_debug", {}))
        link_level_debug = _as_dict(payload.get("link_level_debug", {}))

        dc_pairs: List[Dict[str, object]] = []
        for key, dbg_obj in dc_pair_debug.items():
            dbg = _as_dict(dbg_obj)
            flow_id = str(key)
            fb = _as_dict(flow_breakdown.get(flow_id, {}))

            src_stage = int(dbg.get("src_stage", fb.get("src_stage", -1)))
            dst_stage = int(dbg.get("dst_stage", fb.get("dst_stage", -1)))
            direction = "F" if str(flow_id).startswith("F_") else ("B" if str(flow_id).startswith("B_") else str(fb.get("direction", "")))

            route_key = f"{src_stage}->{dst_stage}"
            route_dbg = _as_dict(routes.get(route_key, {}))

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
                    "prefix_components": fb.get("prefix_components", []),
                    "tail_components": fb.get("tail_components", []),
                    "decomposition_s": {
                        "start_time_s": float(dbg.get("start_time_s", 0.0)),
                        "send_duration_s": float(dbg.get("send_duration_s", 0.0)),
                        "finish_tail_s": float(dbg.get("finish_tail_s", 0.0)),
                        "sum": float(dbg.get("start_time_s", 0.0))
                        + float(dbg.get("send_duration_s", 0.0))
                        + float(dbg.get("finish_tail_s", 0.0)),
                    },
                }
            )
        dc_pairs.sort(key=lambda it: float(it.get("estimate_end_s", 0.0)), reverse=True)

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
                        "sum": float(agg.get("earliest_start_s", 0.0))
                        + float(agg.get("transport_s", 0.0))
                        + float(agg.get("shortest_tail_s", 0.0)),
                    },
                }
            )
        links.sort(key=lambda it: float(it.get("estimate_end_s", 0.0)), reverse=True)

        out_path = os.path.join(out_folder, f"{placement_id}.json")
        _write_json(
            out_path,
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

    _write_json(os.path.join(out_dir, "bottleneck_breakdown_index.json"), index)


if __name__ == "__main__":
    main()

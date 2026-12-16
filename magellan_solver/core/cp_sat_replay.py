#!/usr/bin/env python3
"""Solve a pipeline schedule with CP-SAT, then replay on a real topology.

This script implements a 2-phase workflow:

1) CP-SAT (default: no competition):
    - Communication durations are treated as constants derived from the topology + placement.
    - Intra-DC comm is treated as 0 time.
    - Inter-DC comm time is bytes / (bottleneck bandwidth of a widest path), ignoring propagation delay.

    Optional: `--sat-link-exclusive` enables a stricter model:
    - Each directed physical link is an exclusive resource (NoOverlap).
    - Communication occupies all hops along the DC path simultaneously.
    - Communication is uninterrupted.
    - Duration = bits / bottleneck bandwidth (still ignoring propagation delay).

2) Replay (real competition):
   - Takes the CP-SAT solution and enforces the same per-resource operation order (compute per stage,
     comm per directed stage-pair) via extra dependency chains.
   - Runs magellan_solver/core/simulator.py which models bandwidth sharing on links along paths.

Notes:
- Topology file format is the existing "topology.txt" style:
    seed: 123
    link 0 1 bandwidth=100000000000.0 delay=0.001
- Placement file format is the existing "placement.txt" style:
    stage2dc: [0, 1, 1, 2]

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_EXPERIMENTS = (
    "opt_sim",
    "pess_sim",
    "opt_sim_refine",
    "pess_sim_refine",
)


# Ensure the repository root (containing the `magellan_solver/` package directory) is importable
# no matter where this script is launched from.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# Import the existing pipeline model primitives (naming + r_save semantics).
from magellan_solver.core.pipeline_model import (
    CP_SAT_SCALE,
    MEM_EPS_TICKS,
    R_SAVE_SCALE,
    Instance as PipelineInstance,
    OpId,
    ScheduledOp,
    _resources_for_op,
    build_ops_and_deps,
    write_visual_log,
    PhysicalTopology,
    _load_physical_topology,
)

from magellan_solver.core.topology import Topology
from magellan_solver.core.simulator import Simulator


@dataclass(frozen=True)
class ReplayResult:
    sat_makespan_units: float
    sat_makespan_s: float
    replay_makespan_s: float
    r_save: Optional[List[float]]
    out_dir: str
    measured_sat_makespan_units: Optional[float] = None
    measured_sat_makespan_s: Optional[float] = None
    measured_replay_makespan_s: Optional[float] = None


@dataclass(frozen=True)
class SatSolveResult:
    schedule: List[ScheduledOp]
    makespan_units: float
    r_save_scaled: List[int]
    ls: Optional[List[int]] = None
    solver_status_name: Optional[str] = None
    solver_status_code: Optional[int] = None
    solver_wall_time_s: Optional[float] = None
    solver_branches: Optional[int] = None
    solver_conflicts: Optional[int] = None


def _null_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    logger.addHandler(logging.NullHandler())
    return logger


def _read_total_layers_from_model_config(model_config_path: str) -> int:
    """Read total layer count L from a model config JSON.

    The repo's default model config is magellan_solver/config/default_model.json,
    which uses the key `layer`.
    """
    cfg = _read_json(str(model_config_path))
    if not isinstance(cfg, dict):
        raise ValueError(f"model config must be a JSON object: {model_config_path}")
    # Common keys across this repo / conventions.
    for k in ("layer", "layers", "n_layer", "num_layers", "L"):
        if k in cfg:
            try:
                v = int(cfg[k])
            except Exception as e:
                raise ValueError(f"model config key '{k}' must be int-like (got {cfg[k]!r})") from e
            if v <= 0:
                raise ValueError(f"total layers must be positive (got {v})")
            return int(v)
    raise ValueError(
        "model config does not contain a layer count key; expected one of "
        "['layer','layers','n_layer','num_layers','L']"
    )


def _stable_json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256_of_obj(obj: Any) -> str:
    s = _stable_json_dumps(obj)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _short_hash(text: str, *, n: int = 12) -> str:
    """Deterministic short hash for generating stable op names."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[: int(n)]


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _file_logger(name: str, file_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    handler = logging.FileHandler(file_path)
    logger.addHandler(handler)
    return logger


def _read_topology_txt(topo_path: str, dc_count: Optional[int] = None) -> Topology:
    topo = Topology()
    if dc_count is not None:
        for i in range(int(dc_count)):
            topo.add_node(int(i), 0)

    with open(topo_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("seed:"):
                continue
            if not line.startswith("link"):
                continue
            parts = line.split()
            a = int(parts[1]); b = int(parts[2])
            bw = float(parts[3].split("=", 1)[1])
            delay = float(parts[4].split("=", 1)[1])
            topo.add_node(a, 0)
            topo.add_node(b, 0)
            topo.add_link(a, b, bw, delay)

    return topo


def _read_stage2dc_from_placement(placement_path: str) -> List[int]:
    if not os.path.exists(placement_path):
        raise FileNotFoundError(f"placement.txt not found: {placement_path}")
    with open(placement_path, "r", encoding="utf-8") as f:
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


def _bottleneck_bandwidth_bps(topo: Topology, path: Sequence[int]) -> float:
    if len(path) <= 1:
        return float("inf")
    bn = float("inf")
    for a, b in zip(path[:-1], path[1:]):
        edge = topo.edges.get((int(a), int(b)))
        if edge is None:
            raise ValueError(f"missing directed edge {a}->{b} for path {path}")
        bw = float(edge[0])
        bn = min(bn, bw)
    return bn


def _dc_path_by_policy(topo: Topology, src_dc: int, dst_dc: int, *, path_policy: str) -> Optional[List[int]]:
    """Return a DC-node path under a routing policy.

    Policies:
      - 'widest': maximize bottleneck bandwidth (Topology legacy behavior)
      - 'shortest_hop': minimize hop count (BFS)
    """
    return topo.get_path_by_policy(int(src_dc), int(dst_dc), policy=str(path_policy))


def _pair_comm_time_s(
    topo: Topology,
    stage2dc: Sequence[int],
    s_src: int,
    s_dst: int,
    comm_bytes: float,
    *,
    path_policy: str = "widest",
) -> Tuple[float, List[int]]:
    dc_src = int(stage2dc[s_src])
    dc_dst = int(stage2dc[s_dst])
    if dc_src == dc_dst:
        return 0.0, [dc_src]

    path = _dc_path_by_policy(topo, dc_src, dc_dst, path_policy=str(path_policy))
    if path is None:
        raise ValueError(f"no path from DC {dc_src} to DC {dc_dst} (stage {s_src}->{s_dst})")

    bn_bw = _bottleneck_bandwidth_bps(topo, path)
    if bn_bw <= 0:
        raise ValueError(f"non-positive bottleneck bandwidth on path {path}: {bn_bw}")

    # ignore propagation delay; time = bytes / (bits/s)
    t = float(comm_bytes) * 8.0 / float(bn_bw)
    return t, list(map(int, path))


def _build_variable_comm_durations(
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    t_comm_bytes: float,
    *,
    path_policy: str = "widest",
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], List[int]]]:
    pair_time: Dict[Tuple[int, int], float] = {}
    pair_path: Dict[Tuple[int, int], List[int]] = {}
    for s in range(int(stages) - 1):
        t_f, p_f = _pair_comm_time_s(
            topo,
            stage2dc,
            s,
            s + 1,
            t_comm_bytes,
            path_policy=str(path_policy),
        )
        t_b, p_b = _pair_comm_time_s(
            topo,
            stage2dc,
            s + 1,
            s,
            t_comm_bytes,
            path_policy=str(path_policy),
        )
        pair_time[(s, s + 1)] = float(t_f)
        pair_time[(s + 1, s)] = float(t_b)
        pair_path[(s, s + 1)] = p_f
        pair_path[(s + 1, s)] = p_b
    return pair_time, pair_path


def _make_comm_overrides_from_pair(
    *,
    stages: int,
    microbatches: int,
    pair_comm_time_units: Dict[Tuple[int, int], float],
) -> Dict[OpId, float]:
    overrides: Dict[OpId, float] = {}
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            cf = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
            cb = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
            if (s, s + 1) not in pair_comm_time_units or (s + 1, s) not in pair_comm_time_units:
                raise ValueError(f"missing pair comm time for stage pair {s}->{s+1} or {s+1}->{s}")
            overrides[cf] = float(pair_comm_time_units[(s, s + 1)])
            overrides[cb] = float(pair_comm_time_units[(s + 1, s)])
    return overrides


def _parse_adjacent_pair_units(
    units: Sequence[float],
    *,
    stages: int,
) -> Dict[Tuple[int, int], float]:
    """Parse adjacent stage-pair units spec into directed (src,dst)->units.

    Semantics match pipeline_counterexample_search --prop-delay:
    - 1 value: replicate to all directed adjacent pairs
    - S-1 values: undirected adjacent pairs (applied to both directions)
    - 2*(S-1) values: directed pairs, first forward (0->1,1->2,..), then backward (1->0,2->1,..)
    """
    vals = [float(v) for v in list(units)]
    if int(stages) <= 1:
        return {}

    need_undir = int(stages) - 1
    need_dir = 2 * (int(stages) - 1)

    out: Dict[Tuple[int, int], float] = {}
    if len(vals) == 1:
        v = float(vals[0])
        for s in range(int(stages) - 1):
            out[(int(s), int(s + 1))] = float(v)
            out[(int(s + 1), int(s))] = float(v)
        return out

    if len(vals) == need_undir:
        for s in range(int(stages) - 1):
            v = float(vals[int(s)])
            out[(int(s), int(s + 1))] = float(v)
            out[(int(s + 1), int(s))] = float(v)
        return out

    if len(vals) == need_dir:
        for s in range(int(stages) - 1):
            out[(int(s), int(s + 1))] = float(vals[int(s)])
        for s in range(int(stages) - 1):
            out[(int(s + 1), int(s))] = float(vals[int(stages) - 1 + int(s)])
        return out

    raise ValueError(
        f"invalid units length {len(vals)} for stages={stages}; expected 1, {need_undir}, or {need_dir}"
    )


def _make_delay_overrides_from_pair(
    *,
    stages: int,
    microbatches: int,
    pair_delay_time_units: Dict[Tuple[int, int], float],
) -> Dict[OpId, float]:
    overrides: Dict[OpId, float] = {}
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            df = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
            db = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
            if (s, s + 1) not in pair_delay_time_units or (s + 1, s) not in pair_delay_time_units:
                raise ValueError(f"missing pair delay time for stage pair {s}->{s+1} or {s+1}->{s}")
            overrides[df] = float(pair_delay_time_units[(s, s + 1)])
            overrides[db] = float(pair_delay_time_units[(s + 1, s)])
    return overrides


_COMM_NAME_RE = re.compile(r"^Comm_([FB])_(\d+)_(\d+)_(\d+)(?:__.*)?$")
_COMP_NAME_RE = re.compile(r"^([FB])_(\d+)_(\d+)$")


def _parse_comm_name_to_stagepair(op_name: str) -> Optional[Tuple[int, int]]:
    m = _COMM_NAME_RE.match(str(op_name))
    if not m:
        return None
    src = int(m.group(3))
    dst = int(m.group(4))
    return int(src), int(dst)


def _read_comm_intervals_from_visual_log(log_path: str) -> Dict[str, Tuple[float, float]]:
    """Extract {Comm_*: (start_s, end_s)} from a visual log."""
    starts: Dict[str, float] = {}
    ends: Dict[str, float] = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 3:
                continue
            evt, name = parts[0], parts[1]
            if not name.startswith("Comm_"):
                continue
            try:
                ts = float(parts[2])
            except Exception:
                continue
            if evt == "COMM_START":
                starts[name] = ts
            elif evt == "COMM_FINISH":
                ends[name] = ts

    out: Dict[str, Tuple[float, float]] = {}
    for name, st in starts.items():
        en = ends.get(name)
        if en is None:
            continue
        if en < st:
            continue
        out[name] = (float(st), float(en))
    return out


def _compute_link_overlaps(intervals: List[Tuple[float, float, str]]) -> List[Dict[str, object]]:
    """Return list of overlap records for a single link."""
    # sort by start then end
    xs = sorted(intervals, key=lambda x: (float(x[0]), float(x[1]), str(x[2])))
    overlaps: List[Dict[str, object]] = []
    prev_end = -float("inf")
    prev_name = ""
    prev_start = 0.0
    eps = 1e-12
    for st, en, name in xs:
        if float(st) < float(prev_end) - eps:
            overlaps.append(
                {
                    "a": str(prev_name),
                    "b": str(name),
                    "a_start": float(prev_start),
                    "a_end": float(prev_end),
                    "b_start": float(st),
                    "b_end": float(en),
                    "overlap_s": float(prev_end - st),
                }
            )
        if float(en) > float(prev_end) + eps:
            prev_end = float(en)
            prev_name = str(name)
            prev_start = float(st)
    return overlaps


def _pack_link_intervals_into_lanes(
    *,
    link_ids: List[str],
    intervals_by_link: Dict[str, List[Tuple[float, float, str]]],
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Assign a lane index per link so overlapping comms remain visible.

    Returns:
      - ops: flattened list of dicts with {rid,row,start,end,name,lane,lanes}
      - lanes_by_link: {rid: lane_count}
    """

    row_index = {rid: i for i, rid in enumerate(link_ids)}
    ops: List[Dict[str, object]] = []
    lanes_by_link: Dict[str, int] = {}
    eps = 1e-12

    for rid in link_ids:
        intervals = sorted(intervals_by_link.get(rid, []), key=lambda x: (float(x[0]), float(x[1]), str(x[2])))
        lane_ends: List[float] = []
        assigned: List[Tuple[float, float, str, int]] = []
        for st, en, name in intervals:
            st_f = float(st)
            en_f = float(en)
            lane: Optional[int] = None
            for li, last_end in enumerate(lane_ends):
                if st_f >= last_end - eps:
                    lane = li
                    lane_ends[li] = en_f
                    break
            if lane is None:
                lane = len(lane_ends)
                lane_ends.append(en_f)
            assigned.append((st_f, en_f, str(name), int(lane)))

        lane_count = max(1, len(lane_ends))
        lanes_by_link[str(rid)] = int(lane_count)
        for st_f, en_f, name, lane in assigned:
            ops.append(
                {
                    "rid": str(rid),
                    "row": int(row_index[rid]),
                    "start": float(st_f),
                    "end": float(en_f),
                    "name": str(name),
                    "lane": int(lane),
                    "lanes": int(lane_count),
                }
            )

    return ops, lanes_by_link


def _render_link_timeline_html(
    *,
    out_path: str,
    title: str,
    link_ids: List[str],
    intervals_by_link: Dict[str, List[Tuple[float, float, str]]],
    overlap_total: Optional[int] = None,
) -> None:
    """Render a link-row timeline as a self-contained HTML."""
    # Time range.
    t_min = float("inf")
    t_max = -float("inf")
    total_ops = 0
    for rid in link_ids:
        for st, en, _name in intervals_by_link.get(rid, []):
            t_min = min(t_min, float(st))
            t_max = max(t_max, float(en))
            total_ops += 1
    if not math.isfinite(t_min) or not math.isfinite(t_max) or t_max <= t_min:
        t_min, t_max = 0.0, 1.0

    row_h = 22
    left_pad = 160
    top_pad = 30
    width = 1400
    height = top_pad + row_h * max(1, len(link_ids)) + 40

    # Flatten ops for JS and pack overlaps into vertical lanes.
    js_ops, lanes_by_link = _pack_link_intervals_into_lanes(link_ids=link_ids, intervals_by_link=intervals_by_link)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            """<!DOCTYPE html>
<html>
<head>
  <meta charset=\"UTF-8\" />
  <title></title>
  <style>
    body { font-family: Arial, sans-serif; margin: 16px; background: #f5f5f5; }
    #container { background: white; border: 1px solid #ddd; border-radius: 4px; padding: 12px; overflow: auto; }
    #canvas { border: 1px solid #ccc; cursor: crosshair; }
    #tooltip { position: absolute; background: rgba(0,0,0,0.85); color: white; padding: 6px 10px; border-radius: 4px; font-size: 12px; pointer-events: none; display: none; white-space: pre; z-index: 1000; }
    #meta { margin: 8px 0; color: #444; font-size: 13px; }
  </style>
</head>
<body>
  <h3 id=\"title\"></h3>
  <div id=\"meta\"></div>
  <div id=\"container\">
    <canvas id=\"canvas\"></canvas>
    <div id=\"tooltip\"></div>
  </div>
  <script>
    const TITLE = %s;
    const LINK_IDS = %s;
    const OPS = %s;
    const LANES_BY_LINK = %s;
    const OVERLAP_TOTAL = %s;
    const TMIN = %s;
    const TMAX = %s;
    const ROW_H = %d;
    const LEFT_PAD = %d;
    const TOP_PAD = %d;
    const CANVAS_W = %d;
    const CANVAS_H = %d;

    document.title = TITLE;
    document.getElementById('title').innerText = TITLE;
    const ovText = (OVERLAP_TOTAL === null) ? '' : `, overlap_total=${OVERLAP_TOTAL}`;
    document.getElementById('meta').innerText = `links=${LINK_IDS.length}, comm_ops_rendered=${OPS.length}${ovText}, time=[${TMIN.toFixed(6)}, ${TMAX.toFixed(6)}]s`;

    const canvas = document.getElementById('canvas');
    canvas.width = CANVAS_W;
    canvas.height = CANVAS_H;
    const ctx = canvas.getContext('2d');
    const tooltip = document.getElementById('tooltip');

    function xOf(t) {
      return LEFT_PAD + (t - TMIN) / (TMAX - TMIN) * (CANVAS_W - LEFT_PAD - 20);
    }
    function yOfRow(r) {
      return TOP_PAD + r * ROW_H;
    }

        function colorForName(name) {
            // Deterministic HSL color from string.
            let h = 0;
            for (let i = 0; i < name.length; i++) {
                h = (h * 31 + name.charCodeAt(i)) >>> 0;
            }
            const hue = h %% 360;
            return `hsl(${hue}, 70%%, 55%%)`;
        }

    function draw() {
      ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

      // row labels
      ctx.font = '12px Arial';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < LINK_IDS.length; i++) {
        const y = yOfRow(i) + ROW_H / 2;
        ctx.fillStyle = '#333';
        ctx.fillText(LINK_IDS[i], 10, y);
        // row separator
        ctx.strokeStyle = '#eee';
        ctx.beginPath();
        ctx.moveTo(0, yOfRow(i));
        ctx.lineTo(CANVAS_W, yOfRow(i));
        ctx.stroke();
      }

      // time axis
      ctx.fillStyle = '#333';
      ctx.fillText('time (s)', LEFT_PAD, 16);

      // ops
      for (const op of OPS) {
        const x1 = xOf(op.start);
        const x2 = xOf(op.end);
                const lanes = Math.max(1, op.lanes || 1);
                const innerH = ROW_H - 6;
                const h = Math.max(2, innerH / lanes);
                const y = yOfRow(op.row) + 3 + (op.lane || 0) * h;
        const w = Math.max(1, x2 - x1);
                ctx.fillStyle = colorForName(op.name);
                ctx.globalAlpha = 0.72;
                ctx.fillRect(x1, y, w, h);
                ctx.globalAlpha = 1.0;
                ctx.strokeStyle = 'rgba(0,0,0,0.15)';
                ctx.strokeRect(x1, y, w, h);
      }
    }

    // hit test
    function findHit(mx, my) {
      for (let i = OPS.length - 1; i >= 0; i--) {
        const op = OPS[i];
        const x1 = xOf(op.start);
        const x2 = xOf(op.end);
                const lanes = Math.max(1, op.lanes || 1);
                const innerH = ROW_H - 6;
                const h = Math.max(2, innerH / lanes);
                const y = yOfRow(op.row) + 3 + (op.lane || 0) * h;
        const w = Math.max(1, x2 - x1);
        if (mx >= x1 && mx <= x1 + w && my >= y && my <= y + h) {
          return op;
        }
      }
      return null;
    }

    canvas.addEventListener('mousemove', (ev) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const hit = findHit(mx, my);
      if (!hit) {
        tooltip.style.display = 'none';
        return;
      }
      tooltip.style.display = 'block';
      tooltip.style.left = (ev.pageX + 12) + 'px';
      tooltip.style.top = (ev.pageY + 12) + 'px';
      tooltip.textContent = `${hit.name}\n${hit.rid}\nstart=${hit.start.toFixed(6)}s\nend=${hit.end.toFixed(6)}s\ndur=${(hit.end-hit.start).toFixed(6)}s`;
    });

    draw();
  </script>
</body>
</html>
"""
            % (
                json.dumps(str(title), ensure_ascii=False),
                json.dumps(list(link_ids), ensure_ascii=False),
                json.dumps(js_ops, ensure_ascii=False),
                json.dumps(lanes_by_link, ensure_ascii=False),
                ("null" if overlap_total is None else json.dumps(int(overlap_total))),
                json.dumps(float(t_min)),
                json.dumps(float(t_max)),
                int(row_h),
                int(left_pad),
                int(top_pad),
                int(width),
                int(height),
            )
        )


def _render_link_timeline_merged_html(
        *,
        out_path: str,
        title: str,
        link_ids: List[str],
        intervals_a: Dict[str, List[Tuple[float, float, str]]],
        intervals_b: Dict[str, List[Tuple[float, float, str]]],
        label_a: str,
        label_b: str,
) -> None:
        """Render a 2-panel merged link-row timeline with shared time range."""

        def time_range(intervals_by_link: Dict[str, List[Tuple[float, float, str]]]) -> Tuple[float, float, int]:
                t_min = float("inf")
                t_max = -float("inf")
                count = 0
                for rid in link_ids:
                        for st, en, _name in intervals_by_link.get(rid, []):
                                t_min = min(t_min, float(st))
                                t_max = max(t_max, float(en))
                                count += 1
                if not math.isfinite(t_min) or not math.isfinite(t_max) or t_max <= t_min:
                        return 0.0, 1.0, int(count)
                return float(t_min), float(t_max), int(count)

        a_min, a_max, a_cnt = time_range(intervals_a)
        b_min, b_max, b_cnt = time_range(intervals_b)
        g_min = min(a_min, b_min)
        g_max = max(a_max, b_max)
        if not (g_max > g_min):
                g_max = g_min + 1.0

        row_h = 22
        left_pad = 160
        top_pad = 30
        width = 1400
        single_h = top_pad + row_h * max(1, len(link_ids)) + 40
        gap = 24
        height = single_h * 2 + gap + 30

        ops_a, _lanes_a = _pack_link_intervals_into_lanes(link_ids=link_ids, intervals_by_link=intervals_a)
        ops_b, _lanes_b = _pack_link_intervals_into_lanes(link_ids=link_ids, intervals_by_link=intervals_b)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
                f.write(
                        """<!DOCTYPE html>
<html>
<head>
    <meta charset=\"UTF-8\" />
    <title></title>
    <style>
        body { font-family: Arial, sans-serif; margin: 16px; background: #f5f5f5; }
        .panel { background: white; border: 1px solid #ddd; border-radius: 4px; padding: 12px; overflow: auto; margin-bottom: 14px; }
        canvas { border: 1px solid #ccc; }
        #tooltip { position: absolute; background: rgba(0,0,0,0.85); color: white; padding: 6px 10px; border-radius: 4px; font-size: 12px; pointer-events: none; display: none; white-space: pre; z-index: 1000; }
        .meta { margin: 8px 0; color: #444; font-size: 13px; }
        h3 { margin-bottom: 8px; }
    </style>
</head>
<body>
    <h3 id=\"title\"></h3>
    <div class=\"meta\" id=\"meta\"></div>
    <div class=\"panel\">
        <div class=\"meta\" id=\"metaA\"></div>
        <canvas id=\"canvasA\"></canvas>
    </div>
    <div class=\"panel\">
        <div class=\"meta\" id=\"metaB\"></div>
        <canvas id=\"canvasB\"></canvas>
    </div>
    <div id=\"tooltip\"></div>
    <script>
        const TITLE = %s;
        const LINK_IDS = %s;
        const OPS_A = %s;
        const OPS_B = %s;
        const LABEL_A = %s;
        const LABEL_B = %s;
        const TMIN = %s;
        const TMAX = %s;
        const ROW_H = %d;
        const LEFT_PAD = %d;
        const TOP_PAD = %d;
        const CANVAS_W = %d;
        const CANVAS_H = %d;
        const SINGLE_H = %d;

        document.title = TITLE;
        document.getElementById('title').innerText = TITLE;
        document.getElementById('meta').innerText = `links=${LINK_IDS.length}, global_time=[${TMIN.toFixed(6)}, ${TMAX.toFixed(6)}]s`;
        document.getElementById('metaA').innerText = `${LABEL_A}: comm_ops_rendered=${OPS_A.length}`;
        document.getElementById('metaB').innerText = `${LABEL_B}: comm_ops_rendered=${OPS_B.length}`;

        const tooltip = document.getElementById('tooltip');

        function xOf(t) {
            return LEFT_PAD + (t - TMIN) / (TMAX - TMIN) * (CANVAS_W - LEFT_PAD - 20);
        }
        function yOfRow(r) {
            return TOP_PAD + r * ROW_H;
        }

        function colorForName(name) {
            let h = 0;
            for (let i = 0; i < name.length; i++) {
                h = (h * 31 + name.charCodeAt(i)) >>> 0;
            }
            const hue = h %% 360;
            return `hsl(${hue}, 70%%, 55%%)`;
        }

        function drawPanel(ctx, ops, titleText) {
            ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
            ctx.fillStyle = '#fff';
            ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

            ctx.font = '12px Arial';
            ctx.textBaseline = 'middle';
            ctx.fillStyle = '#333';
            ctx.fillText(titleText, LEFT_PAD, 16);

            for (let i = 0; i < LINK_IDS.length; i++) {
                const y = yOfRow(i) + ROW_H / 2;
                ctx.fillStyle = '#333';
                ctx.fillText(LINK_IDS[i], 10, y);
                ctx.strokeStyle = '#eee';
                ctx.beginPath();
                ctx.moveTo(0, yOfRow(i));
                ctx.lineTo(CANVAS_W, yOfRow(i));
                ctx.stroke();
            }
            for (const op of ops) {
                const x1 = xOf(op.start);
                const x2 = xOf(op.end);
                const lanes = Math.max(1, op.lanes || 1);
                const innerH = ROW_H - 6;
                const h = Math.max(2, innerH / lanes);
                const y = yOfRow(op.row) + 3 + (op.lane || 0) * h;
                const w = Math.max(1, x2 - x1);
                ctx.fillStyle = colorForName(op.name);
                ctx.globalAlpha = 0.72;
                ctx.fillRect(x1, y, w, h);
                ctx.globalAlpha = 1.0;
                ctx.strokeStyle = 'rgba(0,0,0,0.15)';
                ctx.strokeRect(x1, y, w, h);
            }
        }

        function findHit(ops, mx, my) {
            for (let i = ops.length - 1; i >= 0; i--) {
                const op = ops[i];
                const x1 = xOf(op.start);
                const x2 = xOf(op.end);
                const lanes = Math.max(1, op.lanes || 1);
                const innerH = ROW_H - 6;
                const h = Math.max(2, innerH / lanes);
                const y = yOfRow(op.row) + 3 + (op.lane || 0) * h;
                const w = Math.max(1, x2 - x1);
                if (mx >= x1 && mx <= x1 + w && my >= y && my <= y + h) return op;
            }
            return null;
        }

        function bindHover(canvas, ops) {
            canvas.addEventListener('mousemove', (ev) => {
                const rect = canvas.getBoundingClientRect();
                const mx = ev.clientX - rect.left;
                const my = ev.clientY - rect.top;
                const hit = findHit(ops, mx, my);
                if (!hit) { tooltip.style.display = 'none'; return; }
                tooltip.style.display = 'block';
                tooltip.style.left = (ev.pageX + 12) + 'px';
                tooltip.style.top = (ev.pageY + 12) + 'px';
                tooltip.textContent = `${hit.name}\n${hit.rid}\nstart=${hit.start.toFixed(6)}s\nend=${hit.end.toFixed(6)}s\ndur=${(hit.end-hit.start).toFixed(6)}s`;
            });
            canvas.addEventListener('mouseleave', () => { tooltip.style.display = 'none'; });
        }

        const canvasA = document.getElementById('canvasA');
        const canvasB = document.getElementById('canvasB');
        canvasA.width = CANVAS_W; canvasA.height = CANVAS_H;
        canvasB.width = CANVAS_W; canvasB.height = CANVAS_H;
        const ctxA = canvasA.getContext('2d');
        const ctxB = canvasB.getContext('2d');

        drawPanel(ctxA, OPS_A, LABEL_A);
        drawPanel(ctxB, OPS_B, LABEL_B);
        bindHover(canvasA, OPS_A);
        bindHover(canvasB, OPS_B);
    </script>
</body>
</html>
"""
                        % (
                                json.dumps(str(title), ensure_ascii=False),
                                json.dumps(list(link_ids), ensure_ascii=False),
                                json.dumps(ops_a, ensure_ascii=False),
                                json.dumps(ops_b, ensure_ascii=False),
                                json.dumps(str(label_a), ensure_ascii=False),
                                json.dumps(str(label_b), ensure_ascii=False),
                                json.dumps(float(g_min)),
                                json.dumps(float(g_max)),
                                int(row_h),
                                int(left_pad),
                                int(top_pad),
                                int(width),
                                int(single_h),
                                int(single_h),
                        )
                )


def _render_link_view_outputs(
    *,
    out_dir: str,
    topo_folder: str,
    stages: int,
    path_policy: str = "shortest_hop",
) -> None:
    """Create link-row HTMLs and overlap reports.

    Always renders the default pair (CP-SAT vs competition replay).
    If a notification replay log exists, also renders:
      - CP-SAT vs notification replay
      - notification replay vs competition replay
    """

    topo = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy=str(path_policy))
    link_ids = sorted([str(k) for k in topo.link_bandwidth_bps.keys() if str(k).startswith("dcdir_")])

    def build_intervals(log_path: str) -> Dict[str, List[Tuple[float, float, str]]]:
        comm_itv = _read_comm_intervals_from_visual_log(log_path)
        by_link: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}
        for name, (st, en) in comm_itv.items():
            pair = _parse_comm_name_to_stagepair(name)
            if pair is None:
                continue
            links = topo.stage_path_links.get((int(pair[0]), int(pair[1])), [])
            for rid in links:
                by_link.setdefault(str(rid), []).append((float(st), float(en), str(name)))
        return by_link

    def build_overlap_report(intervals_by_link: Dict[str, List[Tuple[float, float, str]]]) -> Dict[str, object]:
        report: Dict[str, object] = {"scope": "directed_physical_link", "links": []}
        total = 0
        for rid in link_ids:
            intervals = intervals_by_link.get(rid, [])
            ovs = _compute_link_overlaps(intervals)
            total += len(ovs)
            report["links"].append(
                {
                    "rid": str(rid),
                    "op_count": int(len(intervals)),
                    "overlap_count": int(len(ovs)),
                    "overlaps": ovs[:50],
                }
            )
        report["total_overlap_count"] = int(total)
        return report

    def render_pair(
        *,
        log_a: str,
        log_b: str,
        label_a: str,
        label_b: str,
        html_a: str,
        html_b: str,
        merged_html: str,
        report_a: str,
        report_b: str,
        merged_title: str,
    ) -> None:
        if not (os.path.exists(log_a) and os.path.exists(log_b)):
            return
        a_by_link = build_intervals(log_a)
        b_by_link = build_intervals(log_b)
        a_rep = build_overlap_report(a_by_link)
        b_rep = build_overlap_report(b_by_link)
        _write_json(str(report_a), a_rep)
        _write_json(str(report_b), b_rep)
        _render_link_timeline_html(
            out_path=str(html_a),
            title=f"Link View ({label_a})",
            link_ids=link_ids,
            intervals_by_link=a_by_link,
            overlap_total=int(a_rep.get("total_overlap_count", 0)),
        )
        _render_link_timeline_html(
            out_path=str(html_b),
            title=f"Link View ({label_b})",
            link_ids=link_ids,
            intervals_by_link=b_by_link,
            overlap_total=int(b_rep.get("total_overlap_count", 0)),
        )
        _render_link_timeline_merged_html(
            out_path=str(merged_html),
            title=str(merged_title),
            link_ids=link_ids,
            intervals_a=a_by_link,
            intervals_b=b_by_link,
            label_a=str(label_a),
            label_b=str(label_b),
        )
        print(f"Merged HTML: {merged_html}")

    sat_log = os.path.join(out_dir, "sat.visual.log")
    replay_log = os.path.join(out_dir, "replay.simulator.visual.log")

    # Backward-compatible default outputs.
    render_pair(
        log_a=sat_log,
        log_b=replay_log,
        label_a="no_competition",
        label_b="competition",
        html_a=os.path.join(out_dir, "link_view.no_competition.links.html"),
        html_b=os.path.join(out_dir, "link_view.competition.links.html"),
        merged_html=os.path.join(out_dir, "link_view.merged.links.html"),
        report_a=os.path.join(out_dir, "link_view.sat.overlap_report.json"),
        report_b=os.path.join(out_dir, "link_view.replay.overlap_report.json"),
        merged_title="Link View (Merged)",
    )

    notif_log = os.path.join(out_dir, "replay.notification.no_competition.simulator.visual.log")
    if os.path.exists(notif_log):
        render_pair(
            log_a=sat_log,
            log_b=notif_log,
            label_a="no_competition",
            label_b="notification_no_competition",
            html_a=os.path.join(out_dir, "link_view.theory.no_competition.links.html"),
            html_b=os.path.join(out_dir, "link_view.theory.notification_no_competition.links.html"),
            merged_html=os.path.join(out_dir, "link_view.theory_vs_notification.merged.links.html"),
            report_a=os.path.join(out_dir, "link_view.theory.no_competition.overlap_report.json"),
            report_b=os.path.join(out_dir, "link_view.theory.notification_no_competition.overlap_report.json"),
            merged_title="Link View (Merged: theory vs notification)",
        )
        render_pair(
            log_a=notif_log,
            log_b=replay_log,
            label_a="notification_no_competition",
            label_b="competition",
            html_a=os.path.join(out_dir, "link_view.notification_no_competition.links.html"),
            html_b=os.path.join(out_dir, "link_view.notification_vs_competition.competition.links.html"),
            merged_html=os.path.join(out_dir, "link_view.notification_vs_competition.merged.links.html"),
            report_a=os.path.join(out_dir, "link_view.notification_no_competition.overlap_report.json"),
            report_b=os.path.join(out_dir, "link_view.notification_vs_competition.competition.overlap_report.json"),
            merged_title="Link View (Merged: notification vs competition)",
        )


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    comm_model: str
    sat_makespan_units: float
    sat_makespan_s: float
    replay_makespan_s: Optional[float]
    r_save: Optional[List[float]]
    out_dir: str
    sa_makespan_s: Optional[float] = None
    notification_replay_makespan_s: Optional[float] = None
    measured_sat_makespan_units: Optional[float] = None
    measured_sat_makespan_s: Optional[float] = None
    measured_replay_makespan_s: Optional[float] = None


def _parse_experiments_arg(exps: Optional[Sequence[str]], *, refine_flag: bool) -> List[str]:
    if exps is None or len(exps) == 0:
        return ["opt_sim_refine"] if bool(refine_flag) else ["opt_sim"]
    chosen = [str(x).strip() for x in exps if str(x).strip()]
    # allow comma-separated
    out: List[str] = []
    for x in chosen:
        out.extend([p.strip() for p in x.split(",") if p.strip()])
    bad = sorted(set(out) - set(SUPPORTED_EXPERIMENTS))
    if bad:
        raise ValueError(f"unknown experiments: {bad}. supported={list(SUPPORTED_EXPERIMENTS)}")
    # de-dup while preserving order
    seen = set()
    uniq: List[str] = []
    for x in out:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def _experiment_comm_model(name: str) -> str:
    if name.startswith("opt_"):
        return "optimistic"
    if name.startswith("pess_"):
        return "pessimistic"
    raise ValueError(f"unrecognized experiment name: {name}")


def _experiment_refine(name: str) -> bool:
    return name.endswith("_refine")


def _path_to_directed_edges(path: Sequence[int]) -> List[Tuple[int, int]]:
    if len(path) <= 1:
        return []
    return [(int(a), int(b)) for a, b in zip(path[:-1], path[1:])]


def _analyze_stagepair_path_contention(
    pair_paths: Dict[Tuple[int, int], List[int]],
) -> Tuple[
    Dict[Tuple[int, int], int],
    Dict[Tuple[int, int], List[str]],
    Dict[Tuple[int, int], int],
]:
    """Pessimistic contention model at the stage-pair granularity.

    We treat each directed stage-pair (s->t) as a "flow" that may overlap in time with
    other stage-pair flows. Within a stage-pair, CP-SAT already serializes comm ops.

    Returns:
        edge_load: (u,v)->count of stage-pairs using this directed edge
        edge_users: (u,v)->["s->t", ...]
        pair_k: (s,t)->max edge_load on its path (>=1)
    """
    edge_load: Dict[Tuple[int, int], int] = {}
    edge_users: Dict[Tuple[int, int], List[str]] = {}

    # Count usage per directed edge by directed stage-pair.
    for (s, t), path in pair_paths.items():
        label = f"{int(s)}->{int(t)}"
        edges = _path_to_directed_edges(path)
        for e in edges:
            edge_load[e] = int(edge_load.get(e, 0)) + 1
            edge_users.setdefault(e, []).append(label)

    pair_k: Dict[Tuple[int, int], int] = {}
    for (s, t), path in pair_paths.items():
        edges = _path_to_directed_edges(path)
        if not edges:
            pair_k[(int(s), int(t))] = 1
            continue
        k = 1
        for e in edges:
            k = max(k, int(edge_load.get(e, 0)))
        pair_k[(int(s), int(t))] = int(k)

    return edge_load, edge_users, pair_k


def _apply_pessimistic_scaling_to_pair_units(
    pair_comm_time_units_base: Dict[Tuple[int, int], float],
    pair_k: Dict[Tuple[int, int], int],
    *,
    comm_round_decimals: int,
) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    for k, base in pair_comm_time_units_base.items():
        mult = int(pair_k.get(k, 1))
        out[k] = round(float(base) * float(mult), int(comm_round_decimals))
    return out


def _parse_comm_op_name(name: str) -> Optional[OpId]:
    m = _COMM_NAME_RE.match(str(name))
    if not m:
        return None
    phase = str(m.group(1))
    microbatch = int(m.group(2))
    src = int(m.group(3))
    dst = int(m.group(4))
    seg: Optional[int] = None
    mseg = re.search(r"__seg(\d+)", str(name))
    if mseg is not None:
        try:
            seg = int(mseg.group(1))
        except Exception:
            seg = None
    return OpId(kind="comm", phase=phase, microbatch=microbatch, stage=-1, src=src, dst=dst, seg=seg)


def _parse_comp_op_name(name: str) -> Optional[OpId]:
    m = _COMP_NAME_RE.match(str(name))
    if not m:
        return None
    phase = str(m.group(1))
    microbatch = int(m.group(2))
    stage = int(m.group(3))
    return OpId(kind="comp", phase=phase, microbatch=microbatch, stage=stage)


def _opid_from_name(name: str) -> OpId:
    op = _parse_comm_op_name(name)
    if op is not None:
        return op
    op = _parse_comp_op_name(name)
    if op is not None:
        return op
    raise ValueError(f"unrecognized op name: {name}")


def _split_comm_ops_in_dag(
    durations: Dict[OpId, float],
    deps: Dict[OpId, List[OpId]],
    *,
    comm_split_k: int,
) -> Tuple[Dict[OpId, float], Dict[OpId, List[OpId]]]:
    """Split each comm op into K serial segments in (durations, deps).

    The original comm op is replaced by:
      Comm_*__seg0 -> Comm_*__seg1 -> ... -> Comm_*__seg(K-1)

    - seg0 keeps the original predecessors
    - all consumers of the original comm depend on the last segment
    - duration is split equally across segments
    """
    k = int(comm_split_k)
    if k <= 1:
        return durations, deps

    # If already segmented, assume the DAG is already split.
    if any(getattr(op, "kind", None) == "comm" and getattr(op, "seg", None) is not None for op in durations):
        return durations, deps

    comm_ops = [op for op in durations.keys() if op.kind == "comm" and getattr(op, "seg", None) is None]
    if not comm_ops:
        return durations, deps

    comm_set = set(comm_ops)
    users: Dict[OpId, List[OpId]] = {c: [] for c in comm_ops}
    for op, preds in deps.items():
        for p in preds:
            if p in comm_set:
                users[p].append(op)

    new_durations: Dict[OpId, float] = dict(durations)
    new_deps: Dict[OpId, List[OpId]] = {op: list(preds) for op, preds in deps.items()}

    for comm in comm_ops:
        base_dur = float(new_durations.pop(comm))
        preds = list(new_deps.pop(comm, []))
        if comm.src is None or comm.dst is None:
            raise ValueError(f"invalid comm op missing src/dst: {comm}")

        seg_ops = [
            OpId(
                kind="comm",
                phase=str(comm.phase),
                microbatch=int(comm.microbatch),
                stage=-1,
                src=int(comm.src),
                dst=int(comm.dst),
                seg=int(i),
            )
            for i in range(k)
        ]

        per = float(base_dur) / float(k)
        for i, seg_op in enumerate(seg_ops):
            new_durations[seg_op] = float(per)
            if i == 0:
                new_deps[seg_op] = list(preds)
            else:
                new_deps[seg_op] = [seg_ops[i - 1]]

        last = seg_ops[-1]
        for u in users.get(comm, []):
            lst = list(new_deps.get(u, []))
            if not lst:
                continue
            new_deps[u] = [last if x == comm else x for x in lst]

    return new_durations, new_deps


def _read_comm_durations_from_visual_log(
    *,
    log_path: str,
    t_fwd_s: float,
    comm_split_k: int = 1,
) -> Tuple[Dict[OpId, float], List[Tuple[str, float, float, float, float]]]:
    """Parse COMM_START/COMM_FINISH from a visual log.

    Returns:
        overrides: {OpId: duration_units} where duration_units = round(duration_s / t_fwd_s, 2)
        rows: list of (op_name, start_s, end_s, duration_s, duration_units)
    """
    if float(t_fwd_s) <= 0:
        raise ValueError("t_fwd_s must be positive")

    starts: Dict[str, float] = {}
    finishes: Dict[str, float] = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 3:
                continue
            evt, name = parts[0], parts[1]
            if evt not in ("COMM_START", "COMM_FINISH"):
                continue
            try:
                ts = float(parts[2])
            except Exception:
                continue
            if evt == "COMM_START":
                starts[name] = ts
            else:
                finishes[name] = ts

    k = int(comm_split_k)
    if k <= 0:
        raise ValueError("comm_split_k must be >= 1")

    overrides: Dict[OpId, float] = {}
    rows: List[Tuple[str, float, float, float, float]] = []
    for name, st in starts.items():
        if name not in finishes:
            print(f"[warn] comm op missing finish in log: {name}", file=sys.stderr)
            continue
        en = finishes[name]
        if en < st:
            print(f"[warn] comm op finish < start in log: {name}", file=sys.stderr)
            continue
        op = _parse_comm_op_name(name)
        if op is None:
            continue
        dur_s = float(en - st)
        dur_u = round(dur_s / float(t_fwd_s), 2)
        if int(k) > 1 and getattr(op, "seg", None) is not None:
            # Aggregate segmented comms back into the base (seg=None) override,
            # since CP-SAT applies overrides before splitting the comm DAG.
            base = OpId(
                kind="comm",
                phase=str(op.phase),
                microbatch=int(op.microbatch),
                stage=-1,
                src=int(op.src) if op.src is not None else None,
                dst=int(op.dst) if op.dst is not None else None,
                seg=None,
            )
            overrides[base] = float(overrides.get(base, 0.0) + float(dur_u))
        else:
            overrides[op] = float(dur_u)
        rows.append((name, float(st), float(en), dur_s, float(dur_u)))

    rows.sort(key=lambda x: (x[1], x[0]))
    return overrides, rows


def _write_measured_comm_log(
    *,
    out_path: str,
    t_fwd_s: float,
    rows: Sequence[Tuple[str, float, float, float, float]],
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Measured comm durations from replay log\n")
        f.write(f"# t_fwd_s={float(t_fwd_s):.6g}s\n")
        f.write("# columns: op_name start_s end_s duration_s duration_units(t_fwd=1)\n")
        for name, st, en, dur_s, dur_u in rows:
            f.write(f"{name} {st:.6g} {en:.6g} {dur_s:.6g} {dur_u:.6g}\n")


def _print_quantized_comm_times(
    *,
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    t_fwd_s: float,
    comm_bytes: Optional[float],
    comm_units: Optional[float],
    pair_comm_time_s: Dict[Tuple[int, int], float],
    pair_comm_time_units: Dict[Tuple[int, int], float],
    pair_paths: Dict[Tuple[int, int], List[int]],
) -> None:
    print("[comm] Quantized comm durations (per stage-pair)")
    if comm_units is not None:
        print(f"[comm] t_fwd_s={float(t_fwd_s):.6g}s, comm_units={float(comm_units):.6g} (t_fwd=1)")
    if comm_bytes is not None:
        print(f"[comm] comm_bytes_for_sim={float(comm_bytes):.6g}B")
    print("[comm] columns: stage_pair | dc_pair | bottleneck_Gbps | comm_s | comm_units(t_fwd=1) | path")
    for s in range(int(stages) - 1):
        for (a, b) in ((s, s + 1), (s + 1, s)):
            dc_a = int(stage2dc[a])
            dc_b = int(stage2dc[b])
            path = pair_paths.get((a, b), [])
            bn_bps = float("inf") if (dc_a == dc_b) else _bottleneck_bandwidth_bps(topo, path)
            bn_gbps = (bn_bps / 1e9) if bn_bps != float("inf") else float("inf")
            t_s = float(pair_comm_time_s[(a, b)])
            t_u = float(pair_comm_time_units[(a, b)])
            bn_str = ("inf" if bn_gbps == float("inf") else f"{bn_gbps:.6g}")
            print(
                f"[comm] {a}->{b} | {dc_a}->{dc_b} | {bn_str} | {t_s:.6g} | {t_u:.6g} | {path}"
            )


def _write_contention_debug(
    *,
    out_dir: str,
    pair_paths: Dict[Tuple[int, int], List[int]],
    edge_load: Dict[Tuple[int, int], int],
    edge_users: Dict[Tuple[int, int], List[str]],
    pair_k: Dict[Tuple[int, int], int],
) -> None:
    report_edges = []
    for (u, v), cnt in edge_load.items():
        users = sorted(set(edge_users.get((u, v), [])))
        report_edges.append({"edge": f"{u}->{v}", "count": int(cnt), "users": users})
    report_edges.sort(key=lambda x: (-int(x["count"]), str(x["edge"])))

    report_pairs = []
    for (s, t), k in pair_k.items():
        report_pairs.append({"pair": f"{s}->{t}", "k": int(k), "path": list(map(int, pair_paths[(s, t)]))})
    report_pairs.sort(key=lambda x: (-int(x["k"]), str(x["pair"])))

    report = {
        "scope": "stage_pair",
        "edge_count": int(len(report_edges)),
        "pair_count": int(len(report_pairs)),
        "edges": report_edges,
        "pairs": report_pairs,
    }
    _write_json(os.path.join(out_dir, "debug.path_contention.stagepair.json"), report)


def _solve_cp_sat_then_replay(
    *,
    topo_folder: str,
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    comm_units: Optional[float] = None,
    t_fwd_s: float,
    pair_paths: Dict[Tuple[int, int], List[int]],
    mem_caps: Sequence[int],
    time_limit_s: float,
    seed: int,
    out_dir: str,
    require_optimal: bool,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save: Optional[Sequence[float]],
    comm_overrides: Dict[OpId, float],
    comm_overrides_meta: Dict[str, Any],
    replay_order_spec: Optional[Dict[str, Any]],
    sat_link_exclusive: bool,
    comm_round_decimals: int,
    optimize_layers: bool,
    total_layers: Optional[int],
    ls_fixed: Optional[Sequence[int]] = None,
    delay_units: Optional[Sequence[float]] = None,
    enable_replay: bool = True,
    enable_sa_competition: bool = False,
    sa_max_iterations: int = 500,
    sa_initial_temp: float = 1.0,
    sa_final_temp: float = 1e-3,
    sa_cooling_rate: float = 0.995,
    path_policy: str = "widest",
    comm_split_k: int = 1,
) -> Tuple[SatSolveResult, Optional[float], Optional[float], Optional[float], List[int], str, Optional[str]]:
    """Solve CP-SAT with given comm overrides, then (optionally) replay on simulator.

    Returns:
        sat_res,
        replay_makespan_s (None if replay disabled),
        notification_replay_makespan_s (None if not generated),
        sa_best_makespan_s (None if SA disabled),
        r_save_scaled_used,
        sat_visual_log_path,
        replay_visual_log_path (None if replay disabled)
    """
    physical_topology: Optional[PhysicalTopology] = None
    comm_overrides_used = dict(comm_overrides)
    comm_overrides_meta_used = dict(comm_overrides_meta)

    # Propagation delay in CP-SAT (CAT): add Delay ops so that deps become Comm -> Delay -> Compute.
    # Delay ops have *no* resources (see pipeline_counterexample_search._resources_for_op).
    pair_delay_units: Dict[Tuple[int, int], float]
    delay_meta: Dict[str, Any]
    if delay_units is not None:
        pair_delay_units = _parse_adjacent_pair_units(list(delay_units), stages=int(stages))
        delay_meta = {
            "type": "manual_delay_units",
            "delay_units": list(map(float, list(delay_units))),
        }
    else:
        pair_delay_units = {}
        for s in range(int(stages) - 1):
            for (src, dst) in ((s, s + 1), (s + 1, s)):
                if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                    pair_delay_units[(int(src), int(dst))] = 0.0
                    continue
                path = list(map(int, pair_paths.get((int(src), int(dst)), [])))
                d_s = 0.0
                if len(path) > 1:
                    for u, v in zip(path[:-1], path[1:]):
                        try:
                            d_s += float(topo.edges[(int(u), int(v))][1])
                        except Exception:
                            # Best-effort fallback for undirected edge dicts.
                            d_s += float(topo.edges[(int(v), int(u))][1])
                pair_delay_units[(int(src), int(dst))] = float(d_s) / float(t_fwd_s)
        delay_meta = {
            "type": "topology_path_delay_sum",
            "t_fwd_s": float(t_fwd_s),
        }

    # Enforce intra-DC adjacent delay == 0 even under manual override.
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_delay_units[(int(src), int(dst))] = 0.0

    for (src, dst), u in list(pair_delay_units.items()):
        if float(u) < 0.0:
            raise ValueError(f"delay_units must be >= 0 (got {src}->{dst}={u})")

    delay_overrides_used = _make_delay_overrides_from_pair(
        stages=int(stages),
        microbatches=int(microbatches),
        pair_delay_time_units=pair_delay_units,
    )

    # Merge comm + delay overrides for CP-SAT.
    duration_overrides_merged: Dict[OpId, float] = dict(comm_overrides_used)
    duration_overrides_merged.update(delay_overrides_used)

    # Optional: if manual delay units are provided, also use explicit delay durations in simulator replay.
    delay_time_s_by_pair: Optional[Dict[Tuple[int, int], float]] = None
    if delay_units is not None:
        delay_time_s_by_pair = {k: float(v) * float(t_fwd_s) for k, v in pair_delay_units.items()}

    if bool(sat_link_exclusive):
        # CP-SAT: directed physical-link exclusive resources (u->v independent of v->u).
        # Comm occupies all hops simultaneously and is uninterrupted.
        # Duration model:
        #   - default: derive durations from bytes and bottleneck bandwidth (bits/bn), ignoring propagation delay
        #   - if comm_units is provided: use the user-specified duration units directly (still using link exclusivity)
        physical_topology = _load_physical_topology(
            str(topo_folder),
            stages=int(stages),
            path_policy=str(path_policy),
        )

        if comm_units is None:
            bits = int(comm_bytes) * 8
            pair_units: Dict[Tuple[int, int], float] = {}
            for s in range(int(stages) - 1):
                for (src, dst) in ((s, s + 1), (s + 1, s)):
                    # Intra-DC comm is treated as 0 time (consistent with the non-exclusive CP-SAT model).
                    if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                        pair_units[(int(src), int(dst))] = 0.0
                        continue

                    bn = int(physical_topology.stage_path_bottleneck_bps.get((int(src), int(dst)), 0))
                    if bn <= 0:
                        # Best-effort fallback: compute bottleneck from the (DC-level) topology path.
                        try:
                            dc_src = int(stage2dc[int(src)])
                            dc_dst = int(stage2dc[int(dst)])
                            path = _dc_path_by_policy(topo, dc_src, dc_dst, path_policy=str(path_policy))
                            bn_fallback = float(_bottleneck_bandwidth_bps(topo, path))
                            if bn_fallback > 0:
                                bn = int(bn_fallback)
                        except Exception:
                            bn = bn
                    if bn <= 0:
                        raise ValueError(
                            f"invalid bottleneck bandwidth for stage path {(src, dst)} (dc {stage2dc[int(src)]}->{stage2dc[int(dst)]})"
                        )
                    t_s = float(bits) / float(bn)  # ignore delay
                    u = float(t_s) / float(t_fwd_s)
                    pair_units[(int(src), int(dst))] = round(float(u), int(comm_round_decimals))

            comm_overrides_used = _make_comm_overrides_from_pair(
                stages=int(stages),
                microbatches=int(microbatches),
                pair_comm_time_units=pair_units,
            )
            comm_overrides_meta_used = {
                "type": "topology_quantized_physical_link_exclusive",
                "comm_model": "link_exclusive",
                "comm_round_decimals": int(comm_round_decimals),
                "t_fwd_s": float(t_fwd_s),
                "comm_bytes": float(comm_bytes),
            }
        else:
            # Keep the caller-provided comm_overrides (already in units of t_fwd).
            # Note: link exclusivity constraints still apply (resource usage per directed physical link).
            comm_overrides_meta_used.setdefault("comm_model", "link_exclusive")
            comm_overrides_meta_used.setdefault("type", "fixed_comm_units_physical_link_exclusive")
            comm_overrides_meta_used["t_fwd_s"] = float(t_fwd_s)
            comm_overrides_meta_used["comm_units"] = float(comm_units)
            comm_overrides_meta_used["comm_bytes"] = float(comm_bytes)

    inst = PipelineInstance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=0.0,  # unused; overwritten per-op
        mem_caps=list(map(int, mem_caps)),
        comm_bidirectional_shared=False,
        comm_occupy_stage=False,
        enforce_microbatch_order=True,
        comm_competition_pairs=(),
        topo_folder=(str(topo_folder) if bool(sat_link_exclusive) else None),
        comm_bytes=(int(comm_bytes) if bool(sat_link_exclusive) else None),
        physical_topology=physical_topology,
        t_fwd_s=float(t_fwd_s),
        include_delay_ops=True,
    )

    order_precedence: Optional[List[Tuple[OpId, OpId]]] = None
    inst_for_order = inst
    if replay_order_spec is not None:
        order_precedence = _build_order_precedence_pairs(
            replay_order_spec,
            stages=int(stages),
            microbatches=int(microbatches),
        )
        inst_for_order = PipelineInstance(
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd=1.0,
            t_bwd=2.0,
            t_comm=0.0,
            mem_caps=list(map(int, mem_caps)),
            comm_bidirectional_shared=False,
            comm_occupy_stage=False,
            enforce_microbatch_order=False,
            comm_competition_pairs=(),
            topo_folder=(str(topo_folder) if bool(sat_link_exclusive) else None),
            comm_bytes=(int(comm_bytes) if bool(sat_link_exclusive) else None),
            physical_topology=physical_topology,
            t_fwd_s=float(t_fwd_s),
            include_delay_ops=True,
        )

    max_workers = max(1, min(8, os.cpu_count() or 1))

    os.makedirs(out_dir, exist_ok=True)

    # Debug: dump comm overrides fed into CP-SAT.
    comm_overrides_dump = {op.name: float(v) for op, v in comm_overrides_used.items()}
    comm_overrides_meta = dict(comm_overrides_meta_used)
    comm_overrides_meta.update(
        {
            "sha256": _sha256_of_obj(comm_overrides_dump),
            "count": int(len(comm_overrides_dump)),
        }
    )
    _write_json(os.path.join(out_dir, "debug.comm_overrides.input.json"), comm_overrides_dump)
    _write_json(os.path.join(out_dir, "debug.comm_overrides.input.meta.json"), comm_overrides_meta)

    # Debug: dump delay overrides fed into CP-SAT.
    delay_overrides_dump = {op.name: float(v) for op, v in delay_overrides_used.items()}
    delay_overrides_meta = dict(delay_meta)
    delay_overrides_meta.update(
        {
            "sha256": _sha256_of_obj(delay_overrides_dump),
            "count": int(len(delay_overrides_dump)),
        }
    )
    _write_json(os.path.join(out_dir, "debug.delay_overrides.input.json"), delay_overrides_dump)
    _write_json(os.path.join(out_dir, "debug.delay_overrides.input.meta.json"), delay_overrides_meta)

    sat_res = _solve_optimal_with_r_save_variable_comm_retry(
        inst,
        duration_overrides=duration_overrides_merged,
        time_limit_s=float(time_limit_s),
        seed=int(seed),
        workers=int(max_workers),
        require_optimal=bool(require_optimal),
        optimize_r_save=bool(optimize_r_save),
        lex_min_mem=bool(lex_min_mem),
        r_save_fixed=r_save,
        optimize_layers=bool(optimize_layers),
        total_layers=total_layers,
        ls_fixed=ls_fixed,
        comm_split_k=int(comm_split_k),
    )

    sat_sched = sat_res.schedule
    sat_ms = float(sat_res.makespan_units)
    r_save_scaled = list(map(int, sat_res.r_save_scaled))
    ls = None if sat_res.ls is None else list(map(int, sat_res.ls))

    # Dump order spec derived from CP-SAT for manual editing.
    order_spec = _build_order_from_schedule(
        sat_sched,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_split_k=int(comm_split_k),
    )
    _write_json(os.path.join(out_dir, "replay.order.json"), order_spec)
    if replay_order_spec is not None:
        _write_json(os.path.join(out_dir, "replay.order.override.json"), replay_order_spec)

        # With a fixed order, re-optimize r_save for that order ONLY when optimize_r_save is enabled.
        if bool(optimize_r_save):
            assert order_precedence is not None
            order_res = _solve_optimal_with_r_save_variable_comm_retry(
                inst_for_order,
                duration_overrides=duration_overrides_merged,
                time_limit_s=float(time_limit_s),
                seed=int(seed),
                workers=int(max_workers),
                require_optimal=bool(require_optimal),
                optimize_r_save=True,
                lex_min_mem=False,
                r_save_fixed=None,
                optimize_layers=bool(optimize_layers),
                total_layers=total_layers,
                ls_fixed=ls_fixed,
                extra_precedence=order_precedence,
                maximize_r_save=True,
                minimize_makespan_after_max_r_save=True,
                comm_split_k=int(comm_split_k),
            )
            r_save_scaled = list(map(int, order_res.r_save_scaled))
            ls = None if order_res.ls is None else list(map(int, order_res.ls))
            _write_json(
                os.path.join(out_dir, "debug.r_save.order_override.json"),
                {
                    "r_save_scaled": list(map(int, r_save_scaled)),
                    "r_save": [float(v) / float(R_SAVE_SCALE) for v in r_save_scaled],
                    "ls": ls,
                    "total_layers": (None if total_layers is None else int(total_layers)),
                },
            )

    # Debug: summarize the CP-SAT solution.
    tick_scale = int(CP_SAT_SCALE) * (int(total_layers) if (bool(optimize_layers) and total_layers is not None) else 1)
    sat_sched_ticks = {
        x.op.name: {
            "start": int(round(float(x.start) * float(tick_scale))),
            "end": int(round(float(x.end) * float(tick_scale))),
        }
        for x in sat_sched
    }
    sat_summary = {
        "phase": "cp_sat",
        "makespan_units": float(sat_ms),
        "r_save_scaled": list(map(int, r_save_scaled)),
        "ls": ls,
        "total_layers": (None if total_layers is None else int(total_layers)),
        "schedule_sha256": _sha256_of_obj(sat_sched_ticks),
        "solver": {
            "wall_time_s": sat_res.solver_wall_time_s,
            "branches": sat_res.solver_branches,
            "conflicts": sat_res.solver_conflicts,
        },
    }
    _write_json(os.path.join(out_dir, "debug.sat_solution.json"), sat_summary)

    # Write CP-SAT visual logs, scaled to seconds for consistency with simulator outputs.
    sat_log = os.path.join(out_dir, "sat.visual.log")
    sat_sched_s = [
        ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s))
        for o in sat_sched
    ]
    write_visual_log(sat_log, list(sat_sched_s))

    sim_log: Optional[str] = None
    replay_ms: Optional[float] = None
    notif_ms: Optional[float] = None
    sa_ms: Optional[float] = None
    if bool(enable_replay):
        # Replay in simulator
        sim_log = os.path.join(out_dir, "replay.simulator.visual.log")
        replay_ms = float(
            _replay_on_simulator(
                topo,
                stage2dc=stage2dc,
                stages=stages,
                microbatches=microbatches,
                t_fwd_s=float(t_fwd_s),
                r_save_scaled=r_save_scaled,
                ls=ls,
                total_layers=total_layers,
                comm_bytes=comm_bytes,
                pair_paths=pair_paths,
                sat_schedule=sat_sched,
                out_visual_log=sim_log,
                order_override=replay_order_spec,
                include_delay_ops=True,
                enable_notifications=False,
                delay_time_s_by_pair=delay_time_s_by_pair,
                path_policy=str(path_policy),
                comm_split_k=int(comm_split_k),
            )
        )

        if bool(sat_link_exclusive):
            notif_log = os.path.join(out_dir, "replay.notification.no_competition.simulator.visual.log")
            notif_ms = float(
                _replay_on_simulator(
                topo,
                stage2dc=stage2dc,
                stages=stages,
                microbatches=microbatches,
                t_fwd_s=float(t_fwd_s),
                r_save_scaled=r_save_scaled,
                    ls=ls,
                    total_layers=total_layers,
                comm_bytes=comm_bytes,
                pair_paths=pair_paths,
                sat_schedule=sat_sched,
                out_visual_log=str(notif_log),
                order_override=replay_order_spec,
                include_delay_ops=True,
                enable_notifications=True,
                delay_time_s_by_pair=delay_time_s_by_pair,
                path_policy=str(path_policy),
                comm_split_k=int(comm_split_k),
                )
            )

    if bool(enable_sa_competition):
        if not bool(enable_replay):
            raise ValueError("--sa-competition requires --enable-replay")
        sa_initial = replay_order_spec if replay_order_spec is not None else order_spec
        _best_order, sa_ms_val, _meta = _run_sa_competition_order_search(
            topo=topo,
            stage2dc=stage2dc,
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd_s=float(t_fwd_s),
            r_save_scaled=r_save_scaled,
            mem_caps=list(map(int, mem_caps)),
            derive_r_save_from_mem_caps=bool(optimize_r_save),
            ls=ls,
            total_layers=total_layers,
            comm_bytes=float(comm_bytes),
            pair_paths=pair_paths,
            sat_schedule=sat_sched,
            initial_order_spec=dict(sa_initial),
            out_dir=str(out_dir),
            seed=int(seed),
            max_iterations=int(sa_max_iterations),
            initial_temp=float(sa_initial_temp),
            final_temp=float(sa_final_temp),
            cooling_rate=float(sa_cooling_rate),
            include_delay_ops=True,
            delay_time_s_by_pair=delay_time_s_by_pair,
            path_policy=str(path_policy),
            comm_split_k=int(comm_split_k),
        )
        sa_ms = float(sa_ms_val)

    return sat_res, replay_ms, notif_ms, sa_ms, r_save_scaled, sat_log, sim_log


def _refine_measured_comm_and_rerun(
    *,
    topo_folder: str,
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    pair_paths: Dict[Tuple[int, int], List[int]],
    mem_caps: Sequence[int],
    time_limit_s: float,
    seed: int,
    out_dir: str,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save: Optional[Sequence[float]],
    replay_order_spec: Optional[Dict[str, Any]],
    base_comm_overrides: Dict[OpId, float],
    base_sim_log: str,
    comm_round_decimals: int,
    optimize_layers: bool,
    total_layers: Optional[int],
    delay_units: Optional[Sequence[float]] = None,
    path_policy: str = "widest",
    comm_split_k: int = 1,
) -> Tuple[SatSolveResult, float]:
    """Extract measured comm durations from simulator log, re-solve, and replay."""

    measured_log = os.path.join(out_dir, "measured_comm_durations.log")
    measured_overrides, rows = _read_comm_durations_from_visual_log(
        log_path=base_sim_log,
        t_fwd_s=float(t_fwd_s),
        comm_split_k=int(comm_split_k),
    )
    _write_measured_comm_log(out_path=measured_log, t_fwd_s=float(t_fwd_s), rows=rows)

    # Debug: dump measured overrides and diff vs base overrides.
    measured_overrides_dump = {op.name: float(v) for op, v in measured_overrides.items()}
    measured_meta = {
        "type": "measured_from_replay_log",
        "t_fwd_s": float(t_fwd_s),
        "sha256": _sha256_of_obj(measured_overrides_dump),
        "count": int(len(measured_overrides_dump)),
    }
    _write_json(os.path.join(out_dir, "debug.comm_overrides.measured.json"), measured_overrides_dump)
    _write_json(os.path.join(out_dir, "debug.comm_overrides.measured.meta.json"), measured_meta)

    diffs: List[Dict[str, Any]] = []
    max_abs = 0.0
    changed = 0
    missing_in_measured: List[str] = []
    for op in base_comm_overrides:
        name = op.name
        base_v = float(base_comm_overrides[op])
        if op not in measured_overrides:
            missing_in_measured.append(name)
            continue
        meas_v = float(measured_overrides[op])
        delta = meas_v - base_v
        absd = abs(delta)
        if absd > 0:
            changed += 1
        max_abs = max(max_abs, absd)
        diffs.append({"op": name, "base": base_v, "measured": meas_v, "delta": delta, "abs_delta": absd})
    diffs.sort(key=lambda x: (-float(x["abs_delta"]), str(x["op"])))
    diff_report = {
        "measured_sha256": str(measured_meta["sha256"]),
        "changed_ops": int(changed),
        "max_abs_delta": float(max_abs),
        "missing_in_measured": missing_in_measured,
        "top_diffs": diffs[:50],
    }
    _write_json(os.path.join(out_dir, "debug.comm_overrides.diff.json"), diff_report)

    # Ensure all comm ops have measured durations.
    for op in base_comm_overrides:
        if op not in measured_overrides:
            raise RuntimeError(f"missing measured comm duration for op {op.name}")

    # Re-solve + replay with measured overrides.
    sat_measured, measured_replay_ms, _notif_ms, _sa_ms, _r_save_scaled, _sat_log, _sim_log = _solve_cp_sat_then_replay(
        topo_folder=str(topo_folder),
        topo=topo,
        stage2dc=stage2dc,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_bytes=float(comm_bytes),
        t_fwd_s=float(t_fwd_s),
        pair_paths=pair_paths,
        mem_caps=list(map(int, mem_caps)),
        time_limit_s=float(time_limit_s),
        seed=int(seed),
        out_dir=str(out_dir),
        require_optimal=True,
        optimize_r_save=bool(optimize_r_save),
        lex_min_mem=bool(lex_min_mem),
        r_save=r_save,
        comm_overrides=measured_overrides,
        comm_overrides_meta={
            "type": "measured_from_replay_log",
            "t_fwd_s": float(t_fwd_s),
        },
        replay_order_spec=replay_order_spec,
        sat_link_exclusive=False,
        comm_round_decimals=int(comm_round_decimals),
        optimize_layers=bool(optimize_layers),
        total_layers=total_layers,
        delay_units=delay_units,
        path_policy=str(path_policy),
        comm_split_k=int(comm_split_k),
    )

    # Additional visual logs with stable names for downstream HTML merge.
    sat_measured_log = os.path.join(out_dir, "sat.measured_comm.visual.log")
    sat_measured_sched_s = [
        ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s))
        for o in sat_measured.schedule
    ]
    write_visual_log(sat_measured_log, list(sat_measured_sched_s))

    sim_measured_log = os.path.join(out_dir, "replay.measured_comm.simulator.visual.log")
    # Re-run replay to this stable path using the measured schedule
    delay_time_s_by_pair: Optional[Dict[Tuple[int, int], float]] = None
    if delay_units is not None:
        pair_delay_units = _parse_adjacent_pair_units(list(delay_units), stages=int(stages))
        for s in range(int(stages) - 1):
            for (src, dst) in ((s, s + 1), (s + 1, s)):
                if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                    pair_delay_units[(int(src), int(dst))] = 0.0
        delay_time_s_by_pair = {k: float(v) * float(t_fwd_s) for k, v in pair_delay_units.items()}
    measured_replay_ms2 = _replay_on_simulator(
        topo,
        stage2dc=stage2dc,
        stages=stages,
        microbatches=microbatches,
        t_fwd_s=float(t_fwd_s),
        r_save_scaled=sat_measured.r_save_scaled,
        ls=sat_measured.ls,
        total_layers=total_layers,
        comm_bytes=comm_bytes,
        pair_paths=pair_paths,
        sat_schedule=sat_measured.schedule,
        out_visual_log=sim_measured_log,
        order_override=replay_order_spec,
        include_delay_ops=True,
        enable_notifications=False,
        delay_time_s_by_pair=delay_time_s_by_pair,
        path_policy=str(path_policy),
        comm_split_k=int(comm_split_k),
    )

    # Prefer the stable second replay log result.
    return sat_measured, float(measured_replay_ms2 if measured_replay_ms2 is not None else measured_replay_ms)


def _build_ops_and_deps_variable_comm(
    inst: PipelineInstance,
    pair_comm_time: Dict[Tuple[int, int], float],
) -> Tuple[Dict[OpId, float], Dict[OpId, List[OpId]]]:
    overrides = _make_comm_overrides_from_pair(
        stages=int(inst.stages),
        microbatches=int(inst.microbatches),
        pair_comm_time_units=pair_comm_time,
    )
    return build_ops_and_deps(inst, duration_overrides=overrides)


def _solve_optimal_with_r_save_variable_comm(
    inst: PipelineInstance,
    duration_overrides: Optional[Dict[OpId, float]],
    time_limit_s: float,
    seed: int,
    workers: int,
    *,
    require_optimal: bool = True,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save_fixed: Optional[Sequence[float]],
    optimize_layers: bool,
    total_layers: Optional[int],
    ls_fixed: Optional[Sequence[int]] = None,
    extra_precedence: Optional[Sequence[Tuple[OpId, OpId]]] = None,
    maximize_r_save: bool = False,
    minimize_makespan_after_max_r_save: bool = True,
    comm_split_k: int = 1,
) -> SatSolveResult:
    """CP-SAT solve (no network competition) with variable comm durations.

    Memory-related knobs:
    - If optimize_r_save=True: r_save[s] is a decision var in [0,1] (scaled), and backward time is 3-r_save.
      Activation demand per microbatch is r_save[s].
    - If optimize_r_save=False: r_save[s] is fixed (default 1.0), and backward time becomes 2.0 when r_save=1.
    - If lex_min_mem=True: after proving makespan-optimal, lexicographically minimize r_save[0], r_save[1], ...
      (requires optimize_r_save=True).
    """
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    durations, deps = build_ops_and_deps(inst, duration_overrides=duration_overrides)
    durations, deps = _split_comm_ops_in_dag(durations, deps, comm_split_k=int(comm_split_k))

    base_scale = int(CP_SAT_SCALE)
    r_scale = int(R_SAVE_SCALE)
    if base_scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")

    if bool(optimize_layers):
        if total_layers is None:
            raise ValueError("total_layers must be provided when optimize_layers is enabled")
        L = int(total_layers)
        if L <= 0:
            raise ValueError("total_layers must be positive")
    else:
        L = 1

    # Exact scaling for per-stage layer factor S*ls/L: multiply the internal tick scale by L.
    scale = int(base_scale) * int(L)
    r_to_time = scale // r_scale

    def to_int(x: float) -> int:
        return int(round(float(x) * scale))

    S = int(inst.stages)
    N = int(inst.microbatches)

    if bool(optimize_layers) and int(total_layers or 0) < S:
        raise ValueError(f"total_layers must be >= stages (got total_layers={total_layers} stages={S})")

    if (not bool(require_optimal)) and bool(lex_min_mem):
        raise ValueError("lex_min_mem requires require_optimal")
    if bool(lex_min_mem) and (not bool(optimize_r_save)):
        raise ValueError("lex_min_mem requires optimize_r_save")
    if bool(maximize_r_save) and (not bool(optimize_r_save)):
        raise ValueError("maximize_r_save requires optimize_r_save")
    if bool(maximize_r_save) and bool(lex_min_mem):
        raise ValueError("lex_min_mem is incompatible with maximize_r_save")

    # Backward can be as slow as 3.0 (when r_save=0), so use 3.0 as the worst-case.
    max_comm = 0.0
    for op, dur in durations.items():
        if op.kind == "comm":
            max_comm = max(max_comm, float(dur))
    horizon = to_int(N * (S * (inst.t_fwd + 3.0) + 2 * (S - 1) * max_comm) + 10) + int(MEM_EPS_TICKS)

    model = cp_model.CpModel()

    # Per-stage layer count ls handling
    ls: Optional[List["cp_model.IntVar"]] = None
    if bool(optimize_layers):
        assert total_layers is not None
        Ltot = int(total_layers)
        max_ls = int(Ltot - (S - 1))
        if max_ls < 1:
            raise ValueError(f"total_layers too small for stages: L={Ltot} S={S}")

        if ls_fixed is not None:
            fixed_vals = list(map(int, list(ls_fixed)))
            if len(fixed_vals) != int(S):
                raise ValueError(f"ls_fixed must have length stages={S} (got {len(fixed_vals)})")
            if any(int(v) < 1 for v in fixed_vals):
                raise ValueError(f"ls_fixed must be >=1 per stage (got {fixed_vals})")
            if int(sum(fixed_vals)) != int(Ltot):
                raise ValueError(f"ls_fixed must sum to total_layers={Ltot} (got sum={sum(fixed_vals)})")
            if any(int(v) > int(max_ls) for v in fixed_vals):
                raise ValueError(f"ls_fixed values exceed max_ls={max_ls}: {fixed_vals}")
            ls = [model.NewIntVar(int(v), int(v), f"ls_s{s}") for s, v in enumerate(fixed_vals)]
        else:
            ls = [model.NewIntVar(1, max_ls, f"ls_s{s}") for s in range(S)]
            model.Add(sum(ls) == int(Ltot))
            # Guide the solver: decide layer splits early.
            model.AddDecisionStrategy(ls, cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE)

    # r_save handling
    if optimize_r_save:
        r_save = [model.NewIntVar(0, r_scale, f"r_save_s{s}") for s in range(S)]
        model.AddDecisionStrategy(r_save, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
    else:
        # Fixed r_save per stage (default 1.0). Accept 1 value to replicate.
        fixed = [1.0 for _ in range(S)]
        if r_save_fixed is not None:
            if len(r_save_fixed) == 1:
                fixed = [float(r_save_fixed[0]) for _ in range(S)]
            elif len(r_save_fixed) == S:
                fixed = [float(x) for x in r_save_fixed]
            else:
                raise ValueError(f"r_save_fixed must have length 1 or S={S} (got {len(r_save_fixed)})")
        fixed_scaled: List[int] = []
        for s in range(S):
            v = fixed[s]
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"r_save must be in [0,1] (got r_save[{s}]={v})")
            fixed_scaled.append(int(round(v * float(r_scale))))
        r_save = [model.NewIntVar(v, v, f"r_save_s{s}") for s, v in enumerate(fixed_scaled)]

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}

    # Stage-level derived vars for layer-scaled durations and memory.
    # When optimize_layers=False, we keep original behavior (t_fwd=1, bwd=3-r_save, mem_demand=r_save).
    fwd_dur_s: Optional[List["cp_model.IntVar"]] = None
    bwd_dur_s: Optional[List["cp_model.IntVar"]] = None
    mem_demand_s: Optional[List["cp_model.IntVar"]] = None
    mem_cap_scale = int(r_scale)

    if bool(optimize_layers):
        assert ls is not None
        # Forward duration ticks: (S*ls/L) * scale = base_scale*S*ls (exact integer).
        fwd_dur_s = []
        for s in range(S):
            # ls in [1, max_ls]
            max_ls = int(total_layers) - (S - 1)  # type: ignore[arg-type]
            lo = int(base_scale) * int(S) * 1
            hi = int(base_scale) * int(S) * int(max_ls)
            d = model.NewIntVar(lo, hi, f"dF_s{s}")
            model.Add(d == int(base_scale) * int(S) * ls[s])
            fwd_dur_s.append(d)

        # Backward duration ticks: (3-r_s)*(S*ls/L)*scale = base_scale*S*ls*(3 - r_s).
        # With r_s = R_s/r_scale => ticks = (base_scale/r_scale)*S*ls*(3*r_scale - R_s).
        base_per_r = int(base_scale) // int(r_scale)
        bwd_dur_s = []
        for s in range(S):
            a = model.NewIntVar(2 * r_scale, 3 * r_scale, f"bwdA_s{s}")
            model.Add(a == 3 * r_scale - r_save[s])

            # prod = ls[s] * a
            max_ls = int(total_layers) - (S - 1)  # type: ignore[arg-type]
            prod = model.NewIntVar(2 * r_scale, 3 * r_scale * int(max_ls), f"bwdProd_s{s}")
            model.AddMultiplicationEquality(prod, ls[s], a)

            lo = int(base_per_r) * int(S) * (2 * r_scale) * 1
            hi = int(base_per_r) * int(S) * (3 * r_scale) * int(max_ls)
            d = model.NewIntVar(lo, hi, f"dB_s{s}")
            model.Add(d == int(base_per_r) * int(S) * prod)
            bwd_dur_s.append(d)

        # Memory demand scaled by (r_scale * L): demand = r_s*(S*ls/L)
        # demand_scaled = demand * (r_scale*L) = R_s * S * ls
        mem_cap_scale = int(r_scale) * int(total_layers)
        mem_demand_s = []
        for s in range(S):
            max_ls = int(total_layers) - (S - 1)  # type: ignore[arg-type]
            prod = model.NewIntVar(0, int(r_scale) * int(max_ls), f"memProd_s{s}")
            model.AddMultiplicationEquality(prod, r_save[s], ls[s])
            d = model.NewIntVar(0, int(S) * int(r_scale) * int(max_ls), f"memD_s{s}")
            model.Add(d == int(S) * prod)
            mem_demand_s.append(d)

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if op.kind == "comp" and op.phase == "F" and bool(optimize_layers):
            assert fwd_dur_s is not None
            dur_var = fwd_dur_s[int(op.stage)]
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
        elif op.kind == "comp" and op.phase == "B":
            if bool(optimize_layers):
                assert bwd_dur_s is not None
                dur_var = bwd_dur_s[int(op.stage)]
                model.Add(e_var == s_var + dur_var)
                itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
            else:
                dur_var = model.NewIntVar(2 * scale, 3 * scale, f"d_{op.name}")
                model.Add(dur_var == 3 * scale - r_save[int(op.stage)] * r_to_time)
                model.Add(e_var == s_var + dur_var)
                itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
        else:
            d = to_int(dur)
            model.Add(e_var == s_var + d)
            itv = model.NewIntervalVar(s_var, d, e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    for op, ds in deps.items():
        for dep in ds:
            model.Add(start[op] >= end[dep])

    if extra_precedence is not None:
        for prev, cur in extra_precedence:
            model.Add(start[cur] >= end[prev])

    # Optional symmetry-breaking: enforce microbatch order within each op stream.
    # This is a major solver speedup and matches pipeline_counterexample_search.
    if bool(inst.enforce_microbatch_order):
        for s in range(S):
            for m in range(1, N):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        # NOTE: when comm is split into K segments, enforcing a global microbatch order
        # on comm would largely eliminate the intended scheduling flexibility.
        if int(comm_split_k) <= 1:
            for s in range(S - 1):
                for m in range(1, N):
                    cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[cf_cur] >= end[cf_prev])
                    model.Add(start[cb_cur] >= end[cb_prev])

    # resources: same as pipeline model (no network competition here)
    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        for rid in _resources_for_op(inst, op):
            res_to_ops.setdefault(rid, []).append(interval[op])
    for _rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # activation memory:
    # - default: demand=r_save[s] (scaled by r_scale)
    # - optimize_layers: demand=r_save[s]*S*ls[s]/L (scaled by r_scale*L)
    for s in range(S):
        act_itvs = []
        demands = []
        for m in range(N):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + int(MEM_EPS_TICKS))
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            if bool(optimize_layers):
                assert mem_demand_s is not None
                demands.append(mem_demand_s[s])
            else:
                demands.append(r_save[s])
        model.AddCumulative(act_itvs, demands, int(inst.mem_caps[s]) * int(mem_cap_scale))

    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(N)]
    model.AddMaxEquality(makespan, end_b0)

    sum_r_save: Optional["cp_model.IntVar"] = None
    if maximize_r_save:
        sum_r_save = model.NewIntVar(0, r_scale * S, "sum_r_save")
        model.Add(sum_r_save == sum(r_save))
        model.Maximize(sum_r_save)
    else:
        model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)
    # Match pipeline_counterexample_search behavior:
    # - FIXED_SEARCH only when we set an explicit decision strategy.
    if bool(optimize_r_save) or bool(optimize_layers):
        solver.parameters.search_branching = cp_model.FIXED_SEARCH

    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    # Default behavior is strict: only accept proven OPTIMAL.
    if status != cp_model.OPTIMAL:
        if status == cp_model.FEASIBLE and (not bool(require_optimal)):
            # Best-effort: accept a feasible schedule.
            pass
        else:
            if status == cp_model.FEASIBLE:
                if maximize_r_save:
                    obj = float(solver.ObjectiveValue()) / float(r_scale)
                    bound = float(solver.BestObjectiveBound()) / float(r_scale)
                    obj_label = "sum_r_save"
                else:
                    obj = float(solver.ObjectiveValue()) / float(scale)
                    bound = float(solver.BestObjectiveBound()) / float(scale)
                    obj_label = "makespan"
                wall = float(solver.WallTime())
                raise RuntimeError(
                    "solver did not prove optimal within time limit "
                    f"(status={status_name}, {obj_label} best={obj:.6g}, bound={bound:.6g}, wall={wall:.3f}s)"
                )
            raise RuntimeError(f"no feasible schedule found (status={status_name})")

    if bool(require_optimal) and maximize_r_save and bool(minimize_makespan_after_max_r_save):
        assert sum_r_save is not None
        opt_sum = int(solver.Value(sum_r_save))
        model.Add(sum_r_save == opt_sum)
        model.Minimize(makespan)
        status2 = solver.Solve(model)
        if status2 != cp_model.OPTIMAL:
            raise RuntimeError("solver did not prove makespan-optimal after max r_save")

    # Optional lexicographic minimization for memory: minimize r_save[0], then r_save[1], ...
    # Only valid after proving makespan-optimal.
    if lex_min_mem:
        ms_opt = int(solver.Value(makespan))
        model.Add(makespan == ms_opt)
        # Re-solve per-stage objective.
        for s in range(S):
            model.Minimize(r_save[s])
            status2 = solver.Solve(model)
            if status2 != cp_model.OPTIMAL:
                raise RuntimeError("solver did not prove lex-min step optimal within time limit")
            v = int(solver.Value(r_save[s]))
            model.Add(r_save[s] == v)
        # Final solve to get a consistent schedule under all fixed r_save.
        model.Minimize(0)
        status3 = solver.Solve(model)
        if status3 != cp_model.OPTIMAL:
            raise RuntimeError("solver did not prove final solution optimal within time limit")

    r_vals = [int(solver.Value(v)) for v in r_save]
    ls_vals: Optional[List[int]] = None
    if bool(optimize_layers):
        assert ls is not None
        ls_vals = [int(solver.Value(v)) for v in ls]

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / scale
        en = solver.Value(end[op]) / scale
        sched.append(ScheduledOp(op=op, start=st, end=en))

    ms = solver.Value(makespan) / scale
    return SatSolveResult(
        schedule=sched,
        makespan_units=float(ms),
        r_save_scaled=r_vals,
        ls=ls_vals,
        solver_status_name=str(status_name),
        solver_status_code=int(status),
        solver_wall_time_s=float(solver.WallTime()),
        solver_branches=int(solver.NumBranches()),
        solver_conflicts=int(solver.NumConflicts()),
    )


def _solve_optimal_with_r_save_variable_comm_retry(
    inst: PipelineInstance,
    duration_overrides: Optional[Dict[OpId, float]],
    time_limit_s: float,
    seed: int,
    workers: int,
    *,
    require_optimal: bool = True,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save_fixed: Optional[Sequence[float]],
    optimize_layers: bool,
    total_layers: Optional[int],
    ls_fixed: Optional[Sequence[int]] = None,
    extra_precedence: Optional[Sequence[Tuple[OpId, OpId]]] = None,
    maximize_r_save: bool = False,
    minimize_makespan_after_max_r_save: bool = True,
    comm_split_k: int = 1,
) -> SatSolveResult:
    """Retry wrapper matching pipeline_counterexample_search's solve strategy.

    Default is strict (requires OPTIMAL). If require_optimal=False, returns the first FEASIBLE schedule found.
    """
    total_budget = float(time_limit_s)
    if total_budget <= 0:
        raise ValueError("time_limit_s must be positive")

    max_workers = int(max(1, workers))
    configs = [
        (int(seed), max_workers),
        (int(seed) + 1, max_workers),
        (int(seed), 1),
        (int(seed) + 2, max_workers),
    ]

    import time as _time

    t0 = _time.time()
    last_err: Optional[Exception] = None
    for s, w in configs:
        elapsed = _time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            break
        per_try = max(1.0, remaining)
        try:
            res = _solve_optimal_with_r_save_variable_comm(
                inst,
                duration_overrides=duration_overrides,
                time_limit_s=per_try,
                seed=int(s),
                workers=int(w),
                require_optimal=bool(require_optimal),
                optimize_r_save=bool(optimize_r_save),
                lex_min_mem=bool(lex_min_mem),
                r_save_fixed=r_save_fixed,
                optimize_layers=bool(optimize_layers),
                total_layers=total_layers,
                ls_fixed=ls_fixed,
                extra_precedence=extra_precedence,
                maximize_r_save=bool(maximize_r_save),
                minimize_makespan_after_max_r_save=bool(minimize_makespan_after_max_r_save),
                comm_split_k=int(comm_split_k),
            )
            return res
        except RuntimeError as e:
            last_err = e
            continue
    raise RuntimeError(str(last_err) if last_err else "solver failed")


def _enforce_order_by_dependencies(
    base_deps: Dict[str, List[str]],
    ordered: Sequence[str],
) -> Dict[str, List[str]]:
    deps = {k: list(v) for k, v in base_deps.items()}
    for prev, cur in zip(ordered[:-1], ordered[1:]):
        deps.setdefault(cur, []).append(prev)
    return deps


def _build_order_from_schedule(
    sat_schedule: Sequence[ScheduledOp],
    *,
    stages: int,
    microbatches: int,
    comm_split_k: int = 1,
) -> Dict[str, Any]:
    start_time: Dict[str, float] = {str(x.op.name): float(x.start) for x in sat_schedule}

    compute: Dict[str, List[str]] = {}
    for s in range(int(stages)):
        comps = [
            OpId(kind="comp", phase=ph, microbatch=m, stage=s)
            for m in range(int(microbatches))
            for ph in ("F", "B")
        ]
        comps_sorted = sorted([o.name for o in comps], key=lambda n: (start_time.get(n, 0.0), n))
        compute[f"stage_{s}"] = comps_sorted

    comm: Dict[str, List[str]] = {}
    for s in range(int(stages) - 1):
        k = int(comm_split_k)
        if k <= 1:
            comms_f = [
                OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1, seg=None).name
                for m in range(int(microbatches))
            ]
            comms_b = [
                OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s, seg=None).name
                for m in range(int(microbatches))
            ]
        else:
            comms_f = [
                OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1, seg=seg).name
                for m in range(int(microbatches))
                for seg in range(int(k))
            ]
            comms_b = [
                OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s, seg=seg).name
                for m in range(int(microbatches))
                for seg in range(int(k))
            ]
        comms_f_sorted = sorted(comms_f, key=lambda n: (start_time.get(n, 0.0), n))
        comms_b_sorted = sorted(comms_b, key=lambda n: (start_time.get(n, 0.0), n))
        comm[f"F_{s}_{s+1}"] = comms_f_sorted
        comm[f"B_{s+1}_{s}"] = comms_b_sorted

    return {
        "version": 1,
        "compute": compute,
        "comm": comm,
    }


def _validate_and_normalize_order_spec(
    order_spec: Dict[str, Any],
    *,
    stages: int,
    microbatches: int,
    comm_split_k: int = 1,
) -> Dict[str, Dict[str, List[str]]]:
    if not isinstance(order_spec, dict):
        raise ValueError("order_spec must be a dict")

    compute_raw = order_spec.get("compute")
    comm_raw = order_spec.get("comm")
    if not isinstance(compute_raw, dict) or not isinstance(comm_raw, dict):
        raise ValueError("order_spec must contain 'compute' and 'comm' dicts")

    compute: Dict[str, List[str]] = {}
    for s in range(int(stages)):
        key = f"stage_{s}"
        seq = compute_raw.get(key)
        if not isinstance(seq, list):
            raise ValueError(f"order_spec.compute['{key}'] must be a list")
        seq = [str(x) for x in seq]
        expected = {
            OpId(kind="comp", phase=ph, microbatch=m, stage=s).name
            for m in range(int(microbatches))
            for ph in ("F", "B")
        }
        if len(seq) != len(expected) or set(seq) != expected:
            missing = sorted(expected - set(seq))
            extra = sorted(set(seq) - expected)
            raise ValueError(
                f"order_spec.compute['{key}'] must be a permutation of all compute ops; "
                f"missing={missing[:5]} extra={extra[:5]}"
            )
        compute[key] = seq

    comm: Dict[str, List[str]] = {}
    for s in range(int(stages) - 1):
        for ph, a, b in (("F", s, s + 1), ("B", s + 1, s)):
            key = f"{ph}_{a}_{b}"
            seq = comm_raw.get(key)
            if not isinstance(seq, list):
                raise ValueError(f"order_spec.comm['{key}'] must be a list")
            seq = [str(x) for x in seq]
            k = int(comm_split_k)
            if k <= 1:
                expected = {
                    OpId(kind="comm", phase=ph, microbatch=m, stage=-1, src=a, dst=b, seg=None).name
                    for m in range(int(microbatches))
                }
            else:
                expected = {
                    OpId(kind="comm", phase=ph, microbatch=m, stage=-1, src=a, dst=b, seg=seg).name
                    for m in range(int(microbatches))
                    for seg in range(int(k))
                }
            if len(seq) != len(expected) or set(seq) != expected:
                missing = sorted(expected - set(seq))
                extra = sorted(set(seq) - expected)
                raise ValueError(
                    f"order_spec.comm['{key}'] must be a permutation of all comm ops; "
                    f"missing={missing[:5]} extra={extra[:5]}"
                )
            comm[key] = seq

    return {"compute": compute, "comm": comm}


def _build_order_precedence_pairs(
    order_spec: Dict[str, Any],
    *,
    stages: int,
    microbatches: int,
    comm_split_k: int = 1,
) -> List[Tuple[OpId, OpId]]:
    normalized = _validate_and_normalize_order_spec(
        order_spec,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_split_k=int(comm_split_k),
    )
    pairs: List[Tuple[OpId, OpId]] = []
    for s in range(int(stages)):
        seq = normalized["compute"][f"stage_{s}"]
        for prev, cur in zip(seq[:-1], seq[1:]):
            pairs.append((_opid_from_name(prev), _opid_from_name(cur)))

    for s in range(int(stages) - 1):
        for key in (f"F_{s}_{s+1}", f"B_{s+1}_{s}"):
            seq = normalized["comm"][key]
            for prev, cur in zip(seq[:-1], seq[1:]):
                pairs.append((_opid_from_name(prev), _opid_from_name(cur)))

    return pairs


def _sa_neighbor_order(
    order_spec: Dict[str, Any],
    *,
    stages: int,
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate a neighbor order by swapping two ops within one sequence.

    Keeps each sequence a permutation (same elements, different order).
    """
    compute = order_spec.get("compute")
    comm = order_spec.get("comm")
    if not isinstance(compute, dict) or not isinstance(comm, dict):
        raise ValueError("invalid order_spec")

    out = {
        "version": int(order_spec.get("version", 1)),
        "compute": dict(compute),
        "comm": dict(comm),
    }

    if rng.random() < 0.5:
        s = int(rng.randrange(int(stages)))
        key = f"stage_{s}"
        seq = list(map(str, out["compute"][key]))
        if len(seq) >= 2:
            i = int(rng.randrange(len(seq)))
            j = int(rng.randrange(len(seq)))
            if i == j:
                j = (i + 1) % len(seq)
            seq[i], seq[j] = seq[j], seq[i]
        out["compute"][key] = seq
        return out

    if int(stages) <= 1:
        return out
    s = int(rng.randrange(int(stages) - 1))
    ph = "F" if rng.random() < 0.5 else "B"
    key = f"F_{s}_{s+1}" if ph == "F" else f"B_{s+1}_{s}"
    seq = list(map(str, out["comm"][key]))
    if len(seq) >= 2:
        i = int(rng.randrange(len(seq)))
        j = int(rng.randrange(len(seq)))
        if i == j:
            j = (i + 1) % len(seq)
        seq[i], seq[j] = seq[j], seq[i]
    out["comm"][key] = seq
    return out


def _peak_live_activations_from_compute_sequence(seq: Sequence[str]) -> Tuple[int, bool]:
    """Compute the peak number of live activations from a serialized compute order.

    Assumes each forward op makes one activation live, and each backward op frees one.
    This matches the CP-SAT activation cumulative model (demands scale by r_save).

    Returns:
        (peak_live, valid)
    """

    live = 0
    peak = 0
    for name in seq:
        try:
            op = _opid_from_name(str(name))
        except Exception:
            return 0, False
        if op.kind != "comp":
            return 0, False
        if op.phase == "F":
            live += 1
            peak = max(peak, live)
        elif op.phase == "B":
            live -= 1
            if live < 0:
                return int(peak), False
        else:
            return 0, False
    if live != 0:
        return int(peak), False
    return int(peak), True


def _derive_r_save_scaled_from_order_spec(
    order_spec: Dict[str, Any],
    *,
    stages: int,
    microbatches: int,
    mem_caps: Sequence[int],
    ls: Optional[Sequence[int]],
    total_layers: Optional[int],
    comm_split_k: int = 1,
) -> Tuple[List[int], List[int], bool]:
    """Derive a per-stage r_save_scaled from peak live activations and mem caps.

    This intentionally avoids re-solving CP-SAT during SA. It follows the same
    linear memory model as the CP-SAT constraints:

    - default: peak * r_save_scaled <= mem_cap * R_SAVE_SCALE
    - optimize_layers: peak * r_save_scaled * S * ls[s] <= mem_cap * R_SAVE_SCALE * total_layers

    Returns:
        (r_save_scaled, peak_live_per_stage, order_valid)
    """

    normalized = _validate_and_normalize_order_spec(
        dict(order_spec),
        stages=int(stages),
        microbatches=int(microbatches),
        comm_split_k=int(comm_split_k),
    )

    caps = list(map(int, mem_caps))
    if len(caps) == 1:
        caps = [int(caps[0]) for _ in range(int(stages))]
    if len(caps) != int(stages):
        raise ValueError(f"mem_caps must have length 1 or stages={stages} (got {len(caps)})")

    if (ls is None) != (total_layers is None):
        raise ValueError("ls and total_layers must be both set or both None")
    if ls is not None:
        if len(list(ls)) != int(stages):
            raise ValueError(f"ls must have length stages={stages} (got {len(list(ls))})")
        if int(total_layers) <= 0:
            raise ValueError("total_layers must be positive")

    out_r: List[int] = []
    peaks: List[int] = []
    ok_all = True
    for s in range(int(stages)):
        seq = normalized["compute"][f"stage_{s}"]
        peak_live, ok = _peak_live_activations_from_compute_sequence(seq)
        peaks.append(int(peak_live))
        ok_all = bool(ok_all and ok)

        if int(peak_live) <= 0:
            out_r.append(int(R_SAVE_SCALE))
            continue

        cap = int(caps[s])
        if cap <= 0:
            out_r.append(0)
            continue

        if ls is None:
            # r_scaled <= floor(mem_cap * scale / peak)
            r_max = (int(cap) * int(R_SAVE_SCALE)) // int(peak_live)
        else:
            # r_scaled <= floor(mem_cap * scale * L / (peak * S * ls[s]))
            denom = int(peak_live) * int(stages) * int(list(ls)[s])
            if denom <= 0:
                out_r.append(0)
                continue
            r_max = (int(cap) * int(R_SAVE_SCALE) * int(total_layers)) // int(denom)

        r_max = max(0, min(int(R_SAVE_SCALE), int(r_max)))
        out_r.append(int(r_max))

    return out_r, peaks, bool(ok_all)


def _run_sa_competition_order_search(
    *,
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    microbatches: int,
    t_fwd_s: float,
    r_save_scaled: Sequence[int],
    mem_caps: Sequence[int],
    derive_r_save_from_mem_caps: bool,
    ls: Optional[Sequence[int]],
    total_layers: Optional[int],
    comm_bytes: float,
    pair_paths: Dict[Tuple[int, int], List[int]],
    sat_schedule: Sequence[ScheduledOp],
    initial_order_spec: Dict[str, Any],
    out_dir: str,
    seed: int,
    max_iterations: int,
    initial_temp: float,
    final_temp: float,
    cooling_rate: float,
    include_delay_ops: bool = True,
    delay_time_s_by_pair: Optional[Dict[Tuple[int, int], float]] = None,
    path_policy: str = "widest",
    comm_split_k: int = 1,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    import random

    rng = random.Random(int(seed))

    norm0 = _validate_and_normalize_order_spec(
        dict(initial_order_spec),
        stages=int(stages),
        microbatches=int(microbatches),
        comm_split_k=int(comm_split_k),
    )
    cur_order: Dict[str, Any] = {"version": 1, "compute": norm0["compute"], "comm": norm0["comm"]}
    best_order: Dict[str, Any] = dict(cur_order)

    cache: Dict[str, float] = {}

    def _key(order: Dict[str, Any]) -> str:
        return _sha256_of_obj(order)

    def _cost(order: Dict[str, Any]) -> float:
        k = _key(order)
        if k in cache:
            return float(cache[k])

        cand_r_save_scaled = list(map(int, r_save_scaled))
        if bool(derive_r_save_from_mem_caps):
            try:
                cand_r_save_scaled, _peaks, ok = _derive_r_save_scaled_from_order_spec(
                    order,
                    stages=int(stages),
                    microbatches=int(microbatches),
                    mem_caps=mem_caps,
                    ls=ls,
                    total_layers=total_layers,
                    comm_split_k=int(comm_split_k),
                )
                if not bool(ok):
                    cache[k] = 1e30
                    return float(cache[k])
            except Exception:
                cache[k] = 1e30
                return float(cache[k])
        try:
            ms = float(
                _replay_on_simulator(
                    topo,
                    stage2dc=stage2dc,
                    stages=int(stages),
                    microbatches=int(microbatches),
                    t_fwd_s=float(t_fwd_s),
                    r_save_scaled=cand_r_save_scaled,
                    ls=ls,
                    total_layers=total_layers,
                    comm_bytes=float(comm_bytes),
                    pair_paths=pair_paths,
                    sat_schedule=sat_schedule,
                    out_visual_log=None,
                    order_override=order,
                    include_delay_ops=bool(include_delay_ops),
                    enable_notifications=False,
                    validate_complete=True,
                    delay_time_s_by_pair=delay_time_s_by_pair,
                    path_policy=str(path_policy),
                    comm_split_k=int(comm_split_k),
                )
            )
        except Exception:
            ms = 1e30
        cache[k] = float(ms)
        return float(ms)

    cur_cost = float(_cost(cur_order))
    best_cost = float(cur_cost)

    T = float(initial_temp)
    T_min = float(final_temp)
    cool = float(cooling_rate)
    if T <= 0.0:
        T = 1.0
    if T_min <= 0.0:
        T_min = 1e-6
    if not (0.0 < cool < 1.0):
        cool = 0.995

    accepted = 0
    evals = 1
    for _it in range(int(max_iterations)):
        if float(T) <= float(T_min):
            break

        cand = _sa_neighbor_order(cur_order, stages=int(stages), rng=rng)
        try:
            norm = _validate_and_normalize_order_spec(
                cand,
                stages=int(stages),
                microbatches=int(microbatches),
                comm_split_k=int(comm_split_k),
            )
            cand = {"version": 1, "compute": norm["compute"], "comm": norm["comm"]}
        except Exception:
            T = max(float(T_min), float(T) * float(cool))
            continue

        cand_cost = float(_cost(cand))
        evals += 1
        delta = float(cand_cost) - float(cur_cost)

        accept = False
        if delta <= 0.0:
            accept = True
        else:
            try:
                p = math.exp(-delta / float(T))
            except Exception:
                p = 0.0
            if rng.random() < float(p):
                accept = True

        if accept:
            accepted += 1
            cur_order = cand
            cur_cost = float(cand_cost)
            if float(cur_cost) < float(best_cost):
                best_cost = float(cur_cost)
                best_order = dict(cur_order)

        T = max(float(T_min), float(T) * float(cool))

    os.makedirs(out_dir, exist_ok=True)
    best_order_path = os.path.join(out_dir, "sa.best.order.json")
    best_log_path = os.path.join(out_dir, "sa.best.simulator.visual.log")

    best_r_save_scaled = list(map(int, r_save_scaled))
    best_peaks: List[int] = []
    if bool(derive_r_save_from_mem_caps):
        best_r_save_scaled, best_peaks, ok = _derive_r_save_scaled_from_order_spec(
            best_order,
            stages=int(stages),
            microbatches=int(microbatches),
            mem_caps=mem_caps,
            ls=ls,
            total_layers=total_layers,
            comm_split_k=int(comm_split_k),
        )
        if not bool(ok):
            # Fall back (should not happen if best_order was evaluated successfully).
            best_r_save_scaled = list(map(int, r_save_scaled))
            best_peaks = []
    best_ms = float(
        _replay_on_simulator(
            topo,
            stage2dc=stage2dc,
            stages=int(stages),
            microbatches=int(microbatches),
            t_fwd_s=float(t_fwd_s),
            r_save_scaled=best_r_save_scaled,
            ls=ls,
            total_layers=total_layers,
            comm_bytes=float(comm_bytes),
            pair_paths=pair_paths,
            sat_schedule=sat_schedule,
            out_visual_log=str(best_log_path),
            order_override=best_order,
            include_delay_ops=bool(include_delay_ops),
            enable_notifications=False,
            validate_complete=True,
            delay_time_s_by_pair=delay_time_s_by_pair,
            path_policy=str(path_policy),
            comm_split_k=int(comm_split_k),
        )
    )
    _write_json(best_order_path, best_order)
    meta = {
        "seed": int(seed),
        "max_iterations": int(max_iterations),
        "initial_temp": float(initial_temp),
        "final_temp": float(final_temp),
        "cooling_rate": float(cooling_rate),
        "accepted_moves": int(accepted),
        "total_evaluations": int(evals),
        "best_makespan_s": float(best_ms),
        "derive_r_save_from_mem_caps": bool(derive_r_save_from_mem_caps),
        "best_r_save_scaled": list(map(int, best_r_save_scaled)),
        "best_r_save": [float(v) / float(R_SAVE_SCALE) for v in best_r_save_scaled],
        "best_peak_live_activations": (None if not best_peaks else list(map(int, best_peaks))),
        "files": {
            "best_order": os.path.relpath(best_order_path, out_dir),
            "best_log": os.path.relpath(best_log_path, out_dir),
        },
    }
    _write_json(os.path.join(out_dir, "sa.summary.json"), meta)
    return best_order, float(best_ms), meta


def _replay_on_simulator(
    topo: Topology,
    stage2dc: Sequence[int],
    stages: int,
    microbatches: int,
    t_fwd_s: float,
    r_save_scaled: Sequence[int],
    ls: Optional[Sequence[int]],
    total_layers: Optional[int],
    comm_bytes: float,
    pair_paths: Dict[Tuple[int, int], List[int]],
    sat_schedule: Sequence[ScheduledOp],
    out_visual_log: Optional[str],
    order_override: Optional[Dict[str, Any]] = None,
    comm_rate_overrides_bps: Optional[Dict[str, float]] = None,
    *,
    extra_dependency_edges: Optional[Sequence[Tuple[str, str]]] = None,
    include_delay_ops: bool = True,
    enable_notifications: bool = False,
    validate_complete: bool = False,
    enforce_compute_order_deps: bool = True,
    use_compute_order_as_priority: bool = True,
    comp_pick_policy: str = "queue",
    stage_schedule_limit: Optional[int] = None,
    delay_time_s_by_pair: Optional[Dict[Tuple[int, int], float]] = None,
    path_policy: str = "widest",
    comm_split_k: int = 1,
) -> float:
    """Replay a CP-SAT schedule on the real topology with bandwidth competition."""

    def _write_notification_dependency_edges_report(
        *,
        visual_log_path: str,
        edges: Sequence[Dict[str, Any]],
    ) -> Optional[str]:
        if not edges:
            return None

        out_path = str(visual_log_path)
        if out_path.endswith(".simulator.visual.log"):
            out_path = out_path[: -len(".simulator.visual.log")] + ".notification_deps.json"
        else:
            out_path = out_path + ".notification_deps.json"

        _write_json(
            out_path,
            {
                "visual_log": os.path.basename(str(visual_log_path)),
                "edge_count": int(len(edges)),
                "edges": list(edges),
            },
        )
        return str(out_path)

    def _write_notification_replay_report(
        *,
        visual_log_path: str,
        notification_ops: Sequence[Dict[str, Any]],
    ) -> Optional[str]:
        """Write a structured report for Notify_* DelayOps.

        The report includes actual start/finish times extracted from simulator visual log.
        """
        if not notification_ops:
            return None

        names = {str(x.get("name")) for x in notification_ops if x.get("name") is not None}
        if not names:
            return None

        start_s: Dict[str, float] = {}
        finish_s: Dict[str, float] = {}
        try:
            with open(str(visual_log_path), "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    # Format written by simulator.py:
                    #   DELAY_START <name> <time>
                    #   DELAY_FINISH <name> <time>
                    parts = line.split()
                    if len(parts) != 3:
                        continue
                    etype, name, t = parts
                    if name not in names:
                        continue
                    try:
                        tt = float(t)
                    except Exception:
                        continue
                    if etype == "DELAY_START":
                        start_s[str(name)] = float(tt)
                    elif etype == "DELAY_FINISH":
                        finish_s[str(name)] = float(tt)
        except FileNotFoundError:
            return None

        rows: List[Dict[str, Any]] = []
        for op in notification_ops:
            name = str(op.get("name"))
            st = start_s.get(name)
            ft = finish_s.get(name)
            prop = None if (st is None or ft is None) else float(ft) - float(st)
            rows.append(
                {
                    "name": name,
                    "start_time_s": st,
                    "finish_time_s": ft,
                    "propagation_time_s": prop,
                    "trigger_comm": op.get("trigger_comm"),
                    "target_comm": op.get("target_comm"),
                    "directed_link": op.get("directed_link"),
                    "src_dc": op.get("src"),
                    "dst_dc": op.get("dst"),
                    "src_stage": op.get("src_stage"),
                    "dst_stage": op.get("dst_stage"),
                    "path": op.get("path"),
                }
            )

        report_path = str(visual_log_path)
        if report_path.endswith(".simulator.visual.log"):
            report_path = report_path[: -len(".simulator.visual.log")] + ".notifications.json"
        else:
            report_path = report_path + ".notifications.json"

        _write_json(
            report_path,
            {
                "visual_log": os.path.basename(str(visual_log_path)),
                "notifications": rows,
            },
        )
        return str(report_path)

    # Prepare base dependency DAG (string-keyed) to feed Simulator.
    base_deps: Dict[str, List[str]] = {}

    def op_name(op: OpId) -> str:
        return op.name

    k = int(comm_split_k)
    if k <= 0:
        raise ValueError("comm_split_k must be >= 1")

    def _comm_name(*, ph: str, m: int, src: int, dst: int, seg: Optional[int]) -> str:
        return op_name(
            OpId(
                kind="comm",
                phase=str(ph),
                microbatch=int(m),
                stage=-1,
                src=int(src),
                dst=int(dst),
                seg=(None if seg is None else int(seg)),
            )
        )

    def _comm_last_seg(*, ph: str, m: int, src: int, dst: int) -> str:
        if int(k) <= 1:
            return _comm_name(ph=str(ph), m=int(m), src=int(src), dst=int(dst), seg=None)
        return _comm_name(ph=str(ph), m=int(m), src=int(src), dst=int(dst), seg=int(k) - 1)

    # Pipeline dependencies (same as pipeline_counterexample_search build_ops_and_deps).
    # Note: simulator's COMM_FINISH is "send-finish" (all bytes transmitted), not including propagation.
    # When include_delay_ops=True, we add Delay_* ops to model propagation and make compute depend on Delay_*.
    for m in range(int(microbatches)):
        for s in range(int(stages)):
            fname = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            bname = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            base_deps[op_name(fname)] = []
            base_deps[op_name(bname)] = [op_name(fname)]
            if s > 0:
                if bool(include_delay_ops):
                    base_deps[op_name(fname)].append(f"Delay_F_{m}_{s-1}_{s}")
                else:
                    base_deps[op_name(fname)].append(_comm_last_seg(ph="F", m=int(m), src=int(s - 1), dst=int(s)))
            if s < int(stages) - 1:
                if bool(include_delay_ops):
                    base_deps[op_name(bname)].append(f"Delay_B_{m}_{s+1}_{s}")
                else:
                    base_deps[op_name(bname)].append(_comm_last_seg(ph="B", m=int(m), src=int(s + 1), dst=int(s)))

        for s in range(int(stages) - 1):
            pred_f = op_name(OpId(kind="comp", phase="F", microbatch=m, stage=s))
            pred_b = op_name(OpId(kind="comp", phase="B", microbatch=m, stage=s + 1))
            if int(k) <= 1:
                cf_name = _comm_name(ph="F", m=int(m), src=int(s), dst=int(s + 1), seg=None)
                cb_name = _comm_name(ph="B", m=int(m), src=int(s + 1), dst=int(s), seg=None)
                base_deps[cf_name] = [pred_f]
                base_deps[cb_name] = [pred_b]
            else:
                prev = pred_f
                for seg in range(int(k)):
                    name = _comm_name(ph="F", m=int(m), src=int(s), dst=int(s + 1), seg=int(seg))
                    base_deps[name] = [str(prev)]
                    prev = name
                prev = pred_b
                for seg in range(int(k)):
                    name = _comm_name(ph="B", m=int(m), src=int(s + 1), dst=int(s), seg=int(seg))
                    base_deps[name] = [str(prev)]
                    prev = name

    # Optional: notification DelayOps on directed physical links.
    #
    # For each directed physical link dcdir_u_v:
    #   - collect all comm ops whose DC path uses hop (u->v)
    #   - sort them by CP-SAT comm start time
    #   - let each comm have a "source DC" = stage2dc[src_stage] (i.e., the comm's end-to-end src)
    #   - if adjacent comms on this link have different source DCs, insert a Notify DelayOp:
    #         prev_comm -> Notify(src_dc_prev -> src_dc_next) -> next_comm
    #     Notify path is topo.get_path(src_dc_prev, src_dc_next), so duration equals sum of link delays on that path.
    #   - if source DC is the same, just enforce prev_comm -> next_comm
    #
    # Notify ops do not compete for bandwidth (DelayOp).
    notification_delay_ops: List[Dict[str, Any]] = []
    notification_added_edges: List[Dict[str, Any]] = []
    if bool(enable_notifications):
        comm_start: Dict[str, float] = {}
        for it in sat_schedule:
            if getattr(it.op, "kind", None) != "comm":
                continue
            comm_start[str(it.op.name)] = float(it.start)

        # directed link rid -> list[(start, comm_name, src_dc)]
        by_dlink: Dict[str, List[Tuple[float, str, int]]] = {}
        for cname, st in comm_start.items():
            sp = _parse_comm_name_to_stagepair(str(cname))
            if sp is None:
                continue
            src_stage = int(sp[0])
            src_dc = int(stage2dc[src_stage])
            path = pair_paths.get((int(sp[0]), int(sp[1])))
            if not path or len(path) <= 1:
                continue
            for a, b in zip(path[:-1], path[1:]):
                rid = f"dcdir_{int(a)}_{int(b)}"
                by_dlink.setdefault(str(rid), []).append((float(st), str(cname), int(src_dc)))

        for rid, items in by_dlink.items():
            xs = sorted(items, key=lambda t: (float(t[0]), str(t[1])))
            for (_st_a, a_name, a_src_dc), (_st_b, b_name, b_src_dc) in zip(xs[:-1], xs[1:]):
                base_deps.setdefault(str(a_name), [])
                base_deps.setdefault(str(b_name), [])

                # Same source DC: pure serialization on this directed link.
                if int(a_src_dc) == int(b_src_dc):
                    if str(a_name) not in base_deps[str(b_name)]:
                        base_deps[str(b_name)].append(str(a_name))
                        notification_added_edges.append(
                            {
                                "reason": "serialize_same_src_dc_on_directed_link",
                                "directed_link": str(rid),
                                "from_op": str(a_name),
                                "to_op": str(b_name),
                                "src_dc": int(a_src_dc),
                            }
                        )
                    continue

                # Different source DCs: insert a notify DelayOp.
                try:
                    notify_path = _dc_path_by_policy(
                        topo,
                        int(a_src_dc),
                        int(b_src_dc),
                        path_policy=str(path_policy),
                    )
                except Exception:
                    notify_path = None
                if notify_path is None:
                    raise ValueError(f"no path for notification {a_src_dc}->{b_src_dc} on {rid}")

                # Best-effort stagepair label for visualization: attach to the previous comm stagepair.
                a_sp = _parse_comm_name_to_stagepair(str(a_name))
                notify_src_stage = int(a_sp[0]) if a_sp is not None else 0
                notify_dst_stage = int(a_sp[1]) if a_sp is not None else 0

                notify_name = (
                    f"Notify_{rid}_{a_src_dc}_to_{b_src_dc}_"
                    f"{_short_hash(f'{rid}::{a_name}({a_src_dc})->{b_name}({b_src_dc})') }"
                )
                notification_delay_ops.append(
                    {
                        "type": "delay",
                        "name": str(notify_name),
                        "src": int(a_src_dc),
                        "dst": int(b_src_dc),
                        "src_stage": int(notify_src_stage),
                        "dst_stage": int(notify_dst_stage),
                        "duration": None,
                        "path": list(map(int, notify_path)),
                        "dependencies": [str(a_name)],
                        "trigger_comm": str(a_name),
                        "target_comm": str(b_name),
                        "directed_link": str(rid),
                    }
                )
                notification_added_edges.append(
                    {
                        "reason": "insert_notify_delay_op",
                        "directed_link": str(rid),
                        "from_op": str(a_name),
                        "to_op": str(notify_name),
                        "src_dc": int(a_src_dc),
                        "dst_dc": int(b_src_dc),
                        "trigger_comm": str(a_name),
                        "target_comm": str(b_name),
                    }
                )
                if str(notify_name) not in base_deps[str(b_name)]:
                    base_deps[str(b_name)].append(str(notify_name))
                    notification_added_edges.append(
                        {
                            "reason": "insert_notify_delay_op",
                            "directed_link": str(rid),
                            "from_op": str(notify_name),
                            "to_op": str(b_name),
                            "src_dc": int(a_src_dc),
                            "dst_dc": int(b_src_dc),
                            "trigger_comm": str(a_name),
                            "target_comm": str(b_name),
                        }
                    )

    if order_override is None:
        order_spec = _build_order_from_schedule(
            sat_schedule,
            stages=int(stages),
            microbatches=int(microbatches),
            comm_split_k=int(comm_split_k),
        )
    else:
        order_spec = order_override

    normalized = _validate_and_normalize_order_spec(
        order_spec,
        stages=int(stages),
        microbatches=int(microbatches),
        comm_split_k=int(comm_split_k),
    )

    # Optionally enforce per-stage compute order as *hard* precedence constraints.
    # When disabled, compute order is treated as a soft priority only (see below).
    if bool(enforce_compute_order_deps):
        for s in range(int(stages)):
            base_deps = _enforce_order_by_dependencies(base_deps, normalized["compute"][f"stage_{s}"])

    for s in range(int(stages) - 1):
        base_deps = _enforce_order_by_dependencies(base_deps, normalized["comm"][f"F_{s}_{s+1}"])
        base_deps = _enforce_order_by_dependencies(base_deps, normalized["comm"][f"B_{s+1}_{s}"])

    # Optional: caller-provided extra hard dependency edges.
    # Each tuple is (pred_op_name, succ_op_name) meaning succ depends on pred.
    if extra_dependency_edges:
        for a, b in list(extra_dependency_edges):
            if a is None or b is None:
                continue
            pa = str(a)
            pb = str(b)
            if not pa or not pb:
                continue
            base_deps.setdefault(pb, [])
            if pa not in base_deps[pb]:
                base_deps[pb].append(pa)

    # Build simulator ops.
    ops: List[Dict[str, Any]] = []

    # Use a huge intra-DC bandwidth and 0 bytes for intra comm to make it effectively zero-time.
    INTRA_BW = 1e30

    # Add stages/DCs
    vis_logger = _null_logger("replay_visual.null") if out_visual_log is None else _file_logger("replay_visual", str(out_visual_log))
    sim = Simulator(visual_log=vis_logger)
    sim.set_intra_DC_bandwidth(INTRA_BW)
    if comm_rate_overrides_bps is not None:
        try:
            sim.set_comm_rate_overrides(dict(comm_rate_overrides_bps))
        except Exception:
            # Best-effort: do not fail replay if override parsing fails.
            sim.set_comm_rate_overrides(None)

    # Compute selection policy (only affects when multiple ready comp ops exist).
    try:
        sim.set_comp_pick_policy(str(comp_pick_policy))
    except Exception:
        # Best-effort: fall back to default policy.
        pass

    # If compute-order deps are relaxed, still use the compute order to prioritize
    # ready ops within each stage (does not add dependencies).
    if bool(use_compute_order_as_priority):
        try:
            prio: Dict[str, int] = {}
            for s in range(int(stages)):
                seq = normalized["compute"].get(f"stage_{s}", [])
                for idx, name in enumerate(list(seq)):
                    # Keep the first (best) rank if duplicates somehow appear.
                    if str(name) not in prio:
                        prio[str(name)] = int(idx)
            sim.set_comp_priority(prio)
        except Exception:
            # Best-effort: do not fail replay if priority mapping fails.
            pass

    # add DCs and stages
    dcs = set(int(x) for x in stage2dc)
    for (a, b) in topo.edges.keys():
        dcs.add(int(a))
        dcs.add(int(b))
    for dc in sorted(dcs):
        sim.add_dc(int(dc))
    for s in range(int(stages)):
        sim.add_stage(stage_id=s, dc_id=int(stage2dc[s]), mem_capacity=1e18)
        if stage_schedule_limit is not None:
            sim.set_stage_schedule_limit(int(s), int(stage_schedule_limit))

    # push links with real propagation delay
    for (a, b), (bw, delay_s) in topo.edges.items():
        sim.add_link(int(a), int(b), float(bw), float(delay_s))

    # comp ops
    for m in range(int(microbatches)):
        for s in range(int(stages)):
            r = float(r_save_scaled[s]) / float(R_SAVE_SCALE)
            layer_factor = 1.0
            if (ls is not None) and (total_layers is not None):
                layer_factor = float(int(stages) * int(ls[s])) / float(int(total_layers))
            # activation memory unit is arbitrary here; simulator enforces mem_capacity, we set huge.
            mem_delta = +r * float(layer_factor)

            ops.append(
                {
                    "type": "comp",
                    "name": f"F_{m}_{s}",
                    "dc": int(stage2dc[s]),
                    "stage": s,
                    "op_type": "F",
                    "mem_delta": +mem_delta,
                    "duration": float(t_fwd_s) * float(layer_factor),
                    "dependencies": list(base_deps.get(f"F_{m}_{s}", [])),
                }
            )

            # backward duration per r_save: 3 - r_save (with t_fwd assumed 1)
            bwd = 3.0 - r
            ops.append(
                {
                    "type": "comp",
                    "name": f"B_{m}_{s}",
                    "dc": int(stage2dc[s]),
                    "stage": s,
                    "op_type": "B",
                    "mem_delta": -mem_delta,
                    "duration": float(bwd) * float(t_fwd_s) * float(layer_factor),
                    "dependencies": list(base_deps.get(f"B_{m}_{s}", [])),
                }
            )

    # comm ops
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            # forward comm s->s+1
            src_dc = int(stage2dc[s])
            dst_dc = int(stage2dc[s + 1])
            path = pair_paths[(s, s + 1)]
            bytes_total = 0.0 if src_dc == dst_dc else float(comm_bytes)
            if int(k) <= 1:
                comm_names_f = [_comm_name(ph="F", m=int(m), src=int(s), dst=int(s + 1), seg=None)]
            else:
                comm_names_f = [
                    _comm_name(ph="F", m=int(m), src=int(s), dst=int(s + 1), seg=int(seg)) for seg in range(int(k))
                ]
            per_bytes_f = float(bytes_total) / float(len(comm_names_f)) if comm_names_f else 0.0
            for cname in comm_names_f:
                ops.append(
                    {
                        "type": "comm",
                        "name": str(cname),
                        "src": src_dc,
                        "dst": dst_dc,
                        "src_stage": s,
                        "dst_stage": s + 1,
                        "remaining_bytes": float(per_bytes_f),
                        "path": path,
                        "dependencies": list(base_deps.get(str(cname), [])),
                    }
                )
            if bool(include_delay_ops):
                ops.append(
                    {
                        "type": "delay",
                        "name": f"Delay_F_{m}_{s}_{s+1}",
                        "src": src_dc,
                        "dst": dst_dc,
                        "src_stage": s,
                        "dst_stage": s + 1,
                        "duration": (
                            None
                            if delay_time_s_by_pair is None
                            else float(delay_time_s_by_pair.get((int(s), int(s + 1)), 0.0))
                        ),
                        "path": path,
                        "dependencies": [str(comm_names_f[-1])],
                    }
                )

            # backward comm s+1->s
            src_dc2 = int(stage2dc[s + 1])
            dst_dc2 = int(stage2dc[s])
            path2 = pair_paths[(s + 1, s)]
            bytes_total2 = 0.0 if src_dc2 == dst_dc2 else float(comm_bytes)
            if int(k) <= 1:
                comm_names_b = [_comm_name(ph="B", m=int(m), src=int(s + 1), dst=int(s), seg=None)]
            else:
                comm_names_b = [
                    _comm_name(ph="B", m=int(m), src=int(s + 1), dst=int(s), seg=int(seg)) for seg in range(int(k))
                ]
            per_bytes_b = float(bytes_total2) / float(len(comm_names_b)) if comm_names_b else 0.0
            for cname in comm_names_b:
                ops.append(
                    {
                        "type": "comm",
                        "name": str(cname),
                        "src": src_dc2,
                        "dst": dst_dc2,
                        "src_stage": s + 1,
                        "dst_stage": s,
                        "remaining_bytes": float(per_bytes_b),
                        "path": path2,
                        "dependencies": list(base_deps.get(str(cname), [])),
                    }
                )
            if bool(include_delay_ops):
                ops.append(
                    {
                        "type": "delay",
                        "name": f"Delay_B_{m}_{s+1}_{s}",
                        "src": src_dc2,
                        "dst": dst_dc2,
                        "src_stage": s + 1,
                        "dst_stage": s,
                        "duration": (
                            None
                            if delay_time_s_by_pair is None
                            else float(delay_time_s_by_pair.get((int(s + 1), int(s)), 0.0))
                        ),
                        "path": path2,
                        "dependencies": [str(comm_names_b[-1])],
                    }
                )

    if notification_delay_ops:
        ops.extend(notification_delay_ops)

    sim.add_op_list(ops)
    sim.initialize()
    sim.run()

    # Write peak per-stage memory usage (best-effort).
    if out_visual_log is not None:
        try:
            peak = {
                f"stage_{int(s)}": float(getattr(st, "peak_mem_used", getattr(st, "mem_used", 0.0)))
                for s, st in sorted(sim.stages.items(), key=lambda kv: int(kv[0]))
            }
            _write_json(
                os.path.join(os.path.dirname(str(out_visual_log)), "replay.peak_mem.json"),
                {
                    "unit": "simulator_mem_units",
                    "peak_mem_used_by_stage": peak,
                },
            )
        except Exception:
            pass

    # Ensure visual log is flushed before parsing it.
    try:
        for h in getattr(vis_logger, "handlers", []) or []:
            try:
                h.flush()
            except Exception:
                pass
    except Exception:
        pass

    # When notifications are enabled, write a structured list report.
    if bool(enable_notifications) and out_visual_log is not None and notification_delay_ops:
        _write_notification_replay_report(
            visual_log_path=str(out_visual_log),
            notification_ops=list(notification_delay_ops),
        )
        if notification_added_edges:
            _write_notification_dependency_edges_report(
                visual_log_path=str(out_visual_log),
                edges=list(notification_added_edges),
            )

    if bool(validate_complete):
        total = int(len(sim.comps) + len(sim.comms) + len(sim.delays))
        finished = 0
        finished += sum(1 for v in sim.comps.values() if getattr(v, "finished", False))
        finished += sum(1 for v in sim.comms.values() if getattr(v, "finished", False))
        finished += sum(1 for v in sim.delays.values() if getattr(v, "finished", False))
        if total > 0 and int(finished) != int(total):
            raise RuntimeError(
                f"simulator did not finish all ops (finished={finished}/{total}); order may create a cycle"
            )

    # The simulator advances self.now to last processed event time.
    return float(sim.now)


def run_once(
    *,
    topo_folder: str,
    microbatches: int,
    stages: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_caps: Sequence[int],
    time_limit_s: float,
    seed: int,
    out_dir: str,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save: Optional[Sequence[float]],
    refine_measured_comm: bool,
    comm_round_decimals: int,
    replay_order_spec: Optional[Dict[str, Any]],
    path_policy: str = "widest",
    sat_link_exclusive: bool = False,
    comm_split_k: int = 1,
    optimize_layers: bool = False,
    model_config: Optional[str] = None,
    require_optimal: bool = True,
) -> ReplayResult:
    # Backward-compatible wrapper: run the default experiment set.
    results = run_experiments(
        topo_folder=str(topo_folder),
        microbatches=int(microbatches),
        stages=int(stages),
        comm_bytes=float(comm_bytes),
        t_fwd_s=float(t_fwd_s),
        mem_caps=list(map(int, mem_caps)),
        time_limit_s=float(time_limit_s),
        seed=int(seed),
        out_dir=str(out_dir),
        require_optimal=bool(require_optimal),
        optimize_r_save=bool(optimize_r_save),
        lex_min_mem=bool(lex_min_mem),
        r_save=r_save,
        comm_round_decimals=int(comm_round_decimals),
        replay_order_spec=replay_order_spec,
        path_policy=str(path_policy),
        sat_link_exclusive=bool(sat_link_exclusive),
        comm_split_k=int(comm_split_k),
        optimize_layers=bool(optimize_layers),
        model_config=model_config,
        experiments=_parse_experiments_arg(None, refine_flag=bool(refine_measured_comm)),
    )
    if len(results) != 1:
        raise RuntimeError("run_once expected a single experiment result")
    r0 = results[0]
    return ReplayResult(
        sat_makespan_units=float(r0.sat_makespan_units),
        sat_makespan_s=float(r0.sat_makespan_s),
        replay_makespan_s=float(r0.replay_makespan_s),
        r_save=r0.r_save,
        out_dir=str(r0.out_dir),
        measured_sat_makespan_units=r0.measured_sat_makespan_units,
        measured_sat_makespan_s=r0.measured_sat_makespan_s,
        measured_replay_makespan_s=r0.measured_replay_makespan_s,
    )


def run_experiments(
    *,
    topo_folder: str,
    microbatches: int,
    stages: int,
    comm_bytes: Optional[float],
    comm_units: Optional[float] = None,
    t_fwd_s: float,
    mem_caps: Sequence[int],
    time_limit_s: float,
    seed: int,
    out_dir: str,
    require_optimal: bool = True,
    optimize_r_save: bool,
    lex_min_mem: bool,
    r_save: Optional[Sequence[float]],
    comm_round_decimals: int,
    replay_order_spec: Optional[Dict[str, Any]],
    sat_link_exclusive: bool = False,
    comm_split_k: int = 1,
    enable_replay: bool = True,
    enable_sa_competition: bool = False,
    sa_max_iterations: int = 500,
    sa_initial_temp: float = 1.0,
    sa_final_temp: float = 1e-3,
    sa_cooling_rate: float = 0.995,
    optimize_layers: bool = False,
    model_config: Optional[str] = None,
    ls_fixed: Optional[Sequence[int]] = None,
    delay_units: Optional[Sequence[float]] = None,
    path_policy: str = "widest",
    experiments: Sequence[str],
) -> List[ExperimentResult]:
    topo_path = os.path.join(topo_folder, "topology.txt")
    placement_path = os.path.join(topo_folder, "placement.txt")

    topo = _read_topology_txt(topo_path)
    stage2dc = _read_stage2dc_from_placement(placement_path)
    if len(stage2dc) < int(stages):
        raise ValueError(f"stage2dc length {len(stage2dc)} < stages {stages}")
    if len(stage2dc) > int(stages):
        logging.getLogger(__name__).warning(
            "placement.txt has stage2dc length=%d but --stages=%d; using the first %d entries",
            len(stage2dc),
            int(stages),
            int(stages),
        )
        stage2dc = stage2dc[: int(stages)]

    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")

    if int(comm_split_k) <= 0:
        raise ValueError("comm_split_k must be >= 1")

    total_layers: Optional[int] = None
    if bool(optimize_layers):
        cfg_path = (
            str(model_config)
            if model_config is not None
            else os.path.join(_REPO_ROOT, "magellan_solver", "config", "default_model.json")
        )
        total_layers = _read_total_layers_from_model_config(cfg_path)
        if int(total_layers) < int(stages):
            raise ValueError(f"total_layers ({total_layers}) must be >= stages ({stages})")

    if bool(sat_link_exclusive):
        # With physical-link exclusivity modeled directly, the pessimistic (k-multiplied)
        # comm-time experiments no longer make sense.
        bad = [x for x in experiments if str(x).startswith("pess_")]
        if bad:
            raise ValueError(f"--sat-link-exclusive does not support pessimistic experiments: {bad}")

    if comm_units is not None and bool(sat_link_exclusive):
        print(
            "[info] using --comm-units with --sat-link-exclusive: CP-SAT durations are fixed by comm_units (not derived from bytes/bandwidth)",
            file=sys.stderr,
        )

    # Paths are topology/placement-derived; independent of bytes. We use t_comm_bytes=1 to extract paths.
    _dummy_pair_time_s, pair_paths = _build_variable_comm_durations(
        topo,
        stage2dc,
        stages=stages,
        t_comm_bytes=1.0,
        path_policy=str(path_policy),
    )

    # Base (optimistic) comm units in CP-SAT time units (t_fwd=1).
    if comm_units is not None:
        if float(comm_units) < 0.0:
            raise ValueError("comm_units must be >= 0")
        comm_units_q = round(float(comm_units), int(comm_round_decimals))
        pair_comm_time_units_base = {}
        for s in range(int(stages) - 1):
            for (a, b) in ((s, s + 1), (s + 1, s)):
                dc_a = int(stage2dc[int(a)])
                dc_b = int(stage2dc[int(b)])
                pair_comm_time_units_base[(int(a), int(b))] = 0.0 if dc_a == dc_b else float(comm_units_q)

        pair_comm_time_s = {k: float(v) * float(t_fwd_s) for k, v in pair_comm_time_units_base.items()}

        # If replay is enabled, simulator still needs bytes. If not provided, derive a conservative constant bytes
        # based on the minimum bottleneck across adjacent stage-pairs, so all simulated comms take <= comm_units.
        if comm_bytes is None and bool(enable_replay):
            min_bn = float("inf")
            for s in range(int(stages) - 1):
                for (a, b) in ((s, s + 1), (s + 1, s)):
                    dc_a = int(stage2dc[int(a)])
                    dc_b = int(stage2dc[int(b)])
                    if dc_a == dc_b:
                        continue
                    path = pair_paths.get((int(a), int(b)))
                    if not path:
                        continue
                    min_bn = min(min_bn, float(_bottleneck_bandwidth_bps(topo, path)))
            if min_bn == float("inf"):
                comm_bytes = 0.0
            else:
                comm_bytes = float(comm_units_q) * float(t_fwd_s) * float(min_bn) / 8.0
                print(
                    f"[warn] --comm-units provided without --comm-bytes; derived comm_bytes_for_sim={comm_bytes:.6g}B "
                    f"using min bottleneck bw={min_bn/1e9:.6g}Gbps (so some stage-pairs may simulate faster than comm_units)",
                    file=sys.stderr,
                )
    else:
        if comm_bytes is None:
            raise ValueError("must provide --comm-bytes or --comm-units")
        if float(comm_bytes) < 0.0:
            raise ValueError("comm_bytes must be >= 0")
        # Base (optimistic) topology-derived comm times in seconds.
        pair_comm_time_s, pair_paths = _build_variable_comm_durations(
            topo,
            stage2dc,
            stages=stages,
            t_comm_bytes=float(comm_bytes),
            path_policy=str(path_policy),
        )
        pair_comm_time_units_base = {
            k: round(float(v) / float(t_fwd_s), int(comm_round_decimals)) for k, v in pair_comm_time_s.items()
        }

    _print_quantized_comm_times(
        topo=topo,
        stage2dc=stage2dc,
        stages=int(stages),
        t_fwd_s=float(t_fwd_s),
        comm_bytes=(None if comm_bytes is None else float(comm_bytes)),
        comm_units=(None if comm_units is None else float(comm_units)),
        pair_comm_time_s=pair_comm_time_s,
        pair_comm_time_units=pair_comm_time_units_base,
        pair_paths=pair_paths,
    )

    # Precompute pessimistic scaling once (stage-pair scope).
    edge_load, edge_users, pair_k = _analyze_stagepair_path_contention(pair_paths)
    _write_contention_debug(
        out_dir=str(out_dir),
        pair_paths=pair_paths,
        edge_load=edge_load,
        edge_users=edge_users,
        pair_k=pair_k,
    )
    pair_comm_time_units_pess = _apply_pessimistic_scaling_to_pair_units(
        pair_comm_time_units_base,
        pair_k,
        comm_round_decimals=int(comm_round_decimals),
    )

    results: List[ExperimentResult] = []
    for exp_name in list(experiments):
        comm_model = "link_exclusive" if bool(sat_link_exclusive) else _experiment_comm_model(exp_name)
        do_refine = _experiment_refine(exp_name)

        if bool(do_refine) and (not bool(enable_replay)):
            raise ValueError("*_refine experiments require --enable-replay (they need measured comm from replay logs)")

        if bool(sat_link_exclusive) and bool(do_refine):
            raise ValueError("--sat-link-exclusive is not compatible with *_refine experiments")

        exp_out_dir = os.path.join(str(out_dir), f"exp_{exp_name}")
        os.makedirs(exp_out_dir, exist_ok=True)

        if comm_model == "link_exclusive":
            pair_units = pair_comm_time_units_base
            comm_meta = {
                "type": "topology_quantized_physical_link_exclusive",
                "comm_model": "link_exclusive",
                "comm_round_decimals": int(comm_round_decimals),
                "t_fwd_s": float(t_fwd_s),
                "comm_bytes": (None if comm_bytes is None else float(comm_bytes)),
                "comm_units": (None if comm_units is None else float(comm_units)),
                "path_policy": str(path_policy),
            }
        elif comm_model == "optimistic":
            pair_units = pair_comm_time_units_base
            comm_meta = {
                "type": "topology_quantized",
                "comm_model": "optimistic",
                "comm_round_decimals": int(comm_round_decimals),
                "t_fwd_s": float(t_fwd_s),
                "comm_bytes": (None if comm_bytes is None else float(comm_bytes)),
                "comm_units": (None if comm_units is None else float(comm_units)),
                "path_policy": str(path_policy),
            }
        elif comm_model == "pessimistic":
            pair_units = pair_comm_time_units_pess
            comm_meta = {
                "type": "topology_quantized_with_path_contention",
                "comm_model": "pessimistic",
                "scope": "stage_pair",
                "comm_round_decimals": int(comm_round_decimals),
                "t_fwd_s": float(t_fwd_s),
                "comm_bytes": (None if comm_bytes is None else float(comm_bytes)),
                "comm_units": (None if comm_units is None else float(comm_units)),
                "path_policy": str(path_policy),
            }
            _write_json(os.path.join(exp_out_dir, "debug.pessimistic.pair_k.json"), {f"{a}->{b}": int(pair_k[(a, b)]) for (a, b) in pair_k})
        else:
            raise RuntimeError(f"unknown comm_model: {comm_model}")

        comm_overrides = _make_comm_overrides_from_pair(
            stages=int(stages),
            microbatches=int(microbatches),
            pair_comm_time_units=pair_units,
        )

        try:
            sat_res, replay_ms, notif_ms, sa_ms, r_save_scaled, _sat_log, sim_log = _solve_cp_sat_then_replay(
                topo_folder=str(topo_folder),
                topo=topo,
                stage2dc=stage2dc,
                stages=int(stages),
                microbatches=int(microbatches),
                comm_bytes=float(comm_bytes if comm_bytes is not None else 0.0),
                comm_units=(None if comm_units is None else float(comm_units)),
                t_fwd_s=float(t_fwd_s),
                pair_paths=pair_paths,
                mem_caps=list(map(int, mem_caps)),
                time_limit_s=float(time_limit_s),
                seed=int(seed),
                out_dir=str(exp_out_dir),
                require_optimal=bool(require_optimal),
                optimize_r_save=bool(optimize_r_save),
                lex_min_mem=bool(lex_min_mem),
                r_save=r_save,
                comm_overrides=comm_overrides,
                comm_overrides_meta=comm_meta,
                replay_order_spec=replay_order_spec,
                sat_link_exclusive=bool(sat_link_exclusive),
                comm_round_decimals=int(comm_round_decimals),
                optimize_layers=bool(optimize_layers),
                total_layers=total_layers,
                ls_fixed=ls_fixed,
                delay_units=delay_units,
                enable_replay=bool(enable_replay),
                enable_sa_competition=bool(enable_sa_competition),
                sa_max_iterations=int(sa_max_iterations),
                sa_initial_temp=float(sa_initial_temp),
                sa_final_temp=float(sa_final_temp),
                sa_cooling_rate=float(sa_cooling_rate),
                path_policy=str(path_policy),
                comm_split_k=int(comm_split_k),
            )
        except RuntimeError as e:
            if (not bool(optimize_r_save)) and ("no feasible schedule" in str(e) or "prove optimal" in str(e)):
                raise RuntimeError(
                    str(e)
                    + "\nHint: try --optimize-r-save (your pipeline_counterexample_search run used it), "
                    + "or increase --mem / --time-limit."
                ) from e
            raise

        r_save_list = [float(v) / float(R_SAVE_SCALE) for v in r_save_scaled]
        sat_ms_s = float(sat_res.makespan_units) * float(t_fwd_s)

        measured_sat_ms: Optional[float] = None
        measured_sat_ms_s: Optional[float] = None
        measured_replay_ms: Optional[float] = None
        measured_sat_status_name: Optional[str] = None
        measured_sat_status_code: Optional[int] = None
        if bool(do_refine):
            if sim_log is None:
                raise RuntimeError("internal: sim_log is None but do_refine is True")
            sat_measured, measured_replay_ms_val = _refine_measured_comm_and_rerun(
                topo_folder=str(topo_folder),
                topo=topo,
                stage2dc=stage2dc,
                stages=int(stages),
                microbatches=int(microbatches),
                comm_bytes=float(comm_bytes),
                t_fwd_s=float(t_fwd_s),
                pair_paths=pair_paths,
                mem_caps=list(map(int, mem_caps)),
                time_limit_s=float(time_limit_s),
                seed=int(seed),
                out_dir=str(exp_out_dir),
                optimize_r_save=bool(optimize_r_save),
                lex_min_mem=bool(lex_min_mem),
                r_save=r_save_list if not bool(optimize_r_save) else None,
                replay_order_spec=replay_order_spec,
                base_comm_overrides=comm_overrides,
                base_sim_log=str(sim_log),
                comm_round_decimals=int(comm_round_decimals),
                optimize_layers=bool(optimize_layers),
                total_layers=total_layers,
                delay_units=delay_units,
                path_policy=str(path_policy),
                comm_split_k=int(comm_split_k),
            )
            measured_sat_ms = float(sat_measured.makespan_units)
            measured_sat_ms_s = float(sat_measured.makespan_units) * float(t_fwd_s)
            measured_replay_ms = float(measured_replay_ms_val)
            measured_sat_status_name = sat_measured.solver_status_name
            measured_sat_status_code = sat_measured.solver_status_code

        notif_report_rel: Optional[str] = None
        notif_report_count: Optional[int] = None
        if bool(enable_replay) and bool(sat_link_exclusive):
            notif_report_abs = os.path.join(str(exp_out_dir), "replay.notification.no_competition.notifications.json")
            if os.path.exists(str(notif_report_abs)):
                notif_report_rel = os.path.relpath(str(notif_report_abs), str(exp_out_dir))
                try:
                    payload = _read_json(str(notif_report_abs))
                    notif_report_count = int(len(payload.get("notifications", [])))
                except Exception:
                    notif_report_count = None

        summary = {
            "experiment": exp_name,
            "comm_model": comm_model,
            "refine_measured_comm": bool(do_refine),
            "sat_solver_status": {
                "name": sat_res.solver_status_name,
                "code": sat_res.solver_status_code,
            },
            # Backward-/grep-friendly flat fields.
            "solver_status_name": sat_res.solver_status_name,
            "solver_status_code": sat_res.solver_status_code,
            "sat_makespan_units": float(sat_res.makespan_units),
            "sat_makespan_s": float(sat_ms_s),
            "replay_makespan_s": (None if replay_ms is None else float(replay_ms)),
            "notification_replay_makespan_s": (None if notif_ms is None else float(notif_ms)),
            "notification_replay_notifications_json": notif_report_rel,
            "notification_replay_notification_count": notif_report_count,
            "sa_competition_best_makespan_s": (None if sa_ms is None else float(sa_ms)),
            "r_save": r_save_list,
            "measured": {
                "sat_solver_status": {
                    "name": measured_sat_status_name,
                    "code": measured_sat_status_code,
                },
                "solver_status_name": measured_sat_status_name,
                "solver_status_code": measured_sat_status_code,
                "sat_makespan_units": measured_sat_ms,
                "sat_makespan_s": measured_sat_ms_s,
                "replay_makespan_s": measured_replay_ms,
            },
        }
        _write_json(os.path.join(exp_out_dir, "experiment.summary.json"), summary)

        results.append(
            ExperimentResult(
                name=str(exp_name),
                comm_model=str(comm_model),
                sat_makespan_units=float(sat_res.makespan_units),
                sat_makespan_s=float(sat_ms_s),
                replay_makespan_s=(None if replay_ms is None else float(replay_ms)),
                sa_makespan_s=(None if sa_ms is None else float(sa_ms)),
                notification_replay_makespan_s=(None if notif_ms is None else float(notif_ms)),
                r_save=list(r_save_list),
                out_dir=str(exp_out_dir),
                measured_sat_makespan_units=measured_sat_ms,
                measured_sat_makespan_s=measured_sat_ms_s,
                measured_replay_makespan_s=measured_replay_ms,
            )
        )

    return results


def _render_html_pair(
    *,
    sat_log: str,
    replay_log: str,
    sat_html: str,
    replay_html: str,
    merged_html: str,
    label1: str,
    label2: str,
) -> None:
    from magellan_solver.core.visualizer import visualize_log

    visualize_log(sat_log, sat_html)
    visualize_log(replay_log, replay_html)

    merge_script = os.path.join(_REPO_ROOT, "magellan_solver", "core", "merge_html.py")
    try:
        subprocess.run(
            [
                sys.executable,
                merge_script,
                "--html1",
                sat_html,
                "--html2",
                replay_html,
                "--out",
                merged_html,
                "--label1",
                label1,
                "--label2",
                label2,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Merged HTML: {merged_html}")
    except Exception as e:
        print(f"[warn] failed to merge HTML ({e}); skipping {os.path.basename(merged_html)}", file=sys.stderr)


def _render_html_outputs(
    out_dir: str,
    *,
    topo_folder: str,
    stages: int,
    render_measured: bool,
    path_policy: str = "widest",
) -> None:
    """Render HTML visualizations and merged comparison HTMLs."""

    project_root = _REPO_ROOT
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    sat_log = os.path.join(out_dir, "sat.visual.log")
    replay_log = os.path.join(out_dir, "replay.simulator.visual.log")
    sat_html = os.path.join(out_dir, "no_competition.pipeline.html")
    replay_html = os.path.join(out_dir, "competition.pipeline.html")
    merged_html = os.path.join(out_dir, "merged.pipeline.html")
    _render_html_pair(
        sat_log=sat_log,
        replay_log=replay_log,
        sat_html=sat_html,
        replay_html=replay_html,
        merged_html=merged_html,
        label1="no_competition",
        label2="competition",
    )

    sa_log = os.path.join(out_dir, "sa.best.simulator.visual.log")
    if os.path.exists(sa_log):
        sa_html = os.path.join(out_dir, "sa.best.simulator.pipeline.html")
        merged_sa = os.path.join(out_dir, "merged.sat_vs_sa.pipeline.html")
        _render_html_pair(
            sat_log=sat_log,
            replay_log=sa_log,
            sat_html=sat_html,
            replay_html=sa_html,
            merged_html=merged_sa,
            label1="no_competition",
            label2="sa_competition",
        )

        # Additional comparison: replay under bandwidth competition vs SA-optimized replay (also under competition).
        # This isolates the effect of SA from the no-competition CP-SAT model.
        if os.path.exists(replay_log):
            merged_comp_sa = os.path.join(out_dir, "merged.competition_vs_sa.pipeline.html")
            _render_html_pair(
                sat_log=replay_log,
                replay_log=sa_log,
                sat_html=replay_html,
                replay_html=sa_html,
                merged_html=merged_comp_sa,
                label1="competition",
                label2="sa_competition",
            )

    notif_log = os.path.join(out_dir, "replay.notification.no_competition.simulator.visual.log")
    if os.path.exists(notif_log):
        notif_html = os.path.join(out_dir, "notification_no_competition.pipeline.html")
        merged_theory_notif = os.path.join(out_dir, "merged.theory_vs_notification.pipeline.html")
        _render_html_pair(
            sat_log=sat_log,
            replay_log=notif_log,
            sat_html=sat_html,
            replay_html=notif_html,
            merged_html=merged_theory_notif,
            label1="no_competition",
            label2="notification_no_competition",
        )

        merged_notif_comp = os.path.join(out_dir, "merged.notification_vs_competition.pipeline.html")
        _render_html_pair(
            sat_log=notif_log,
            replay_log=replay_log,
            sat_html=notif_html,
            replay_html=replay_html,
            merged_html=merged_notif_comp,
            label1="notification_no_competition",
            label2="competition",
        )

    # Link-row view: one row per directed physical link, with each comm duplicated
    # on every hop link along its path.
    try:
        _render_link_view_outputs(
            out_dir=str(out_dir),
            topo_folder=str(topo_folder),
            stages=int(stages),
            path_policy=str(path_policy),
        )
    except Exception as e:
        print(f"[warn] failed to render link-view HTML ({e})", file=sys.stderr)

    if bool(render_measured):
        sat_log2 = os.path.join(out_dir, "sat.measured_comm.visual.log")
        replay_log2 = os.path.join(out_dir, "replay.measured_comm.simulator.visual.log")
        if os.path.exists(sat_log2) and os.path.exists(replay_log2):
            sat_html2 = os.path.join(out_dir, "no_competition.measured_comm.pipeline.html")
            replay_html2 = os.path.join(out_dir, "competition.measured_comm.pipeline.html")
            merged_html2 = os.path.join(out_dir, "merged.measured_comm.pipeline.html")
            _render_html_pair(
                sat_log=sat_log2,
                replay_log=replay_log2,
                sat_html=sat_html2,
                replay_html=replay_html2,
                merged_html=merged_html2,
                label1="no_competition_measured_comm",
                label2="competition_measured_comm",
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo-folder", type=str, required=True, help="folder containing topology.txt and placement.txt")
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--stages", type=int, default=None, help="number of pipeline stages (default: infer from placement.txt)")
    ap.add_argument(
        "--path-policy",
        type=str,
        choices=["widest", "shortest_hop"],
        default="widest",
        help="DC-to-DC path policy for precomputed routing: widest bottleneck bandwidth or shortest hop count",
    )
    comm_g = ap.add_mutually_exclusive_group(required=True)
    comm_g.add_argument("--comm-bytes", type=float, default=None, help="bytes per activation/gradient transfer")
    comm_g.add_argument(
        "--comm-units",
        type=float,
        default=None,
        help=(
            "communication duration per adjacent stage-pair in units of t_fwd (i.e., comm_time_s = comm_units * t_fwd_s). "
            "Intra-DC adjacent pairs are forced to 0. If replay is enabled and --comm-bytes is not provided, "
            "a conservative constant comm_bytes will be derived from topology (min bottleneck)."
        ),
    )
    ap.add_argument(
        "--t-fwd-s",
        type=float,
        default=1.0,
        help="forward compute time per microbatch per stage, in seconds (CP-SAT normalizes time so t_fwd=1)",
    )
    ap.add_argument(
        "--delay-units",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Propagation delay duration(s) in units of t_fwd (used in CP-SAT as Delay ops: Comm->Delay->Compute; Delay has no resources). "
            "If omitted, delay defaults to the physical path delay sum from topology.txt. "
            "Provide 1 value to replicate, S-1 values for undirected adjacent pairs, or 2*(S-1) values for directed pairs "
            "(first forward 0->1.., then backward 1->0..)."
        ),
    )
    ap.add_argument(
        "--optimize-save",
        action="store_true",
        default=False,
        help="convenience switch: enable both --optimize-r-save and --optimize-layers",
    )
    ap.add_argument(
        "--optimize-r-save",
        action="store_true",
        default=False,
        help="optimize per-stage r_save in [0,1] (activation demand=r_save, backward time=3-r_save); default off",
    )
    ap.add_argument(
        "--r-save",
        type=float,
        nargs="+",
        default=[1.0],
        help="fixed r_save in [0,1] (1 value to replicate or S values). Used when --optimize-r-save is off.",
    )
    ap.add_argument(
        "--lex-min-mem",
        action="store_true",
        default=False,
        help="within makespan-optimal solutions, lexicographically minimize r_save[0], r_save[1], ... (requires --optimize-r-save)",
    )
    ap.add_argument(
        "--mem",
        type=int,
        nargs="+",
        default=[6, 5, 4, 3],
        help="memory caps per stage in activation units (matching pipeline_counterexample_search semantics)",
    )
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render-html", action="store_true", default=False, help="render HTML timelines")
    ap.add_argument(
        "--sa-competition",
        action="store_true",
        default=False,
        help="run simulated annealing to optimize replay order under bandwidth competition (writes sa.* logs)",
    )
    ap.add_argument("--sa-max-iterations", type=int, default=500, help="SA max iterations")
    ap.add_argument("--sa-initial-temp", type=float, default=1.0, help="SA initial temperature")
    ap.add_argument("--sa-final-temp", type=float, default=0.001, help="SA final temperature")
    ap.add_argument("--sa-cooling-rate", type=float, default=0.995, help="SA cooling rate per iteration")
    ap.add_argument(
        "--enable-replay",
        dest="enable_replay",
        action="store_true",
        default=True,
        help="run simulator replay(s) to measure makespan (default: enabled)",
    )
    ap.add_argument(
        "--no-enable-replay",
        dest="enable_replay",
        action="store_false",
        help="disable simulator replay(s); only run CP-SAT and write sat.visual.log/summary",
    )
    ap.add_argument(
        "--refine-measured-comm",
        action="store_true",
        default=False,
        help="refine by re-solving with measured per-op comm durations from the replay log",
    )
    ap.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=None,
        help=(
            "experiments to run (space- or comma-separated). supported: "
            + ",".join(SUPPORTED_EXPERIMENTS)
            + ". If omitted, defaults to opt_sim or opt_sim_refine when --refine-measured-comm is set."
        ),
    )
    ap.add_argument(
        "--comm-round-decimals",
        type=int,
        default=2,
        help="round comm durations (in t_fwd units) to this many decimals before feeding CP-SAT; set higher to debug",
    )
    ap.add_argument(
        "--sat-link-exclusive",
        action="store_true",
        default=False,
        help=(
            "CP-SAT models contention using directed physical links as exclusive NoOverlap resources. "
            "Comm occupies all hops simultaneously, is uninterrupted, and duration=bits/bottleneck (ignoring delay)."
        ),
    )
    ap.add_argument(
        "--sat-comm-split-k",
        type=int,
        default=1,
        help=(
            "Split each adjacent stage-pair comm into K equal serial segments in both CP-SAT and replay: "
            "Comp->Comm__seg0->...->Comm__seg(K-1)->Delay->Comp. Default 1 (no split)."
        ),
    )
    ap.add_argument(
        "--optimize-layers",
        action="store_true",
        default=False,
        help=(
            "optimize per-stage layer counts ls (positive integers) with sum(ls)=L from --model-config; "
            "scale per-stage compute time and activation memory by S*ls/L (exact via tick-scale * L)"
        ),
    )
    ap.add_argument(
        "--model-config",
        type=str,
        default=os.path.join(_REPO_ROOT, "magellan_solver", "config", "default_model.json"),
        help="model config JSON containing total layers key (default: magellan_solver/config/default_model.json)",
    )
    ap.add_argument(
        "--replay-order-json",
        type=str,
        default=None,
        help=(
            "optional JSON file to override replay order; format matches replay.order.json "
            "(compute per stage and comm per directed stage-pair)"
        ),
    )
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    # Infer stage count from placement if not explicitly provided.
    if args.stages is None:
        placement_path = os.path.join(str(args.topo_folder), "placement.txt")
        stage2dc = _read_stage2dc_from_placement(placement_path)
        args.stages = len(stage2dc)

    if int(args.stages) <= 0:
        raise SystemExit("--stages must be positive")
    if args.microbatches <= 0:
        raise SystemExit("--microbatches must be positive")
    if float(args.t_fwd_s) <= 0.0:
        raise SystemExit("--t-fwd-s must be positive")

    if int(args.sat_comm_split_k) <= 0:
        raise SystemExit("--sat-comm-split-k must be >= 1")

    if len(args.mem) == 1:
        args.mem = [int(args.mem[0]) for _ in range(int(args.stages))]
    if len(args.mem) != int(args.stages):
        raise SystemExit(f"--mem must provide 1 value or exactly --stages values (got {len(args.mem)} for stages={args.stages})")

    # --optimize-save is a convenience flag (enable both); it should not override
    # explicit user choices when it is off.
    if bool(args.optimize_save):
        args.optimize_r_save = True
        args.optimize_layers = True

    if bool(args.lex_min_mem) and (not bool(args.optimize_r_save)):
        raise SystemExit("--lex-min-mem requires --optimize-r-save (enabled automatically by --optimize-save)")

    r_save_vals: Optional[List[float]] = None
    if not bool(args.optimize_r_save):
        # Normalize fixed r_save: allow 1 value (replicate) or exactly S values.
        if len(args.r_save) == 1:
            r_save_vals = [float(args.r_save[0]) for _ in range(int(args.stages))]
        elif len(args.r_save) == int(args.stages):
            r_save_vals = [float(v) for v in args.r_save]
        else:
            raise SystemExit(f"--r-save must provide 1 value or exactly --stages values (got {len(args.r_save)} for stages={args.stages})")
        for i, v in enumerate(r_save_vals):
            if not (0.0 <= float(v) <= 1.0):
                raise SystemExit(f"--r-save values must be in [0,1] (got r_save[{i}]={v})")

    out_dir = args.out_dir
    if out_dir is None:
        topo_tag = os.path.basename(os.path.normpath(str(args.topo_folder)))
        mem_vals = list(map(int, args.mem))
        if len(set(mem_vals)) == 1:
            mem_tag = f"mem{mem_vals[0]}"
        else:
            mem_tag = "mem" + "_".join(str(x) for x in mem_vals)

        if bool(args.optimize_save):
            rs_tag = "optSave"
        elif bool(args.optimize_r_save) or bool(args.optimize_layers):
            rs_tag = "opt"
        else:
            rs_tag = "noSave"

        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        rnd = secrets.token_hex(3)  # 6 hex chars
        if args.comm_bytes is not None:
            comm_tag = f"bytes{int(args.comm_bytes)}"
        else:
            # Stable-ish tag for floats.
            comm_tag = f"units{str(float(args.comm_units)).replace('.', 'p')}"

        tag = f"replay_{topo_tag}_S{args.stages}_N{args.microbatches}_{comm_tag}_{mem_tag}_{rs_tag}_t{ts}_{rnd}"
        out_dir = os.path.join(os.path.dirname(__file__), "single_schedule_test", tag)

    replay_order_spec: Optional[Dict[str, Any]] = None
    if args.replay_order_json is not None:
        replay_order_spec = _read_json(str(args.replay_order_json))

    exp_list = _parse_experiments_arg(args.experiments, refine_flag=bool(args.refine_measured_comm))
    if args.experiments is not None and bool(args.refine_measured_comm):
        print("[warn] --experiments provided; ignoring --refine-measured-comm", file=sys.stderr)

    try:
        results = run_experiments(
            topo_folder=str(args.topo_folder),
            microbatches=int(args.microbatches),
            stages=int(args.stages),
            comm_bytes=(None if args.comm_bytes is None else float(args.comm_bytes)),
            comm_units=(None if args.comm_units is None else float(args.comm_units)),
            t_fwd_s=float(args.t_fwd_s),
            mem_caps=list(args.mem),
            time_limit_s=float(args.time_limit),
            seed=int(args.seed),
            out_dir=str(out_dir),
            optimize_r_save=bool(args.optimize_r_save),
            lex_min_mem=bool(args.lex_min_mem),
            r_save=r_save_vals,
            comm_round_decimals=int(args.comm_round_decimals),
            replay_order_spec=replay_order_spec,
            sat_link_exclusive=bool(args.sat_link_exclusive),
            comm_split_k=int(args.sat_comm_split_k),
            enable_replay=bool(args.enable_replay),
            enable_sa_competition=bool(args.sa_competition),
            sa_max_iterations=int(args.sa_max_iterations),
            sa_initial_temp=float(args.sa_initial_temp),
            sa_final_temp=float(args.sa_final_temp),
            sa_cooling_rate=float(args.sa_cooling_rate),
            optimize_layers=bool(args.optimize_layers),
            model_config=str(args.model_config) if args.model_config is not None else None,
            delay_units=(None if args.delay_units is None else list(map(float, list(args.delay_units)))),
            path_policy=str(args.path_policy),
            experiments=exp_list,
        )
    except RuntimeError as e:
        print(f"[error] {e}", file=sys.stderr)
        raise SystemExit(2) from e

    print("=" * 70)
    for r in results:
        print(f"[exp] {r.name} (comm_model={r.comm_model})")
        print(f"  CP-SAT makespan: {r.sat_makespan_units:.6f} * t_fwd  ({r.sat_makespan_s:.6f}s)")
        if r.replay_makespan_s is None:
            print("  Replay makespan: <disabled>")
        else:
            print(f"  Replay makespan: {float(r.replay_makespan_s):.6f}s")
        if r.sa_makespan_s is not None:
            print(f"  SA (competition) makespan: {float(r.sa_makespan_s):.6f}s")
        if r.notification_replay_makespan_s is not None:
            print(f"  Notification replay makespan: {float(r.notification_replay_makespan_s):.6f}s")
        if r.measured_sat_makespan_units is not None:
            print(f"  Refined CP-SAT makespan: {r.measured_sat_makespan_units:.6f} * t_fwd ({float(r.measured_sat_makespan_s):.6f}s)")
            print(f"  Refined replay makespan: {float(r.measured_replay_makespan_s):.6f}s")
        print(f"  Outputs: {r.out_dir}")
    print("=" * 70)
    print(f"Root outputs: {out_dir}")

    if bool(args.render_html):
        for r in results:
            if bool(args.enable_replay):
                _render_html_outputs(
                    r.out_dir,
                    topo_folder=str(args.topo_folder),
                    stages=int(args.stages),
                    render_measured=bool(r.measured_sat_makespan_units is not None),
                    path_policy=str(args.path_policy),
                )
            else:
                print("[info] --no-enable-replay set; skipping HTML rendering", file=sys.stderr)


if __name__ == "__main__":
    main()

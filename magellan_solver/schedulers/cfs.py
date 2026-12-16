#!/usr/bin/env python3
"""CP-SAT pipeline scheduler (contention-free, sat_link_exclusive only).

This script is based on magellan_solver/Motivation/motivation_example/no_contention_schedule.py,
but adapted for evaluation usage:
- No comm splitting (no --sat-comm-split-k; no segmented Comm ops)
- Memory inputs are in GB (floats) and normalized by per_stage_para_mem
  with 0.1 precision in the normalized unit.
- Activation memory per microbatch is a scalar per_microbatch_act_mem (GB):
  demand = per_microbatch_act_mem * r_save (r_save=1 means full activation).
- Each stage has a static parameter memory per_stage_para_mem (GB) that is
  always occupied.

Not included:
- Bandwidth competition modeling
- Replay/simulator
- SA order search

Optional outputs:
- Pipeline HTML (from sat.visual.log)
- SAT per-link view (directed physical link timelines)

Input:
- topo folder with topology.txt + placement.txt (same format as other Magellan scripts)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import re
import heapq
import contextlib
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple


@contextlib.contextmanager
def _suppress_stdio():
    with open(os.devnull, "w", encoding="utf-8") as dn:
        with redirect_stdout(dn), redirect_stderr(dn):
            yield


# Ensure repository root (containing the `magellan_solver/` package directory) is importable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


from magellan_solver.core.pipeline_model import (  # noqa: E402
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


def _pure_dependency_replay(
    *,
    ops_by_name: Dict[str, OpId],
    durations_s: Dict[str, float],
    deps: Dict[str, List[str]],
) -> Tuple[List[ScheduledOp], float]:
    """Pure dependency replay: each op starts immediately after all deps finish.

    Returns (schedule_s, makespan_s).
    """
    # Normalize deps to ensure all ops exist.
    all_ops = set(map(str, ops_by_name.keys()))

    dep_map: Dict[str, List[str]] = {str(k): list(map(str, v)) for k, v in deps.items()}
    for name in list(all_ops):
        dep_map.setdefault(str(name), [])

    # Build indegree + adjacency.
    indeg: Dict[str, int] = {str(n): 0 for n in list(all_ops)}
    adj: Dict[str, List[str]] = {str(n): [] for n in list(all_ops)}
    for b, preds in list(dep_map.items()):
        if str(b) not in all_ops:
            continue
        for a in list(preds):
            if str(a) not in all_ops:
                continue
            adj[str(a)].append(str(b))
            indeg[str(b)] = int(indeg.get(str(b), 0)) + 1

    # Kahn topo with deterministic tie-break by op name.
    heap: List[str] = []
    for n, d in indeg.items():
        if int(d) == 0:
            heapq.heappush(heap, str(n))

    start_s: Dict[str, float] = {}
    finish_s: Dict[str, float] = {}
    out: List[ScheduledOp] = []
    processed = 0

    while heap:
        n = heapq.heappop(heap)
        preds = dep_map.get(str(n), [])
        st = 0.0
        if preds:
            st = max(float(finish_s.get(str(p), 0.0)) for p in preds if str(p) in all_ops)
        dur = float(durations_s.get(str(n), 0.0))
        if float(dur) < 0.0:
            dur = 0.0
        en = float(st) + float(dur)
        start_s[str(n)] = float(st)
        finish_s[str(n)] = float(en)
        op = ops_by_name.get(str(n))
        if op is not None:
            out.append(ScheduledOp(op=op, start=float(st), end=float(en)))
        processed += 1
        for succ in adj.get(str(n), []):
            indeg[str(succ)] = int(indeg.get(str(succ), 0)) - 1
            if int(indeg[str(succ)]) == 0:
                heapq.heappush(heap, str(succ))

    if int(processed) != int(len(all_ops)):
        remaining = sorted([n for n, d in indeg.items() if int(d) > 0])
        raise RuntimeError(f"pure replay dependency graph has a cycle or missing nodes; remaining={remaining[:20]}")

    ms = 0.0
    if finish_s:
        ms = max(float(v) for v in finish_s.values())
    return out, float(ms)


def _stage2dc_dict_to_list(stage2dc: Dict[int, int], *, stages: int) -> List[int]:
    keys = sorted([int(k) for k in stage2dc.keys()])
    expected = list(range(int(stages)))
    if keys != expected:
        raise ValueError(f"stage2dc keys must be exactly 0..{int(stages)-1} (got {keys})")
    out = [int(stage2dc[int(i)]) for i in range(int(stages))]
    return list(map(int, out))


def _read_stage2dc_from_placement(placement_path: str) -> List[int]:
    with open(str(placement_path), "r", encoding="utf-8") as f:
        raw = f.read().strip()
    # expected format: "stage2dc: [0, 1, 1, 2]"
    if "stage2dc" not in raw:
        raise ValueError(f"invalid placement.txt (missing stage2dc): {placement_path}")
    _k, _v = raw.split(":", 1)
    arr = json.loads(_v.strip())
    return [int(x) for x in arr]


_COMM_NAME_RE = re.compile(r"^Comm_([FB])_(\d+)_(\d+)_(\d+)(?:__.*)?$")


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
    with open(str(log_path), "r", encoding="utf-8") as f:
        for raw in f:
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

    out: Dict[str, Tuple[float, float]] = {}
    for name, st in starts.items():
        en = ends.get(name)
        if en is None:
            continue
        if float(en) < float(st):
            continue
        out[str(name)] = (float(st), float(en))
    return out


def _compute_link_overlaps(intervals: List[Tuple[float, float, str]]) -> List[Dict[str, Any]]:
    """Find overlaps on a single link timeline."""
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
    out_path: str,
    title: str,
    link_ids: Sequence[str],
    intervals_by_link: Dict[str, List[Tuple[float, float, str]]],
    overlap_total: int,
) -> None:
    # Minimal self-contained HTML canvas timeline.
    payload = {
        "title": str(title),
        "link_ids": list(map(str, link_ids)),
        "intervals_by_link": {
            str(rid): [(float(st), float(en), str(name)) for st, en, name in intervals_by_link.get(str(rid), [])]
            for rid in list(map(str, link_ids))
        },
        "overlap_total": int(overlap_total),
    }
    with open(str(out_path), "w", encoding="utf-8") as f:
        f.write(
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
  <div class=\"hint\">Hover bars to see op name + time window.</div>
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

    const bars = []; // {x,y,w,h,name,st,en}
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
      tip.textContent = `${hit.name} [${hit.st.toFixed(3)}, ${hit.en.toFixed(3)}]`;
    });
    canvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
  </script>
</body>
</html>
"""
            % {
                "title": str(title),
                "data": json.dumps(payload, ensure_ascii=False),
            }
        )


def _links_to_dc_path(links: Sequence[str]) -> Optional[List[int]]:
    """Best-effort reconstruct DC node path from dcdir_u_v resource ids."""
    nodes: List[int] = []
    for rid in list(links):
        m = re.match(r"^dcdir_(\d+)_(\d+)$", str(rid))
        if not m:
            return None
        u = int(m.group(1))
        v = int(m.group(2))
        if not nodes:
            nodes.extend([u, v])
        else:
            if nodes[-1] != u:
                nodes.append(u)
            nodes.append(v)
    return nodes


def _write_operations_txt(
    *,
    out_path: str,
    schedule_s: Sequence[ScheduledOp],
    physical_topology: object,
) -> None:
    """Write operations.txt (one python dict per line) for visual.py tooltips."""
    rows: List[Dict[str, Any]] = []
    for item in schedule_s:
        op = item.op
        if op.kind not in ("comm", "delay"):
            continue
        if op.src is None or op.dst is None:
            continue
        links = list(getattr(physical_topology, "stage_path_links", {}).get((int(op.src), int(op.dst)), []))
        path = _links_to_dc_path(links)
        rows.append(
            {
                "type": str(op.kind),
                "name": str(op.name),
                "src_stage": int(op.src),
                "dst_stage": int(op.dst),
                "path": (None if path is None else list(map(int, path))),
                "links": list(map(str, links)),
            }
        )
    with open(str(out_path), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(str(r) + "\n")


def _make_comm_overrides_from_pair(
    *,
    stages: int,
    microbatches: int,
    pair_comm_time_units: Dict[Tuple[int, int], float],
) -> Dict[OpId, float]:
    overrides: Dict[OpId, float] = {}
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            cf = OpId(kind="comm", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=None)
            cb = OpId(kind="comm", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=None)
            overrides[cf] = float(pair_comm_time_units[(int(s), int(s + 1))])
            overrides[cb] = float(pair_comm_time_units[(int(s + 1), int(s))])
    return overrides


def _make_delay_overrides_from_pair(
    *,
    stages: int,
    microbatches: int,
    pair_delay_time_units: Dict[Tuple[int, int], float],
) -> Dict[OpId, float]:
    overrides: Dict[OpId, float] = {}
    for m in range(int(microbatches)):
        for s in range(int(stages) - 1):
            df = OpId(kind="delay", phase="F", microbatch=int(m), stage=-1, src=int(s), dst=int(s + 1), seg=None)
            db = OpId(kind="delay", phase="B", microbatch=int(m), stage=-1, src=int(s + 1), dst=int(s), seg=None)
            overrides[df] = float(pair_delay_time_units[(int(s), int(s + 1))])
            overrides[db] = float(pair_delay_time_units[(int(s + 1), int(s))])
    return overrides


def _round_0p1(x: float) -> float:
    return round(float(x) + 1e-12, 1)


def solve_contention_free(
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
    optimize_r_save: bool,
    r_save: Optional[Sequence[float]],
    path_policy: str,
    out_dir: str,
    comm_round_decimals: int,
    require_optimal: bool = True,
) -> Tuple[List[ScheduledOp], float, List[int], Dict[str, Any], Dict[OpId, float], Dict[OpId, List[OpId]]]:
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

    topo = _load_physical_topology(str(topo_folder), stages=int(stages), path_policy=str(path_policy))

    placement_path = os.path.join(str(topo_folder), "placement.txt")
    stage2dc = _read_stage2dc_from_placement(str(placement_path))
    if len(stage2dc) < int(stages):
        raise ValueError(f"placement stage2dc length {len(stage2dc)} < stages {stages}")
    stage2dc = stage2dc[: int(stages)]

    # Adjacent stage-pair comm duration units (t_fwd=1) from bytes/bottleneck.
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
            t_s = float(bits) / float(bn)  # ignore propagation
            u = float(t_s) / float(t_fwd_s)
            if int(comm_round_decimals) >= 0:
                u = round(float(u), int(comm_round_decimals))
            pair_comm_units[(int(src), int(dst))] = float(u)

    # Propagation delay as Delay ops (no resources) using same path.
    pair_delay_units: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            if int(stage2dc[int(src)]) == int(stage2dc[int(dst)]):
                pair_delay_units[(int(src), int(dst))] = 0.0
                continue
            delay_s = float(topo.stage_path_delay_s.get((int(src), int(dst)), 0.0))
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
        t_comm=0.0,  # overridden per-op
        mem_caps=[0 for _ in range(int(stages))],  # not used in this script (we model memory here)
        comm_bidirectional_shared=False,
        comm_occupy_stage=False,
        enforce_microbatch_order=True,
        comm_competition_pairs=(),
        topo_folder=str(topo_folder),
        comm_bytes=int(comm_bytes),
        physical_topology=topo,
        t_fwd_s=float(t_fwd_s),
        include_delay_ops=True,
    )

    durations, deps = build_ops_and_deps(inst, duration_overrides=duration_overrides)

    tick_scale = int(CP_SAT_SCALE)
    r_scale = int(R_SAVE_SCALE)
    if tick_scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")
    r_to_time = tick_scale // r_scale

    def to_int(x: float) -> int:
        return int(round(float(x) * float(tick_scale)))

    # Simple horizon upper bound.
    max_d = 0.0
    for _op, d in durations.items():
        max_d = max(float(max_d), float(d))
    horizon = to_int(float(microbatches) * float(stages) * (1.0 + 3.0 + 2.0 * max_d) + 10.0) + int(MEM_EPS_TICKS)

    model = cp_model.CpModel()

    # r_save per stage (scaled int in [0, R_SAVE_SCALE]).
    r_save_vars = [model.NewIntVar(0, r_scale, f"r_save_s{s}") for s in range(int(stages))]
    if bool(optimize_r_save):
        model.AddDecisionStrategy(r_save_vars, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
    else:
        if r_save is None:
            raise ValueError("r_save must be provided when optimize_r_save=False")
        vals = list(map(float, r_save))
        if len(vals) == 1:
            vals = [float(vals[0]) for _ in range(int(stages))]
        if len(vals) != int(stages):
            raise ValueError(f"r_save must have length 1 or stages={stages}")
        for s, v in enumerate(vals):
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"r_save[{s}] must be in [0,1] (got {v})")
            model.Add(r_save_vars[int(s)] == int(round(float(v) * float(r_scale))))

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if op.kind == "comp" and op.phase == "B":
            # dur_B = 3 - r_save_s
            dur_var = model.NewIntVar(2 * tick_scale, 3 * tick_scale, f"d_{op.name}")
            model.Add(dur_var == 3 * tick_scale - r_save_vars[int(op.stage)] * int(r_to_time))
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
        else:
            d = to_int(float(dur))
            model.Add(e_var == s_var + int(d))
            itv = model.NewIntervalVar(s_var, int(d), e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    # Precedence constraints.
    for op, preds in deps.items():
        for p in preds:
            model.Add(start[op] >= end[p])

    # Strict enforce_microbatch_order semantics:
    # - per stage compute (F and B) strictly increasing with microbatch id
    # - per adjacent stage-pair comm strictly increasing with microbatch id
    if int(inst.enforce_microbatch_order):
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

    # NoOverlap resources: stage compute + directed physical links.
    res_to_itvs: Dict[str, List["cp_model.IntervalVar"]] = {}
    from magellan_solver.core.pipeline_model import _resources_for_op  # local import to keep file minimal

    for op in durations:
        for rid in _resources_for_op(inst, op):
            res_to_itvs.setdefault(str(rid), []).append(interval[op])
    for _rid, itvs in res_to_itvs.items():
        model.AddNoOverlap(itvs)

    # Memory model (GB inputs) normalized by per_microbatch_act_mem with discretized precision.
    # Unit: 1.0 == per_microbatch_act_mem_gb.
    # - Static param mem: (per_stage_para_mem_gb / per_microbatch_act_mem_gb) units (always occupied)
    # - Activation per microbatch: 1.0 unit, multiplied by r_save
    # - Capacity per stage: (mem_caps_gb / per_microbatch_act_mem_gb) units
    # NOTE: Under activation-normalization, per_stage_para_mem_norm is often a small fraction.
    # Using 0.1 precision would round it to 0.0 and effectively drop static param memory.
    mem_scale = 1000  # 0.001 resolution

    act_int = int(mem_scale)  # act_norm == 1.0
    para_int = int(round((float(per_stage_para_mem_gb) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))
    act_norm = float(act_int) / float(mem_scale)
    para_norm = float(para_int) / float(mem_scale)

    mem_caps_norm: List[float] = []
    mem_caps_int: List[int] = []
    for x in list(mem_caps_gb):
        if float(x) <= 0.0:
            raise ValueError("--mem values must be positive (GB)")
        xi = int(round((float(x) / float(per_microbatch_act_mem_gb)) * float(mem_scale)))
        mem_caps_int.append(int(xi))
        mem_caps_norm.append(float(xi) / float(mem_scale))

    # Activation memory cumulative (strict peak semantics).
    # Implement as Cumulative over activation intervals + one always-on interval for static param memory.
    # Demands are represented in (mem_scale * r_scale) integer units.
    mem_eps_ticks = int(MEM_EPS_TICKS)
    for s in range(int(stages)):
        act_itvs: List["cp_model.IntervalVar"] = []
        demands: List["cp_model.IntVar"] = []

        # Always-on param memory interval.
        z0 = model.NewIntVar(0, 0, f"mem_zero_s{s}")
        hz = model.NewIntVar(horizon, horizon, f"mem_hz_s{s}")
        sz = model.NewIntVar(horizon, horizon, f"mem_size_s{s}")
        model.Add(sz == hz - z0)
        para_itv = model.NewIntervalVar(z0, sz, hz, f"para_mem_s{s}")
        para_dem = model.NewIntVar(0, para_int * r_scale, f"para_dem_s{s}")
        model.Add(para_dem == int(para_int) * int(r_scale))
        act_itvs.append(para_itv)
        demands.append(para_dem)

        # Per-microbatch activation intervals.
        for m in range(int(microbatches)):
            f = OpId(kind="comp", phase="F", microbatch=int(m), stage=int(s))
            b = OpId(kind="comp", phase="B", microbatch=int(m), stage=int(s))
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            # +eps ensures alloc-before-release on ties.
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)

            dem = model.NewIntVar(0, act_int * r_scale, f"act_dem_s{s}_m{m}")
            # demand = act_int * r_save_scaled
            model.Add(dem == int(act_int) * r_save_vars[int(s)])
            demands.append(dem)

        cap = int(mem_caps_int[int(s)]) * int(r_scale)
        # Quick infeasibility check: static param mem alone exceeds cap.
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
    if bool(require_optimal) and status != cp_model.OPTIMAL:
        try:
            best_bound = float(solver.BestObjectiveBound()) / float(tick_scale)
        except Exception:
            best_bound = None
        raise RuntimeError(
            "time limit reached before OPTIMAL; "
            f"status={solver.StatusName(status)} "
            f"obj={float(solver.ObjectiveValue())/float(tick_scale):.6f} "
            + (f"best_bound={best_bound:.6f} " if isinstance(best_bound, float) else "")
            + f"wall_time_s={float(getattr(solver, 'WallTime', lambda: float('nan'))()):.3f}"
        )

    sched: List[ScheduledOp] = []
    for op in durations:
        st = float(solver.Value(start[op])) / float(tick_scale)
        en = float(solver.Value(end[op])) / float(tick_scale)
        sched.append(ScheduledOp(op=op, start=float(st), end=float(en)))

    ms = float(solver.Value(makespan)) / float(tick_scale)
    r_vals = [int(solver.Value(v)) for v in r_save_vars]

    mem_meta = {
        "unit": "GB",
        "normalize_by_per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "normalized_precision": float(1.0) / float(mem_scale),
        "per_stage_para_mem_norm": float(para_norm),
        "per_microbatch_act_mem_norm": float(act_norm),
        "mem_caps_norm": list(map(float, mem_caps_norm)),
        # Explicit aliases requested by user.
        "para_mem_norm": float(para_norm),
        "mem_limit_norm": list(map(float, mem_caps_norm)),
        "mem_scale": int(mem_scale),
        "r_scale": int(r_scale),
    }

    return sched, ms, r_vals, mem_meta, dict(durations), {op: list(preds) for op, preds in deps.items()}


def run_contention_free_schedule(
    *,
    physical_topology: Any,
    stage2dc: Dict[int, int],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    mem_gb: Sequence[float],
    per_microbatch_act_mem_gb: float,
    per_stage_para_mem_gb: float,
    time_limit_s: float = 60.0,
    seed: int = 0,
    workers: int = 8,
    comm_round_decimals: int = 2,
    path_policy: str = "widest",
    optimize_r_save: bool = False,
    r_save: Optional[Sequence[float]] = None,
    allow_feasible: bool = False,
    render_html: bool = True,
    out_dir: Optional[str] = None,
    out_root: str = os.path.join(_REPO_ROOT, "magellan_solver", "outputs", "cfs"),
    experiment_folder: str = "demo_pipe",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """In-process API wrapper (no subprocess).

    Inputs match the CLI semantics, except:
    - topology is provided as a precomputed PhysicalTopology
    - placement is provided as a stage2dc dict with keys 0..S-1
    """

    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")
    stage2dc_list = _stage2dc_dict_to_list(dict(stage2dc), stages=int(stages))

    mem_caps_gb = list(map(float, list(mem_gb)))
    if len(mem_caps_gb) == 1:
        mem_caps_gb = [float(mem_caps_gb[0]) for _ in range(int(stages))]
    if len(mem_caps_gb) != int(stages):
        raise ValueError("mem_gb must provide 1 value or exactly stages values")

    if out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uniq = int(time.time() * 1_000_000) % 1_000_000
        rid = run_id or f"run_{ts}_S{int(stages)}_N{int(microbatches)}_seed{int(seed)}_{uniq:06d}"
        out_dir = os.path.join(str(out_root), str(experiment_folder), str(rid))
    os.makedirs(str(out_dir), exist_ok=True)

    inputs_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "api": "run_contention_free_schedule",
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "time_limit_s": float(time_limit_s),
        "seed": int(seed),
        "workers": int(workers),
        "comm_round_decimals": int(comm_round_decimals),
        "path_policy": str(path_policy),
        "optimize_r_save": bool(optimize_r_save),
        "r_save": (None if bool(optimize_r_save) else (None if r_save is None else list(map(float, list(r_save))))),
        "render_html": bool(render_html),
        "stage2dc": list(map(int, stage2dc_list)),
    }
    with open(os.path.join(str(out_dir), "inputs.json"), "w", encoding="utf-8") as f:
        json.dump(inputs_payload, f, indent=2, ensure_ascii=False)

    # Keep behavior identical to the CLI solver by delegating to the existing folder-based implementation.
    # We materialize an ephemeral topo folder (topology.txt + placement.txt) from the provided PhysicalTopology
    # and stage2dc mapping.
    import tempfile

    def _write_topology_txt_from_physical(path: str, phy: Any) -> None:
        # Write undirected links once (Topology.add_link is bidirectional).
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
            # Prefer the u->v direction for params.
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

    with tempfile.TemporaryDirectory(prefix="cf_schedule_api_") as td:
        topo_folder = str(td)
        _write_topology_txt_from_physical(os.path.join(topo_folder, "topology.txt"), physical_topology)
        with open(os.path.join(topo_folder, "placement.txt"), "w", encoding="utf-8") as f:
            f.write(f"stage2dc: {list(map(int, stage2dc_list))}\n")

        sched_units, ms_units, r_scaled, mem_meta, durations, deps = solve_contention_free(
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
            optimize_r_save=bool(optimize_r_save),
            r_save=(None if bool(optimize_r_save) else (None if r_save is None else list(map(float, list(r_save))))),
            path_policy=str(path_policy),
            out_dir=str(out_dir),
            comm_round_decimals=int(comm_round_decimals),
            require_optimal=(not bool(allow_feasible)),
        )

    # Write outputs in the same format as CLI.
    sched_path = os.path.join(str(out_dir), "schedule.json")
    with open(str(sched_path), "w", encoding="utf-8") as f:
        json.dump([{"op": x.op.name, "start": x.start, "end": x.end} for x in sched_units], f, indent=2)

    sat_log = os.path.join(str(out_dir), "sat.visual.log")
    sched_s = [ScheduledOp(op=o.op, start=float(o.start) * float(t_fwd_s), end=float(o.end) * float(t_fwd_s)) for o in sched_units]
    write_visual_log(str(sat_log), list(sched_s))

    try:
        _write_operations_txt(
            out_path=os.path.join(str(out_dir), "operations.txt"),
            schedule_s=list(sched_s),
            physical_topology=physical_topology,
        )
    except Exception:
        pass

    if bool(render_html):
        try:
            from magellan_solver.core.visualizer import visualize_log

            with _suppress_stdio():
                visualize_log(str(sat_log), os.path.join(str(out_dir), "sat.pipeline.html"))
        except Exception:
            pass

    # ------------------------- replay (pure dependency) -------------------------
    replay_wall_time_s: Optional[float] = None
    replay_makespan_s: Optional[float] = None
    replay_visual_log: Optional[str] = None
    replay_pipeline_html: Optional[str] = None
    replay_added_deps_txt: Optional[str] = None

    try:
        from time import perf_counter

        # Convert deps to string-keyed graph.
        ops_by_name: Dict[str, OpId] = {str(op.name): op for op in durations.keys()}
        deps_by_name: Dict[str, List[str]] = {}
        for op, preds in deps.items():
            deps_by_name[str(op.name)] = [str(p.name) for p in list(preds)]

        # Enforce CP-SAT-derived per-resource order (compute per stage + comm per stage-pair)
        # as hard dependencies, to ensure replay respects solver order without modeling resources.
        from magellan_solver.core.cp_sat_replay import (
            _build_order_from_schedule,
            _enforce_order_by_dependencies,
            _validate_and_normalize_order_spec,
        )

        order_spec = _build_order_from_schedule(
            list(sched_units),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_split_k=1,
        )
        normalized = _validate_and_normalize_order_spec(
            dict(order_spec),
            stages=int(stages),
            microbatches=int(microbatches),
            comm_split_k=1,
        )
        # Compute order.
        for s in range(int(stages)):
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["compute"][f"stage_{s}"])
        # Comm order per adjacent stage-pair.
        for s in range(int(stages) - 1):
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["comm"][f"F_{s}_{s+1}"])
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["comm"][f"B_{s+1}_{s}"])

        # Existing edges after base+order.
        existing_edges: set[Tuple[str, str]] = set()
        for b, preds in deps_by_name.items():
            for a in list(preds):
                existing_edges.add((str(a), str(b)))

        # Add per-hop comm serialization deps (like notifications serialization, but NO Notify/Delay).
        comm_start_s: Dict[str, float] = {}
        comm_end_s: Dict[str, float] = {}
        durations_s: Dict[str, float] = {}
        for it in list(sched_s):
            name = str(it.op.name)
            durations_s[str(name)] = float(it.end) - float(it.start)
            if it.op.kind == "comm":
                comm_start_s[str(name)] = float(it.start)
                comm_end_s[str(name)] = float(it.end)

        # directed link rid -> list[(start_s, comm_name)]
        by_link: Dict[str, List[Tuple[float, str]]] = {}
        for cname, st in comm_start_s.items():
            op = ops_by_name.get(str(cname))
            if op is None or op.kind != "comm" or op.src is None or op.dst is None:
                continue
            links = list(getattr(physical_topology, "stage_path_links", {}).get((int(op.src), int(op.dst)), []))
            for rid in links:
                by_link.setdefault(str(rid), []).append((float(st), str(cname)))

        def _stagepair_key(name: str) -> Optional[Tuple[str, int, int]]:
            op = ops_by_name.get(str(name))
            if op is None or op.kind != "comm" or op.src is None or op.dst is None:
                return None
            return (str(op.phase), int(op.src), int(op.dst))

        added_for_log: List[Tuple[str, str]] = []
        for rid, items in by_link.items():
            xs = sorted(items, key=lambda t: (float(t[0]), str(t[1])))
            for (_st_a, a_name), (_st_b, b_name) in zip(xs[:-1], xs[1:]):
                deps_by_name.setdefault(str(b_name), [])
                if str(a_name) not in deps_by_name[str(b_name)]:
                    deps_by_name[str(b_name)].append(str(a_name))
                edge = (str(a_name), str(b_name))
                if edge in existing_edges:
                    continue
                # Do not log same-stage-pair edges (still enforced in replay).
                if _stagepair_key(str(a_name)) == _stagepair_key(str(b_name)):
                    continue
                added_for_log.append(edge)
                existing_edges.add(edge)

        replay_added_deps_txt = os.path.join(str(out_dir), "replay.added_deps.txt")
        lines_added: List[str] = []
        lines_added.append("# Added replay dependencies (format: A B means B executes after A)")
        for a, b in added_for_log:
            lines_added.append(f"{str(a)} {str(b)}")
        with open(str(replay_added_deps_txt), "w", encoding="utf-8") as f:
            f.write("\n".join(lines_added) + "\n")

        t0 = perf_counter()
        replay_sched_s, replay_makespan_s_val = _pure_dependency_replay(
            ops_by_name=dict(ops_by_name),
            durations_s=dict(durations_s),
            deps=dict(deps_by_name),
        )
        replay_visual_log = os.path.join(str(out_dir), "replay.visual.log")
        write_visual_log(str(replay_visual_log), list(replay_sched_s))
        replay_pipeline_html = os.path.join(str(out_dir), "replay.pipeline.html")
        try:
            from magellan_solver.core.visualizer import visualize_log

            with _suppress_stdio():
                visualize_log(str(replay_visual_log), str(replay_pipeline_html))
        except Exception:
            replay_pipeline_html = None

        t1 = perf_counter()
        replay_wall_time_s = float(t1 - t0)
        replay_makespan_s = float(replay_makespan_s_val)
    except Exception:
        # Best-effort: keep sat outputs even if replay fails.
        replay_wall_time_s = None
        replay_makespan_s = None
        replay_visual_log = None
        replay_pipeline_html = None
        replay_added_deps_txt = None

    meta = {
        "out_dir": str(out_dir),
        "stages": int(stages),
        "microbatches": int(microbatches),
        "comm_bytes": float(comm_bytes),
        "t_fwd_s": float(t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(per_microbatch_act_mem_gb),
        "per_stage_para_mem_gb": float(per_stage_para_mem_gb),
        "stage2dc": list(map(int, stage2dc_list)),
        "memory_normalization": dict(mem_meta),
        "para_mem_norm": float(mem_meta.get("para_mem_norm", mem_meta.get("per_stage_para_mem_norm", 1.0))),
        "mem_limit_norm": list(map(float, mem_meta.get("mem_limit_norm", mem_meta.get("mem_caps_norm", [])))),
        "optimize_r_save": bool(optimize_r_save),
        "r_save_scaled": list(map(int, r_scaled)),
        "r_save": [float(v) / float(R_SAVE_SCALE) for v in r_scaled],
        "makespan_units": float(ms_units),
        "makespan_s": float(ms_units) * float(t_fwd_s),
        "replay_makespan_s": (None if replay_makespan_s is None else float(replay_makespan_s)),
        "replay_wall_time_s": (None if replay_wall_time_s is None else float(replay_wall_time_s)),
        "files": {
            "inputs": "inputs.json",
            "schedule": os.path.relpath(str(sched_path), str(out_dir)),
            "sat_visual_log": os.path.relpath(str(sat_log), str(out_dir)),
            "sat_pipeline_html": ("sat.pipeline.html" if bool(render_html) else None),
            "replay_visual_log": (None if replay_visual_log is None else os.path.relpath(str(replay_visual_log), str(out_dir))),
            "replay_pipeline_html": (None if replay_pipeline_html is None else os.path.relpath(str(replay_pipeline_html), str(out_dir))),
            "replay_added_deps": (None if replay_added_deps_txt is None else os.path.relpath(str(replay_added_deps_txt), str(out_dir))),
        },
    }
    with open(os.path.join(str(out_dir), "summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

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
        help="activation memory per microbatch in GB (scalar, same for all stages); demand scales with r_save.",
    )
    ap.add_argument(
        "--per-stage-para-mem",
        type=float,
        required=True,
        help="static parameter memory per stage in GB (scalar, same for all stages); always occupied.",
    )

    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--comm-round-decimals",
        type=int,
        default=2,
        help=(
            "round comm duration units (t_fwd=1) to this many decimals before CP-SAT; "
            "set to -1 to disable rounding (use full precision)"
        ),
    )
    ap.add_argument(
        "--path-policy",
        type=str,
        choices=["widest", "shortest_hop"],
        default="widest",
        help="path policy used to precompute stage-pair physical paths",
    )
    ap.add_argument(
        "--optimize-r-save",
        action="store_true",
        default=False,
        help="optimize per-stage r_save in [0,1] (enables recomputation)",
    )
    ap.add_argument(
        "--r-save",
        type=float,
        nargs="+",
        default=[1.0],
        help="fixed r_save values when --optimize-r-save is off (1 value or S values)",
    )
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument(
        "--allow-feasible",
        action="store_true",
        default=False,
        help="allow returning FEASIBLE schedules (i.e., do not require OPTIMAL)",
    )
    ap.add_argument(
        "--render-html",
        action="store_true",
        default=True,
        help="render pipeline HTML and SAT link-view HTML (default: enabled)",
    )
    ap.add_argument(
        "--no-render-html",
        dest="render_html",
        action="store_false",
        help="disable HTML rendering",
    )

    args = ap.parse_args()

    if float(args.t_fwd_s) <= 0.0:
        raise SystemExit("--t-fwd-s must be positive")

    mem_caps_gb = list(map(float, list(args.mem)))
    if len(mem_caps_gb) == 1:
        mem_caps_gb = [float(mem_caps_gb[0]) for _ in range(int(args.stages))]
    if len(mem_caps_gb) != int(args.stages):
        raise SystemExit(f"--mem must provide 1 value or exactly --stages values")

    out_dir = args.out_dir
    if out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uniq = int(time.time() * 1_000_000) % 1_000_000
        base = os.path.join(_REPO_ROOT, "magellan_solver", "outputs", "cfs")
        run_id = f"run_{ts}_S{int(args.stages)}_N{int(args.microbatches)}_seed{int(args.seed)}_{uniq:06d}"
        out_dir = os.path.join(base, run_id)
    os.makedirs(str(out_dir), exist_ok=True)

    # Persist basic inputs + copy topology/placement for each run.
    try:
        topo_txt = os.path.join(str(args.topo_folder), "topology.txt")
        placement_txt = os.path.join(str(args.topo_folder), "placement.txt")
        if os.path.exists(topo_txt):
            shutil.copy2(topo_txt, os.path.join(str(out_dir), "topology.txt"))
        if os.path.exists(placement_txt):
            shutil.copy2(placement_txt, os.path.join(str(out_dir), "placement.txt"))
    except Exception:
        pass

    inputs_payload: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "cmd": " ".join(sys.argv),
        "topo_folder": str(args.topo_folder),
        "stages": int(args.stages),
        "microbatches": int(args.microbatches),
        "comm_bytes": float(args.comm_bytes),
        "t_fwd_s": float(args.t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(args.per_microbatch_act_mem),
        "per_stage_para_mem_gb": float(args.per_stage_para_mem),
        "time_limit": float(args.time_limit),
        "seed": int(args.seed),
        "workers": int(args.workers),
        "comm_round_decimals": int(args.comm_round_decimals),
        "path_policy": str(args.path_policy),
        "optimize_r_save": bool(args.optimize_r_save),
        "r_save": (None if bool(args.optimize_r_save) else list(map(float, list(args.r_save)))),
        "render_html": bool(args.render_html),
    }
    with open(os.path.join(str(out_dir), "inputs.json"), "w", encoding="utf-8") as f:
        json.dump(inputs_payload, f, indent=2)

    r_save_vals: Optional[List[float]] = None
    if not bool(args.optimize_r_save):
        vals = list(map(float, list(args.r_save)))
        if len(vals) == 1:
            r_save_vals = [float(vals[0]) for _ in range(int(args.stages))]
        elif len(vals) == int(args.stages):
            r_save_vals = list(map(float, vals))
        else:
            raise SystemExit("--r-save must provide 1 value or exactly --stages values")

    t0 = time.time()
    sched, ms_units, r_scaled, mem_meta, _durations, _deps = solve_contention_free(
        topo_folder=str(args.topo_folder),
        stages=int(args.stages),
        microbatches=int(args.microbatches),
        mem_caps_gb=list(mem_caps_gb),
        per_microbatch_act_mem_gb=float(args.per_microbatch_act_mem),
        per_stage_para_mem_gb=float(args.per_stage_para_mem),
        comm_bytes=float(args.comm_bytes),
        t_fwd_s=float(args.t_fwd_s),
        time_limit_s=float(args.time_limit),
        seed=int(args.seed),
        workers=int(args.workers),
        optimize_r_save=bool(args.optimize_r_save),
        r_save=r_save_vals,
        path_policy=str(args.path_policy),
        out_dir=str(out_dir),
        comm_round_decimals=int(args.comm_round_decimals),
        require_optimal=(not bool(args.allow_feasible)),
    )
    t1 = time.time()
    run_time_s = float(t1 - t0)

    # Write outputs.
    sched_path = os.path.join(str(out_dir), "schedule.json")
    with open(str(sched_path), "w", encoding="utf-8") as f:
        json.dump([{"op": x.op.name, "start": x.start, "end": x.end} for x in sched], f, indent=2)

    sat_log = os.path.join(str(out_dir), "sat.visual.log")
    sched_s = [
        ScheduledOp(op=o.op, start=float(o.start) * float(args.t_fwd_s), end=float(o.end) * float(args.t_fwd_s))
        for o in sched
    ]
    write_visual_log(str(sat_log), list(sched_s))

    try:
        physical_topology = _load_physical_topology(str(args.topo_folder), stages=int(args.stages), path_policy=str(args.path_policy))
        _write_operations_txt(
            out_path=os.path.join(str(out_dir), "operations.txt"),
            schedule_s=list(sched_s),
            physical_topology=physical_topology,
        )
    except Exception:
        pass

    if bool(args.render_html):
        try:
            from magellan_solver.core.visualizer import visualize_log

            with _suppress_stdio():
                visualize_log(str(sat_log), os.path.join(str(out_dir), "sat.pipeline.html"))
        except Exception:
            pass

        try:
            physical_topology = _load_physical_topology(str(args.topo_folder), stages=int(args.stages), path_policy=str(args.path_policy))
            link_ids = sorted([str(k) for k in physical_topology.link_bandwidth_bps.keys() if str(k).startswith("dcdir_")])
            comm_itv = _read_comm_intervals_from_visual_log(str(sat_log))
            by_link: Dict[str, List[Tuple[float, float, str]]] = {rid: [] for rid in link_ids}
            for name, (st, en) in comm_itv.items():
                pair = _parse_comm_name_to_stagepair(str(name))
                if pair is None:
                    continue
                links = list(physical_topology.stage_path_links.get((int(pair[0]), int(pair[1])), []))
                for rid in links:
                    by_link.setdefault(str(rid), []).append((float(st), float(en), str(name)))
            report: Dict[str, Any] = {"scope": "directed_physical_link", "links": [], "total_overlap_count": 0}
            total_ov = 0
            for rid in link_ids:
                intervals = by_link.get(str(rid), [])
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
            with open(os.path.join(str(out_dir), "sat.link_view.overlap_report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            _render_link_timeline_html(
                out_path=os.path.join(str(out_dir), "sat.link_view.links.html"),
                title="SAT Link View",
                link_ids=link_ids,
                intervals_by_link=by_link,
                overlap_total=int(total_ov),
            )
        except Exception:
            pass

    # ------------------------- replay (pure dependency) -------------------------
    replay_wall_time_s: Optional[float] = None
    replay_makespan_s: Optional[float] = None
    replay_visual_log: Optional[str] = None
    replay_pipeline_html: Optional[str] = None
    replay_added_deps_txt: Optional[str] = None

    try:
        from time import perf_counter

        physical_topology = _load_physical_topology(
            str(args.topo_folder),
            stages=int(args.stages),
            path_policy=str(args.path_policy),
        )

        durations = dict(_durations)
        deps = {op: list(preds) for op, preds in _deps.items()}

        # Convert deps to string-keyed graph.
        ops_by_name: Dict[str, OpId] = {str(op.name): op for op in durations.keys()}
        deps_by_name: Dict[str, List[str]] = {}
        for op, preds in deps.items():
            deps_by_name[str(op.name)] = [str(p.name) for p in list(preds)]

        # Enforce CP-SAT-derived per-resource order (compute per stage + comm per stage-pair)
        # as hard dependencies, to ensure replay respects solver order without modeling resources.
        from magellan_solver.core.cp_sat_replay import (
            _build_order_from_schedule,
            _enforce_order_by_dependencies,
            _validate_and_normalize_order_spec,
        )

        order_spec = _build_order_from_schedule(
            list(sched),
            stages=int(args.stages),
            microbatches=int(args.microbatches),
            comm_split_k=1,
        )
        normalized = _validate_and_normalize_order_spec(
            dict(order_spec),
            stages=int(args.stages),
            microbatches=int(args.microbatches),
            comm_split_k=1,
        )
        # Compute order.
        for s in range(int(args.stages)):
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["compute"][f"stage_{s}"])
        # Comm order per adjacent stage-pair.
        for s in range(int(args.stages) - 1):
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["comm"][f"F_{s}_{s+1}"])
            deps_by_name = _enforce_order_by_dependencies(deps_by_name, normalized["comm"][f"B_{s+1}_{s}"])

        # Existing edges after base+order.
        existing_edges: set[Tuple[str, str]] = set()
        for b, preds in deps_by_name.items():
            for a in list(preds):
                existing_edges.add((str(a), str(b)))

        # Add per-hop comm serialization deps (like notifications serialization, but NO Notify/Delay).
        comm_start_s: Dict[str, float] = {}
        durations_s: Dict[str, float] = {}
        for it in list(sched_s):
            name = str(it.op.name)
            durations_s[str(name)] = float(it.end) - float(it.start)
            if it.op.kind == "comm":
                comm_start_s[str(name)] = float(it.start)

        # directed link rid -> list[(start_s, comm_name)]
        by_link: Dict[str, List[Tuple[float, str]]] = {}
        for cname, st in comm_start_s.items():
            op = ops_by_name.get(str(cname))
            if op is None or op.kind != "comm" or op.src is None or op.dst is None:
                continue
            links = list(getattr(physical_topology, "stage_path_links", {}).get((int(op.src), int(op.dst)), []))
            for rid in links:
                by_link.setdefault(str(rid), []).append((float(st), str(cname)))

        def _stagepair_key(name: str) -> Optional[Tuple[str, int, int]]:
            op = ops_by_name.get(str(name))
            if op is None or op.kind != "comm" or op.src is None or op.dst is None:
                return None
            return (str(op.phase), int(op.src), int(op.dst))

        added_for_log: List[Tuple[str, str]] = []
        for _rid, items in by_link.items():
            xs = sorted(items, key=lambda t: (float(t[0]), str(t[1])))
            for (_st_a, a_name), (_st_b, b_name) in zip(xs[:-1], xs[1:]):
                deps_by_name.setdefault(str(b_name), [])
                if str(a_name) not in deps_by_name[str(b_name)]:
                    deps_by_name[str(b_name)].append(str(a_name))
                edge = (str(a_name), str(b_name))
                if edge in existing_edges:
                    continue
                # Do not log same-stage-pair edges (still enforced in replay).
                if _stagepair_key(str(a_name)) == _stagepair_key(str(b_name)):
                    continue
                added_for_log.append(edge)
                existing_edges.add(edge)

        replay_added_deps_txt = os.path.join(str(out_dir), "replay.added_deps.txt")
        lines_added: List[str] = []
        lines_added.append("# Added replay dependencies (format: A B means B executes after A)")
        for a, b in added_for_log:
            lines_added.append(f"{str(a)} {str(b)}")
        with open(str(replay_added_deps_txt), "w", encoding="utf-8") as f:
            f.write("\n".join(lines_added) + "\n")

        t_replay0 = perf_counter()
        replay_sched_s, replay_makespan_s_val = _pure_dependency_replay(
            ops_by_name=dict(ops_by_name),
            durations_s=dict(durations_s),
            deps=dict(deps_by_name),
        )
        replay_visual_log = os.path.join(str(out_dir), "replay.visual.log")
        write_visual_log(str(replay_visual_log), list(replay_sched_s))
        replay_pipeline_html = os.path.join(str(out_dir), "replay.pipeline.html")
        try:
            from magellan_solver.core.visualizer import visualize_log

            with _suppress_stdio():
                visualize_log(str(replay_visual_log), str(replay_pipeline_html))
        except Exception:
            replay_pipeline_html = None

        t_replay1 = perf_counter()
        replay_wall_time_s = float(t_replay1 - t_replay0)
        replay_makespan_s = float(replay_makespan_s_val)
    except Exception:
        # Best-effort: keep sat outputs even if replay fails.
        replay_wall_time_s = None
        replay_makespan_s = None
        replay_visual_log = None
        replay_pipeline_html = None
        replay_added_deps_txt = None

    meta = {
        "out_dir": str(out_dir),
        "topo_folder": str(args.topo_folder),
        "stages": int(args.stages),
        "microbatches": int(args.microbatches),
        "comm_bytes": float(args.comm_bytes),
        "t_fwd_s": float(args.t_fwd_s),
        "mem_gb": list(map(float, mem_caps_gb)),
        "per_microbatch_act_mem_gb": float(args.per_microbatch_act_mem),
        "per_stage_para_mem_gb": float(args.per_stage_para_mem),
        "memory_normalization": dict(mem_meta),
        "optimize_r_save": bool(args.optimize_r_save),
        "r_save_scaled": list(map(int, r_scaled)),
        "r_save": [float(v) / float(R_SAVE_SCALE) for v in r_scaled],
        "makespan_units": float(ms_units),
        "makespan_s": float(ms_units) * float(args.t_fwd_s),
        "replay_makespan_s": (None if replay_makespan_s is None else float(replay_makespan_s)),
        "replay_wall_time_s": (None if replay_wall_time_s is None else float(replay_wall_time_s)),
        "run_time_s": float(run_time_s),
        "comm_round_decimals": int(args.comm_round_decimals),
        "path_policy": str(args.path_policy),
        "files": {
            "inputs": "inputs.json",
            "topology": ("topology.txt" if os.path.exists(os.path.join(str(out_dir), "topology.txt")) else None),
            "placement": ("placement.txt" if os.path.exists(os.path.join(str(out_dir), "placement.txt")) else None),
            "schedule": os.path.relpath(str(sched_path), str(out_dir)),
            "sat_visual_log": os.path.relpath(str(sat_log), str(out_dir)),
            "sat_pipeline_html": ("sat.pipeline.html" if bool(args.render_html) else None),
            "sat_link_view_html": ("sat.link_view.links.html" if bool(args.render_html) else None),
            "sat_link_view_overlap_report": ("sat.link_view.overlap_report.json" if bool(args.render_html) else None),
            "replay_visual_log": (None if replay_visual_log is None else os.path.relpath(str(replay_visual_log), str(out_dir))),
            "replay_pipeline_html": (None if replay_pipeline_html is None else os.path.relpath(str(replay_pipeline_html), str(out_dir))),
            "replay_added_deps": (None if replay_added_deps_txt is None else os.path.relpath(str(replay_added_deps_txt), str(out_dir))),
        },
    }
    with open(os.path.join(str(out_dir), "summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"solve_time_s={float(run_time_s):.6f}")
    print(f"out_dir={os.path.abspath(str(out_dir))}")


if __name__ == "__main__":
    main()

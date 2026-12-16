#!/usr/bin/env python3
"""Search a counterexample where a greedy heuristic schedule is >20% slower than optimal.

Scenario (fixed per user request):
- 4 pipeline stages.
- Each microbatch has: forward compute (same duration), backward compute (2x forward),
  and inter-stage communication (same duration for all comm ops).
- Dependencies follow standard pipeline training:
  forward: F(s,m) -> CommF(s->s+1,m) -> F(s+1,m)
  backward: B(s+1,m) -> CommB(s+1->s,m) -> B(s,m)
  plus B(s,m) requires F(s,m) done.
- Resource constraints:
  * each stage has one compute resource (F/B compute cannot overlap on same stage)
  * each adjacent stage pair has one comm resource (optionally bidirectional shared)
- Memory constraint:
  * after F(s,m) finishes, activation occupies 1 unit on stage s until B(s,m) starts.
  * each stage has a capacity (in units = "#microbatches activations").

Greedy heuristic:
- Whenever a resource becomes idle, schedule any dependency-ready op that doesn't violate memory.
- Priority: backward-related ops before forward-related ops; within same phase, smaller microbatch id first.

Outputs:
- Finds an instance with (greedy - optimal)/optimal >= threshold.
- Writes two log files in the format consumed by magellan_solver/core/visualizer.py.
- Optionally renders PNG timelines via visualize_log_png().

Run:
  python pipeline_counterexample_search.py --comm 3 --mem 6 5 4 3 --n-min 4 --n-max 14 --time-limit 10

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple
import argparse
import ast
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import deque

from magellan_solver.core.topology import Topology

if TYPE_CHECKING:  # pragma: no cover
    from ortools.sat.python import cp_model


# Memory semantics:
# The project now uses the user's requested **strict** interpretation:
# if an allocation (+1 at end(F)) and a release (-1 at start(B)) happen at the same timestamp,
# we count the instantaneous peak as if allocations happen before releases.
#
# In CP-SAT, AddCumulative uses half-open intervals [start, end), so a point-in-time peak cannot be
# represented directly. We approximate the instantaneous inclusion by extending each activation
# interval's end by a tiny epsilon in integer ticks.
CP_SAT_SCALE = 1000  # higher scale => smaller epsilon in real time
MEM_EPS_TICKS = 1    # epsilon = 1/CP_SAT_SCALE time units

# r_save semantics (new):
# Each stage s has r_save_s in [0, 1]. Larger r_save means saving more activations:
# - Activation memory per microbatch on stage s becomes r_save_s (instead of 1)
# - Backward time on stage s becomes 2 + (1 - r_save_s) = 3 - r_save_s
# We implement this in CP-SAT via integer scaling: R_s in [0, R_SAVE_SCALE], r_save_s = R_s / R_SAVE_SCALE.
# Note: we keep time scale (CP_SAT_SCALE) larger than R_SAVE_SCALE and map via an integer factor.
R_SAVE_SCALE = 100  # 0.01 granularity by default (CP_SAT_SCALE must be divisible by this)

# Debug/diagnostics: enable CP-SAT search logs via --cp-sat-log.
CP_SAT_LOG = False


@dataclass(frozen=True)
class OpId:
    kind: str  # 'comp' | 'comm' | 'delay'
    phase: str  # 'F' or 'B'
    microbatch: int
    stage: int
    src: Optional[int] = None
    dst: Optional[int] = None
    # Optional segment index for comm splitting. When set, comm names become
    #   Comm_<phase>_<microbatch>_<src>_<dst>__seg<seg>
    # to preserve uniqueness and allow serial comm chains.
    seg: Optional[int] = None

    @property
    def name(self) -> str:
        if self.kind == "comp":
            # matches visual.py: ([FB])_(\d+)_(\d+)
            return f"{self.phase}_{self.microbatch}_{self.stage}"
        assert self.src is not None and self.dst is not None
        if self.kind == "comm":
            # matches visual.py: Comm_([FB])_(\d+)_(\d+)_(\d+)
            base = f"Comm_{self.phase}_{self.microbatch}_{self.src}_{self.dst}"
            if self.seg is None:
                return base
            return f"{base}__seg{int(self.seg)}"
        if self.kind == "delay":
            # matches visual.py: Delay_([FB])_(\d+)_(\d+)_(\d+)
            return f"Delay_{self.phase}_{self.microbatch}_{self.src}_{self.dst}"
        raise ValueError(f"unknown op kind: {self.kind}")


@dataclass
class ScheduledOp:
    op: OpId
    start: float
    end: float
    # Optional extra timestamp for the paired recv operation (only used when
    # `Instance.comm_send_recv_stream` is enabled).
    recv_start: Optional[float] = None


@dataclass
class Instance:
    stages: int
    microbatches: int
    t_fwd: float
    t_bwd: float
    t_comm: float
    mem_caps: List[int]
    # Default: separate link resources per direction (forward/backward do NOT contend).
    comm_bidirectional_shared: bool = False
    comm_occupy_stage: bool = False
    # Default: enable symmetry-breaking by enforcing microbatch order within each stream.
    enforce_microbatch_order: bool = True
    # If True, each comm op is realized by a paired (send, recv) on per-stage comm streams:
    # - each stage has one comm stream that serializes all its sends/recvs
    # - recv may start before send (recv_start <= send_start)
    # - recv end equals send end
    # - send duration is fixed (t_comm)
    # In this mode we do NOT model link-level bandwidth competition.
    comm_send_recv_stream: bool = False
    # If True (requires comm_send_recv_stream=True), each stage has two independent comm streams:
    # - comm_send_stage_s serializes sends originating from stage s
    # - comm_recv_stage_s serializes recvs terminating at stage s
    # This allows a send and a recv on the same stage to overlap.
    comm_send_recv_split_streams: bool = False
    # Optional: pairs of link resource IDs that compete via bandwidth sharing.
    # Each link resource ID is one returned by `_link_resource_for_comm()`.
    # Constraint: each link appears in at most one pair.
    comm_competition_pairs: Tuple[Tuple[str, str], ...] = ()

    # Optional: tau-bin fair-share model on link bandwidth (scheme 1).
    # If set (in internal CP-SAT ticks), comm ops on the same link may overlap and share
    # per-bin capacity equally among simultaneously active comm ops.
    # Communication start/end are constrained to tau-bin boundaries.
    # This is incompatible with comm_send_recv_stream and comm_competition_pairs.
    comm_fairshare_bin_ticks: Optional[int] = None

    # Optional: physical topology support (used by --topo-folder).
    # If provided, comm ops between adjacent stages map to one or more physical links.
    # This primarily affects competition modeling under --comm-fairshare.
    topo_folder: Optional[str] = None
    comm_bytes: Optional[int] = None
    physical_topology: Optional["PhysicalTopology"] = None
    # Seconds per forward unit (t_fwd == 1.0). When provided, enables converting tau-bin ticks back to seconds.
    t_fwd_s: Optional[float] = None

    # Optional: per-op duration overrides (e.g., comm duration from topology + bytes).
    # When set, `build_ops_and_deps(inst)` will apply these overrides automatically.
    duration_overrides: Optional[Dict[OpId, float]] = None

    # Optional: override CP-SAT horizon upper bound in internal ticks.
    # Used to shrink the fair-share model size using a quick replay-derived schedule upper bound.
    horizon_ticks_ub: Optional[int] = None

    # Propagation delay op support.
    # If enabled, each comm op is followed by a delay op (no resources), and compute depends on delay.
    include_delay_ops: bool = False


@dataclass(frozen=True)
class PhysicalTopology:
    # Undirected physical links, identified by resource id (e.g. 'dc_0_2').
    link_bandwidth_bps: Dict[str, int]
    link_delay_s: Dict[str, float]
    # For each directed stage pair (src_stage, dst_stage), the list of physical link resource ids on its path.
    stage_path_links: Dict[Tuple[int, int], List[str]]
    # For each directed stage pair, path bottleneck bandwidth (bps) and total delay (s).
    stage_path_bottleneck_bps: Dict[Tuple[int, int], int]
    stage_path_delay_s: Dict[Tuple[int, int], float]


def build_physical_topology_from_topology_and_stage2dc(
    topo: Topology,
    *,
    stages: int,
    stage2dc: List[int],
    path_policy: str = "shortest_hop",
) -> PhysicalTopology:
    """Build `PhysicalTopology` from an in-memory DC `Topology` and a stage placement.

    This is the in-memory equivalent of `_load_physical_topology(topo_folder, ...)`.

    Inputs:
    - topo: DC-level graph (bidirectional links stored as directed edges).
    - stage2dc: list of DC ids per stage (length >= stages).

    Output fields:
    - link_* are keyed by directed physical link resource id `dcdir_u_v`.
    - stage_path_* are keyed by directed adjacent stage pair (src_stage, dst_stage).
    """
    if int(stages) <= 0:
        raise ValueError("stages must be positive")
    if len(stage2dc) < int(stages):
        raise ValueError(f"stage2dc length {len(stage2dc)} < stages {stages}")

    # Directed physical links.
    link_bandwidth_bps: Dict[str, int] = {}
    link_delay_s: Dict[str, float] = {}
    for (u, v), (bw, delay) in topo.edges.items():
        rid = f"dcdir_{int(u)}_{int(v)}"
        link_bandwidth_bps[str(rid)] = int(float(bw))
        link_delay_s[str(rid)] = float(delay)

    def _links_for_path(path: List[int]) -> List[str]:
        if len(path) <= 1:
            return []
        out: List[str] = []
        for a, b in zip(path[:-1], path[1:]):
            out.append(f"dcdir_{int(a)}_{int(b)}")
        return out

    stage_path_links: Dict[Tuple[int, int], List[str]] = {}
    stage_path_bottleneck_bps: Dict[Tuple[int, int], int] = {}
    stage_path_delay_s: Dict[Tuple[int, int], float] = {}

    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            dc_src = int(stage2dc[int(src)])
            dc_dst = int(stage2dc[int(dst)])
            if dc_src == dc_dst:
                stage_path_links[(int(src), int(dst))] = []
                stage_path_bottleneck_bps[(int(src), int(dst))] = int(10**30)
                stage_path_delay_s[(int(src), int(dst))] = 0.0
                continue

            path = topo.get_path_by_policy(int(dc_src), int(dc_dst), policy=str(path_policy))
            if not path:
                raise ValueError(f"no path from DC {dc_src} to DC {dc_dst} under policy={path_policy}")

            links = _links_for_path(list(map(int, path)))
            stage_path_links[(int(src), int(dst))] = list(map(str, links))

            # Compute bottleneck bw and total delay from link metadata.
            bn = float("inf")
            total_delay = 0.0
            for rid in links:
                bw = float(link_bandwidth_bps.get(str(rid), 0))
                if bw <= 0:
                    raise ValueError(f"missing/invalid bandwidth for link rid={rid}")
                bn = min(float(bn), float(bw))
                total_delay += float(link_delay_s.get(str(rid), 0.0))

            stage_path_bottleneck_bps[(int(src), int(dst))] = int(bn)
            stage_path_delay_s[(int(src), int(dst))] = float(total_delay)

    return PhysicalTopology(
        link_bandwidth_bps=dict(link_bandwidth_bps),
        link_delay_s=dict(link_delay_s),
        stage_path_links=dict(stage_path_links),
        stage_path_bottleneck_bps=dict(stage_path_bottleneck_bps),
        stage_path_delay_s=dict(stage_path_delay_s),
    )


def _is_link_resource_id(rid: str) -> bool:
    return (
        str(rid).startswith("link_")
        or str(rid).startswith("dc_")
        or str(rid).startswith("dcdir_")
    )


def _load_physical_topology(
    topo_folder: str,
    *,
    stages: int,
    path_policy: str = "shortest_hop",
) -> PhysicalTopology:
    """Load a simple topology from magellan_solver/topologies/* folders.

    Expected files:
    - topology.txt: lines like `link a b bandwidth=... delay=...`
    - placement.txt: `stage2dc: [..]`
    """
    topo_txt = os.path.join(str(topo_folder), "topology.txt")
    placement_txt = os.path.join(str(topo_folder), "placement.txt")
    if not os.path.isfile(topo_txt):
        raise ValueError(f"topology file not found: {topo_txt}")
    if not os.path.isfile(placement_txt):
        raise ValueError(f"placement file not found: {placement_txt}")

    # Parse links.
    # We model *directed* physical links as separate exclusive resources so that
    # u->v and v->u do not contend (user request: directions independent).
    link_bandwidth_bps: Dict[str, int] = {}
    link_delay_s: Dict[str, float] = {}
    # Also build a Topology instance so routing policy can be switched.
    dc_topo = Topology()

    with open(topo_txt, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if (not line) or line.startswith("#"):
                continue
            if line.startswith("seed:"):
                continue
            if not line.startswith("link "):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            a = int(parts[1])
            b = int(parts[2])
            kv = {k: v for k, v in (p.split("=", 1) for p in parts[3:] if "=" in p)}
            bw = int(kv.get("bandwidth", "0"))
            delay = float(kv.get("delay", "0"))
            rid_ab = f"dcdir_{a}_{b}"
            rid_ba = f"dcdir_{b}_{a}"
            link_bandwidth_bps[rid_ab] = bw
            link_bandwidth_bps[rid_ba] = bw
            link_delay_s[rid_ab] = delay
            link_delay_s[rid_ba] = delay
            dc_topo.add_link(int(a), int(b), float(bw), float(delay))

    # Parse placement.
    stage2dc: List[int] = []
    with open(placement_txt, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("stage2dc"):
                _k, _v = line.split(":", 1)
                stage2dc = list(ast.literal_eval(_v.strip()))
                break
    if len(stage2dc) < int(stages):
        raise ValueError(f"placement stage2dc has length {len(stage2dc)} but stages={stages}")

    policy = str(path_policy)
    if policy not in ("shortest_hop", "widest"):
        raise ValueError(f"unknown path_policy: {path_policy}. expected one of: shortest_hop, widest")

    stage_path_links: Dict[Tuple[int, int], List[str]] = {}
    stage_path_bottleneck_bps: Dict[Tuple[int, int], int] = {}
    stage_path_delay_s: Dict[Tuple[int, int], float] = {}

    for s in range(int(stages) - 1):
        for (src_stage, dst_stage) in ((s, s + 1), (s + 1, s)):
            dc_src = int(stage2dc[src_stage])
            dc_dst = int(stage2dc[dst_stage])
            nodes = dc_topo.get_path_by_policy(int(dc_src), int(dc_dst), policy=policy)
            if nodes is None:
                raise ValueError(f"no path between dc nodes {dc_src} and {dc_dst} in {topo_folder}")
            links: List[str] = []
            bws: List[int] = []
            delays: List[float] = []
            for i in range(len(nodes) - 1):
                a = int(nodes[i])
                b = int(nodes[i + 1])
                rid = f"dcdir_{a}_{b}"
                if rid not in link_bandwidth_bps:
                    raise ValueError(f"missing link definition for {rid} on path {nodes}")
                links.append(rid)
                bws.append(int(link_bandwidth_bps[rid]))
                delays.append(float(link_delay_s.get(rid, 0.0)))
            stage_path_links[(src_stage, dst_stage)] = links
            stage_path_bottleneck_bps[(src_stage, dst_stage)] = int(min(bws)) if bws else 0
            stage_path_delay_s[(src_stage, dst_stage)] = float(sum(delays))

    return PhysicalTopology(
        link_bandwidth_bps=link_bandwidth_bps,
        link_delay_s=link_delay_s,
        stage_path_links=stage_path_links,
        stage_path_bottleneck_bps=stage_path_bottleneck_bps,
        stage_path_delay_s=stage_path_delay_s,
    )


def _stagepair_comm_units_from_physical_topology(
    topo: PhysicalTopology,
    *,
    stages: int,
    comm_bytes: int,
    t_fwd_s: float,
    round_decimals: Optional[int] = None,
) -> Dict[Tuple[int, int], float]:
    """Per (src_stage,dst_stage) comm duration in t_fwd units.

    User-requested semantics for the link-exclusive mode:
    - ignore propagation delay
    - duration = bits / bottleneck_bandwidth
    """
    if int(stages) <= 0:
        raise ValueError("stages must be positive")
    if int(comm_bytes) < 0:
        raise ValueError("comm_bytes must be non-negative")
    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")

    bits = int(comm_bytes) * 8
    out: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            bn = int(topo.stage_path_bottleneck_bps.get((int(src), int(dst)), 0))
            if bn <= 0:
                raise ValueError(f"invalid bottleneck bandwidth for stage path {(src, dst)}")
            t_s = float(bits) / float(bn)  # ignore delay
            u = float(t_s) / float(t_fwd_s)
            if round_decimals is not None:
                u = round(float(u), int(round_decimals))
            out[(int(src), int(dst))] = float(u)
    return out


def _make_comm_overrides_from_stagepair_units(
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
            overrides[cf] = float(pair_comm_time_units[(int(s), int(s + 1))])
            overrides[cb] = float(pair_comm_time_units[(int(s + 1), int(s))])
    return overrides


def _stagepair_delay_units_from_physical_topology(
    topo: PhysicalTopology,
    *,
    stages: int,
    t_fwd_s: float,
    round_decimals: Optional[int] = None,
) -> Dict[Tuple[int, int], float]:
    """Per (src_stage,dst_stage) propagation delay duration in t_fwd units."""
    if int(stages) <= 0:
        raise ValueError("stages must be positive")
    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")

    out: Dict[Tuple[int, int], float] = {}
    for s in range(int(stages) - 1):
        for (src, dst) in ((s, s + 1), (s + 1, s)):
            d_s = float(topo.stage_path_delay_s.get((int(src), int(dst)), 0.0))
            u = float(d_s) / float(t_fwd_s)
            if round_decimals is not None:
                u = round(float(u), int(round_decimals))
            out[(int(src), int(dst))] = float(u)
    return out


def _make_delay_overrides_from_stagepair_units(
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
            overrides[df] = float(pair_delay_time_units[(int(s), int(s + 1))])
            overrides[db] = float(pair_delay_time_units[(int(s + 1), int(s))])
    return overrides


def _fairshare_bin_ticks_from_tau_ms(*, tick_scale: int, t_fwd_s: float, tau_ms: float) -> int:
    if float(t_fwd_s) <= 0.0:
        raise ValueError("t_fwd_s must be positive")
    if float(tau_ms) <= 0.0:
        raise ValueError("tau_ms must be positive")
    tau_s = float(tau_ms) / 1000.0
    # time is modeled in units where t_fwd == 1.0, so tau in units is tau_s / t_fwd_s.
    tau_units = tau_s / float(t_fwd_s)
    ticks = int(round(float(tau_units) * float(tick_scale)))
    return max(1, ticks)


def _link_resource_for_comm(inst: Instance, op: OpId) -> str:
    """Return the *link* resource id for a comm op (independent of comm_occupy_stage)."""
    if op.kind != "comm":
        raise ValueError("op must be comm")
    assert op.src is not None and op.dst is not None
    a, b = sorted([op.src, op.dst])
    return f"link_{a}_{b}" if inst.comm_bidirectional_shared else f"link_{op.src}_{op.dst}"


_LINK_SPEC_RE = re.compile(r"^(?:link_)?(\d+)(?:\s*(->|-)\s*)(\d+)$")


def _parse_link_spec_to_resource_id(inst: Instance, spec: str) -> str:
    """Parse a user link spec (e.g., '0-1', '0->1', 'link_0_1') into a link resource id."""
    s = str(spec).strip()
    if s.startswith("link_"):
        return s
    m = _LINK_SPEC_RE.match(s)
    if not m:
        raise ValueError(f"invalid link spec: {spec!r} (expected like '0-1', '0->1', or 'link_0_1')")
    src = int(m.group(1))
    arrow = m.group(2)
    dst = int(m.group(3))
    if arrow == "-":
        a, b = sorted([src, dst])
        return f"link_{a}_{b}"
    # '->'
    if inst.comm_bidirectional_shared:
        a, b = sorted([src, dst])
        return f"link_{a}_{b}"
    return f"link_{src}_{dst}"


def _validate_competition_pairs(pairs: Iterable[Tuple[str, str]]) -> Tuple[Tuple[str, str], ...]:
    seen: set[str] = set()
    out: List[Tuple[str, str]] = []
    for a, b in pairs:
        if a == b:
            raise ValueError(f"invalid competition pair: ({a}, {b})")
        if a in seen or b in seen:
            raise ValueError(f"each link can appear in at most one competition pair (duplicate: {a} or {b})")
        seen.add(a)
        seen.add(b)
        out.append((a, b))
    return tuple(out)


def _peak_activation_memory_scaled_from_schedule(
    inst: Instance,
    schedule: List[ScheduledOp],
    r_save_scaled: List[int],
    *,
    alloc_before_release_on_ties: bool,
) -> List[int]:
    """Peak activation memory per stage in *scaled* units.

    Uses the same tie semantics as `_peak_activation_memory_from_schedule`, but with per-stage
    activation demand `r_save_scaled[s]` instead of 1.

    Returns peaks in units of 1/R_SAVE_SCALE.
    """
    if len(r_save_scaled) != inst.stages:
        raise ValueError("r_save_scaled length must match inst.stages")

    events: List[Tuple[float, int, int, int]] = []
    alloc_order = 0 if alloc_before_release_on_ties else 1
    rel_order = 1 if alloc_before_release_on_ties else 0
    for item in schedule:
        op = item.op
        if op.kind != "comp":
            continue
        stage = int(op.stage)
        delta = int(r_save_scaled[stage])
        if op.phase == "F":
            events.append((float(item.end), alloc_order, +delta, stage))
        else:
            events.append((float(item.start), rel_order, -delta, stage))

    peaks = [0 for _ in range(inst.stages)]
    cur = [0 for _ in range(inst.stages)]
    events.sort(key=lambda x: (x[0], x[1]))
    for _t, _ord, delta, stage in events:
        cur[stage] += int(delta)
        if cur[stage] < 0:
            raise RuntimeError(f"memory underflow at stage {stage}")
        peaks[stage] = max(peaks[stage], cur[stage])
    return peaks


def _validate_activation_memory_with_r_save(inst: Instance, schedule: List[ScheduledOp], r_save_scaled: List[int]) -> List[int]:
    """Validate activation memory under strict semantics with per-stage r_save.

    Returns peak memory in scaled units.
    """
    peaks = _peak_activation_memory_scaled_from_schedule(
        inst, schedule, r_save_scaled, alloc_before_release_on_ties=True
    )
    for s, p in enumerate(peaks):
        cap_scaled = int(inst.mem_caps[s]) * int(R_SAVE_SCALE)
        if p > cap_scaled:
            raise RuntimeError(
                f"activation memory cap violated at stage {s}: peak={p}/{R_SAVE_SCALE} cap={cap_scaled}/{R_SAVE_SCALE}"
            )
    return peaks


def _solve_optimal_with_r_save_once(
    inst: Instance, time_limit_s: float, seed: int, workers: int
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Single CP-SAT run that jointly optimizes the schedule and per-stage r_save.

    Returns (schedule, makespan, r_save_scaled_per_stage).
    Raises if OPTIMAL is not proven.
    """
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    durations, deps = build_ops_and_deps(inst)

    tick_scale, mem_eps_ticks = _cp_sat_tick_scale(inst)
    r_scale = int(R_SAVE_SCALE)
    if tick_scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")
    r_to_time = tick_scale // r_scale  # 1 unit of r_scale corresponds to r_to_time ticks

    def to_int(x: float) -> int:
        return int(round(float(x) * tick_scale))

    S = inst.stages
    N = inst.microbatches
    max_comm = 0.0
    max_delay = 0.0
    for op, dur in durations.items():
        if op.kind == "comm":
            max_comm = max(float(max_comm), float(dur))
        elif op.kind == "delay":
            max_delay = max(float(max_delay), float(dur))
    # Backward can be as slow as 3.0 (when r_save=0), so use 3.0 as the worst-case.
    horizon = to_int(N * (S * (inst.t_fwd + 3.0) + 2 * (S - 1) * (max_comm + max_delay)) + 10) + mem_eps_ticks

    model = cp_model.CpModel()

    # r_save per stage (scaled)
    r_save: List["cp_model.IntVar"] = [model.NewIntVar(0, r_scale, f"r_save_s{s}") for s in range(S)]

    # Heuristic: try saving more first (usually reduces backward time).
    # Using FIXED_SEARCH makes the decision strategy effective.
    model.AddDecisionStrategy(r_save, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_base_ticks: Dict[OpId, int] = {}
    comm_dur_vars: Dict[OpId, "cp_model.IntVar"] = {}

    comm_recv_start: Dict[OpId, "cp_model.IntVar"] = {}
    comm_send_itv: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_recv_itv: Dict[OpId, "cp_model.IntervalVar"] = {}

    competing_links = {x for pair in inst.comm_competition_pairs for x in pair}

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if op.kind == "comp" and op.phase == "B":
            # dur_B = 3 - r_save_s
            # in ticks: 3*scale - R_s * (scale/R_SAVE_SCALE)
            dur_var = model.NewIntVar(2 * tick_scale, 3 * tick_scale, f"d_{op.name}")
            model.Add(dur_var == 3 * tick_scale - r_save[int(op.stage)] * r_to_time)
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
        elif inst.comm_send_recv_stream and op.kind == "comm":
            d = to_int(dur)
            model.Add(e_var == s_var + d)

            itv_send = model.NewIntervalVar(s_var, d, e_var, f"itv_send_{op.name}")
            r_s = model.NewIntVar(0, horizon, f"rs_{op.name}")
            model.Add(r_s <= s_var)
            r_d = model.NewIntVar(0, horizon, f"rd_{op.name}")
            model.Add(r_d == e_var - r_s)
            itv_recv = model.NewIntervalVar(r_s, r_d, e_var, f"itv_recv_{op.name}")

            comm_recv_start[op] = r_s
            comm_send_itv[op] = itv_send
            comm_recv_itv[op] = itv_recv
            itv = itv_send
        elif op.kind == "comm" and inst.comm_competition_pairs and _link_resource_for_comm(inst, op) in competing_links:
            w = to_int(dur)
            dur_var = model.NewIntVar(w, 2 * w, f"d_{op.name}")
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
            comm_base_ticks[op] = int(w)
            comm_dur_vars[op] = dur_var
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

    if inst.comm_competition_pairs and (not inst.comm_send_recv_stream):
        _add_bandwidth_competition_constraints(
            model, inst, horizon, start, end, comm_base_ticks=comm_base_ticks, comm_dur_vars=comm_dur_vars
        )

    if inst.enforce_microbatch_order:
        for s in range(inst.stages):
            for m in range(1, inst.microbatches):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        for s in range(inst.stages - 1):
            for m in range(1, inst.microbatches):
                cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                model.Add(start[cf_cur] >= end[cf_prev])
                model.Add(start[cb_cur] >= end[cb_prev])

        if inst.include_delay_ops:
            for s in range(inst.stages - 1):
                for m in range(1, inst.microbatches):
                    df_prev = OpId(kind="delay", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    df_cur = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    db_prev = OpId(kind="delay", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    db_cur = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[df_cur] >= end[df_prev])
                    model.Add(start[db_cur] >= end[db_prev])

        if inst.include_delay_ops:
            for s in range(inst.stages - 1):
                for m in range(1, inst.microbatches):
                    df_prev = OpId(kind="delay", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    df_cur = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    db_prev = OpId(kind="delay", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    db_cur = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[df_cur] >= end[df_prev])
                    model.Add(start[db_cur] >= end[db_prev])

        if inst.include_delay_ops:
            for s in range(inst.stages - 1):
                for m in range(1, inst.microbatches):
                    df_prev = OpId(kind="delay", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    df_cur = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    db_prev = OpId(kind="delay", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    db_cur = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[df_cur] >= end[df_prev])
                    model.Add(start[db_cur] >= end[db_prev])

    # Resources
    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        if inst.comm_send_recv_stream and op.kind == "comm":
            assert op.src is not None and op.dst is not None
            if inst.comm_send_recv_split_streams:
                res_to_ops.setdefault(f"comm_send_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_recv_stage_{op.dst}", []).append(comm_recv_itv[op])
            else:
                res_to_ops.setdefault(f"comm_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_stage_{op.dst}", []).append(comm_recv_itv[op])
            continue
        for rid in _resources_for_op(inst, op):
            res_to_ops.setdefault(rid, []).append(interval[op])
    for _rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # Activation memory cumulative (strict semantics): demand = r_save[s] (scaled), cap = mem_caps[s] * r_scale
    for s in range(inst.stages):
        act_itvs = []
        demands = []
        for m in range(inst.microbatches):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            demands.append(r_save[s])
        model.AddCumulative(act_itvs, demands, int(inst.mem_caps[s]) * r_scale)

    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(inst.microbatches)]
    model.AddMaxEquality(makespan, end_b0)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)
    if CP_SAT_LOG:
        solver.parameters.log_search_progress = True


    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no feasible schedule found (status={solver.StatusName(status)})")
    if status != cp_model.OPTIMAL:
        raise RuntimeError("solver did not prove optimal within time limit")

    r_vals = [int(solver.Value(v)) for v in r_save]

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / tick_scale
        en = solver.Value(end[op]) / tick_scale
        if inst.comm_send_recv_stream and op.kind == "comm":
            rs = solver.Value(comm_recv_start[op]) / tick_scale
            sched.append(ScheduledOp(op=op, start=st, end=en, recv_start=rs))
        else:
            sched.append(ScheduledOp(op=op, start=st, end=en))

    ms = solver.Value(makespan) / tick_scale
    return sched, ms, r_vals


def solve_optimal_with_r_save(
    inst: Instance, time_limit_s: float, seed: int = 0
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Retry wrapper for `_solve_optimal_with_r_save_once()`.

    Returns (schedule, makespan, r_save_scaled_per_stage).
    """
    max_workers = max(1, min(8, os.cpu_count() or 1))
    configs = [
        (seed, max_workers),
        (seed + 1, max_workers),
        (seed, 1),
        (seed + 2, max_workers),
    ]
    total_budget = float(time_limit_s)
    t0 = time.time()
    last_err: Optional[Exception] = None
    for i, (s, w) in enumerate(configs):
        elapsed = time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            break
        # Don't split time too aggressively here: proving OPTIMAL with extra r_save vars may
        # require a longer continuous run.
        per_try = max(1.0, remaining)
        try:
            return _solve_optimal_with_r_save_once(inst, time_limit_s=per_try, seed=s, workers=w)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(str(last_err) if last_err else "solver failed")


def build_ops_and_deps(
    inst: Instance,
    *,
    duration_overrides: Optional[Dict[OpId, float]] = None,
) -> Tuple[Dict[OpId, float], Dict[OpId, List[OpId]]]:
    """Return durations and dependency list for each op.

    Args:
        duration_overrides: optional dict to override specific op durations.
    """
    S = inst.stages
    N = inst.microbatches
    durations: Dict[OpId, float] = {}
    deps: Dict[OpId, List[OpId]] = {}

    # Create all ops.
    for m in range(N):
        for s in range(S):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            durations[f] = inst.t_fwd
            durations[b] = inst.t_bwd
            deps[f] = []
            deps[b] = []

        for s in range(S - 1):
            cf = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
            cb = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
            durations[cf] = inst.t_comm
            durations[cb] = inst.t_comm
            deps[cf] = []
            deps[cb] = []

            if inst.include_delay_ops:
                df = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                db = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                durations[df] = 0.0
                durations[db] = 0.0
                deps[df] = []
                deps[db] = []

    # Dependencies.
    for m in range(N):
        for s in range(S):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            # forward comp depends on forward comm from previous stage
            if s > 0:
                if inst.include_delay_ops:
                    deps[f].append(OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s - 1, dst=s))
                else:
                    deps[f].append(OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s - 1, dst=s))

            # backward comp depends on forward comp on same stage
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            deps[b].append(f)
            if s < S - 1:
                # need gradient comm from next stage
                if inst.include_delay_ops:
                    deps[b].append(OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s))
                else:
                    deps[b].append(OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s))

        for s in range(S - 1):
            # forward comm depends on forward comp at src
            deps[OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)].append(
                OpId(kind="comp", phase="F", microbatch=m, stage=s)
            )
            # backward comm depends on backward comp at src (which is s+1)
            deps[OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)].append(
                OpId(kind="comp", phase="B", microbatch=m, stage=s + 1)
            )

            if inst.include_delay_ops:
                df = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                db = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                deps[df].append(OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1))
                deps[db].append(OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s))

    if duration_overrides is None and inst.duration_overrides is not None:
        duration_overrides = inst.duration_overrides

    if duration_overrides:
        for op, dur in duration_overrides.items():
            if op not in durations:
                raise ValueError(f"duration override op not found: {op}")
            durations[op] = float(dur)

    return durations, deps


def _resources_for_op(inst: Instance, op: OpId) -> List[str]:
    """Return the list of resources an op occupies."""
    if op.kind == "comp":
        return [f"stage_{op.stage}"]

    if op.kind == "delay":
        # Propagation delay is overlap-able with all ops (no resources).
        return []

    if inst.comm_send_recv_stream:
        assert op.src is not None and op.dst is not None
        if inst.comm_send_recv_split_streams:
            return [f"comm_send_stage_{op.src}", f"comm_recv_stage_{op.dst}"]
        return [f"comm_stage_{op.src}", f"comm_stage_{op.dst}"]

    assert op.src is not None and op.dst is not None

    # If a physical topology is provided, map the (stage->stage) comm to the path's physical links.
    # NOTE: we treat physical links as undirected resources by default.
    if inst.physical_topology is not None:
        links = list(inst.physical_topology.stage_path_links.get((int(op.src), int(op.dst)), []))
        if not links:
            # Intra-DC comm maps to an empty path (no physical links). Treat as occupying no link resources.
            # If comm_occupy_stage is enabled, still occupy the endpoint stages.
            if not inst.comm_occupy_stage:
                return []
            return [f"stage_{op.src}", f"stage_{op.dst}"]
        if not inst.comm_occupy_stage:
            return links
        return links + [f"stage_{op.src}", f"stage_{op.dst}"]

    a, b = sorted([op.src, op.dst])
    link = f"link_{a}_{b}" if inst.comm_bidirectional_shared else f"link_{op.src}_{op.dst}"
    if not inst.comm_occupy_stage:
        return [link]
    return [link, f"stage_{op.src}", f"stage_{op.dst}"]


def _cp_sat_tick_scale(inst: Instance) -> Tuple[int, int]:
    """Return (tick_scale, mem_eps_ticks) for CP-SAT.

    If competition is enabled and any base durations would force half-tick results, we
    automatically double the internal time resolution so the model stays exact.
    """
    base_scale = int(CP_SAT_SCALE)
    time_mult = 1
    if inst.comm_competition_pairs:
        # If any base duration in ticks is odd, overlap/2 can yield half-ticks.
        base_ticks = [
            int(round(float(inst.t_fwd) * base_scale)),
            int(round(float(inst.t_bwd) * base_scale)),
            int(round(float(inst.t_comm) * base_scale)),
        ]
        if any((t % 2) != 0 for t in base_ticks):
            time_mult = 2
    return base_scale * time_mult, int(MEM_EPS_TICKS) * time_mult


def _add_overlap_length(
    model: "cp_model.CpModel",
    horizon: int,
    s_i: "cp_model.IntVar",
    e_i: "cp_model.IntVar",
    s_j: "cp_model.IntVar",
    e_j: "cp_model.IntVar",
    name: str,
) -> "cp_model.IntVar":
    """Create an IntVar equal to the overlap length between [s_i,e_i) and [s_j,e_j)."""
    a = model.NewIntVar(0, horizon, f"ov_maxS_{name}")
    b = model.NewIntVar(0, horizon, f"ov_minE_{name}")
    model.AddMaxEquality(a, [s_i, s_j])
    model.AddMinEquality(b, [e_i, e_j])

    r = model.NewIntVar(-horizon, horizon, f"ov_raw_{name}")
    model.Add(r == b - a)

    o = model.NewIntVar(0, horizon, f"ov_len_{name}")
    model.AddMaxEquality(o, [r, 0])
    return o


def _add_bandwidth_competition_constraints(
    model: "cp_model.CpModel",
    inst: Instance,
    horizon: int,
    start: Dict[OpId, "cp_model.IntVar"],
    end: Dict[OpId, "cp_model.IntVar"],
    comm_base_ticks: Dict[OpId, int],
    comm_dur_vars: Dict[OpId, "cp_model.IntVar"],
) -> None:
    """Apply bandwidth sharing constraints for competing links.

    Exact under these assumptions:
    - each (virtual) link resource is serial (`NoOverlap` already enforced)
    - each link competes with at most one other link (matching pairs)
    - if links A and B compete, any comm on A and any comm on B share bandwidth when overlapping

    For each comm op i on a competing link, enforce:
        2*D_i = 2*W_i + O_i
    where O_i is the total time i overlaps any comm on the competing link.
    """
    if not inst.comm_competition_pairs:
        return

    # Build comm ops by link resource.
    link_to_comms: Dict[str, List[OpId]] = {}
    for op in comm_base_ticks.keys():
        rid = _link_resource_for_comm(inst, op)
        link_to_comms.setdefault(rid, []).append(op)

    overlap_terms: Dict[OpId, List["cp_model.IntVar"]] = {op: [] for op in comm_dur_vars.keys()}

    for link_a, link_b in inst.comm_competition_pairs:
        ops_a = link_to_comms.get(link_a, [])
        ops_b = link_to_comms.get(link_b, [])
        if not ops_a or not ops_b:
            # No cross-link comms to couple.
            continue

        for i in ops_a:
            for j in ops_b:
                if i not in comm_dur_vars or j not in comm_dur_vars:
                    raise RuntimeError(
                        "competition pairs require variable-duration comm ops; "
                        f"missing duration var for {i.name if i not in comm_dur_vars else j.name}"
                    )
                name = f"{i.name}__{j.name}"
                o_ij = _add_overlap_length(model, horizon, start[i], end[i], start[j], end[j], name=name)
                # Helpful implied bounds.
                model.Add(o_ij <= comm_dur_vars[i])
                model.Add(o_ij <= comm_dur_vars[j])
                # Under per-link NoOverlap, these overlaps are disjoint over time for fixed i.
                overlap_terms[i].append(o_ij)
                overlap_terms[j].append(o_ij)

        # Feed overlap back into duration.
        for op in list(ops_a) + list(ops_b):
            if op not in comm_dur_vars:
                raise RuntimeError(
                    f"internal error: comm op {op.name} participates in competition but has no duration var"
                )
            w = int(comm_base_ticks[op])
            d = comm_dur_vars[op]
            terms = overlap_terms.get(op, [])
            model.Add(2 * d == 2 * w + (sum(terms) if terms else 0))


def greedy_schedule(inst: Instance) -> Tuple[List[ScheduledOp], float, List[List[Tuple[float, int]]]]:
    """Simulate the greedy heuristic. Returns schedule, makespan, and per-stage memory timeline."""
    durations, deps = build_ops_and_deps(inst)
    remaining = set(durations.keys())

    # Fast lookup: dep finish times.
    finish_time: Dict[OpId, float] = {}

    # Resource availability.
    resources = set()
    for op in remaining:
        resources.update(_resources_for_op(inst, op))
    res_free: Dict[str, float] = {r: 0.0 for r in resources}
    res_busy_until: Dict[str, float] = {r: 0.0 for r in resources}

    mem_used = [0 for _ in range(inst.stages)]
    mem_timeline: List[List[Tuple[float, int]]] = [[(0.0, 0)] for _ in range(inst.stages)]

    schedule: List[ScheduledOp] = []

    # Priority key: backward before forward; then smaller microbatch; then compute before comm.
    def prio(op: OpId) -> Tuple[int, int, int, int, int]:
        phase_rank = 0 if op.phase == "B" else 1
        kind_rank = 0 if op.kind == "comp" else (1 if op.kind == "comm" else 2)
        src_rank = op.src if op.src is not None else -1
        return (phase_rank, op.microbatch, kind_rank, op.stage, src_rank)

    # Helper: dependency-ready at time t?
    def deps_ready(op: OpId, t: float) -> bool:
        for d in deps.get(op, []):
            ft = finish_time.get(d)
            if ft is None or ft > t + 1e-12:
                return False
        return True

    # Helper: can start op at time t on its resource (resource is idle at t)
    def can_start(op: OpId, t: float) -> bool:
        if not deps_ready(op, t):
            return False

        # Optional symmetry-breaking / speedup constraint:
        # For each stage resource, enforce microbatch order within each op type:
        #   F(m) before F(m+1), B(m) before B(m+1).
        # For each directed comm stream (phase, src->dst), enforce microbatch order as well.
        if inst.enforce_microbatch_order and op.microbatch > 0:
            prev_mb = op.microbatch - 1
            if op.kind == "comp":
                prev = OpId(kind="comp", phase=op.phase, microbatch=prev_mb, stage=op.stage)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            elif op.kind == "comm":
                assert op.src is not None and op.dst is not None
                prev = OpId(kind="comm", phase=op.phase, microbatch=prev_mb, stage=-1, src=op.src, dst=op.dst)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            elif op.kind == "delay":
                assert op.src is not None and op.dst is not None
                prev = OpId(kind="delay", phase=op.phase, microbatch=prev_mb, stage=-1, src=op.src, dst=op.dst)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            else:
                raise ValueError(f"unknown op kind: {op.kind}")

        for r in _resources_for_op(inst, op):
            if res_busy_until[r] > t + 1e-12:
                return False
        if op.kind == "comp" and op.phase == "F":
            # memory will increase after this forward finishes; since stage compute is exclusive,
            # memory won't be freed before it finishes.
            if mem_used[op.stage] + 1 > inst.mem_caps[op.stage]:
                return False
        return True

    # Event-driven loop
    t = 0.0
    while remaining:
        # Try dispatch at current time for all idle resources (repeat until no more assignments at t)
        progressed = True
        while progressed:
            progressed = False
            idle_resources = [r for r in resources if res_busy_until[r] <= t + 1e-12]
            # Deterministic order: GPUs then links
            idle_resources.sort(key=lambda x: (0 if x.startswith("gpu") else 1, x))
            for r in idle_resources:
                # candidates that use this resource
                candidates = [op for op in remaining if r in _resources_for_op(inst, op) and can_start(op, t)]
                if not candidates:
                    continue
                op = min(candidates, key=prio)

                start = t
                end = t + durations[op]

                # memory release at backward *start*
                if op.kind == "comp" and op.phase == "B":
                    mem_used[op.stage] -= 1
                    mem_timeline[op.stage].append((start, mem_used[op.stage]))
                    if mem_used[op.stage] < 0:
                        raise RuntimeError("memory underflow; check dependency model")

                schedule.append(
                    ScheduledOp(
                        op=op,
                        start=start,
                        end=end,
                        recv_start=(start if (inst.comm_send_recv_stream and op.kind == "comm") else None),
                    )
                )
                for rr in _resources_for_op(inst, op):
                    res_busy_until[rr] = end
                    res_free[rr] = end

                # finalize later when completes
                finish_time[op] = end
                remaining.remove(op)

                # memory add at forward *finish*
                if op.kind == "comp" and op.phase == "F":
                    mem_used[op.stage] += 1
                    mem_timeline[op.stage].append((end, mem_used[op.stage]))
                    if mem_used[op.stage] > inst.mem_caps[op.stage]:
                        raise RuntimeError("memory cap violated by greedy (should have been prevented)")

                progressed = True

            # Also start any resource-free ops (e.g., delay ops) that are ready at time t.
            free_ops = [op for op in remaining if (not _resources_for_op(inst, op)) and can_start(op, t)]
            if free_ops:
                free_ops.sort(key=prio)
                for op in free_ops:
                    start = t
                    end = t + durations[op]
                    schedule.append(ScheduledOp(op=op, start=start, end=end, recv_start=None))
                    finish_time[op] = end
                    remaining.remove(op)
                progressed = True

        if not remaining:
            break

        # Advance time to next completion (including resource-free delay ops).
        next_t = min((ft for ft in finish_time.values() if ft > t + 1e-12), default=None)
        if next_t is None:
            # Deadlock (shouldn't happen)
            raise RuntimeError("deadlock in greedy schedule")
        t = next_t

    makespan = max((x.end for x in schedule), default=0.0)
    return schedule, makespan, mem_timeline


def _build_1f1b_compute_queues(inst: Instance) -> Dict[int, List[OpId]]:
    """Return per-stage compute op order for 1F1B.

    User-specified warmup rule:
      warmup(stage=i) = stages - i
    clamped to microbatches.
    """
    S = int(inst.stages)
    M = int(inst.microbatches)
    queues: Dict[int, List[OpId]] = {}
    for i in range(S):
        warmup = min(M, S - i)
        q: List[OpId] = []

        for m in range(int(warmup)):
            q.append(OpId(kind="comp", phase="F", microbatch=int(m), stage=int(i)))

        next_f = int(warmup)
        next_b = 0
        while next_f < M:
            q.append(OpId(kind="comp", phase="B", microbatch=int(next_b), stage=int(i)))
            q.append(OpId(kind="comp", phase="F", microbatch=int(next_f), stage=int(i)))
            next_b += 1
            next_f += 1

        while next_b < M:
            q.append(OpId(kind="comp", phase="B", microbatch=int(next_b), stage=int(i)))
            next_b += 1

        if len(q) != 2 * M:
            raise RuntimeError(f"internal error: 1F1B queue length mismatch at stage {i}: {len(q)} vs {2*M}")
        queues[int(i)] = q
    return queues


def schedule_1f1b(inst: Instance) -> Tuple[List[ScheduledOp], float, List[List[Tuple[float, int]]]]:
    """Simulate a 1F1B baseline schedule.

    This is identical to `greedy_schedule()` in how it:
      - respects deps/resources/memory semantics
      - starts comm and delay as soon as possible

    but adds a hard per-stage ordering constraint on *compute* ops:
      - warmup forward count on stage i is (stages - i)
      - then alternate B/F until all F complete
      - then finish remaining B
    """
    durations, deps = build_ops_and_deps(inst)
    remaining = set(durations.keys())

    finish_time: Dict[OpId, float] = {}

    resources = set()
    for op in remaining:
        resources.update(_resources_for_op(inst, op))
    res_free: Dict[str, float] = {r: 0.0 for r in resources}
    res_busy_until: Dict[str, float] = {r: 0.0 for r in resources}

    mem_used = [0 for _ in range(inst.stages)]
    mem_timeline: List[List[Tuple[float, int]]] = [[(0.0, 0)] for _ in range(inst.stages)]

    schedule: List[ScheduledOp] = []

    compute_queues = _build_1f1b_compute_queues(inst)
    compute_idx: Dict[int, int] = {s: 0 for s in range(int(inst.stages))}

    def prio(op: OpId) -> Tuple[int, int, int, int, int]:
        phase_rank = 0 if op.phase == "B" else 1
        kind_rank = 0 if op.kind == "comp" else (1 if op.kind == "comm" else 2)
        src_rank = op.src if op.src is not None else -1
        return (phase_rank, op.microbatch, kind_rank, op.stage, src_rank)

    def deps_ready(op: OpId, t: float) -> bool:
        for d in deps.get(op, []):
            ft = finish_time.get(d)
            if ft is None or ft > t + 1e-12:
                return False
        return True

    def _next_compute_for_stage(stage: int) -> Optional[OpId]:
        idx = int(compute_idx.get(int(stage), 0))
        q = compute_queues.get(int(stage))
        if q is None or idx >= len(q):
            return None
        return q[idx]

    def can_start(op: OpId, t: float) -> bool:
        if not deps_ready(op, t):
            return False

        if inst.enforce_microbatch_order and op.microbatch > 0:
            prev_mb = op.microbatch - 1
            if op.kind == "comp":
                prev = OpId(kind="comp", phase=op.phase, microbatch=prev_mb, stage=op.stage)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            elif op.kind == "comm":
                assert op.src is not None and op.dst is not None
                prev = OpId(kind="comm", phase=op.phase, microbatch=prev_mb, stage=-1, src=op.src, dst=op.dst)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            elif op.kind == "delay":
                assert op.src is not None and op.dst is not None
                prev = OpId(kind="delay", phase=op.phase, microbatch=prev_mb, stage=-1, src=op.src, dst=op.dst)
                prev_ft = finish_time.get(prev)
                if prev_ft is None or prev_ft > t + 1e-12:
                    return False
            else:
                raise ValueError(f"unknown op kind: {op.kind}")

        for r in _resources_for_op(inst, op):
            if res_busy_until[r] > t + 1e-12:
                return False
        if op.kind == "comp" and op.phase == "F":
            if mem_used[op.stage] + 1 > inst.mem_caps[op.stage]:
                return False
        return True

    t = 0.0
    while remaining:
        progressed = True
        while progressed:
            progressed = False
            idle_resources = [r for r in resources if res_busy_until[r] <= t + 1e-12]
            idle_resources.sort(key=lambda x: (0 if x.startswith("stage_") else 1, x))
            for r in idle_resources:
                next_comp: Optional[OpId] = None
                if r.startswith("stage_"):
                    try:
                        stage = int(r.split("_", 1)[1])
                    except Exception:
                        stage = -1
                    if stage >= 0:
                        next_comp = _next_compute_for_stage(stage)

                candidates: List[OpId] = []
                for op in remaining:
                    if r not in _resources_for_op(inst, op):
                        continue
                    if op.kind == "comp" and next_comp is not None and op != next_comp:
                        continue
                    if not can_start(op, t):
                        continue
                    candidates.append(op)

                if not candidates:
                    continue
                op = min(candidates, key=prio)

                start = t
                end = t + durations[op]

                if op.kind == "comp" and op.phase == "B":
                    mem_used[op.stage] -= 1
                    mem_timeline[op.stage].append((start, mem_used[op.stage]))
                    if mem_used[op.stage] < 0:
                        raise RuntimeError("memory underflow; check dependency model")

                schedule.append(
                    ScheduledOp(
                        op=op,
                        start=start,
                        end=end,
                        recv_start=(start if (inst.comm_send_recv_stream and op.kind == "comm") else None),
                    )
                )

                for rr in _resources_for_op(inst, op):
                    res_busy_until[rr] = end
                    res_free[rr] = end

                finish_time[op] = end
                remaining.remove(op)

                if op.kind == "comp":
                    compute_idx[int(op.stage)] = int(compute_idx.get(int(op.stage), 0)) + 1

                if op.kind == "comp" and op.phase == "F":
                    mem_used[op.stage] += 1
                    mem_timeline[op.stage].append((end, mem_used[op.stage]))
                    if mem_used[op.stage] > inst.mem_caps[op.stage]:
                        raise RuntimeError("memory cap violated by 1F1B (should have been prevented)")

                progressed = True

            free_ops = [op for op in remaining if (not _resources_for_op(inst, op)) and can_start(op, t)]
            if free_ops:
                free_ops.sort(key=prio)
                for op in free_ops:
                    start = t
                    end = t + durations[op]
                    schedule.append(ScheduledOp(op=op, start=start, end=end, recv_start=None))
                    finish_time[op] = end
                    remaining.remove(op)
                progressed = True

        if not remaining:
            break

        next_t = min((ft for ft in finish_time.values() if ft > t + 1e-12), default=None)
        if next_t is None:
            raise RuntimeError("deadlock in 1F1B schedule")
        t = next_t

    makespan = max((x.end for x in schedule), default=0.0)
    return schedule, makespan, mem_timeline


def _solve_optimal_once(inst: Instance, time_limit_s: float, seed: int, workers: int) -> Tuple[List[ScheduledOp], float]:
    """Single CP-SAT run. Raises if OPTIMAL is not proven."""
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    if inst.comm_fairshare_bin_ticks is not None:
        return _solve_optimal_fairshare_bins_once(inst, time_limit_s=time_limit_s, seed=seed, workers=workers)

    durations, deps = build_ops_and_deps(inst)

    tick_scale, mem_eps_ticks = _cp_sat_tick_scale(inst)

    def to_int(x: float) -> int:
        return int(round(float(x) * tick_scale))

    # horizon upper bound
    S = inst.stages
    N = inst.microbatches
    max_comm = 0.0
    max_delay = 0.0
    for op, dur in durations.items():
        if op.kind == "comm":
            max_comm = max(float(max_comm), float(dur))
        elif op.kind == "delay":
            max_delay = max(float(max_delay), float(dur))
    horizon = to_int(N * (S * (inst.t_fwd + inst.t_bwd) + 2 * (S - 1) * (max_comm + max_delay)) + 10) + mem_eps_ticks

    model = cp_model.CpModel()

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_base_ticks: Dict[OpId, int] = {}
    comm_dur_vars: Dict[OpId, "cp_model.IntVar"] = {}

    # For comm_send_recv_stream mode.
    comm_recv_start: Dict[OpId, "cp_model.IntVar"] = {}
    comm_send_itv: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_recv_itv: Dict[OpId, "cp_model.IntervalVar"] = {}

    competing_links = {x for pair in inst.comm_competition_pairs for x in pair}

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if inst.comm_send_recv_stream and op.kind == "comm":
            d = to_int(dur)
            model.Add(e_var == s_var + d)

            itv_send = model.NewIntervalVar(s_var, d, e_var, f"itv_send_{op.name}")
            r_s = model.NewIntVar(0, horizon, f"rs_{op.name}")
            model.Add(r_s <= s_var)
            r_d = model.NewIntVar(0, horizon, f"rd_{op.name}")
            model.Add(r_d == e_var - r_s)
            itv_recv = model.NewIntervalVar(r_s, r_d, e_var, f"itv_recv_{op.name}")

            comm_recv_start[op] = r_s
            comm_send_itv[op] = itv_send
            comm_recv_itv[op] = itv_recv
            itv = itv_send
        elif op.kind == "comm" and inst.comm_competition_pairs and _link_resource_for_comm(inst, op) in competing_links:
            w = to_int(dur)
            dur_var = model.NewIntVar(w, 2 * w, f"d_{op.name}")
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
            comm_base_ticks[op] = int(w)
            comm_dur_vars[op] = dur_var
        else:
            d = to_int(dur)
            model.Add(e_var == s_var + d)
            itv = model.NewIntervalVar(s_var, d, e_var, f"itv_{op.name}")

        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    # Precedence constraints
    for op, ds in deps.items():
        for dep in ds:
            model.Add(start[op] >= end[dep])

    if inst.comm_competition_pairs and (not inst.comm_send_recv_stream):
        _add_bandwidth_competition_constraints(
            model, inst, horizon, start, end, comm_base_ticks=comm_base_ticks, comm_dur_vars=comm_dur_vars
        )

    # Optional symmetry-breaking: enforce microbatch order within each op stream.
    if inst.enforce_microbatch_order:
        for s in range(inst.stages):
            for m in range(1, inst.microbatches):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        for s in range(inst.stages - 1):
            for m in range(1, inst.microbatches):
                cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                model.Add(start[cf_cur] >= end[cf_prev])
                model.Add(start[cb_cur] >= end[cb_prev])

        if inst.include_delay_ops:
            for s in range(inst.stages - 1):
                for m in range(1, inst.microbatches):
                    df_prev = OpId(kind="delay", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    df_cur = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    db_prev = OpId(kind="delay", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    db_cur = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[df_cur] >= end[df_prev])
                    model.Add(start[db_cur] >= end[db_prev])

    # Resource constraints
    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        if inst.comm_send_recv_stream and op.kind == "comm":
            assert op.src is not None and op.dst is not None
            if inst.comm_send_recv_split_streams:
                res_to_ops.setdefault(f"comm_send_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_recv_stage_{op.dst}", []).append(comm_recv_itv[op])
            else:
                res_to_ops.setdefault(f"comm_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_stage_{op.dst}", []).append(comm_recv_itv[op])
            continue
        for rid in _resources_for_op(inst, op):
            res_to_ops.setdefault(rid, []).append(interval[op])

    for rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # Memory cumulative (strict semantics): activation lifetime [end(F), start(B)] in continuous time.
    # Implemented as [end(F), start(B)+eps) in CP-SAT half-open intervals.
    for s in range(inst.stages):
        act_itvs = []
        demands = []
        for m in range(inst.microbatches):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            # interval start = end(F), end = start(B)+eps, size = (start(B)+eps) - end(F)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            demands.append(1)
        model.AddCumulative(act_itvs, demands, int(inst.mem_caps[s]))

    # Objective: minimize makespan = max end of B at stage 0
    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(inst.microbatches)]
    model.AddMaxEquality(makespan, end_b0)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)
    if CP_SAT_LOG:
        solver.parameters.log_search_progress = True

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("no feasible schedule found")

    if status != cp_model.OPTIMAL:
        # We require proven optimal to claim a gap.
        raise RuntimeError("solver did not prove optimal within time limit")

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / tick_scale
        en = solver.Value(end[op]) / tick_scale
        if inst.comm_send_recv_stream and op.kind == "comm":
            rs = solver.Value(comm_recv_start[op]) / tick_scale
            sched.append(ScheduledOp(op=op, start=st, end=en, recv_start=rs))
        else:
            sched.append(ScheduledOp(op=op, start=st, end=en))

    ms = solver.Value(makespan) / tick_scale
    return sched, ms


def _solve_optimal_lex_min_mem_once(
    inst: Instance, time_limit_s: float, seed: int, workers: int
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Single CP-SAT run with lexicographic objective.

    Objective order:
      1) Minimize makespan
      2) Subject to makespan optimal, minimize peak activation memory on stage 0
      3) Then stage 1, ...

    Raises if any phase cannot be proven OPTIMAL within the provided time limit.
    """
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    durations, deps = build_ops_and_deps(inst)

    tick_scale, mem_eps_ticks = _cp_sat_tick_scale(inst)

    def to_int(x: float) -> int:
        return int(round(float(x) * tick_scale))

    S = inst.stages
    N = inst.microbatches
    max_comm = 0.0
    max_delay = 0.0
    for op, dur in durations.items():
        if op.kind == "comm":
            max_comm = max(float(max_comm), float(dur))
        elif op.kind == "delay":
            max_delay = max(float(max_delay), float(dur))
    horizon = to_int(N * (S * (inst.t_fwd + inst.t_bwd) + 2 * (S - 1) * (max_comm + max_delay)) + 10) + mem_eps_ticks

    model = cp_model.CpModel()

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_base_ticks: Dict[OpId, int] = {}
    comm_dur_vars: Dict[OpId, "cp_model.IntVar"] = {}

    comm_recv_start: Dict[OpId, "cp_model.IntVar"] = {}
    comm_send_itv: Dict[OpId, "cp_model.IntervalVar"] = {}
    comm_recv_itv: Dict[OpId, "cp_model.IntervalVar"] = {}

    competing_links = {x for pair in inst.comm_competition_pairs for x in pair}

    for op, dur in durations.items():
        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")

        if inst.comm_send_recv_stream and op.kind == "comm":
            d = to_int(dur)
            model.Add(e_var == s_var + d)

            itv_send = model.NewIntervalVar(s_var, d, e_var, f"itv_send_{op.name}")
            r_s = model.NewIntVar(0, horizon, f"rs_{op.name}")
            model.Add(r_s <= s_var)
            r_d = model.NewIntVar(0, horizon, f"rd_{op.name}")
            model.Add(r_d == e_var - r_s)
            itv_recv = model.NewIntervalVar(r_s, r_d, e_var, f"itv_recv_{op.name}")

            comm_recv_start[op] = r_s
            comm_send_itv[op] = itv_send
            comm_recv_itv[op] = itv_recv
            itv = itv_send
        elif op.kind == "comm" and inst.comm_competition_pairs and _link_resource_for_comm(inst, op) in competing_links:
            w = to_int(dur)
            dur_var = model.NewIntVar(w, 2 * w, f"d_{op.name}")
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
            comm_base_ticks[op] = int(w)
            comm_dur_vars[op] = dur_var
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

    if inst.comm_competition_pairs and (not inst.comm_send_recv_stream):
        _add_bandwidth_competition_constraints(
            model, inst, horizon, start, end, comm_base_ticks=comm_base_ticks, comm_dur_vars=comm_dur_vars
        )

    # Optional symmetry-breaking: enforce microbatch order within each op stream.
    if inst.enforce_microbatch_order:
        for s in range(inst.stages):
            for m in range(1, inst.microbatches):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        for s in range(inst.stages - 1):
            for m in range(1, inst.microbatches):
                cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                model.Add(start[cf_cur] >= end[cf_prev])
                model.Add(start[cb_cur] >= end[cb_prev])

        if inst.include_delay_ops:
            for s in range(inst.stages - 1):
                for m in range(1, inst.microbatches):
                    df_prev = OpId(kind="delay", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                    df_cur = OpId(kind="delay", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                    db_prev = OpId(kind="delay", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                    db_cur = OpId(kind="delay", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                    model.Add(start[df_cur] >= end[df_prev])
                    model.Add(start[db_cur] >= end[db_prev])

    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        if inst.comm_send_recv_stream and op.kind == "comm":
            assert op.src is not None and op.dst is not None
            if inst.comm_send_recv_split_streams:
                res_to_ops.setdefault(f"comm_send_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_recv_stage_{op.dst}", []).append(comm_recv_itv[op])
            else:
                res_to_ops.setdefault(f"comm_stage_{op.src}", []).append(comm_send_itv[op])
                res_to_ops.setdefault(f"comm_stage_{op.dst}", []).append(comm_recv_itv[op])
            continue
        for rid in _resources_for_op(inst, op):
            res_to_ops.setdefault(rid, []).append(interval[op])
    for _rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # Memory cumulative (strict semantics) + peak variables
    peak_mem: List["cp_model.IntVar"] = []
    for s in range(inst.stages):
        act_itvs = []
        demands = []
        for m in range(inst.microbatches):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            demands.append(1)

        cap = int(inst.mem_caps[s])
        peak = model.NewIntVar(0, cap, f"peak_mem_s{s}")
        # Using an IntVar capacity makes `peak` an explicit upper bound on concurrent activations.
        # Minimizing it yields the minimum peak activation memory.
        model.AddCumulative(act_itvs, demands, peak)
        peak_mem.append(peak)

    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(inst.microbatches)]
    model.AddMaxEquality(makespan, end_b0)

    # Time-budgeted multi-phase solves.
    total_budget = float(time_limit_s)
    t0 = time.time()

    def _solve_phase(obj_var: "cp_model.IntVar") -> "cp_model.CpSolver":
        elapsed = time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            raise RuntimeError("solver did not prove optimal within time limit")
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(remaining)
        solver.parameters.num_search_workers = int(max(1, workers))
        solver.parameters.random_seed = int(seed)
        model.Minimize(obj_var)
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError("no feasible schedule found")
        if status != cp_model.OPTIMAL:
            raise RuntimeError("solver did not prove optimal within time limit")
        return solver

    # Phase 1: minimize makespan
    solver = _solve_phase(makespan)
    ms_opt = solver.Value(makespan)
    model.Add(makespan == ms_opt)

    # Phase 2+: lexicographically minimize peak_mem[0], peak_mem[1], ...
    peak_vals: List[int] = []
    for s in range(inst.stages):
        solver = _solve_phase(peak_mem[s])
        p_opt = solver.Value(peak_mem[s])
        peak_vals.append(int(p_opt))
        model.Add(peak_mem[s] == p_opt)

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / tick_scale
        en = solver.Value(end[op]) / tick_scale
        if inst.comm_send_recv_stream and op.kind == "comm":
            rs = solver.Value(comm_recv_start[op]) / tick_scale
            sched.append(ScheduledOp(op=op, start=st, end=en, recv_start=rs))
        else:
            sched.append(ScheduledOp(op=op, start=st, end=en))

    return sched, ms_opt / tick_scale, peak_vals


def solve_optimal_lex_min_mem(
    inst: Instance, time_limit_s: float, seed: int = 0
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Solve an optimal-makespan schedule, then lexicographically minimize peak activation memory.

    Returns (schedule, makespan, peak_mem_per_stage).
    """
    max_workers = max(1, min(8, os.cpu_count() or 1))
    if inst.comm_competition_pairs:
        # Competition introduces strong coupling (duration depends on overlap), so proving OPTIMAL
        # can require a longer continuous run.
        configs = [(seed, max_workers)]
    else:
        configs = [
            (seed, max_workers),
            (seed + 1, max_workers),
            (seed, 1),
            (seed + 2, max_workers),
        ]
    total_budget = float(time_limit_s)
    t0 = time.time()
    last_err: Optional[Exception] = None
    for i, (s, w) in enumerate(configs):
        elapsed = time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            break
        if inst.comm_competition_pairs:
            per_try = max(1.0, remaining)
        else:
            remaining_tries = max(1, len(configs) - i)
            per_try = max(1.0, remaining / remaining_tries)
        try:
            return _solve_optimal_lex_min_mem_once(inst, time_limit_s=per_try, seed=s, workers=w)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(str(last_err) if last_err else "solver failed")


def solve_optimal(inst: Instance, time_limit_s: float, seed: int = 0) -> Tuple[List[ScheduledOp], float]:
    """Solve optimal schedule using OR-Tools CP-SAT.

    Notes:
    - `_solve_optimal_once()` builds and solves the CP-SAT model once.
    - This wrapper retries a few times (different seeds / worker counts) to increase
      the chance of proving OPTIMAL, while respecting a *total* wall-clock time budget.
    """
    max_workers = max(1, min(8, os.cpu_count() or 1))
    if inst.comm_competition_pairs:
        configs = [(seed, max_workers)]
    else:
        configs = [
            (seed, max_workers),
            (seed + 1, max_workers),
            (seed, 1),
            (seed + 2, max_workers),
        ]
    total_budget = float(time_limit_s)
    t0 = time.time()
    last_err: Optional[Exception] = None
    for i, (s, w) in enumerate(configs):
        elapsed = time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            break
        if inst.comm_competition_pairs:
            per_try = max(1.0, remaining)
        else:
            remaining_tries = max(1, len(configs) - i)
            # Give each remaining try a fair share, but keep a small minimum so the solver
            # can do something meaningful.
            per_try = max(1.0, remaining / remaining_tries)
        try:
            return _solve_optimal_once(inst, time_limit_s=per_try, seed=s, workers=w)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(str(last_err) if last_err else "solver failed")


def _solve_optimal_fairshare_bins_once(
    inst: Instance,
    *,
    time_limit_s: float,
    seed: int,
    workers: int,
) -> Tuple[List[ScheduledOp], float]:
    """Single CP-SAT run with tau-bin fair-share comm modeling (scheme 1).

    - Keeps compute/dep/memory constraints identical to the baseline model.
    - Replaces per-link NoOverlap on comm with a per-bin fair-share capacity model.
    - Enforces comm start/end aligned to tau-bin boundaries.
    """
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    if inst.comm_send_recv_stream:
        raise ValueError("comm_fairshare_bin_ticks is incompatible with comm_send_recv_stream")
    if inst.comm_competition_pairs:
        raise ValueError("comm_fairshare_bin_ticks is incompatible with comm_competition_pairs")
    bin_ticks = int(inst.comm_fairshare_bin_ticks) if inst.comm_fairshare_bin_ticks is not None else 0
    if bin_ticks <= 0:
        raise ValueError("comm_fairshare_bin_ticks must be positive when enabled")

    durations, deps = build_ops_and_deps(inst)
    tick_scale, mem_eps_ticks = _cp_sat_tick_scale(inst)

    def to_int(x: float) -> int:
        return int(round(float(x) * tick_scale))

    # Use a safe horizon that remains feasible under alignment: replace comm duration by its
    # rounded-up-to-bin multiple (serial schedule is always feasible).
    S = int(inst.stages)
    N = int(inst.microbatches)
    base_comm_ticks = to_int(float(inst.t_comm))
    comm_ticks_rounded = int(((base_comm_ticks + bin_ticks - 1) // bin_ticks) * bin_ticks)
    eff_t_comm = float(comm_ticks_rounded) / float(tick_scale)
    max_delay = 0.0
    for op, dur in durations.items():
        if op.kind == "delay":
            max_delay = max(float(max_delay), float(dur))
    base = S * (float(inst.t_fwd) + float(inst.t_bwd)) + 2 * (S - 1) * (eff_t_comm + float(max_delay))
    horizon = to_int(N * base + 20) + 1 + int(mem_eps_ticks)
    if inst.horizon_ticks_ub is not None:
        horizon = min(int(horizon), int(inst.horizon_ticks_ub))
    horizon_bins = int((horizon + bin_ticks - 1) // bin_ticks)

    use_bits = (inst.comm_bytes is not None) and (inst.physical_topology is not None) and (inst.t_fwd_s is not None)
    tau_s = (float(bin_ticks) / float(tick_scale)) * float(inst.t_fwd_s) if use_bits else None

    # Capacity per bin (per link): either normalized "tick-work" units (legacy), or real bits.
    cap_bin_ticks = int(bin_ticks)
    cap_bits_by_link: Dict[str, int] = {}
    max_cap_bits = 0
    if use_bits:
        assert tau_s is not None
        for rid, bw in inst.physical_topology.link_bandwidth_bps.items():
            cap_bits = int(round(float(bw) * float(tau_s)))
            cap_bits_by_link[rid] = max(1, cap_bits)
            max_cap_bits = max(max_cap_bits, cap_bits_by_link[rid])
        if max_cap_bits <= 0:
            raise ValueError("invalid topology link capacities")

    model = cp_model.CpModel()

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}

    # Fair-share variables
    comm_start_bin: Dict[OpId, "cp_model.IntVar"] = {}
    comm_end_bin: Dict[OpId, "cp_model.IntVar"] = {}
    comm_dur_bins: Dict[OpId, "cp_model.IntVar"] = {}
    comm_x: Dict[Tuple[OpId, int], "cp_model.IntVar"] = {}
    comm_active: Dict[Tuple[OpId, int], "cp_model.BoolVar"] = {}

    # Build time vars + intervals.
    for op, dur in durations.items():
        if op.kind == "comm":
            # ticks (for deps / stage-occupancy)
            s_tick = model.NewIntVar(0, horizon, f"s_{op.name}")
            e_tick = model.NewIntVar(0, horizon, f"e_{op.name}")
            # bins (for fair-share accounting)
            s_bin = model.NewIntVar(0, horizon_bins, f"sb_{op.name}")
            e_bin = model.NewIntVar(0, horizon_bins, f"eb_{op.name}")
            d_bin = model.NewIntVar(1, horizon_bins, f"db_{op.name}")
            model.Add(d_bin == e_bin - s_bin)
            # Align to bin boundaries in ticks.
            model.Add(s_tick == s_bin * bin_ticks)
            model.Add(e_tick == e_bin * bin_ticks)
            # Duration in ticks derived from bins.
            d_tick = model.NewIntVar(bin_ticks, horizon, f"d_{op.name}")
            model.Add(d_tick == d_bin * bin_ticks)
            model.Add(e_tick == s_tick + d_tick)
            itv = model.NewIntervalVar(s_tick, d_tick, e_tick, f"itv_{op.name}")

            start[op] = s_tick
            end[op] = e_tick
            interval[op] = itv
            comm_start_bin[op] = s_bin
            comm_end_bin[op] = e_bin
            comm_dur_bins[op] = d_bin
        else:
            s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
            e_var = model.NewIntVar(0, horizon, f"e_{op.name}")
            d = to_int(dur)
            model.Add(e_var == s_var + d)
            itv = model.NewIntervalVar(s_var, d, e_var, f"itv_{op.name}")
            start[op] = s_var
            end[op] = e_var
            interval[op] = itv

    # Precedence constraints
    for op, ds in deps.items():
        for dep in ds:
            model.Add(start[op] >= end[dep])

    # Optional symmetry-breaking: enforce microbatch order within each op stream.
    if inst.enforce_microbatch_order:
        for s in range(inst.stages):
            for m in range(1, inst.microbatches):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        for s in range(inst.stages - 1):
            for m in range(1, inst.microbatches):
                cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                model.Add(start[cf_cur] >= end[cf_prev])
                model.Add(start[cb_cur] >= end[cb_prev])

    # Resource constraints
    # - Keep stage NoOverlap semantics unchanged.
    # - For link_* resources, do NOT add NoOverlap (comm ops may overlap under fair-share).
    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        for rid in _resources_for_op(inst, op):
            if op.kind == "comm" and _is_link_resource_id(str(rid)):
                continue
            res_to_ops.setdefault(rid, []).append(interval[op])
    for rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # Memory cumulative (strict semantics): activation lifetime [end(F), start(B)+eps)
    for s in range(inst.stages):
        act_itvs = []
        demands = []
        for m in range(inst.microbatches):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            demands.append(1)
        model.AddCumulative(act_itvs, demands, int(inst.mem_caps[s]))

    # Fair-share accounting on each link per bin.
    link_to_comms: Dict[str, List[OpId]] = {}
    for op in durations:
        if op.kind != "comm":
            continue
        for rid in _resources_for_op(inst, op):
            if not _is_link_resource_id(str(rid)):
                continue
            link_to_comms.setdefault(str(rid), []).append(op)

    # Per-comm: active bins, transmitted work per bin, and total work requirement.
    for op in durations:
        if op.kind != "comm":
            continue
        # active bins must cover exactly the comm duration in bins.
        d_bin = comm_dur_bins[op]
        act_sum = []
        for b in range(horizon_bins):
            a = model.NewBoolVar(f"active_{op.name}_b{b}")
            comm_active[(op, b)] = a
            act_sum.append(a)

            # Enforce a <-> (s_bin <= b and e_bin >= b+1) so the active bins are exactly the
            # contiguous range [s_bin, e_bin).
            b1 = model.NewBoolVar(f"sb_le_{op.name}_b{b}")
            model.Add(comm_start_bin[op] <= b).OnlyEnforceIf(b1)
            model.Add(comm_start_bin[op] > b).OnlyEnforceIf(b1.Not())
            b2 = model.NewBoolVar(f"eb_ge_{op.name}_b{b}")
            model.Add(comm_end_bin[op] >= b + 1).OnlyEnforceIf(b2)
            model.Add(comm_end_bin[op] < b + 1).OnlyEnforceIf(b2.Not())
            model.AddBoolAnd([b1, b2]).OnlyEnforceIf(a)
            model.AddBoolOr([b1.Not(), b2.Not()]).OnlyEnforceIf(a.Not())

            # x is the amount sent in this bin:
            # - legacy mode: in tick-work units (0..bin_ticks)
            # - bits mode: in bits (0..max_cap_bits)
            x_ub = int(max_cap_bits) if use_bits else int(cap_bin_ticks)
            x = model.NewIntVar(0, x_ub, f"x_{op.name}_b{b}")
            comm_x[(op, b)] = x
            model.Add(x == 0).OnlyEnforceIf(a.Not())

            if use_bits:
                # Avoid degenerate solutions where a comm is marked active but makes no progress.
                model.Add(x >= 1).OnlyEnforceIf(a)

        model.Add(sum(act_sum) == d_bin)

        # Total transmitted work requirement.
        if use_bits:
            assert inst.comm_bytes is not None and inst.physical_topology is not None
            assert op.src is not None and op.dst is not None
            key = (int(op.src), int(op.dst))
            bottleneck = int(inst.physical_topology.stage_path_bottleneck_bps.get(key, 0))
            delay_s = float(inst.physical_topology.stage_path_delay_s.get(key, 0.0))
            if bottleneck <= 0:
                raise ValueError(f"invalid bottleneck bandwidth for stage path {key}")
            bits = int(inst.comm_bytes) * 8
            # Conservative modeling of per-link propagation delay as additional serialization work.
            delay_equiv_bits = int(round(delay_s * float(bottleneck)))
            work_bits = int(bits + max(0, delay_equiv_bits))
            model.Add(sum(comm_x[(op, b)] for b in range(horizon_bins)) >= work_bits)
        else:
            base_work = int(to_int(float(inst.t_comm)))
            model.Add(sum(comm_x[(op, b)] for b in range(horizon_bins)) >= base_work)

    # Per-link per-bin: compute k (active flow count) and enforce per-flow fair-share upper bounds.
    # Implementation detail: avoid a K-sized one-hot per (link,bin). Instead, use AddElement
    # to map k -> share (= floor(cap/k)), then add x <= share for each comm op on the link.
    for rid, ops in link_to_comms.items():
        K = int(len(ops))
        if K <= 0:
            continue

        cap = int(cap_bits_by_link[rid]) if use_bits else int(cap_bin_ticks)
        # share_values[k] = per-flow share when k flows are active.
        # k=0 is a don't-care (no active flows => all x forced to 0), so set it to cap.
        share_values = [cap] + [int(cap // n) for n in range(1, K + 1)]

        for b in range(horizon_bins):
            k = model.NewIntVar(0, K, f"k_{rid}_b{b}")
            model.Add(k == sum(comm_active[(op, b)] for op in ops))

            share = model.NewIntVar(0, cap, f"share_{rid}_b{b}")
            model.AddElement(k, share_values, share)

            for op in ops:
                model.Add(comm_x[(op, b)] <= share)

    # Objective: minimize makespan = max end of B at stage 0
    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(inst.microbatches)]
    model.AddMaxEquality(makespan, end_b0)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)
    if CP_SAT_LOG:
        solver.parameters.log_search_progress = True

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no feasible schedule found (status={solver.StatusName(status)})")
    if status != cp_model.OPTIMAL:
        raise RuntimeError("solver did not prove optimal within time limit")

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / tick_scale
        en = solver.Value(end[op]) / tick_scale
        sched.append(ScheduledOp(op=op, start=st, end=en))
    ms = solver.Value(makespan) / tick_scale
    return sched, float(ms)


def _solve_optimal_fairshare_bins_with_r_save_once(
    inst: Instance,
    *,
    time_limit_s: float,
    seed: int,
    workers: int,
    hint_schedule: Optional[List[ScheduledOp]] = None,
    hint_r_save_scaled: Optional[List[int]] = None,
    hint_comm_x_by_bin: Optional[Dict[Tuple[OpId, int], int]] = None,
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Single CP-SAT run: tau-bin fair-share + jointly optimize per-stage r_save.

    Returns (schedule, makespan, r_save_scaled_per_stage). Raises if OPTIMAL is not proven.
    """
    try:
        from ortools.sat.python import cp_model
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ortools is required: pip install ortools") from e

    if inst.comm_send_recv_stream:
        raise ValueError("comm_fairshare_bin_ticks is incompatible with comm_send_recv_stream")
    if inst.comm_competition_pairs:
        raise ValueError("comm_fairshare_bin_ticks is incompatible with comm_competition_pairs")
    bin_ticks = int(inst.comm_fairshare_bin_ticks) if inst.comm_fairshare_bin_ticks is not None else 0
    if bin_ticks <= 0:
        raise ValueError("comm_fairshare_bin_ticks must be positive when enabled")

    durations, deps = build_ops_and_deps(inst)
    tick_scale, mem_eps_ticks = _cp_sat_tick_scale(inst)

    r_scale = int(R_SAVE_SCALE)
    if tick_scale % r_scale != 0:
        raise RuntimeError("CP_SAT_SCALE must be divisible by R_SAVE_SCALE")
    r_to_time = tick_scale // r_scale

    def to_int(x: float) -> int:
        return int(round(float(x) * tick_scale))

    # Conservative horizon: assume worst-case backward time 3.0, and comm rounded up to bin.
    S = int(inst.stages)
    N = int(inst.microbatches)
    base_comm_ticks = to_int(float(inst.t_comm))
    comm_ticks_rounded = int(((base_comm_ticks + bin_ticks - 1) // bin_ticks) * bin_ticks)
    eff_t_comm = float(comm_ticks_rounded) / float(tick_scale)
    max_delay = 0.0
    for op, dur in durations.items():
        if op.kind == "delay":
            max_delay = max(float(max_delay), float(dur))
    base = S * (float(inst.t_fwd) + 3.0) + 2 * (S - 1) * (eff_t_comm + float(max_delay))
    horizon = to_int(N * base + 20) + 1 + int(mem_eps_ticks)
    if inst.horizon_ticks_ub is not None:
        horizon = min(int(horizon), int(inst.horizon_ticks_ub))
    horizon_bins = int((horizon + bin_ticks - 1) // bin_ticks)

    use_bits = (inst.comm_bytes is not None) and (inst.physical_topology is not None) and (inst.t_fwd_s is not None)
    tau_s = (float(bin_ticks) / float(tick_scale)) * float(inst.t_fwd_s) if use_bits else None
    cap_bin_ticks = int(bin_ticks)
    cap_bits_by_link: Dict[str, int] = {}
    max_cap_bits = 0
    if use_bits:
        assert tau_s is not None
        for rid, bw in inst.physical_topology.link_bandwidth_bps.items():
            cap_bits = int(round(float(bw) * float(tau_s)))
            cap_bits_by_link[rid] = max(1, cap_bits)
            max_cap_bits = max(max_cap_bits, cap_bits_by_link[rid])
        if max_cap_bits <= 0:
            raise ValueError("invalid topology link capacities")

    model = cp_model.CpModel()

    r_save: List["cp_model.IntVar"] = [model.NewIntVar(0, r_scale, f"r_save_s{s}") for s in range(S)]
    model.AddDecisionStrategy(r_save, cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)

    if hint_r_save_scaled is not None and len(hint_r_save_scaled) == S:
        for s in range(S):
            v = int(max(0, min(r_scale, int(hint_r_save_scaled[s]))))
            model.AddHint(r_save[s], v)

    start: Dict[OpId, "cp_model.IntVar"] = {}
    end: Dict[OpId, "cp_model.IntVar"] = {}
    interval: Dict[OpId, "cp_model.IntervalVar"] = {}

    comm_start_bin: Dict[OpId, "cp_model.IntVar"] = {}
    comm_end_bin: Dict[OpId, "cp_model.IntVar"] = {}
    comm_dur_bins: Dict[OpId, "cp_model.IntVar"] = {}
    comm_x: Dict[Tuple[OpId, int], "cp_model.IntVar"] = {}
    comm_active: Dict[Tuple[OpId, int], "cp_model.BoolVar"] = {}

    for op, dur in durations.items():
        if op.kind == "comm":
            s_tick = model.NewIntVar(0, horizon, f"s_{op.name}")
            e_tick = model.NewIntVar(0, horizon, f"e_{op.name}")

            s_bin = model.NewIntVar(0, horizon_bins, f"sb_{op.name}")
            e_bin = model.NewIntVar(0, horizon_bins, f"eb_{op.name}")
            d_bin = model.NewIntVar(1, horizon_bins, f"db_{op.name}")
            model.Add(d_bin == e_bin - s_bin)

            model.Add(s_tick == s_bin * bin_ticks)
            model.Add(e_tick == e_bin * bin_ticks)

            d_tick = model.NewIntVar(bin_ticks, horizon, f"d_{op.name}")
            model.Add(d_tick == d_bin * bin_ticks)
            model.Add(e_tick == s_tick + d_tick)
            itv = model.NewIntervalVar(s_tick, d_tick, e_tick, f"itv_{op.name}")

            start[op] = s_tick
            end[op] = e_tick
            interval[op] = itv
            comm_start_bin[op] = s_bin
            comm_end_bin[op] = e_bin
            comm_dur_bins[op] = d_bin
            continue

        s_var = model.NewIntVar(0, horizon, f"s_{op.name}")
        e_var = model.NewIntVar(0, horizon, f"e_{op.name}")
        if op.kind == "comp" and op.phase == "B":
            dur_var = model.NewIntVar(2 * tick_scale, 3 * tick_scale, f"d_{op.name}")
            model.Add(dur_var == 3 * tick_scale - r_save[int(op.stage)] * r_to_time)
            model.Add(e_var == s_var + dur_var)
            itv = model.NewIntervalVar(s_var, dur_var, e_var, f"itv_{op.name}")
        else:
            d = to_int(dur)
            model.Add(e_var == s_var + d)
            itv = model.NewIntervalVar(s_var, d, e_var, f"itv_{op.name}")
        start[op] = s_var
        end[op] = e_var
        interval[op] = itv

    # Optional schedule hint (helps find the first feasible solution).
    if hint_schedule is not None:
        for item in hint_schedule:
            op = item.op
            if op not in start:
                continue
            st = int(round(float(item.start) * float(tick_scale)))
            st = max(0, min(int(horizon), st))
            model.AddHint(start[op], st)
            en = int(round(float(item.end) * float(tick_scale)))
            en = max(0, min(int(horizon), en))
            model.AddHint(end[op], en)
            if op.kind == "comm":
                # Align comm hints to bins.
                sb = int(st // bin_ticks)
                sb = max(0, min(int(horizon_bins), sb))
                model.AddHint(comm_start_bin[op], sb)
                eb = int(en // bin_ticks)
                eb = max(0, min(int(horizon_bins), eb))
                model.AddHint(comm_end_bin[op], eb)
                db = int(max(1, eb - sb))
                db = max(1, min(int(horizon_bins), db))
                model.AddHint(comm_dur_bins[op], db)

    for op, ds in deps.items():
        for dep in ds:
            model.Add(start[op] >= end[dep])

    if inst.enforce_microbatch_order:
        for s in range(inst.stages):
            for m in range(1, inst.microbatches):
                f_prev = OpId(kind="comp", phase="F", microbatch=m - 1, stage=s)
                f_cur = OpId(kind="comp", phase="F", microbatch=m, stage=s)
                b_prev = OpId(kind="comp", phase="B", microbatch=m - 1, stage=s)
                b_cur = OpId(kind="comp", phase="B", microbatch=m, stage=s)
                model.Add(start[f_cur] >= end[f_prev])
                model.Add(start[b_cur] >= end[b_prev])

        for s in range(inst.stages - 1):
            for m in range(1, inst.microbatches):
                cf_prev = OpId(kind="comm", phase="F", microbatch=m - 1, stage=-1, src=s, dst=s + 1)
                cf_cur = OpId(kind="comm", phase="F", microbatch=m, stage=-1, src=s, dst=s + 1)
                cb_prev = OpId(kind="comm", phase="B", microbatch=m - 1, stage=-1, src=s + 1, dst=s)
                cb_cur = OpId(kind="comm", phase="B", microbatch=m, stage=-1, src=s + 1, dst=s)
                model.Add(start[cf_cur] >= end[cf_prev])
                model.Add(start[cb_cur] >= end[cb_prev])

    # Resources: keep stage NoOverlap; do not add NoOverlap on link resources.
    res_to_ops: Dict[str, List["cp_model.IntervalVar"]] = {}
    for op in durations:
        for rid in _resources_for_op(inst, op):
            if op.kind == "comm" and _is_link_resource_id(str(rid)):
                continue
            res_to_ops.setdefault(str(rid), []).append(interval[op])
    for _rid, itvs in res_to_ops.items():
        model.AddNoOverlap(itvs)

    # Activation memory cumulative (strict semantics): demand=r_save[s] (scaled), cap=mem_caps[s]*r_scale
    for s in range(inst.stages):
        act_itvs = []
        demands = []
        for m in range(inst.microbatches):
            f = OpId(kind="comp", phase="F", microbatch=m, stage=s)
            b = OpId(kind="comp", phase="B", microbatch=m, stage=s)
            act_start = end[f]
            act_end = model.NewIntVar(0, horizon, f"act_end_s{s}_m{m}")
            model.Add(act_end == start[b] + mem_eps_ticks)
            size = model.NewIntVar(0, horizon, f"act_size_s{s}_m{m}")
            model.Add(size == act_end - act_start)
            itv = model.NewIntervalVar(act_start, size, act_end, f"act_s{s}_m{m}")
            act_itvs.append(itv)
            demands.append(r_save[s])
        model.AddCumulative(act_itvs, demands, int(inst.mem_caps[s]) * r_scale)

    # Fair-share accounting on each physical link per bin.
    link_to_comms: Dict[str, List[OpId]] = {}
    for op in durations:
        if op.kind != "comm":
            continue
        for rid in _resources_for_op(inst, op):
            if not _is_link_resource_id(str(rid)):
                continue
            link_to_comms.setdefault(str(rid), []).append(op)

    for op in durations:
        if op.kind != "comm":
            continue
        d_bin = comm_dur_bins[op]
        act_sum = []
        for b in range(horizon_bins):
            a = model.NewBoolVar(f"active_{op.name}_b{b}")
            comm_active[(op, b)] = a
            act_sum.append(a)

            b1 = model.NewBoolVar(f"sb_le_{op.name}_b{b}")
            model.Add(comm_start_bin[op] <= b).OnlyEnforceIf(b1)
            model.Add(comm_start_bin[op] > b).OnlyEnforceIf(b1.Not())
            b2 = model.NewBoolVar(f"eb_ge_{op.name}_b{b}")
            model.Add(comm_end_bin[op] >= b + 1).OnlyEnforceIf(b2)
            model.Add(comm_end_bin[op] < b + 1).OnlyEnforceIf(b2.Not())
            model.AddBoolAnd([b1, b2]).OnlyEnforceIf(a)
            model.AddBoolOr([b1.Not(), b2.Not()]).OnlyEnforceIf(a.Not())

            x_ub = int(max_cap_bits) if use_bits else int(cap_bin_ticks)
            x = model.NewIntVar(0, x_ub, f"x_{op.name}_b{b}")
            comm_x[(op, b)] = x
            model.Add(x == 0).OnlyEnforceIf(a.Not())

        model.Add(sum(act_sum) == d_bin)

        if use_bits:
            assert inst.comm_bytes is not None and inst.physical_topology is not None
            assert op.src is not None and op.dst is not None
            key = (int(op.src), int(op.dst))
            bottleneck = int(inst.physical_topology.stage_path_bottleneck_bps.get(key, 0))
            delay_s = float(inst.physical_topology.stage_path_delay_s.get(key, 0.0))
            if bottleneck <= 0:
                raise ValueError(f"invalid bottleneck bandwidth for stage path {key}")
            bits = int(inst.comm_bytes) * 8
            delay_equiv_bits = int(round(delay_s * float(bottleneck)))
            work_bits = int(bits + max(0, delay_equiv_bits))
            model.Add(sum(comm_x[(op, b)] for b in range(horizon_bins)) >= work_bits)
        else:
            base_work = int(to_int(float(inst.t_comm)))
            model.Add(sum(comm_x[(op, b)] for b in range(horizon_bins)) >= base_work)

    for rid, ops in link_to_comms.items():
        K = int(len(ops))
        if K <= 0:
            continue

        cap = int(cap_bits_by_link[rid]) if use_bits else int(cap_bin_ticks)
        share_values = [cap] + [int(cap // n) for n in range(1, K + 1)]

        for b in range(horizon_bins):
            k = model.NewIntVar(0, K, f"k_{rid}_b{b}")
            model.Add(k == sum(comm_active[(op, b)] for op in ops))

            share = model.NewIntVar(0, cap, f"share_{rid}_b{b}")
            model.AddElement(k, share_values, share)

            for op in ops:
                model.Add(comm_x[(op, b)] <= share)

    makespan = model.NewIntVar(0, horizon, "makespan")
    end_b0 = [end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(inst.microbatches)]
    model.AddMaxEquality(makespan, end_b0)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(max(1, workers))
    solver.parameters.random_seed = int(seed)
    solver.parameters.search_branching = cp_model.FIXED_SEARCH

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # Most commonly: UNKNOWN (time limit hit before any solution).
        raise RuntimeError(f"no feasible schedule found (status={solver.StatusName(status)})")
    if status != cp_model.OPTIMAL:
        raise RuntimeError("solver did not prove optimal within time limit")

    r_vals = [int(solver.Value(v)) for v in r_save]

    sched: List[ScheduledOp] = []
    for op in durations:
        st = solver.Value(start[op]) / tick_scale
        en = solver.Value(end[op]) / tick_scale
        sched.append(ScheduledOp(op=op, start=st, end=en))
    ms = solver.Value(makespan) / tick_scale
    return sched, float(ms), r_vals


def solve_optimal_fairshare_with_r_save(
    inst: Instance,
    *,
    time_limit_s: float,
    seed: int = 0,
    hint_schedule: Optional[List[ScheduledOp]] = None,
    hint_r_save_scaled: Optional[List[int]] = None,
    hint_comm_x_by_bin: Optional[Dict[Tuple[OpId, int], int]] = None,
) -> Tuple[List[ScheduledOp], float, List[int]]:
    """Retry wrapper for `_solve_optimal_fairshare_bins_with_r_save_once()`.

    Returns (schedule, makespan, r_save_scaled_per_stage).
    """
    max_workers = max(1, min(8, os.cpu_count() or 1))
    configs = [
        (seed, max_workers),
        (seed + 1, max_workers),
        (seed, 1),
        (seed + 2, max_workers),
    ]
    total_budget = float(time_limit_s)
    t0 = time.time()
    last_err: Optional[Exception] = None
    for i, (s, w) in enumerate(configs):
        elapsed = time.time() - t0
        remaining = total_budget - elapsed
        if remaining <= 0:
            break
        per_try = max(1.0, remaining)
        try:
            return _solve_optimal_fairshare_bins_with_r_save_once(
                inst,
                time_limit_s=per_try,
                seed=s,
                workers=w,
                hint_schedule=hint_schedule,
                hint_r_save_scaled=hint_r_save_scaled,
                hint_comm_x_by_bin=hint_comm_x_by_bin,
            )
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(str(last_err) if last_err else "solver failed")


def write_visual_log(path: str, schedule: List[ScheduledOp]) -> None:
    lines: List[str] = []
    # stable order: by start then name
    schedule_sorted = sorted(schedule, key=lambda x: (x.start, x.op.kind, x.op.name))
    for s in schedule_sorted:
        if s.op.kind == "comp":
            lines.append(f"COMP_START {s.op.name} {s.start}")
            lines.append(f"COMP_FINISH {s.op.name} {s.end}")
        elif s.op.kind == "comm":
            lines.append(f"COMM_START {s.op.name} {s.start}")
            lines.append(f"COMM_FINISH {s.op.name} {s.end}")
        elif s.op.kind == "delay":
            lines.append(f"DELAY_START {s.op.name} {s.start}")
            lines.append(f"DELAY_FINISH {s.op.name} {s.end}")
        else:
            raise ValueError(f"unknown op kind: {s.op.kind}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_visual_log_send_recv(path: str, schedule: List[ScheduledOp]) -> None:
    """Write an *additional* visualization log that shows comm send/recv separately.

    The existing magellan_solver/core/visualizer.py parser understands:
      - COMP_START/COMP_FINISH with names like F_0_0 / B_0_0
      - COMM_START/COMM_FINISH with names like Comm_F_0_0_1

    To visualize send and recv separately without modifying visualizer.py, we emit:
      - send as the original comm op name (Comm_{phase}_{mb}_{src}_{dst})
      - recv as a second COMM op with a reversed direction name
        (Comm_{phase}_{mb}_{dst}_{src}) so it appears on the opposite-direction lane.

    Recv timing is taken from ScheduledOp.recv_start when available; otherwise it defaults
    to the comm op start time.
    """
    events: List[Tuple[float, str, str]] = []

    for item in schedule:
        op = item.op
        if op.kind == "comp":
            events.append((float(item.start), "COMP_START", op.name))
            events.append((float(item.end), "COMP_FINISH", op.name))
            continue

        if op.kind == "delay":
            events.append((float(item.start), "DELAY_START", op.name))
            events.append((float(item.end), "DELAY_FINISH", op.name))
            continue

        # send
        events.append((float(item.start), "COMM_START", op.name))
        events.append((float(item.end), "COMM_FINISH", op.name))

        # recv (reverse direction name)
        assert op.src is not None and op.dst is not None
        recv_start = float(item.recv_start) if item.recv_start is not None else float(item.start)
        recv_name = f"Comm_{op.phase}_{op.microbatch}_{op.dst}_{op.src}"
        events.append((recv_start, "COMM_START", recv_name))
        events.append((float(item.end), "COMM_FINISH", recv_name))

    # stable sort
    events.sort(key=lambda x: (x[0], x[1], x[2]))
    with open(path, "w", encoding="utf-8") as f:
        for ts, et, name in events:
            f.write(f"{et} {name} {ts}\n")


def _replay_fairshare_schedule_bins(inst: Instance, schedule: List[ScheduledOp]) -> Tuple[List[ScheduledOp], float]:
    """Deterministically replay a fair-share schedule in tau bins.

    This is used when `--render-html` is enabled: it replays the CP-SAT schedule under the
    same per-bin fair-share rules and produces a simulated schedule for side-by-side HTML.
    """
    if inst.comm_fairshare_bin_ticks is None or int(inst.comm_fairshare_bin_ticks) <= 0:
        raise ValueError("fairshare replay requires inst.comm_fairshare_bin_ticks")
    if inst.comm_send_recv_stream:
        raise ValueError("fairshare replay is incompatible with comm_send_recv_stream")
    if inst.comm_occupy_stage:
        raise ValueError("fairshare replay currently assumes comm_occupy_stage=False (default)")

    _durations, deps = build_ops_and_deps(inst)
    tick_scale, _mem_eps = _cp_sat_tick_scale(inst)
    bin_ticks = int(inst.comm_fairshare_bin_ticks)

    planned: Dict[OpId, Tuple[int, int]] = {}
    for item in schedule:
        planned[item.op] = (
            int(round(float(item.start) * float(tick_scale))),
            int(round(float(item.end) * float(tick_scale))),
        )

    stage_ops: Dict[int, List[OpId]] = {s: [] for s in range(int(inst.stages))}
    for op in planned:
        if op.kind == "comp":
            stage_ops[int(op.stage)].append(op)
    for s in stage_ops:
        stage_ops[s].sort(key=lambda o: (planned[o][0], o.phase, o.microbatch))

    delay_ops: List[OpId] = [op for op in planned.keys() if op.kind == "delay"]
    delay_ops.sort(key=lambda o: (planned[o][0], o.phase, o.microbatch, int(o.src or -1), int(o.dst or -1)))

    delay_ops: List[OpId] = [op for op in planned.keys() if op.kind == "delay"]
    delay_ops.sort(key=lambda o: (planned[o][0], o.phase, o.microbatch, int(o.src or -1), int(o.dst or -1)))

    delay_ops: List[OpId] = [op for op in planned.keys() if op.kind == "delay"]
    delay_ops.sort(key=lambda o: (planned[o][0], o.phase, o.microbatch, int(o.src or -1), int(o.dst or -1)))

    use_bits = (inst.comm_bytes is not None) and (inst.physical_topology is not None) and (inst.t_fwd_s is not None)
    cap_by_link: Dict[str, int] = {}
    if use_bits:
        tau_s = (float(bin_ticks) / float(tick_scale)) * float(inst.t_fwd_s)
        assert inst.physical_topology is not None
        for rid, bw in inst.physical_topology.link_bandwidth_bps.items():
            cap_by_link[rid] = max(1, int(round(float(bw) * float(tau_s))))
    else:
        for op in planned:
            if op.kind != "comm":
                continue
            for rid in _resources_for_op(inst, op):
                if _is_link_resource_id(str(rid)):
                    cap_by_link[str(rid)] = int(bin_ticks)

    comm_links: Dict[OpId, List[str]] = {}
    comm_work: Dict[OpId, int] = {}
    for op in planned:
        if op.kind != "comm":
            continue
        links = [str(r) for r in _resources_for_op(inst, op) if _is_link_resource_id(str(r))]
        if not links:
            raise ValueError(f"comm op has no link resources: {op}")
        comm_links[op] = links
        if use_bits:
            assert inst.comm_bytes is not None and inst.physical_topology is not None
            assert op.src is not None and op.dst is not None
            key = (int(op.src), int(op.dst))
            bottleneck = int(inst.physical_topology.stage_path_bottleneck_bps.get(key, 0))
            delay_s = float(inst.physical_topology.stage_path_delay_s.get(key, 0.0))
            if bottleneck <= 0:
                raise ValueError(f"invalid bottleneck bandwidth for stage path {key}")
            bits = int(inst.comm_bytes) * 8
            delay_equiv_bits = int(round(delay_s * float(bottleneck)))
            comm_work[op] = int(bits + max(0, delay_equiv_bits))
        else:
            comm_work[op] = int(round(float(inst.t_comm) * float(tick_scale)))

    done: set[OpId] = set()
    actual_start: Dict[OpId, int] = {}
    actual_end: Dict[OpId, int] = {}

    stage_idx: Dict[int, int] = {s: 0 for s in range(int(inst.stages))}
    running_comp: Dict[int, Tuple[OpId, int]] = {}

    running_delay: Dict[OpId, int] = {}

    comm_started: set[OpId] = set()
    comm_remaining: Dict[OpId, int] = {}
    comm_end_tick: Dict[OpId, int] = {}

    all_ops = list(planned.keys())

    def deps_done(op: OpId, t: int) -> bool:
        for d in deps.get(op, []):
            if d not in done:
                return False
            if int(actual_end[d]) > int(t):
                return False
        return True

    def next_planned_time(t: int) -> Optional[int]:
        v: Optional[int] = None
        for op in all_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t and (v is None or ps < v):
                v = ps
        return v

    t = 0
    guard = 0
    while len(done) < len(all_ops):
        guard += 1
        if guard > 2_000_000:
            raise RuntimeError("replay guard hit; potential infinite loop")

        # Finish compute.
        for s, (op, endt) in list(running_comp.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_comp[s]

        for op, endt in list(running_delay.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_delay[op]

        # Finish delay.
        for op, endt in list(running_delay.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_delay[op]

        # Finish comm.
        for op, endt in list(comm_end_tick.items()):
            if int(endt) == int(t) and op not in done:
                done.add(op)
                actual_end[op] = int(t)

        # Start compute (stage serial order).
        for s in range(int(inst.stages)):
            if s in running_comp:
                continue
            if stage_idx[s] >= len(stage_ops[s]):
                continue
            op = stage_ops[s][stage_idx[s]]
            if op in actual_start:
                stage_idx[s] += 1
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_comp[s] = (op, int(t + dur))
            stage_idx[s] += 1

        for op in delay_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_delay[op] = int(t + dur)

        for op in delay_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_delay[op] = int(t + dur)

        if (t % bin_ticks) == 0:
            # Start comm at bin boundary.
            for op in list(comm_links.keys()):
                if op in done or op in comm_started:
                    continue
                ps = int(planned[op][0])
                if ps > t:
                    continue
                if not deps_done(op, t):
                    continue
                comm_started.add(op)
                actual_start[op] = int(t)
                comm_remaining[op] = int(comm_work[op])

            active = [op for op in comm_started if (op not in done) and (comm_end_tick.get(op, 10**18) > t)]

            # Count active flows per link.
            k_by_link: Dict[str, int] = {}
            for rid in cap_by_link.keys():
                k_by_link[rid] = 0
            for op in active:
                for rid in comm_links[op]:
                    k_by_link[rid] = k_by_link.get(rid, 0) + 1

            # Per-op share is the min share across its links.
            share_by_op: Dict[OpId, int] = {}
            for op in active:
                shares = []
                for rid in comm_links[op]:
                    k = int(k_by_link.get(rid, 0))
                    if k <= 0:
                        continue
                    cap = int(cap_by_link.get(rid, 0))
                    shares.append(int(cap // k))
                share_by_op[op] = int(min(shares)) if shares else 0

            if active and any(int(share_by_op[op]) <= 0 for op in active):
                raise RuntimeError("replay stalled: some active comm has zero share in a bin")

            for op in active:
                comm_remaining[op] = int(comm_remaining[op] - share_by_op[op])
                if comm_remaining[op] <= 0 and op not in comm_end_tick:
                    comm_end_tick[op] = int(t + bin_ticks)

        # Next event time.
        candidates: List[int] = []
        if running_comp:
            candidates.append(min(endt for (_op, endt) in running_comp.values()))
        if running_delay:
            candidates.append(min(endt for endt in running_delay.values()))
        future_comm_ends = [endt for endt in comm_end_tick.values() if int(endt) > int(t)]
        if future_comm_ends:
            candidates.append(min(future_comm_ends))
        nxt_ps = next_planned_time(int(t))
        if nxt_ps is not None:
            candidates.append(int(nxt_ps))
        candidates.append(int(((t // bin_ticks) + 1) * bin_ticks))

        t_next = min(candidates) if candidates else None
        if t_next is None or int(t_next) <= int(t):
            raise RuntimeError("replay failed to advance time")
        t = int(t_next)

    sim_sched: List[ScheduledOp] = []
    for op in planned.keys():
        st = float(actual_start.get(op, planned[op][0])) / float(tick_scale)
        en = float(actual_end.get(op, planned[op][1])) / float(tick_scale)
        sim_sched.append(ScheduledOp(op=op, start=st, end=en))

    end_b0 = [actual_end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(int(inst.microbatches))]
    sim_ms = float(max(end_b0)) / float(tick_scale) if end_b0 else 0.0
    return sim_sched, sim_ms


def _replay_fairshare_schedule_bins_with_comm_x_hints(
    inst: Instance, schedule: List[ScheduledOp]
) -> Tuple[List[ScheduledOp], float, Dict[Tuple[OpId, int], int]]:
    """Replay fair-share schedule and also record per-bin transmitted work for comm ops.

    Returns (sim_sched, sim_ms, comm_x_hints) where comm_x_hints maps (op, bin_index) -> x.
    The x values match the replay rule: each active comm in the bin gets min_link_share.
    """
    if inst.comm_fairshare_bin_ticks is None or int(inst.comm_fairshare_bin_ticks) <= 0:
        raise ValueError("fairshare replay requires inst.comm_fairshare_bin_ticks")
    if inst.comm_send_recv_stream:
        raise ValueError("fairshare replay is incompatible with comm_send_recv_stream")
    if inst.comm_occupy_stage:
        raise ValueError("fairshare replay currently assumes comm_occupy_stage=False (default)")

    _durations, deps = build_ops_and_deps(inst)
    tick_scale, _mem_eps = _cp_sat_tick_scale(inst)
    bin_ticks = int(inst.comm_fairshare_bin_ticks)

    planned: Dict[OpId, Tuple[int, int]] = {}
    for item in schedule:
        planned[item.op] = (
            int(round(float(item.start) * float(tick_scale))),
            int(round(float(item.end) * float(tick_scale))),
        )

    stage_ops: Dict[int, List[OpId]] = {s: [] for s in range(int(inst.stages))}
    for op in planned:
        if op.kind == "comp":
            stage_ops[int(op.stage)].append(op)
    for s in stage_ops:
        stage_ops[s].sort(key=lambda o: (planned[o][0], o.phase, o.microbatch))

    delay_ops: List[OpId] = [op for op in planned.keys() if op.kind == "delay"]
    delay_ops.sort(key=lambda o: (planned[o][0], o.phase, o.microbatch, int(o.src or -1), int(o.dst or -1)))

    use_bits = (inst.comm_bytes is not None) and (inst.physical_topology is not None) and (inst.t_fwd_s is not None)
    cap_by_link: Dict[str, int] = {}
    if use_bits:
        tau_s = (float(bin_ticks) / float(tick_scale)) * float(inst.t_fwd_s)
        assert inst.physical_topology is not None
        for rid, bw in inst.physical_topology.link_bandwidth_bps.items():
            cap_by_link[rid] = max(1, int(round(float(bw) * float(tau_s))))
    else:
        for op in planned:
            if op.kind != "comm":
                continue
            for rid in _resources_for_op(inst, op):
                if _is_link_resource_id(str(rid)):
                    cap_by_link[str(rid)] = int(bin_ticks)

    comm_links: Dict[OpId, List[str]] = {}
    comm_work: Dict[OpId, int] = {}
    for op in planned:
        if op.kind != "comm":
            continue
        links = [str(r) for r in _resources_for_op(inst, op) if _is_link_resource_id(str(r))]
        if not links:
            raise ValueError(f"comm op has no link resources: {op}")
        comm_links[op] = links
        if use_bits:
            assert inst.comm_bytes is not None and inst.physical_topology is not None
            assert op.src is not None and op.dst is not None
            key = (int(op.src), int(op.dst))
            bottleneck = int(inst.physical_topology.stage_path_bottleneck_bps.get(key, 0))
            delay_s = float(inst.physical_topology.stage_path_delay_s.get(key, 0.0))
            if bottleneck <= 0:
                raise ValueError(f"invalid bottleneck bandwidth for stage path {key}")
            bits = int(inst.comm_bytes) * 8
            delay_equiv_bits = int(round(delay_s * float(bottleneck)))
            comm_work[op] = int(bits + max(0, delay_equiv_bits))
        else:
            comm_work[op] = int(round(float(inst.t_comm) * float(tick_scale)))

    done: set[OpId] = set()
    actual_start: Dict[OpId, int] = {}
    actual_end: Dict[OpId, int] = {}

    stage_idx: Dict[int, int] = {s: 0 for s in range(int(inst.stages))}
    running_comp: Dict[int, Tuple[OpId, int]] = {}

    running_delay: Dict[OpId, int] = {}

    comm_started: set[OpId] = set()
    comm_remaining: Dict[OpId, int] = {}
    comm_end_tick: Dict[OpId, int] = {}

    comm_x_hints: Dict[Tuple[OpId, int], int] = {}

    all_ops = list(planned.keys())

    def deps_done(op: OpId, t: int) -> bool:
        for d in deps.get(op, []):
            if d not in done:
                return False
            if int(actual_end[d]) > int(t):
                return False
        return True

    def next_planned_time(t: int) -> Optional[int]:
        v: Optional[int] = None
        for op in all_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t and (v is None or ps < v):
                v = ps
        return v

    t = 0
    guard = 0
    while len(done) < len(all_ops):
        guard += 1
        if guard > 2_000_000:
            raise RuntimeError("replay guard hit; potential infinite loop")

        for s, (op, endt) in list(running_comp.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_comp[s]

        for op, endt in list(running_delay.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_delay[op]

        for op, endt in list(running_delay.items()):
            if int(endt) == int(t):
                done.add(op)
                actual_end[op] = int(t)
                del running_delay[op]

        for op, endt in list(comm_end_tick.items()):
            if int(endt) == int(t) and op not in done:
                done.add(op)
                actual_end[op] = int(t)

        for s in range(int(inst.stages)):
            if s in running_comp:
                continue
            if stage_idx[s] >= len(stage_ops[s]):
                continue
            op = stage_ops[s][stage_idx[s]]
            if op in actual_start:
                stage_idx[s] += 1
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_comp[s] = (op, int(t + dur))
            stage_idx[s] += 1

        for op in delay_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_delay[op] = int(t + dur)

        for op in delay_ops:
            if op in done or op in actual_start:
                continue
            ps = int(planned[op][0])
            if ps > t:
                continue
            if not deps_done(op, t):
                continue
            dur = int(planned[op][1] - planned[op][0])
            actual_start[op] = int(t)
            running_delay[op] = int(t + dur)

        if (t % bin_ticks) == 0:
            for op in list(comm_links.keys()):
                if op in done or op in comm_started:
                    continue
                ps = int(planned[op][0])
                if ps > t:
                    continue
                if not deps_done(op, t):
                    continue
                comm_started.add(op)
                actual_start[op] = int(t)
                comm_remaining[op] = int(comm_work[op])

            active = [op for op in comm_started if (op not in done) and (comm_end_tick.get(op, 10**18) > t)]

            k_by_link: Dict[str, int] = {rid: 0 for rid in cap_by_link.keys()}
            for op in active:
                for rid in comm_links[op]:
                    k_by_link[rid] = k_by_link.get(rid, 0) + 1

            share_by_op: Dict[OpId, int] = {}
            for op in active:
                shares = []
                for rid in comm_links[op]:
                    k = int(k_by_link.get(rid, 0))
                    if k <= 0:
                        continue
                    cap = int(cap_by_link.get(rid, 0))
                    shares.append(int(cap // k))
                share_by_op[op] = int(min(shares)) if shares else 0

            if active and any(int(share_by_op[op]) <= 0 for op in active):
                raise RuntimeError("replay stalled: some active comm has zero share in a bin")

            b_idx = int(t // bin_ticks)
            for op in active:
                x = int(share_by_op[op])
                comm_x_hints[(op, b_idx)] = x
                comm_remaining[op] = int(comm_remaining[op] - x)
                if comm_remaining[op] <= 0 and op not in comm_end_tick:
                    comm_end_tick[op] = int(t + bin_ticks)

        candidates: List[int] = []
        if running_comp:
            candidates.append(min(endt for (_op, endt) in running_comp.values()))
        if running_delay:
            candidates.append(min(endt for endt in running_delay.values()))
        future_comm_ends = [endt for endt in comm_end_tick.values() if int(endt) > int(t)]
        if future_comm_ends:
            candidates.append(min(future_comm_ends))
        nxt_ps = next_planned_time(int(t))
        if nxt_ps is not None:
            candidates.append(int(nxt_ps))
        candidates.append(int(((t // bin_ticks) + 1) * bin_ticks))

        t_next = min(candidates) if candidates else None
        if t_next is None or int(t_next) <= int(t):
            raise RuntimeError("replay failed to advance time")
        t = int(t_next)

    sim_sched: List[ScheduledOp] = []
    for op in planned.keys():
        st = float(actual_start.get(op, planned[op][0])) / float(tick_scale)
        en = float(actual_end.get(op, planned[op][1])) / float(tick_scale)
        sim_sched.append(ScheduledOp(op=op, start=st, end=en))

    end_b0 = [actual_end[OpId(kind="comp", phase="B", microbatch=m, stage=0)] for m in range(int(inst.microbatches))]
    sim_ms = float(max(end_b0)) / float(tick_scale) if end_b0 else 0.0
    return sim_sched, sim_ms, comm_x_hints


def write_stage_stream_orders(path: str, stages: int, schedule: List[ScheduledOp]) -> None:
    """Write a log that records per-stage execution order for:

    - compute ops (all comp ops on that stage)
    - send ops (comm ops whose src is that stage)
    - recv ops (comm ops whose dst is that stage)

    Orders are determined by (start_time, end_time, op_name) within each category.
    The output is JSON for easy downstream parsing.
    """
    any_recv_start = any((x.op.kind == "comm" and x.recv_start is not None) for x in schedule)

    by_stage = []
    for s in range(int(stages)):
        comp_items = []
        send_items = []
        recv_items = []
        comm_items = []
        for item in schedule:
            op = item.op
            if op.kind == "comp" and int(op.stage) == int(s):
                comp_items.append(
                    {
                        "name": op.name,
                        "phase": op.phase,
                        "microbatch": int(op.microbatch),
                        "start": float(item.start),
                        "end": float(item.end),
                    }
                )
            elif op.kind == "comm":
                assert op.src is not None and op.dst is not None
                if int(op.src) == int(s):
                    send_items.append(
                        {
                            "name": op.name,
                            "phase": op.phase,
                            "microbatch": int(op.microbatch),
                            "peer": int(op.dst),
                            "start": float(item.start),
                            "end": float(item.end),
                        }
                    )
                    if any_recv_start:
                        comm_items.append(
                            {
                                "name": op.name,
                                "direction": "send",
                                "phase": op.phase,
                                "microbatch": int(op.microbatch),
                                "peer": int(op.dst),
                                "start": float(item.start),
                                "end": float(item.end),
                            }
                        )
                if int(op.dst) == int(s):
                    rs = float(item.recv_start) if item.recv_start is not None else float(item.start)
                    recv_items.append(
                        {
                            "name": f"Comm_{op.phase}_{op.microbatch}_{op.src}_{op.dst}",
                            "phase": op.phase,
                            "microbatch": int(op.microbatch),
                            "peer": int(op.src),
                            "start": rs,
                            "end": float(item.end),
                        }
                    )
                    if any_recv_start:
                        recv_name = f"Comm_{op.phase}_{op.microbatch}_{op.dst}_{op.src}"
                        comm_items.append(
                            {
                                "name": recv_name,
                                "direction": "recv",
                                "phase": op.phase,
                                "microbatch": int(op.microbatch),
                                "peer": int(op.src),
                                "start": rs,
                                "end": float(item.end),
                            }
                        )

        comp_items.sort(key=lambda x: (x["start"], x["end"], x["name"]))
        send_items.sort(key=lambda x: (x["start"], x["end"], x["name"]))
        recv_items.sort(key=lambda x: (x["start"], x["end"], x["name"]))
        out = {"stage": int(s), "compute": comp_items, "send": send_items, "recv": recv_items}
        if any_recv_start:
            comm_items.sort(key=lambda x: (x["start"], x["end"], x["direction"], x["name"]))
            out["comm"] = comm_items
        by_stage.append(out)

    payload = {
        "stages": int(stages),
        "note": (
            "Per-stage order lists sorted by (start, end, name). recv.start uses ScheduledOp.recv_start when present, else comm.start. "
            "If comm send/recv streaming is enabled, an additional 'comm' list is included per stage with send+recv interleaved by time."
        ),
        "by_stage": by_stage,
    }

    import json

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _fmt_ratio(x: float) -> str:
    return f"{x*100:.1f}%"


def _peak_activation_memory_from_schedule(
    inst: Instance, schedule: List[ScheduledOp], *, alloc_before_release_on_ties: bool
) -> List[int]:
    """Compute peak activation memory per stage from a schedule.

    Activation definition:
    - alloc (+1) at end of forward compute F(m,s)
    - release (-1) at start of backward compute B(m,s)

    Tie handling controls the instantaneous peak at equal timestamps:
    - alloc_before_release_on_ties=True  : strict semantics (count instantaneous peak)
    - alloc_before_release_on_ties=False : half-open style (release first)
    """
    # events: (time, kind_order, delta, stage, op)
    # kind_order ensures stable tie-breaking.
    events: List[Tuple[float, int, int, int, OpId]] = []

    # Quantize timestamps to avoid spurious ordering flips from float rounding
    # (e.g., 0.3 vs 0.30000000000000004) which can falsely trigger underflow.
    def qt(x: float) -> float:
        return float(round(float(x), 12))

    alloc_order = 0 if alloc_before_release_on_ties else 1
    rel_order = 1 if alloc_before_release_on_ties else 0
    for item in schedule:
        op = item.op
        if op.kind != "comp":
            continue
        stage = int(op.stage)
        if op.phase == "F":
            events.append((qt(float(item.end)), alloc_order, +1, stage, op))
        else:
            events.append((qt(float(item.start)), rel_order, -1, stage, op))

    peaks = [0 for _ in range(inst.stages)]
    cur = [0 for _ in range(inst.stages)]
    events.sort(key=lambda x: (x[0], x[1]))
    for _t, _ord, delta, stage, op in events:
        cur[stage] += delta
        if cur[stage] < 0:
            raise RuntimeError(
                f"memory underflow at stage {stage} (t={_t}, op={op.name}); "
                "this usually means a backward starts before any forward has finished on that stage, "
                "or timestamps are not comparable without quantization"
            )
        peaks[stage] = max(peaks[stage], cur[stage])
    return peaks


def _validate_activation_memory(inst: Instance, schedule: List[ScheduledOp]) -> List[int]:
    """Validate activation memory does not exceed caps under the model's semantics.

    Returns peak memory per stage.
    """
    # Project-wide default: strict semantics (alloc before release on ties).
    peaks = _peak_activation_memory_from_schedule(inst, schedule, alloc_before_release_on_ties=True)
    for s, p in enumerate(peaks):
        if p > inst.mem_caps[s]:
            raise RuntimeError(f"activation memory cap violated at stage {s}: peak={p} cap={inst.mem_caps[s]}")
    return peaks


def search_counterexample(
    comm: float,
    mem_caps: List[int],
    stages: int,
    n_min: int,
    n_max: int,
    threshold: float,
    time_limit_s: float,
    bidir_link: bool,
    comm_occupy_stage: bool,
    lex_min_mem: bool,
    seed: int,
    enforce_microbatch_order: bool,
    comm_send_recv_stream: bool,
    comm_send_recv_split_streams: bool,
    comm_competition_pairs: Tuple[Tuple[str, str], ...] = (),
    comm_fairshare: bool = False,
    comm_tau_ms: float = 10.0,
    t_fwd_s: float = 1.0,
) -> Dict[str, object]:
    random.seed(seed)

    best = {
        "gap": -1.0,
        "n": None,
        "stages": int(stages),
        "greedy": None,
        "onef1b": None,
        "optimal": None,
        "sched_g": None,
        "sched_1f1b": None,
        "sched_o": None,
    }

    for n in range(n_min, n_max + 1):
        inst = Instance(
            stages=int(stages),
            microbatches=n,
            t_fwd=1.0,
            t_bwd=2.0,
            t_comm=float(comm),
            mem_caps=list(mem_caps),
            comm_bidirectional_shared=bool(bidir_link),
            comm_occupy_stage=bool(comm_occupy_stage),
            enforce_microbatch_order=bool(enforce_microbatch_order),
            comm_send_recv_stream=bool(comm_send_recv_stream),
            comm_send_recv_split_streams=bool(comm_send_recv_split_streams),
            comm_competition_pairs=tuple(comm_competition_pairs),
        )

        if bool(comm_fairshare):
            if inst.comm_send_recv_stream:
                raise ValueError("--comm-fairshare is incompatible with --comm-send-recv-stream")
            if inst.comm_competition_pairs:
                raise ValueError("--comm-fairshare is incompatible with --comm-competition-pair")
            tick_scale, _mem_eps = _cp_sat_tick_scale(inst)
            inst.comm_fairshare_bin_ticks = _fairshare_bin_ticks_from_tau_ms(
                tick_scale=int(tick_scale),
                t_fwd_s=float(t_fwd_s),
                tau_ms=float(comm_tau_ms),
            )

        g_sched, g_ms, _mem = greedy_schedule(inst)
        f1_sched, f1_ms, _mem1 = schedule_1f1b(inst)
        try:
            if lex_min_mem:
                o_sched, o_ms, _peaks = solve_optimal_lex_min_mem(inst, time_limit_s=time_limit_s, seed=seed)
            else:
                o_sched, o_ms = solve_optimal(inst, time_limit_s=time_limit_s, seed=seed)
        except RuntimeError:
            # if not proven optimal within time limit, skip
            continue

        gap = (g_ms - o_ms) / o_ms if o_ms > 0 else 0.0
        if gap > best["gap"]:
            best.update(
                {
                    "gap": gap,
                    "n": n,
                    "greedy": g_ms,
                    "onef1b": f1_ms,
                    "optimal": o_ms,
                    "sched_g": g_sched,
                    "sched_1f1b": f1_sched,
                    "sched_o": o_sched,
                }
            )

        if gap >= threshold:
            return best

    return best


def solve_single_instance(
    microbatches: int,
    comm: float,
    *,
    topo_folder: Optional[str] = None,
    comm_bytes: Optional[int] = None,
    mem_caps: List[int],
    stages: int,
    time_limit_s: float,
    bidir_link: bool,
    comm_occupy_stage: bool,
    lex_min_mem: bool,
    seed: int,
    report_mem_half_open: bool = False,
    enforce_microbatch_order: bool = True,
    optimize_r_save: bool = False,
    comm_send_recv_stream: bool = False,
    comm_send_recv_split_streams: bool = False,
    comm_competition_pairs: Tuple[Tuple[str, str], ...] = (),
    comm_fairshare: bool = False,
    comm_tau_ms: float = 10.0,
    t_fwd_s: float = 1.0,
    include_delay_ops: bool = False,
    prop_delay_units: Optional[List[float]] = None,
) -> Dict[str, object]:
    """Solve a single instance: run greedy and proven-optimal CP-SAT.

    Returns a dict containing schedules and makespans.
    Raises RuntimeError if the optimal solver cannot prove OPTIMAL within time limit.
    """
    physical_topology: Optional[PhysicalTopology] = None
    if topo_folder is not None:
        physical_topology = _load_physical_topology(str(topo_folder), stages=int(stages))

    inst = Instance(
        stages=int(stages),
        microbatches=int(microbatches),
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=float(comm),
        mem_caps=list(mem_caps),
        comm_bidirectional_shared=bool(bidir_link),
        comm_occupy_stage=bool(comm_occupy_stage),
        enforce_microbatch_order=bool(enforce_microbatch_order),
        comm_send_recv_stream=bool(comm_send_recv_stream),
        comm_send_recv_split_streams=bool(comm_send_recv_split_streams),
        comm_competition_pairs=tuple(comm_competition_pairs),
        topo_folder=str(topo_folder) if topo_folder is not None else None,
        comm_bytes=int(comm_bytes) if comm_bytes is not None else None,
        physical_topology=physical_topology,
        t_fwd_s=float(t_fwd_s),
        include_delay_ops=bool(include_delay_ops),
    )

    # If comm is specified by bytes+topology, override *each* comm op duration using the
    # path bottleneck bandwidth. This enables the non-fairshare, physical-link-exclusive model.
    # NOTE: we intentionally ignore propagation delay here (per user request).
    if (
        (not bool(comm_fairshare))
        and inst.physical_topology is not None
        and inst.comm_bytes is not None
        and inst.t_fwd_s is not None
        and (not bool(inst.comm_send_recv_stream))
    ):
        pair_units = _stagepair_comm_units_from_physical_topology(
            inst.physical_topology,
            stages=int(inst.stages),
            comm_bytes=int(inst.comm_bytes),
            t_fwd_s=float(inst.t_fwd_s),
            round_decimals=None,
        )
        inst.duration_overrides = _make_comm_overrides_from_stagepair_units(
            stages=int(inst.stages),
            microbatches=int(inst.microbatches),
            pair_comm_time_units=pair_units,
        )

    # Propagation delay: set durations for delay ops.
    # Priority: explicit CLI list > topology path delays > default 0.
    if bool(inst.include_delay_ops):
        delay_pair_units: Optional[Dict[Tuple[int, int], float]] = None

        if prop_delay_units is not None:
            vals = [float(x) for x in list(prop_delay_units)]
            expected_undirected = int(inst.stages) - 1
            expected_directed = 2 * (int(inst.stages) - 1)
            if len(vals) == 1:
                vals = [float(vals[0]) for _ in range(expected_undirected)]
            if len(vals) == expected_undirected:
                delay_pair_units = {}
                for s in range(int(inst.stages) - 1):
                    v = float(vals[s])
                    delay_pair_units[(s, s + 1)] = v
                    delay_pair_units[(s + 1, s)] = v
            elif len(vals) == expected_directed:
                delay_pair_units = {}
                for s in range(int(inst.stages) - 1):
                    delay_pair_units[(s, s + 1)] = float(vals[s])
                    delay_pair_units[(s + 1, s)] = float(vals[(int(inst.stages) - 1) + s])
            else:
                raise ValueError(
                    "--prop-delay must provide 1 value, S-1 values (undirected), or 2*(S-1) values (directed) "
                    f"(got {len(vals)} for stages={int(inst.stages)})"
                )
        elif inst.physical_topology is not None and inst.t_fwd_s is not None:
            delay_pair_units = _stagepair_delay_units_from_physical_topology(
                inst.physical_topology,
                stages=int(inst.stages),
                t_fwd_s=float(inst.t_fwd_s),
                round_decimals=None,
            )

        if delay_pair_units is not None:
            delay_overrides = _make_delay_overrides_from_stagepair_units(
                stages=int(inst.stages),
                microbatches=int(inst.microbatches),
                pair_delay_time_units=delay_pair_units,
            )
            if inst.duration_overrides is None:
                inst.duration_overrides = {}
            inst.duration_overrides.update(delay_overrides)

    if bool(comm_fairshare):
        if inst.comm_send_recv_stream:
            raise ValueError("--comm-fairshare is incompatible with --comm-send-recv-stream")
        if inst.comm_competition_pairs:
            raise ValueError("--comm-fairshare is incompatible with --comm-competition-pair")
        tick_scale, _mem_eps = _cp_sat_tick_scale(inst)
        inst.comm_fairshare_bin_ticks = _fairshare_bin_ticks_from_tau_ms(
            tick_scale=int(tick_scale),
            t_fwd_s=float(t_fwd_s),
            tau_ms=float(comm_tau_ms),
        )

    # Always build greedy schedule first: also used for hints / replay upper bounds.
    g_sched, g_ms, g_mem = greedy_schedule(inst)

    # Also build a 1F1B baseline schedule (compute order constrained; comm/delay same as greedy).
    f1_sched, f1_ms, f1_mem = schedule_1f1b(inst)

    hint_sched: Optional[List[ScheduledOp]] = None
    hint_r: Optional[List[int]] = None
    hint_comm_x: Optional[Dict[Tuple[OpId, int], int]] = None

    # In fair-share mode, replay the greedy schedule to get a feasible upper bound and a better hint schedule.
    if inst.comm_fairshare_bin_ticks is not None:
        try:
            sim_sched, sim_ms, comm_x_hints = _replay_fairshare_schedule_bins_with_comm_x_hints(inst, g_sched)
            hint_sched = sim_sched
            hint_comm_x = comm_x_hints
            # Shrink horizon using replay makespan upper bound (plus a bit of slack).
            tick_scale, _mem_eps = _cp_sat_tick_scale(inst)
            slack = int(inst.comm_fairshare_bin_ticks) * 10
            # Even when optimizing r_save, r_save=1.0 is always allowed, so the replay schedule
            # is itself a valid feasible upper bound. Keep only a small multiplicative slack.
            mult = 1.05
            inst.horizon_ticks_ub = int(round(float(sim_ms) * float(tick_scale) * float(mult))) + slack
        except Exception:
            hint_sched = None
            hint_comm_x = None
            inst.horizon_ticks_ub = None

    if optimize_r_save:
        if hint_sched is not None:
            # The greedy->replay hint schedule was generated under the baseline timing model
            # (equivalent to r_save=1.0). Hint r_save accordingly so backward durations match.
            hint_r = [int(R_SAVE_SCALE) for _ in range(int(inst.stages))]
        else:
            # Fallback: a conservative memory-friendly starting point.
            hint_r = []
            for s in range(int(inst.stages)):
                cap = int(inst.mem_caps[s])
                v = int((cap * int(R_SAVE_SCALE)) // max(1, int(inst.microbatches)))
                hint_r.append(int(max(0, min(int(R_SAVE_SCALE), v))))

    # Mode A: jointly optimize r_save (per stage) and schedule.
    # Per user request: still run the baseline greedy schedule that ignores recompute
    # (equivalent to r_save=1, i.e. activation demand=1 and backward time=2).
    r_save_scaled: Optional[List[int]] = None
    peak_mem: Optional[List[int]] = None
    if optimize_r_save:
        if inst.comm_fairshare_bin_ticks is not None:
            o_sched, o_ms, r_save_scaled = solve_optimal_fairshare_with_r_save(
                inst,
                time_limit_s=float(time_limit_s),
                seed=int(seed),
                hint_schedule=hint_sched,
                hint_r_save_scaled=hint_r,
                hint_comm_x_by_bin=hint_comm_x,
            )
        else:
            o_sched, o_ms, r_save_scaled = solve_optimal_with_r_save(inst, time_limit_s=float(time_limit_s), seed=int(seed))
    else:
        if lex_min_mem:
            o_sched, o_ms, peak_mem = solve_optimal_lex_min_mem(inst, time_limit_s=float(time_limit_s), seed=int(seed))
        else:
            o_sched, o_ms = solve_optimal(inst, time_limit_s=float(time_limit_s), seed=int(seed))

    gap = (float(g_ms) - o_ms) / o_ms if (g_ms is not None and o_ms > 0) else 0.0

    # Validate memory under the model's semantics.
    peak_g: Optional[List[int]] = None
    peak_1f: Optional[List[int]] = None
    peak_o: Optional[List[float]] = None
    mem_validation_error_greedy: Optional[str] = None
    mem_validation_error_1f1b: Optional[str] = None
    mem_validation_error_optimal: Optional[str] = None

    try:
        peak_g = _validate_activation_memory(inst, g_sched)
    except RuntimeError as e:
        mem_validation_error_greedy = str(e)

    try:
        peak_1f = _validate_activation_memory(inst, f1_sched)
    except RuntimeError as e:
        mem_validation_error_1f1b = str(e)

    try:
        if optimize_r_save:
            assert r_save_scaled is not None
            peak_o_scaled = _validate_activation_memory_with_r_save(inst, o_sched, r_save_scaled)
            peak_o = [p / R_SAVE_SCALE for p in peak_o_scaled]
        else:
            peak_o = [float(v) for v in _validate_activation_memory(inst, o_sched)]
    except RuntimeError as e:
        mem_validation_error_optimal = str(e)

    # Optional debug: half-open (release-before-alloc on ties)
    peak_o_half_open: Optional[List[int]] = None
    if report_mem_half_open and (not optimize_r_save):
        try:
            peak_o_half_open = _peak_activation_memory_from_schedule(inst, o_sched, alloc_before_release_on_ties=False)
        except RuntimeError:
            # If the schedule is invalid under either tie semantics, just omit the debug metric.
            peak_o_half_open = None

    r_save: Optional[List[float]] = None
    if optimize_r_save and r_save_scaled is not None:
        r_save = [v / R_SAVE_SCALE for v in r_save_scaled]

    return {
        "instance": inst,
        "stages": int(inst.stages),
        "n": int(microbatches),
        "comm": float(comm),
        "mem": list(mem_caps),
        "bidir_link": bool(bidir_link),
        "comm_occupy_stage": bool(comm_occupy_stage),
        "greedy": float(g_ms) if g_ms is not None else None,
        "onef1b": float(f1_ms) if f1_ms is not None else None,
        "optimal": float(o_ms),
        "gap": float(gap),
        "peak_mem": peak_mem,
        "peak_mem_greedy": peak_g,
        "peak_mem_1f1b": peak_1f,
        "peak_mem_optimal": peak_o,
        "peak_mem_optimal_half_open": peak_o_half_open,
        "mem_validation_error_greedy": mem_validation_error_greedy,
        "mem_validation_error_1f1b": mem_validation_error_1f1b,
        "mem_validation_error_optimal": mem_validation_error_optimal,
        "r_save": r_save,
        "sched_g": g_sched,
        "sched_1f1b": f1_sched,
        "sched_o": o_sched,
        "mem_timeline_g": g_mem,
        "mem_timeline_1f1b": f1_mem,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, default=4, help="number of pipeline stages")
    ap.add_argument(
        "--comm",
        type=float,
        default=None,
        help=(
            "communication time per comm op, in units of forward time (fwd=1). "
            "Required unless --comm-bytes is provided."
        ),
    )
    ap.add_argument(
        "--topo-folder",
        type=str,
        default=None,
        help=(
            "physical topology folder containing topology.txt and placement.txt (e.g. magellan_solver/topologies/*). "
            "Used with --comm-bytes and/or --comm-fairshare to model physical-link competition."
        ),
    )
    ap.add_argument(
        "--comm-bytes",
        type=int,
        default=None,
        help=(
            "communication payload size per comm op, in bytes. When provided together with --topo-folder, "
            "the script derives comm time (no-contention) and, under --comm-fairshare, per-bin link capacities from bandwidth."
        ),
    )
    ap.add_argument(
        "--include-delay",
        action="store_true",
        default=False,
        help=(
            "insert propagation delay ops: comm -> delay -> compute (delay has no resources and can overlap all ops). "
            "If --topo-folder is provided, delay defaults to the stage-pair path delay sum."
        ),
    )
    ap.add_argument(
        "--prop-delay",
        type=float,
        nargs="+",
        default=None,
        help=(
            "propagation delay durations in forward-time units. Provide 1 value to replicate, S-1 values for undirected adjacent pairs, "
            "or 2*(S-1) values for directed pairs (first forward 0->1.., then backward 1->0..). Only used when --include-delay is set."
        ),
    )
    ap.add_argument(
        "--mem",
        type=int,
        nargs="+",
        default=[6, 5, 4, 3],
        help="memory caps per stage (activation units). Provide 1 value to replicate, or S values.",
    )
    ap.add_argument(
        "--microbatches",
        type=int,
        default=None,
        help="solve a single instance with this microbatch count (disables search mode)",
    )
    ap.add_argument("--n-min", type=int, default=4)
    ap.add_argument("--n-max", type=int, default=14)
    ap.add_argument("--threshold", type=float, default=0.20)
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--lex-min-mem",
        action="store_true",
        help="within makespan-optimal solutions, lexicographically minimize peak activation memory (stage0, then stage1, ...) ",
    )
    ap.add_argument(
        "--optimize-r-save",
        action="store_true",
        default=False,
        help="mode A: optimize per-stage r_save in [0,1] (activation memory demand=r_save, backward time=3-r_save); only supported in single-instance mode",
    )
    link_group = ap.add_mutually_exclusive_group()
    link_group.add_argument(
        "--bidir-link",
        dest="bidir_link",
        action="store_true",
        help="share a single link resource per adjacent pair (forward/backward directions contend)",
    )
    link_group.add_argument(
        "--separate-link",
        dest="bidir_link",
        action="store_false",
        help="use separate link resources per direction (default)",
    )
    ap.set_defaults(bidir_link=False)
    ap.add_argument(
        "--comm-occupy-stage",
        dest="comm_occupy_stage",
        action="store_true",
        default=False,
        help="treat comm as occupying both endpoint stages (default off)",
    )
    ap.add_argument(
        "--comm-free-stage",
        dest="comm_occupy_stage",
        action="store_false",
        help="allow stage compute to overlap with comm (comm only uses link resource; default)",
    )
    ap.add_argument(
        "--comm-send-recv-stream",
        action="store_true",
        default=False,
        help=(
            "enable per-stage comm stream model: each comm is realized by a (send, recv) pair on stage-local comm streams; "
            "recv may start before send and ends with send. In this mode link-level competition is not modeled."
        ),
    )
    ap.add_argument(
        "--comm-send-recv-split-streams",
        action="store_true",
        default=False,
        help="requires --comm-send-recv-stream; use separate per-stage streams for send and recv (send can overlap recv)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="output root directory (default: current working directory). A subfolder will be created per run.",
    )
    ap.add_argument("--render-png", action="store_true", help="render PNG timelines using magellan_solver/core/visualizer.py")
    ap.add_argument("--render-html", action="store_true", help="render HTML timelines using magellan_solver/core/visualizer.py")
    ap.add_argument(
        "--enforce-microbatch-order",
        action="store_true",
        default=True,
        help="speedup: enforce microbatch order within each stage (F/B) and each directed comm stream",
    )
    ap.add_argument(
        "--comm-competition-pair",
        action="append",
        nargs=2,
        metavar=("LINK_A", "LINK_B"),
        default=[],
        help=(
            "enable dynamic bandwidth sharing between two link resources when their comm ops overlap. "
            "Repeatable. LINK spec examples: '0-1', '0->1', or 'link_0_1'. "
            "Constraint: each link can appear in at most one pair."
        ),
    )
    ap.add_argument(
        "--comm-fairshare",
        action="store_true",
        default=False,
        help=(
            "Enable tau-bin fair-share link model (scheme 1): comm ops on the same link may overlap and share per-bin capacity equally. "
            "Comm start/end are aligned to tau bins. Incompatible with --comm-send-recv-stream and --comm-competition-pair."
        ),
    )
    ap.add_argument(
        "--comm-tau-ms",
        type=float,
        default=5.0,
        help="Tau bin size in milliseconds for --comm-fairshare (default: 5ms).",
    )
    ap.add_argument(
        "--t-fwd-s",
        type=float,
        default=1.0,
        help=(
            "Seconds per forward unit (t_fwd==1). Used to convert --comm-tau-ms into CP-SAT ticks for --comm-fairshare. "
            "Default 1.0 means 10ms == 0.01 forward units."
        ),
    )
    ap.add_argument(
        "--report-mem-half-open",
        action="store_true",
        default=False,
        help="debug: also report peak activation memory with half-open tie handling (release before alloc)",
    )
    ap.add_argument(
        "--allow-out-of-scenario-comm",
        action="store_true",
        default=False,
        help="allow --comm outside [2,4] (original scenario constraint); may produce different regimes",
    )
    ap.add_argument(
        "--cp-sat-log",
        action="store_true",
        default=False,
        help="print CP-SAT search progress logs (useful when proving OPTIMAL takes long)",
    )
    args = ap.parse_args()

    global CP_SAT_LOG
    CP_SAT_LOG = bool(args.cp_sat_log)

    if args.stages <= 0:
        raise SystemExit("--stages must be positive")

    # Normalize memory caps: allow 1 value (replicate) or exactly S values.
    if len(args.mem) == 1:
        args.mem = [int(args.mem[0]) for _ in range(int(args.stages))]
    if len(args.mem) != int(args.stages):
        raise SystemExit(f"--mem must provide 1 value or exactly --stages values (got {len(args.mem)} for stages={args.stages})")

    if args.comm is not None and (args.comm_bytes is not None or args.topo_folder is not None):
        raise SystemExit("--comm cannot be combined with --comm-bytes/--topo-folder (pick one way to specify comm)")
    if (args.comm_bytes is None) != (args.topo_folder is None):
        raise SystemExit("--comm-bytes and --topo-folder must be provided together")
    if args.comm is None and args.comm_bytes is None:
        raise SystemExit("must provide either --comm or (--comm-bytes and --topo-folder)")

    # If comm is specified via bytes+topology, derive an equivalent no-contention comm time in forward units.
    physical_topology: Optional[PhysicalTopology] = None
    comm_value: float
    if args.comm is None:
        if float(args.t_fwd_s) <= 0.0:
            raise SystemExit("--t-fwd-s must be positive when using --comm-bytes")
        physical_topology = _load_physical_topology(str(args.topo_folder), stages=int(args.stages))
        bits = int(args.comm_bytes) * 8
        worst_s = 0.0
        for s in range(int(args.stages) - 1):
            for (src, dst) in ((s, s + 1), (s + 1, s)):
                bottleneck = int(physical_topology.stage_path_bottleneck_bps.get((src, dst), 0))
                if bottleneck <= 0:
                    raise SystemExit(f"invalid bottleneck bandwidth for stage path {(src, dst)}")
                # User-requested simplification: ignore propagation delay.
                t_s = float(bits) / float(bottleneck)
                worst_s = max(worst_s, t_s)
        comm_value = float(worst_s) / float(args.t_fwd_s)
    else:
        comm_value = float(args.comm)

    if not (2.0 <= float(comm_value) <= 4.0):
        # Original counterexample search assumed comm in [2,4]. For topology+bytes mode, comm is derived
        # from real bandwidth and may fall outside this range, so we only warn.
        if args.comm is not None and (not bool(args.allow_out_of_scenario_comm)):
            raise SystemExit("--comm must be in [2, 4] per scenario (or pass --allow-out-of-scenario-comm)")
        print(f"[warn] comm={comm_value} is outside the original scenario range [2,4]", file=sys.stderr)

    if args.microbatches is not None and args.microbatches <= 0:
        raise SystemExit("--microbatches must be positive")

    if bool(args.include_delay) and args.microbatches is None:
        raise SystemExit("--include-delay is only supported in single-instance mode; pass --microbatches")
    if args.prop_delay is not None and (not bool(args.include_delay)):
        raise SystemExit("--prop-delay requires --include-delay")

    # Parse and validate comm competition pairs.
    dummy_inst = Instance(
        stages=int(args.stages),
        microbatches=1,
        t_fwd=1.0,
        t_bwd=2.0,
        t_comm=float(comm_value),
        mem_caps=list(args.mem),
        comm_bidirectional_shared=bool(args.bidir_link),
        comm_occupy_stage=bool(args.comm_occupy_stage),
        comm_send_recv_stream=bool(args.comm_send_recv_stream),
        comm_send_recv_split_streams=bool(args.comm_send_recv_split_streams),
    )
    parsed_pairs: List[Tuple[str, str]] = []
    for a_spec, b_spec in list(args.comm_competition_pair or []):
        a = _parse_link_spec_to_resource_id(dummy_inst, a_spec)
        b = _parse_link_spec_to_resource_id(dummy_inst, b_spec)
        parsed_pairs.append((a, b))
    comm_competition_pairs = _validate_competition_pairs(parsed_pairs)

    if bool(args.comm_send_recv_split_streams) and (not bool(args.comm_send_recv_stream)):
        raise SystemExit("--comm-send-recv-split-streams requires --comm-send-recv-stream")

    if bool(args.comm_send_recv_stream) and comm_competition_pairs:
        raise SystemExit("--comm-send-recv-stream does not support --comm-competition-pair (competition not modeled in this mode)")

    if bool(args.comm_fairshare) and bool(args.comm_send_recv_stream):
        raise SystemExit("--comm-fairshare is incompatible with --comm-send-recv-stream")
    if bool(args.comm_fairshare) and comm_competition_pairs:
        raise SystemExit("--comm-fairshare is incompatible with --comm-competition-pair")
    if bool(args.comm_fairshare) and float(args.t_fwd_s) <= 0.0:
        raise SystemExit("--t-fwd-s must be positive")

    # Validate that referenced links exist in this pipeline topology.
    valid_links: set[str] = set()
    for s in range(int(args.stages) - 1):
        if bool(args.bidir_link):
            valid_links.add(f"link_{s}_{s+1}")
        else:
            valid_links.add(f"link_{s}_{s+1}")
            valid_links.add(f"link_{s+1}_{s}")
    for a, b in comm_competition_pairs:
        if a not in valid_links or b not in valid_links:
            raise SystemExit(
                f"--comm-competition-pair refers to unknown link(s): ({a}, {b}); valid={sorted(valid_links)}"
            )

    if args.microbatches is not None:
        best = solve_single_instance(
            microbatches=int(args.microbatches),
            comm=float(comm_value),
            topo_folder=str(args.topo_folder) if args.topo_folder is not None else None,
            comm_bytes=int(args.comm_bytes) if args.comm_bytes is not None else None,
            mem_caps=list(args.mem),
            stages=int(args.stages),
            time_limit_s=float(args.time_limit),
            bidir_link=bool(args.bidir_link),
            comm_occupy_stage=bool(args.comm_occupy_stage),
            lex_min_mem=bool(args.lex_min_mem),
            seed=int(args.seed),
            report_mem_half_open=bool(args.report_mem_half_open),
            enforce_microbatch_order=bool(args.enforce_microbatch_order),
            optimize_r_save=bool(args.optimize_r_save),
            comm_send_recv_stream=bool(args.comm_send_recv_stream),
            comm_send_recv_split_streams=bool(args.comm_send_recv_split_streams),
            comm_competition_pairs=comm_competition_pairs,
            comm_fairshare=bool(args.comm_fairshare),
            comm_tau_ms=float(args.comm_tau_ms),
            t_fwd_s=float(args.t_fwd_s),
            include_delay_ops=bool(args.include_delay),
            prop_delay_units=(list(args.prop_delay) if args.prop_delay is not None else None),
        )
    else:
        if bool(args.optimize_r_save):
            raise SystemExit("--optimize-r-save is only supported in single-instance mode; pass --microbatches")
        if args.comm_bytes is not None or args.topo_folder is not None:
            raise SystemExit("--comm-bytes/--topo-folder is only supported in single-instance mode; pass --microbatches")
        best = search_counterexample(
            comm=float(comm_value),
            mem_caps=list(args.mem),
            stages=int(args.stages),
            n_min=args.n_min,
            n_max=args.n_max,
            threshold=args.threshold,
            time_limit_s=args.time_limit,
            bidir_link=bool(args.bidir_link),
            comm_occupy_stage=bool(args.comm_occupy_stage),
            lex_min_mem=bool(args.lex_min_mem),
            seed=int(args.seed),
            enforce_microbatch_order=bool(args.enforce_microbatch_order),
            comm_send_recv_stream=bool(args.comm_send_recv_stream),
            comm_send_recv_split_streams=bool(args.comm_send_recv_split_streams),
            comm_competition_pairs=comm_competition_pairs,
            comm_fairshare=bool(args.comm_fairshare),
            comm_tau_ms=float(args.comm_tau_ms),
            t_fwd_s=float(args.t_fwd_s),
        )

    if best["n"] is None or best["sched_o"] is None:
        raise SystemExit("No feasible instance solved to optimality in the given range/time limit.")

    stages = int(best.get("stages") or int(args.stages) or 4)
    tag = (
        f"S{stages}_N{best['n']}_comm{round(float(comm_value),6)}_mem{'-'.join(map(str,args.mem))}_"
        f"{'bidir' if args.bidir_link else 'sep'}_{'commOccStage' if args.comm_occupy_stage else 'commFreeStage'}"
    )
    if args.comm_bytes is not None:
        tag += f"_bytes{int(args.comm_bytes)}"
    if args.topo_folder is not None:
        tag += f"_topo{os.path.basename(os.path.normpath(str(args.topo_folder)))}"
    if bool(args.comm_send_recv_stream):
        tag += "_sendRecvStream"
        if bool(args.comm_send_recv_split_streams):
            tag += "Split"
    if bool(args.optimize_r_save):
        tag += "_optRsave"
    if bool(args.include_delay):
        tag += "_withDelay"
    if comm_competition_pairs:
        tag += "_commCompete"

    out_root = args.out_dir or os.getcwd()
    out_dir = os.path.join(out_root, tag)
    os.makedirs(out_dir, exist_ok=True)

    g_path = os.path.join(out_dir, "greedy.visual.log")
    f1_path = os.path.join(out_dir, "1f1b.visual.log")
    o_path = os.path.join(out_dir, "optimal.visual.log")

    g_sr_path = os.path.join(out_dir, "greedy.sendrecv.visual.log")
    f1_sr_path = os.path.join(out_dir, "1f1b.sendrecv.visual.log")
    o_sr_path = os.path.join(out_dir, "optimal.sendrecv.visual.log")

    g_order_path = os.path.join(out_dir, "greedy.stage_orders.json")
    f1_order_path = os.path.join(out_dir, "1f1b.stage_orders.json")
    o_order_path = os.path.join(out_dir, "optimal.stage_orders.json")

    if best.get("sched_g") is not None:
        write_visual_log(g_path, best["sched_g"])
        write_stage_stream_orders(g_order_path, stages=stages, schedule=best["sched_g"])
    if best.get("sched_1f1b") is not None:
        write_visual_log(f1_path, best["sched_1f1b"])
        write_stage_stream_orders(f1_order_path, stages=stages, schedule=best["sched_1f1b"])
    write_visual_log(o_path, best["sched_o"])
    write_stage_stream_orders(o_order_path, stages=stages, schedule=best["sched_o"])

    if bool(args.comm_send_recv_stream):
        if best.get("sched_g") is not None:
            write_visual_log_send_recv(g_sr_path, best["sched_g"])
        if best.get("sched_1f1b") is not None:
            write_visual_log_send_recv(f1_sr_path, best["sched_1f1b"])
        write_visual_log_send_recv(o_sr_path, best["sched_o"])

    gap = float(best["gap"])
    print("=" * 70)
    mode = "single" if args.microbatches is not None else "search"
    label = "Result" if args.microbatches is not None else "Best found"
    print(
        f"{label} (mode={mode}) N={best['n']}, comm={float(comm_value):.6g}, mem={args.mem}, "
        f"link={'bidir' if args.bidir_link else 'separate'}, "
        f"comm_occupy_stage={bool(args.comm_occupy_stage)}"
    )
    print(f"Optimal makespan: {best['optimal']:.3f}")
    if best.get("greedy") is not None:
        print(f"Greedy  makespan: {best['greedy']:.3f}")
        print(f"Gap: {_fmt_ratio(gap)}")
    if best.get("onef1b") is not None:
        onef1b_gap = (float(best["onef1b"]) - float(best["optimal"])) / float(best["optimal"]) if float(best["optimal"]) > 0 else 0.0
        print(f"1F1B   makespan: {float(best['onef1b']):.3f}")
        print(f"1F1B gap: {_fmt_ratio(float(onef1b_gap))}")
    if bool(args.optimize_r_save) and best.get("r_save") is not None:
        r_save = best["r_save"]
        bwd_times = [3.0 - float(r) for r in r_save]
        print(f"r_save per stage: {[round(float(r), 4) for r in r_save]}")
        print(f"Backward time per stage: {[round(float(t), 4) for t in bwd_times]}")
    if args.lex_min_mem and best.get("peak_mem") is not None:
        print(f"Peak activation memory (lex-min): {best['peak_mem']}")
    if best.get("sched_g") is not None:
        print(f"Greedy log : {g_path}")
    if best.get("sched_1f1b") is not None:
        print(f"1F1B  log  : {f1_path}")
    print(f"Optimal log: {o_path}")
    if bool(args.comm_send_recv_stream):
        if best.get("sched_g") is not None:
            print(f"Greedy send/recv log : {g_sr_path}")
        if best.get("sched_1f1b") is not None:
            print(f"1F1B send/recv log  : {f1_sr_path}")
        print(f"Optimal send/recv log: {o_sr_path}")

    # Memory report (useful when post-processing logs and handling equal-timestamp ties)
    if mode == "single":
        report = {
            "mem_caps": list(args.mem),
            "peak_mem_greedy": best.get("peak_mem_greedy"),
            "peak_mem_1f1b": best.get("peak_mem_1f1b"),
            "peak_mem_optimal": best.get("peak_mem_optimal"),
            "mem_validation_error_greedy": best.get("mem_validation_error_greedy"),
            "mem_validation_error_1f1b": best.get("mem_validation_error_1f1b"),
            "mem_validation_error_optimal": best.get("mem_validation_error_optimal"),
            "note": "Memory semantics: strict instantaneous peak (alloc at end(F) is counted before release at start(B) on ties).",
        }
        if bool(args.optimize_r_save):
            report["r_save"] = best.get("r_save")
            report["r_save_semantics"] = {
                "activation_demand_per_microbatch": "r_save_s",
                "backward_time": "3 - r_save_s (since base backward=2 and recompute adds 1-r_save_s)",
                "scale": int(R_SAVE_SCALE),
            }
        if bool(args.report_mem_half_open):
            report["peak_mem_optimal_half_open"] = best.get("peak_mem_optimal_half_open")
            report["note_half_open"] = "Debug metric: half-open style tie handling (release before alloc)."
        try:
            import json

            with open(os.path.join(out_dir, "memory_report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        if best.get("peak_mem_greedy") is not None:
            print(f"Peak activation memory (greedy, strict): {best['peak_mem_greedy']}")
        elif best.get("mem_validation_error_greedy") is not None:
            print(f"[warn] Greedy schedule failed memory validation: {best['mem_validation_error_greedy']}")
        if best.get("peak_mem_1f1b") is not None:
            print(f"Peak activation memory (1f1b, strict): {best['peak_mem_1f1b']}")
        elif best.get("mem_validation_error_1f1b") is not None:
            print(f"[warn] 1F1B schedule failed memory validation: {best['mem_validation_error_1f1b']}")
        if best.get("peak_mem_optimal") is not None:
            print(f"Peak activation memory (optimal, strict): {best['peak_mem_optimal']}")
        elif best.get("mem_validation_error_optimal") is not None:
            print(f"[warn] Optimal schedule failed memory validation: {best['mem_validation_error_optimal']}")
        if bool(args.report_mem_half_open) and best.get("peak_mem_optimal_half_open") is not None:
            print(f"Peak activation memory (optimal, half-open debug): {best['peak_mem_optimal_half_open']}")

    if args.render_png:
        # Make sure project root is importable when running as a script.
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from magellan_solver.core.visualizer import visualize_log_png

        g_png = os.path.join(out_dir, "greedy.png")
        f1_png = os.path.join(out_dir, "1f1b.png")
        o_png = os.path.join(out_dir, "optimal.png")
        visualize_log_png(g_path, g_png)
        if best.get("sched_1f1b") is not None:
            visualize_log_png(f1_path, f1_png)
        visualize_log_png(o_path, o_png)

        if bool(args.comm_send_recv_stream):
            g_sr_png = os.path.join(out_dir, "greedy.sendrecv.png")
            f1_sr_png = os.path.join(out_dir, "1f1b.sendrecv.png")
            o_sr_png = os.path.join(out_dir, "optimal.sendrecv.png")
            if best.get("sched_g") is not None:
                visualize_log_png(g_sr_path, g_sr_png)
            if best.get("sched_1f1b") is not None:
                visualize_log_png(f1_sr_path, f1_sr_png)
            visualize_log_png(o_sr_path, o_sr_png)

    if args.render_html:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from magellan_solver.core.visualizer import visualize_log

        g_html = os.path.join(out_dir, "greedy.html")
        f1_html = os.path.join(out_dir, "1f1b.html")
        o_html = os.path.join(out_dir, "optimal.html")
        visualize_log(g_path, g_html)
        if best.get("sched_1f1b") is not None:
            visualize_log(f1_path, f1_html)
        visualize_log(o_path, o_html)

        # If using the new comm-fairshare model, also replay/simulate and merge theory vs sim.
        try:
            inst_obj = best.get("instance")
        except Exception:
            inst_obj = None
        if bool(args.comm_fairshare) and inst_obj is not None and mode == "single":
            try:
                sim_sched, sim_ms = _replay_fairshare_schedule_bins(inst_obj, best["sched_o"])
                sim_log = os.path.join(out_dir, "optimal.sim.visual.log")
                sim_html = os.path.join(out_dir, "optimal.sim.html")
                write_visual_log(sim_log, sim_sched)
                visualize_log(sim_log, sim_html)

                merge_script = os.path.join(project_root, "magellan_solver", "core", "merge_html.py")
                merged_theory_vs_sim = os.path.join(out_dir, "merged.optimal.theory_vs_sim.html")
                subprocess.run(
                    [
                        sys.executable,
                        merge_script,
                        "--html1",
                        o_html,
                        "--html2",
                        sim_html,
                        "--out",
                        merged_theory_vs_sim,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                theory_ms = float(best["optimal"])
                delta = float(sim_ms) - float(theory_ms)
                ratio = (float(sim_ms) / float(theory_ms) - 1.0) if float(theory_ms) > 0 else 0.0
                print(f"Simulated (replay) makespan: {sim_ms:.3f}")
                print(f"Theory vs sim delta: {delta:.3f} ({_fmt_ratio(ratio)})")
                print(f"Merged theory vs sim HTML: {merged_theory_vs_sim}")

                try:
                    import json

                    with open(os.path.join(out_dir, "replay_report.json"), "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "theory_makespan": theory_ms,
                                "sim_makespan": float(sim_ms),
                                "delta": float(delta),
                                "ratio": float(ratio),
                                "comm_fairshare": True,
                                "comm_tau_ms": float(args.comm_tau_ms),
                                "topo_folder": args.topo_folder,
                                "comm_bytes": args.comm_bytes,
                                "t_fwd_s": float(args.t_fwd_s),
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                except Exception:
                    pass
            except Exception as e:
                print(f"[warn] failed to replay/simulate fairshare schedule ({e}); skipping theory-vs-sim HTML", file=sys.stderr)

        if bool(args.comm_send_recv_stream):
            g_sr_html = os.path.join(out_dir, "greedy.sendrecv.html")
            f1_sr_html = os.path.join(out_dir, "1f1b.sendrecv.html")
            o_sr_html = os.path.join(out_dir, "optimal.sendrecv.html")
            if best.get("sched_g") is not None:
                visualize_log(g_sr_path, g_sr_html)
            if best.get("sched_1f1b") is not None:
                visualize_log(f1_sr_path, f1_sr_html)
            visualize_log(o_sr_path, o_sr_html)

        # Auto-merge greedy/optimal HTML for convenient side-by-side comparison.
        merge_script = os.path.join(project_root, "magellan_solver", "core", "merge_html.py")
        merged_html = os.path.join(out_dir, "merged.html")
        try:
            subprocess.run(
                [
                    sys.executable,
                    merge_script,
                    "--html1",
                    g_html,
                    "--html2",
                    o_html,
                    "--out",
                    merged_html,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Merged HTML: {merged_html}")
        except Exception as e:
            print(f"[warn] failed to merge HTML ({e}); skipping merged.html", file=sys.stderr)


if __name__ == "__main__":
    main()

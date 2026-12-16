from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PhysicalLink:
    src: int
    dst: int
    bandwidth_bps: float
    delay_s: float


@dataclass(frozen=True)
class RoutedStagePair:
    src_stage: int
    dst_stage: int
    src_dc: int
    dst_dc: int
    path: Tuple[int, ...]
    bottleneck_bandwidth_bps: float


@dataclass(frozen=True)
class FlowTemplate:
    flow_id: str
    microbatch: int
    microbatch_count: int
    direction: str
    src_stage: int
    dst_stage: int
    src_dc: int
    dst_dc: int
    path: Tuple[int, ...]
    bytes: float
    route_bottleneck_bandwidth_bps: float
    earliest_start_s: float
    shortest_tail_s: float


@dataclass(frozen=True)
class AggregateFlow:
    aggregate_id: str
    simulation_kind: str
    src_stage: int
    dst_stage: int
    src_dc: int
    dst_dc: int
    path: Tuple[int, ...]
    total_bytes: float
    start_time_s: float
    finish_tail_s: float
    route_bottleneck_bandwidth_bps: float


@dataclass(frozen=True)
class PlacementEvaluation:
    placement_id: str
    stage2dc: Tuple[int, ...]
    dc_pair_estimate_s: float
    link_level_estimate_s: float
    compute_limit_estimate_s: float
    dc_pair_bottleneck_key: str
    link_level_bottleneck_key: str
    compute_limit_bottleneck_key: str
    dc_pair_rank: Optional[int] = None
    link_level_rank: Optional[int] = None
    sat_makespan_s: Optional[float] = None
    replay_makespan_s: Optional[float] = None
    lp_bound_t_s: Optional[float] = None
    lp_feasible_at_bound: Optional[bool] = None
    lp_solve_time_s: Optional[float] = None
    cp_sat_solve_time_s: Optional[float] = None
    cp_sat_skipped_by_lp: bool = False
    replay_exit_code: Optional[int] = None
    replay_out_dir: Optional[str] = None
    selected_by: Tuple[str, ...] = tuple()


@dataclass(frozen=True)
class SearchInputs:
    topology_txt: str
    stages: int
    microbatches: int
    comm_bytes: float
    t_fwd_s: float
    dc_stage_capacities: Tuple[int, ...]
    mem: int
    time_limit: float
    k: int
    path_policy: str = "widest"
    optimize_r_save: bool = True
    render_html: bool = True
    sat_link_exclusive: bool = True
    experiments: str = "opt_sim"
    write_flow_breakdown_md: bool = False
    skip_cp_sat_when_lp_infeasible: bool = False
    replay_script: Optional[str] = None
    out_dir: Optional[str] = None
    python_executable: Optional[str] = None


@dataclass
class PlacementArtifacts:
    routed_stage_pairs: Dict[Tuple[int, int], RoutedStagePair] = field(default_factory=dict)
    flows: List[FlowTemplate] = field(default_factory=list)
    aggregate_flows: List[AggregateFlow] = field(default_factory=list)
    flow_breakdown_debug: Dict[str, Dict[str, object]] = field(default_factory=dict)
    dc_pair_debug: Dict[str, Dict[str, float]] = field(default_factory=dict)
    link_level_debug: Dict[str, Dict[str, float]] = field(default_factory=dict)
    compute_limit_debug: Dict[str, Dict[str, float]] = field(default_factory=dict)


def placement_to_id(stage2dc: Sequence[int]) -> str:
    return "p_" + "-".join(str(int(dc)) for dc in stage2dc)

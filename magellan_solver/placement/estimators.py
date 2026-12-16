from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from .models import AggregateFlow, FlowTemplate, PlacementArtifacts, PlacementEvaluation, placement_to_id
from .routing import route_stage_pairs


def _backward_duration_s(t_fwd_s: float) -> float:
    return float(2.0 * float(t_fwd_s))


def _path_delay_s(path: Sequence[int], topo) -> float:
    total = 0.0
    for src, dst in zip(path[:-1], path[1:]):
        total += float(topo.edges[(int(src), int(dst))][1])
    return float(total)


def _path_bandwidths_bps(path: Sequence[int], topo) -> List[float]:
    values: List[float] = []
    for src, dst in zip(path[:-1], path[1:]):
        values.append(float(topo.edges[(int(src), int(dst))][0]))
    return values


def _comm_send_duration_s(path: Sequence[int], bottleneck_bandwidth_bps: float, comm_bytes: float) -> float:
    if len(path) <= 1 or bottleneck_bandwidth_bps == float("inf"):
        return 0.0
    if bottleneck_bandwidth_bps <= 0.0:
        return float("inf")
    return float(comm_bytes) * 8.0 / float(bottleneck_bandwidth_bps)


def _component(label: str, seconds: float) -> Dict[str, object]:
    return {
        "label": str(label),
        "seconds": float(seconds),
    }


def _sum_components(components: Sequence[Dict[str, object]]) -> float:
    return float(sum(float(item["seconds"]) for item in components))


def _build_exact_pipeline_timing(
    *,
    routed_stage_pairs: Dict[Tuple[int, int], object],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    topo,
 ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, List[Dict[str, object]]], Dict[str, List[Dict[str, object]]], float]:
    stage_count = int(stages)
    t_fwd = float(t_fwd_s)
    t_bwd = _backward_duration_s(t_fwd_s)

    fwd_send_s: Dict[int, float] = {}
    fwd_delay_s: Dict[int, float] = {}
    bwd_send_s: Dict[int, float] = {}
    bwd_delay_s: Dict[int, float] = {}
    for src_stage in range(stage_count - 1):
        dst_stage = src_stage + 1
        fwd_route = routed_stage_pairs[(src_stage, dst_stage)]
        bwd_route = routed_stage_pairs[(dst_stage, src_stage)]
        fwd_send_s[src_stage] = _comm_send_duration_s(
            fwd_route.path,
            float(fwd_route.bottleneck_bandwidth_bps),
            comm_bytes,
        )
        fwd_delay_s[src_stage] = _path_delay_s(fwd_route.path, topo)
        bwd_send_s[dst_stage] = _comm_send_duration_s(
            bwd_route.path,
            float(bwd_route.bottleneck_bandwidth_bps),
            comm_bytes,
        )
        bwd_delay_s[dst_stage] = _path_delay_s(bwd_route.path, topo)

    forward_compute_start_s = [0.0 for _ in range(stage_count)]
    forward_compute_finish_s = [0.0 for _ in range(stage_count)]
    forward_comm_start_s = [0.0 for _ in range(max(0, stage_count - 1))]
    forward_comm_finish_s = [0.0 for _ in range(max(0, stage_count - 1))]
    forward_delay_finish_s = [0.0 for _ in range(max(0, stage_count - 1))]

    for stage in range(stage_count):
        if stage == 0:
            forward_compute_start_s[stage] = 0.0
        else:
            forward_compute_start_s[stage] = float(forward_delay_finish_s[stage - 1])
        forward_compute_finish_s[stage] = float(forward_compute_start_s[stage] + t_fwd)
        if stage < stage_count - 1:
            forward_comm_start_s[stage] = float(forward_compute_finish_s[stage])
            forward_comm_finish_s[stage] = float(forward_comm_start_s[stage] + fwd_send_s[stage])
            forward_delay_finish_s[stage] = float(forward_comm_finish_s[stage] + fwd_delay_s[stage])

    backward_compute_start_s = [0.0 for _ in range(stage_count)]
    backward_compute_finish_s = [0.0 for _ in range(stage_count)]
    backward_comm_start_s = [0.0 for _ in range(stage_count)]
    backward_comm_finish_s = [0.0 for _ in range(stage_count)]
    backward_delay_finish_s = [0.0 for _ in range(stage_count)]

    for stage in range(stage_count - 1, -1, -1):
        if stage == stage_count - 1:
            backward_compute_start_s[stage] = float(forward_compute_finish_s[stage])
        else:
            backward_compute_start_s[stage] = max(
                float(forward_compute_finish_s[stage]),
                float(backward_delay_finish_s[stage + 1]),
            )
        backward_compute_finish_s[stage] = float(backward_compute_start_s[stage] + t_bwd)
        if stage > 0:
            backward_comm_start_s[stage] = float(backward_compute_finish_s[stage])
            backward_comm_finish_s[stage] = float(backward_comm_start_s[stage] + bwd_send_s[stage])
            backward_delay_finish_s[stage] = float(backward_comm_finish_s[stage] + bwd_delay_s[stage])

    forward_compute_tail_s = [0.0 for _ in range(stage_count)]
    backward_compute_tail_s = [0.0 for _ in range(stage_count)]
    forward_comm_tail_s = [0.0 for _ in range(max(0, stage_count - 1))]
    backward_comm_tail_s = [0.0 for _ in range(stage_count)]

    prefix_before_f_compute: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    prefix_before_f_comm: List[List[Dict[str, object]]] = [[] for _ in range(max(0, stage_count - 1))]
    prefix_before_f_delay: List[List[Dict[str, object]]] = [[] for _ in range(max(0, stage_count - 1))]
    prefix_before_b_compute: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    prefix_before_b_comm: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    prefix_before_b_delay: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]

    for stage in range(stage_count):
        if stage == 0:
            prefix_before_f_compute[stage] = []
        else:
            prefix_before_f_compute[stage] = list(prefix_before_f_delay[stage - 1])
        if stage < stage_count - 1:
            prefix_before_f_comm[stage] = list(prefix_before_f_compute[stage]) + [
                _component(f"F_s{stage} compute", t_fwd),
            ]
            prefix_before_f_delay[stage] = list(prefix_before_f_comm[stage]) + [
                _component(f"F_s{stage}_to_s{stage + 1} send", fwd_send_s[stage]),
            ]

    prefix_before_b_compute[stage_count - 1] = list(prefix_before_f_compute[stage_count - 1]) + [
        _component(f"F_s{stage_count - 1} compute", t_fwd),
    ]
    for stage in range(stage_count - 2, -1, -1):
        prefix_before_b_compute[stage] = list(prefix_before_b_delay[stage + 1])
    for stage in range(stage_count - 1, 0, -1):
        prefix_before_b_comm[stage] = list(prefix_before_b_compute[stage]) + [
            _component(f"B_s{stage} compute", t_bwd),
        ]
        prefix_before_b_delay[stage] = list(prefix_before_b_comm[stage]) + [
            _component(f"B_s{stage}_to_s{stage - 1} send", bwd_send_s[stage]),
        ]

    tail_after_f_compute: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    tail_after_f_comm: List[List[Dict[str, object]]] = [[] for _ in range(max(0, stage_count - 1))]
    tail_after_f_delay: List[List[Dict[str, object]]] = [[] for _ in range(max(0, stage_count - 1))]
    tail_after_b_compute: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    tail_after_b_comm: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]
    tail_after_b_delay: List[List[Dict[str, object]]] = [[] for _ in range(stage_count)]

    backward_compute_tail_s[0] = 0.0
    for stage in range(1, stage_count):
        backward_compute_tail_s[stage] = float(
            bwd_send_s[stage]
            + bwd_delay_s[stage]
            + t_bwd
            + backward_compute_tail_s[stage - 1]
        )

    forward_compute_tail_s[stage_count - 1] = float(t_bwd + backward_compute_tail_s[stage_count - 1])
    for stage in range(stage_count - 2, -1, -1):
        forward_compute_tail_s[stage] = float(
            fwd_send_s[stage]
            + fwd_delay_s[stage]
            + t_fwd
            + forward_compute_tail_s[stage + 1]
        )
        forward_comm_tail_s[stage] = float(
            fwd_delay_s[stage]
            + t_fwd
            + forward_compute_tail_s[stage + 1]
        )

    for stage in range(stage_count - 1, 0, -1):
        backward_comm_tail_s[stage] = float(
            bwd_delay_s[stage]
            + t_bwd
            + backward_compute_tail_s[stage - 1]
        )

    tail_after_b_compute[0] = []
    for stage in range(1, stage_count):
        tail_after_b_delay[stage] = [
            _component(f"B_s{stage - 1} compute", t_bwd),
        ] + list(tail_after_b_compute[stage - 1])
        tail_after_b_comm[stage] = [
            _component(f"B_s{stage}_to_s{stage - 1} propagation", bwd_delay_s[stage]),
        ] + list(tail_after_b_delay[stage])
        tail_after_b_compute[stage] = [
            _component(f"B_s{stage}_to_s{stage - 1} send", bwd_send_s[stage]),
        ] + list(tail_after_b_comm[stage])

    tail_after_f_compute[stage_count - 1] = [
        _component(f"B_s{stage_count - 1} compute", t_bwd),
    ] + list(tail_after_b_compute[stage_count - 1])
    for stage in range(stage_count - 2, -1, -1):
        tail_after_f_delay[stage] = [
            _component(f"F_s{stage + 1} compute", t_fwd),
        ] + list(tail_after_f_compute[stage + 1])
        tail_after_f_comm[stage] = [
            _component(f"F_s{stage}_to_s{stage + 1} propagation", fwd_delay_s[stage]),
        ] + list(tail_after_f_delay[stage])
        tail_after_f_compute[stage] = [
            _component(f"F_s{stage}_to_s{stage + 1} send", fwd_send_s[stage]),
        ] + list(tail_after_f_comm[stage])

    earliest_start: Dict[str, float] = {}
    finish_tail: Dict[str, float] = {}
    name_durations: Dict[str, float] = {}
    prefix_components: Dict[str, List[Dict[str, object]]] = {}
    tail_components: Dict[str, List[Dict[str, object]]] = {}

    def _fill_single_microbatch(microbatch: int) -> None:
        for stage in range(stage_count):
            f_name = f"F_{microbatch}_{stage}"
            b_name = f"B_{microbatch}_{stage}"
            earliest_start[f_name] = float(forward_compute_start_s[stage])
            earliest_start[b_name] = float(backward_compute_start_s[stage])
            finish_tail[f_name] = float(forward_compute_tail_s[stage])
            finish_tail[b_name] = float(backward_compute_tail_s[stage])
            name_durations[f_name] = float(t_fwd)
            name_durations[b_name] = float(t_bwd)
            prefix_components[f_name] = list(prefix_before_f_compute[stage])
            prefix_components[b_name] = list(prefix_before_b_compute[stage])
            tail_components[f_name] = list(tail_after_f_compute[stage])
            tail_components[b_name] = list(tail_after_b_compute[stage])

        for stage in range(stage_count - 1):
            f_comm_name = f"Comm_F_{microbatch}_{stage}_{stage + 1}"
            f_delay_name = f"Delay_F_{microbatch}_{stage}_{stage + 1}"
            earliest_start[f_comm_name] = float(forward_comm_start_s[stage])
            earliest_start[f_delay_name] = float(forward_comm_finish_s[stage])
            finish_tail[f_comm_name] = float(forward_comm_tail_s[stage])
            finish_tail[f_delay_name] = float(t_fwd + forward_compute_tail_s[stage + 1])
            name_durations[f_comm_name] = float(fwd_send_s[stage])
            name_durations[f_delay_name] = float(fwd_delay_s[stage])
            prefix_components[f_comm_name] = list(prefix_before_f_comm[stage])
            prefix_components[f_delay_name] = list(prefix_before_f_delay[stage])
            tail_components[f_comm_name] = list(tail_after_f_comm[stage])
            tail_components[f_delay_name] = list(tail_after_f_delay[stage])

        for stage in range(1, stage_count):
            b_comm_name = f"Comm_B_{microbatch}_{stage}_{stage - 1}"
            b_delay_name = f"Delay_B_{microbatch}_{stage}_{stage - 1}"
            earliest_start[b_comm_name] = float(backward_comm_start_s[stage])
            earliest_start[b_delay_name] = float(backward_comm_finish_s[stage])
            finish_tail[b_comm_name] = float(backward_comm_tail_s[stage])
            finish_tail[b_delay_name] = float(t_bwd + backward_compute_tail_s[stage - 1])
            name_durations[b_comm_name] = float(bwd_send_s[stage])
            name_durations[b_delay_name] = float(bwd_delay_s[stage])
            prefix_components[b_comm_name] = list(prefix_before_b_comm[stage])
            prefix_components[b_delay_name] = list(prefix_before_b_delay[stage])
            tail_components[b_comm_name] = list(tail_after_b_comm[stage])
            tail_components[b_delay_name] = list(tail_after_b_delay[stage])

    for microbatch in range(int(microbatches)):
        _fill_single_microbatch(microbatch)

    makespan_s = float(backward_compute_finish_s[0])
    return earliest_start, finish_tail, name_durations, prefix_components, tail_components, makespan_s


def _compute_stage_compute_limit(
    *,
    stages: int,
    microbatches: int,
    earliest_start_s: Dict[str, float],
    microbatch_finish_tail_s: Dict[str, float],
    op_durations_s: Dict[str, float],
) -> Tuple[float, str, Dict[str, Dict[str, float]]]:
    overall_limit = 0.0
    overall_key = ""
    debug: Dict[str, Dict[str, float]] = {}
    last_microbatch = int(microbatches) - 1

    for stage in range(int(stages)):
        first_mb_start = float(earliest_start_s[f"F_0_{stage}"])
        last_mb_tail = float(microbatch_finish_tail_s[f"B_{last_microbatch}_{stage}"])
        total_compute_s = 0.0
        for microbatch in range(int(microbatches)):
            total_compute_s += float(op_durations_s[f"F_{microbatch}_{stage}"])
            total_compute_s += float(op_durations_s[f"B_{microbatch}_{stage}"])
        stage_limit = float(first_mb_start) + float(total_compute_s) + float(last_mb_tail)
        key = f"stage_compute_s{stage}"
        debug[key] = {
            "stage": float(stage),
            "first_microbatch_earliest_start_s": float(first_mb_start),
            "last_microbatch_finish_tail_s": float(last_mb_tail),
            "total_compute_time_s": float(total_compute_s),
            "estimate_end_s": float(stage_limit),
        }
        if stage_limit >= overall_limit:
            overall_limit = float(stage_limit)
            overall_key = key

    return float(overall_limit), overall_key, debug


def _flow_templates(
    *,
    exact_start_s: Dict[str, float],
    microbatch_finish_tail_s: Dict[str, float],
    stage2dc: Sequence[int],
    routed_stage_pairs: Dict[Tuple[int, int], object],
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
) -> List[FlowTemplate]:
    flows: List[FlowTemplate] = []
    total_bytes = float(comm_bytes) * float(microbatches)
    for src_stage in range(int(stages) - 1):
        dst_stage = src_stage + 1
        fwd_route = routed_stage_pairs[(src_stage, dst_stage)]
        fwd_name = f"Comm_F_0_{src_stage}_{dst_stage}"
        flows.append(
            FlowTemplate(
                flow_id=f"F_s{src_stage}_to_s{dst_stage}",
                microbatch=0,
                microbatch_count=int(microbatches),
                direction="F",
                src_stage=src_stage,
                dst_stage=dst_stage,
                src_dc=int(stage2dc[src_stage]),
                dst_dc=int(stage2dc[dst_stage]),
                path=tuple(fwd_route.path),
                bytes=float(total_bytes),
                route_bottleneck_bandwidth_bps=float(fwd_route.bottleneck_bandwidth_bps),
                earliest_start_s=float(exact_start_s[fwd_name]),
                shortest_tail_s=float(microbatch_finish_tail_s[fwd_name]),
            )
        )
        bwd_route = routed_stage_pairs[(dst_stage, src_stage)]
        bwd_name = f"Comm_B_0_{dst_stage}_{src_stage}"
        flows.append(
            FlowTemplate(
                flow_id=f"B_s{dst_stage}_to_s{src_stage}",
                microbatch=0,
                microbatch_count=int(microbatches),
                direction="B",
                src_stage=dst_stage,
                dst_stage=src_stage,
                src_dc=int(stage2dc[dst_stage]),
                dst_dc=int(stage2dc[src_stage]),
                path=tuple(bwd_route.path),
                bytes=float(total_bytes),
                route_bottleneck_bandwidth_bps=float(bwd_route.bottleneck_bandwidth_bps),
                earliest_start_s=float(exact_start_s[bwd_name]),
                shortest_tail_s=float(microbatch_finish_tail_s[bwd_name]),
            )
        )
    return flows


def _simulate_aggregate_flow_competition(aggregate_flows: Sequence[AggregateFlow], topo) -> Dict[str, float]:
    eps = 1e-12

    class _State:
        __slots__ = ("flow", "remaining_bytes", "last_time_s", "send_rate_bps", "finish_send_s", "started")

        def __init__(self, flow: AggregateFlow):
            self.flow = flow
            self.remaining_bytes = float(flow.total_bytes)
            self.last_time_s = float(flow.start_time_s)
            self.send_rate_bps = 0.0
            self.finish_send_s = float(flow.start_time_s) if flow.total_bytes <= 0.0 else None
            self.started = False

    states: Dict[str, _State] = {flow.aggregate_id: _State(flow) for flow in aggregate_flows}
    pending = sorted(aggregate_flows, key=lambda item: (float(item.start_time_s), item.aggregate_id))
    active: List[str] = []
    now_s = 0.0

    def _link_counts() -> Dict[Tuple[int, int], int]:
        counts: Dict[Tuple[int, int], int] = {}
        for aggregate_id in active:
            state = states[aggregate_id]
            if state.remaining_bytes <= 0.0:
                continue
            for src, dst in zip(state.flow.path[:-1], state.flow.path[1:]):
                counts[(int(src), int(dst))] = counts.get((int(src), int(dst)), 0) + 1
        return counts

    def _recompute_rates(current_time_s: float) -> None:
        counts = _link_counts()
        for aggregate_id in active:
            state = states[aggregate_id]
            if state.remaining_bytes <= 0.0:
                state.send_rate_bps = 0.0
                state.finish_send_s = float(current_time_s)
                continue
            if len(state.flow.path) <= 1:
                state.send_rate_bps = float("inf")
                state.finish_send_s = float(current_time_s)
                state.remaining_bytes = 0.0
                continue
            per_link_rates: List[float] = []
            for src, dst in zip(state.flow.path[:-1], state.flow.path[1:]):
                bw = float(topo.edges[(int(src), int(dst))][0])
                cnt = max(1, counts.get((int(src), int(dst)), 1))
                per_link_rates.append(float(bw) / float(cnt))
            state.send_rate_bps = min(per_link_rates) if per_link_rates else 0.0
            if state.send_rate_bps > 0.0:
                state.finish_send_s = float(current_time_s) + (float(state.remaining_bytes) * 8.0 / float(state.send_rate_bps))
            else:
                state.finish_send_s = None

    def _advance_progress(next_time_s: float) -> None:
        for aggregate_id in list(active):
            state = states[aggregate_id]
            elapsed_s = max(0.0, float(next_time_s) - float(state.last_time_s))
            if elapsed_s > 0.0 and state.send_rate_bps not in (0.0, float("inf")):
                sent_bytes = float(state.send_rate_bps) * float(elapsed_s) / 8.0
                state.remaining_bytes = max(0.0, float(state.remaining_bytes) - float(sent_bytes))
            state.last_time_s = float(next_time_s)

    while pending or active:
        next_start_s = float(pending[0].start_time_s) if pending else None
        next_finish_s = None
        for aggregate_id in active:
            finish_send_s = states[aggregate_id].finish_send_s
            if finish_send_s is None:
                continue
            if next_finish_s is None or float(finish_send_s) < float(next_finish_s):
                next_finish_s = float(finish_send_s)

        if next_start_s is not None and float(next_start_s) <= float(now_s) + eps:
            next_start_s = float(now_s)
        if next_finish_s is not None and float(next_finish_s) <= float(now_s) + eps:
            next_finish_s = float(now_s)

        candidate_times = [value for value in [next_start_s, next_finish_s] if value is not None]
        if not candidate_times:
            break
        next_time_s = min(candidate_times)
        _advance_progress(next_time_s)
        now_s = float(next_time_s)

        for aggregate_id in list(active):
            state = states[aggregate_id]
            if state.remaining_bytes <= eps or (
                state.finish_send_s is not None and float(state.finish_send_s) <= float(now_s) + eps
            ):
                state.remaining_bytes = 0.0
                state.finish_send_s = float(now_s)
                active.remove(aggregate_id)

        while pending and float(pending[0].start_time_s) <= float(now_s) + eps:
            flow = pending.pop(0)
            state = states[flow.aggregate_id]
            state.started = True
            state.last_time_s = float(now_s)
            if state.remaining_bytes > 0.0:
                active.append(flow.aggregate_id)
            else:
                state.finish_send_s = float(now_s)

        _recompute_rates(now_s)

    return {
        aggregate_id: float(state.finish_send_s if state.finish_send_s is not None else state.flow.start_time_s)
        for aggregate_id, state in states.items()
    }


def _aggregate_estimate_group(
    group: Sequence[FlowTemplate],
    *,
    bandwidth_bps: float,
) -> Dict[str, float]:
    total_bytes = sum(flow.bytes for flow in group)
    transport_s = 0.0 if bandwidth_bps in (0.0, float("inf")) else total_bytes * 8.0 / float(bandwidth_bps)
    earliest_start_s = min(flow.earliest_start_s for flow in group) if group else 0.0
    shortest_tail_s = min(flow.shortest_tail_s for flow in group) if group else 0.0
    estimate_s = earliest_start_s + shortest_tail_s + transport_s
    return {
        "flow_count": float(len(group)),
        "total_bytes": float(total_bytes),
        "earliest_start_s": float(earliest_start_s),
        "shortest_tail_s": float(shortest_tail_s),
        "transport_s": float(transport_s),
        "estimate_s": float(estimate_s),
    }


def _build_stage_pair_aggregate_flows(
    *,
    flows: Sequence[FlowTemplate],
    microbatches: int,
) -> List[AggregateFlow]:
    by_stage_pair: Dict[Tuple[str, int, int], List[FlowTemplate]] = defaultdict(list)
    for flow in flows:
        by_stage_pair[(str(flow.direction), int(flow.src_stage), int(flow.dst_stage))].append(flow)

    aggregate_flows: List[AggregateFlow] = []
    for (direction, src_stage, dst_stage), group in sorted(by_stage_pair.items()):
        group_sorted = sorted(group, key=lambda item: (float(item.earliest_start_s), int(item.microbatch)))
        first_flow = group_sorted[0]
        last_flow = group_sorted[-1]
        aggregate_flows.append(
            AggregateFlow(
                aggregate_id=f"{direction}_s{src_stage}_to_s{dst_stage}",
                simulation_kind="stage_pair_aggregate",
                src_stage=int(src_stage),
                dst_stage=int(dst_stage),
                src_dc=int(first_flow.src_dc),
                dst_dc=int(first_flow.dst_dc),
                path=tuple(first_flow.path),
                total_bytes=float(sum(flow.bytes for flow in group_sorted)),
                start_time_s=float(first_flow.earliest_start_s),
                finish_tail_s=float(last_flow.shortest_tail_s),
                route_bottleneck_bandwidth_bps=float(first_flow.route_bottleneck_bandwidth_bps),
            )
        )
    return aggregate_flows


def estimate_for_placement(
    *,
    stage2dc: Sequence[int],
    topo,
    stages: int,
    microbatches: int,
    comm_bytes: float,
    t_fwd_s: float,
    path_policy: str,
) -> Tuple[PlacementEvaluation, PlacementArtifacts]:
    routed_stage_pairs = route_stage_pairs(topo, stage2dc, path_policy=path_policy)
    exact_start_s, microbatch_finish_tail_s, op_durations_s, prefix_components, tail_components, _makespan_s = _build_exact_pipeline_timing(
        routed_stage_pairs=routed_stage_pairs,
        stages=stages,
        microbatches=microbatches,
        comm_bytes=comm_bytes,
        t_fwd_s=t_fwd_s,
        topo=topo,
    )
    compute_limit_estimate_s, compute_limit_bottleneck_key, compute_limit_debug = _compute_stage_compute_limit(
        stages=stages,
        microbatches=microbatches,
        earliest_start_s=exact_start_s,
        microbatch_finish_tail_s=microbatch_finish_tail_s,
        op_durations_s=op_durations_s,
    )
    flows = _flow_templates(
        exact_start_s=exact_start_s,
        microbatch_finish_tail_s=microbatch_finish_tail_s,
        stage2dc=stage2dc,
        routed_stage_pairs=routed_stage_pairs,
        stages=stages,
        microbatches=microbatches,
        comm_bytes=comm_bytes,
        t_fwd_s=t_fwd_s,
    )
    flow_breakdown_debug: Dict[str, Dict[str, object]] = {}
    for flow in flows:
        op_name = f"Comm_{flow.direction}_{flow.microbatch}_{flow.src_stage}_{flow.dst_stage}"
        flow_breakdown_debug[flow.flow_id] = {
            "flow_id": str(flow.flow_id),
            "direction": str(flow.direction),
            "microbatch": int(flow.microbatch),
            "microbatch_count": int(flow.microbatch_count),
            "src_stage": int(flow.src_stage),
            "dst_stage": int(flow.dst_stage),
            "earliest_start_s": float(flow.earliest_start_s),
            "finish_tail_s": float(flow.shortest_tail_s),
            "prefix_components": list(prefix_components[op_name]),
            "prefix_total_s": float(_sum_components(prefix_components[op_name])),
            "tail_components": list(tail_components[op_name]),
            "tail_total_s": float(_sum_components(tail_components[op_name])),
        }

    aggregate_flows = _build_stage_pair_aggregate_flows(flows=flows, microbatches=microbatches)
    aggregate_finish_send_s = _simulate_aggregate_flow_competition(aggregate_flows, topo)

    dc_pair_debug: Dict[str, Dict[str, float]] = {}
    dc_pair_estimate_s_raw = 0.0
    dc_pair_bottleneck_key = ""
    for aggregate_flow in aggregate_flows:
        finish_send_s = float(aggregate_finish_send_s[aggregate_flow.aggregate_id])
        send_duration_s = max(0.0, float(finish_send_s) - float(aggregate_flow.start_time_s))
        avg_effective_bandwidth_bps = (
            0.0
            if send_duration_s <= 0.0
            else float(aggregate_flow.total_bytes) * 8.0 / float(send_duration_s)
        )
        path_bandwidths_bps = _path_bandwidths_bps(aggregate_flow.path, topo)
        estimate_s = float(finish_send_s) + float(aggregate_flow.finish_tail_s)
        debug = {
            "src_stage": float(aggregate_flow.src_stage),
            "dst_stage": float(aggregate_flow.dst_stage),
            "src_dc": float(aggregate_flow.src_dc),
            "dst_dc": float(aggregate_flow.dst_dc),
            "microbatch_count": float(microbatches),
            "total_bytes": float(aggregate_flow.total_bytes),
            "start_time_s": float(aggregate_flow.start_time_s),
            "send_duration_s": float(send_duration_s),
            "finish_send_s": float(finish_send_s),
            "finish_tail_s": float(aggregate_flow.finish_tail_s),
            "estimate_end_s": float(estimate_s),
            "path": list(map(int, aggregate_flow.path)),
            "path_bandwidths_bps": list(map(float, path_bandwidths_bps)),
            "route_bottleneck_bandwidth_bps": float(aggregate_flow.route_bottleneck_bandwidth_bps),
            "avg_effective_bandwidth_bps": float(avg_effective_bandwidth_bps),
            "estimate_s": float(estimate_s),
        }
        dc_pair_debug[aggregate_flow.aggregate_id] = debug
        if float(estimate_s) >= dc_pair_estimate_s_raw:
            dc_pair_estimate_s_raw = float(estimate_s)
            dc_pair_bottleneck_key = aggregate_flow.aggregate_id

    link_groups: Dict[str, List[FlowTemplate]] = defaultdict(list)
    link_bandwidths: Dict[str, float] = {}
    for flow in flows:
        if len(flow.path) <= 1:
            continue
        for src, dst in zip(flow.path[:-1], flow.path[1:]):
            link_key = f"link{int(src)}->{int(dst)}"
            link_groups[link_key].append(flow)
            link_bandwidths[link_key] = float(topo.edges[(int(src), int(dst))][0])

    link_level_debug: Dict[str, Dict[str, float]] = {}
    link_level_estimate_s_raw = 0.0
    link_level_bottleneck_key = ""
    for key, group in sorted(link_groups.items()):
        aggregate = _aggregate_estimate_group(
            group,
            bandwidth_bps=float(link_bandwidths[key]),
        )
        start_time_s = float(aggregate["earliest_start_s"])
        finish_send_s = float(start_time_s) + float(aggregate["transport_s"])
        estimate_end_s = float(aggregate["estimate_s"])
        aggregate["finish_send_s"] = float(finish_send_s)
        aggregate["estimate_end_s"] = float(estimate_end_s)
        aggregate["bandwidth_bps"] = float(link_bandwidths[key])
        aggregate["effective_bandwidth_bps"] = float(link_bandwidths[key])
        aggregate["path"] = [int(key.split("link", 1)[1].split("->")[0]), int(key.split("->")[1])]
        aggregate["contributing_flow_ids"] = [str(flow.flow_id) for flow in group]
        aggregate["contributing_stage_pairs"] = [
            f"{flow.direction}_s{flow.src_stage}_to_s{flow.dst_stage}"
            for flow in group
        ]
        link_level_debug[key] = aggregate
        if float(aggregate["estimate_s"]) >= link_level_estimate_s_raw:
            link_level_estimate_s_raw = float(aggregate["estimate_s"])
            link_level_bottleneck_key = key

    dc_pair_estimate_s = max(float(dc_pair_estimate_s_raw), float(compute_limit_estimate_s))
    if float(compute_limit_estimate_s) >= float(dc_pair_estimate_s_raw):
        dc_pair_bottleneck_key = compute_limit_bottleneck_key

    link_level_estimate_s = max(float(link_level_estimate_s_raw), float(compute_limit_estimate_s))
    if float(compute_limit_estimate_s) >= float(link_level_estimate_s_raw):
        link_level_bottleneck_key = compute_limit_bottleneck_key

    evaluation = PlacementEvaluation(
        placement_id=placement_to_id(stage2dc),
        stage2dc=tuple(int(dc) for dc in stage2dc),
        dc_pair_estimate_s=float(dc_pair_estimate_s),
        link_level_estimate_s=float(link_level_estimate_s),
        compute_limit_estimate_s=float(compute_limit_estimate_s),
        dc_pair_bottleneck_key=dc_pair_bottleneck_key,
        link_level_bottleneck_key=link_level_bottleneck_key,
        compute_limit_bottleneck_key=compute_limit_bottleneck_key,
    )
    artifacts = PlacementArtifacts(
        routed_stage_pairs=routed_stage_pairs,
        flows=flows,
        aggregate_flows=aggregate_flows,
        flow_breakdown_debug=flow_breakdown_debug,
        dc_pair_debug=dc_pair_debug,
        link_level_debug=link_level_debug,
        compute_limit_debug=compute_limit_debug,
    )
    return evaluation, artifacts


def evaluation_to_row(evaluation: PlacementEvaluation) -> Dict[str, object]:
    return {
        "placement_id": evaluation.placement_id,
        "stage2dc": list(map(int, evaluation.stage2dc)),
        "dc_pair_estimate_s": float(evaluation.dc_pair_estimate_s),
        "link_level_estimate_s": float(evaluation.link_level_estimate_s),
        "compute_limit_estimate_s": float(evaluation.compute_limit_estimate_s),
        "dc_pair_bottleneck_key": evaluation.dc_pair_bottleneck_key,
        "link_level_bottleneck_key": evaluation.link_level_bottleneck_key,
        "compute_limit_bottleneck_key": evaluation.compute_limit_bottleneck_key,
        "dc_pair_rank": evaluation.dc_pair_rank,
        "link_level_rank": evaluation.link_level_rank,
        "sat_makespan_s": evaluation.sat_makespan_s,
        "replay_makespan_s": evaluation.replay_makespan_s,
        "lp_bound_t_s": evaluation.lp_bound_t_s,
        "lp_feasible_at_bound": evaluation.lp_feasible_at_bound,
        "lp_solve_time_s": evaluation.lp_solve_time_s,
        "cp_sat_solve_time_s": evaluation.cp_sat_solve_time_s,
        "cp_sat_skipped_by_lp": evaluation.cp_sat_skipped_by_lp,
        "replay_exit_code": evaluation.replay_exit_code,
        "replay_out_dir": evaluation.replay_out_dir,
        "selected_by": list(evaluation.selected_by),
    }

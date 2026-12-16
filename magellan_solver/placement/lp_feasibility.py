from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

from ortools.linear_solver import pywraplp


def _sorted_unique_times(values: Sequence[float], eps: float = 1e-12) -> List[float]:
    ordered = sorted(float(value) for value in values)
    unique: List[float] = []
    for value in ordered:
        if not unique or abs(float(value) - float(unique[-1])) > float(eps):
            unique.append(float(value))
    return unique


def feasible(*, T: float, topology, flows: Sequence[Dict[str, object]]) -> bool:
    is_feasible, _solve_time_s = feasible_with_stats(T=T, topology=topology, flows=flows)
    return bool(is_feasible)


def feasible_with_stats(*, T: float, topology, flows: Sequence[Dict[str, object]]) -> Tuple[bool, float]:
    start_clock = time.perf_counter()
    eps = 1e-12
    horizon = float(T)
    if horizon < 0.0:
        return False, float(time.perf_counter() - start_clock)

    network_flows: List[Dict[str, object]] = []
    critical_times: List[float] = []

    for flow in flows:
        start_f = float(flow["start"])
        finish_f = float(flow["finish"])
        deadline = float(horizon) - float(finish_f)
        if float(deadline) + eps < float(start_f):
            return False, float(time.perf_counter() - start_clock)
        path = list(flow["path"])
        demand = float(flow["demand"])
        if len(path) <= 1 or demand <= eps:
            continue
        network_flows.append({
            "path": [(int(src), int(dst)) for src, dst in zip(path[:-1], path[1:])],
            "start": float(start_f),
            "deadline": float(deadline),
            "demand": float(demand),
        })
        critical_times.append(float(start_f))
        critical_times.append(float(deadline))

    if not network_flows:
        return True, float(time.perf_counter() - start_clock)

    time_points = _sorted_unique_times(critical_times, eps=eps)
    if len(time_points) < 2:
        return False, float(time.perf_counter() - start_clock)

    intervals: List[Tuple[float, float]] = []
    for left, right in zip(time_points[:-1], time_points[1:]):
        if float(right) - float(left) > eps:
            intervals.append((float(left), float(right)))
    if not intervals:
        return False, float(time.perf_counter() - start_clock)

    solver = pywraplp.Solver.CreateSolver("GLOP")
    if solver is None:
        raise RuntimeError("failed to create OR-Tools GLOP solver")

    y: Dict[Tuple[int, int], pywraplp.Variable] = {}
    for flow_index, flow in enumerate(network_flows):
        eligible_count = 0
        for interval_index, (left, right) in enumerate(intervals):
            if float(left) + eps < float(flow["start"]):
                continue
            if float(right) > float(flow["deadline"]) + eps:
                continue
            y[(flow_index, interval_index)] = solver.NumVar(0.0, solver.infinity(), f"y_{flow_index}_{interval_index}")
            eligible_count += 1
        if eligible_count == 0 and float(flow["demand"]) > eps:
            return False, float(time.perf_counter() - start_clock)

    for flow_index, flow in enumerate(network_flows):
        ct = solver.Constraint(float(flow["demand"]), float(flow["demand"]))
        for interval_index in range(len(intervals)):
            var = y.get((flow_index, interval_index))
            if var is not None:
                ct.SetCoefficient(var, 1.0)

    edge_caps_bps = {
        (int(src), int(dst)): float(bw_delay[0])
        for (src, dst), bw_delay in topology.edges.items()
    }
    for edge, capacity_bps in edge_caps_bps.items():
        for interval_index, (left, right) in enumerate(intervals):
            interval_bytes = float(capacity_bps) * (float(right) - float(left)) / 8.0
            ct = solver.Constraint(0.0, float(interval_bytes))
            for flow_index, flow in enumerate(network_flows):
                if edge not in flow["path"]:
                    continue
                var = y.get((flow_index, interval_index))
                if var is not None:
                    ct.SetCoefficient(var, 1.0)

    solver.Minimize(0.0)
    status = solver.Solve()
    return status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE), float(time.perf_counter() - start_clock)


def stage_pair_flows_feasible_within_t(*, T: float, topology, aggregate_flows: Sequence[object]) -> bool:
    is_feasible, _solve_time_s = stage_pair_flows_feasible_within_t_with_stats(
        T=T,
        topology=topology,
        aggregate_flows=aggregate_flows,
    )
    return bool(is_feasible)


def stage_pair_flows_feasible_within_t_with_stats(*, T: float, topology, aggregate_flows: Sequence[object]) -> Tuple[bool, float]:
    flows = [
        {
            "path": list(flow.path),
            "start": float(flow.start_time_s),
            "finish": float(flow.finish_tail_s),
            "demand": float(flow.total_bytes),
        }
        for flow in aggregate_flows
    ]
    return feasible_with_stats(T=float(T), topology=topology, flows=flows)
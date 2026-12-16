from __future__ import annotations

from typing import Dict, Sequence, Tuple

from magellan_solver.core.topology import Topology

from .models import RoutedStagePair


def bottleneck_bandwidth_bps(topo: Topology, path: Sequence[int]) -> float:
    if len(path) <= 1:
        return float("inf")
    bottleneck = float("inf")
    for src, dst in zip(path[:-1], path[1:]):
        edge = topo.edges.get((int(src), int(dst)))
        if edge is None:
            raise ValueError(f"missing directed edge {src}->{dst} for path {path}")
        bottleneck = min(bottleneck, float(edge[0]))
    return bottleneck


def route_stage_pairs(
    topo: Topology,
    stage2dc: Sequence[int],
    *,
    path_policy: str,
) -> Dict[Tuple[int, int], RoutedStagePair]:
    routed: Dict[Tuple[int, int], RoutedStagePair] = {}
    for src_stage in range(len(stage2dc) - 1):
        dst_stage = src_stage + 1
        src_dc = int(stage2dc[src_stage])
        dst_dc = int(stage2dc[dst_stage])
        if src_dc == dst_dc:
            path = [src_dc]
            bandwidth_bps = float("inf")
        else:
            path = topo.get_path_by_policy(src_dc, dst_dc, policy=str(path_policy))
            if path is None:
                raise ValueError(f"no route for stage pair {src_stage}->{dst_stage}, dc {src_dc}->{dst_dc}")
            bandwidth_bps = bottleneck_bandwidth_bps(topo, path)
        routed[(src_stage, dst_stage)] = RoutedStagePair(
            src_stage=src_stage,
            dst_stage=dst_stage,
            src_dc=src_dc,
            dst_dc=dst_dc,
            path=tuple(int(node) for node in path),
            bottleneck_bandwidth_bps=float(bandwidth_bps),
        )
        routed[(dst_stage, src_stage)] = RoutedStagePair(
            src_stage=dst_stage,
            dst_stage=src_stage,
            src_dc=dst_dc,
            dst_dc=src_dc,
            path=tuple(int(node) for node in reversed(path)),
            bottleneck_bandwidth_bps=float(bandwidth_bps),
        )
    return routed

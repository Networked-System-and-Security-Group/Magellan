from __future__ import annotations

import os
import re
from typing import List, Set


def parse_dc_nodes_from_topology_txt(topology_path: str) -> Set[int]:
    nodes: Set[int] = set()
    with open(str(topology_path), "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("seed:"):
                continue
            parts = line.split()
            if len(parts) < 3 or parts[0] != "link":
                continue
            try:
                u = int(parts[1])
                v = int(parts[2])
            except Exception:
                continue
            nodes.add(int(u))
            nodes.add(int(v))
    return nodes


def validate_dc_ids_contiguous(dc_nodes: Set[int]) -> int:
    if not dc_nodes:
        raise ValueError("no DC nodes parsed from topology.txt")
    mn = min(dc_nodes)
    mx = max(dc_nodes)
    if mn != 0:
        raise ValueError(f"DC ids must start from 0 (min={mn})")
    expected = set(range(int(mx) + 1))
    if dc_nodes != expected:
        missing = sorted(expected - dc_nodes)
        extra = sorted(dc_nodes - expected)
        raise ValueError(
            "DC ids must be contiguous 0..N-1; "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    return int(mx) + 1


_INT_RE = re.compile(r"[-+]?\d+")


def read_dc_stage_capacities_txt(cap_path: str) -> List[int]:
    if not os.path.exists(cap_path):
        raise FileNotFoundError(f"missing capacities.txt: {cap_path}")

    tokens: List[int] = []
    with open(str(cap_path), "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            for m in _INT_RE.finditer(line):
                tokens.append(int(m.group(0)))

    if not tokens:
        raise ValueError(f"capacities.txt is empty: {cap_path}")
    if any(int(x) < 0 for x in tokens):
        raise ValueError(f"capacities must be non-negative: {tokens}")
    return list(map(int, tokens))


def load_and_validate_dc_stage_capacities(
    *,
    topo_folder: str,
    stages: int,
) -> List[int]:
    topology_path = os.path.join(str(topo_folder), "topology.txt")
    cap_path = os.path.join(str(topo_folder), "capacities.txt")

    dc_nodes = parse_dc_nodes_from_topology_txt(str(topology_path))
    dc_count = validate_dc_ids_contiguous(set(dc_nodes))

    caps = read_dc_stage_capacities_txt(str(cap_path))
    if len(caps) != int(dc_count):
        raise ValueError(
            "capacities length must match topology DC count: "
            f"len(caps)={len(caps)} dc_count={dc_count}"
        )
    if sum(int(x) for x in caps) != int(stages):
        raise ValueError(
            "sum(capacities) must equal number of stages (PP): "
            f"sum={sum(int(x) for x in caps)} stages={int(stages)}"
        )
    return list(map(int, caps))

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from magellan_solver.core.topology import Topology

from .models import PhysicalLink


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_topology_txt(topology_txt: str, dc_stage_capacities: Sequence[int]) -> Topology:
    topo = Topology()
    for dc, cap in enumerate(dc_stage_capacities):
        topo.add_node(int(dc), int(cap))

    with open(topology_txt, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("seed:"):
                continue
            if not line.startswith("link"):
                continue
            parts = line.split()
            src = int(parts[1])
            dst = int(parts[2])
            bandwidth_bps = float(parts[3].split("=", 1)[1])
            delay_s = float(parts[4].split("=", 1)[1])
            topo.add_link(src, dst, bandwidth_bps, delay_s)
    return topo


def topology_links(topo: Topology) -> List[PhysicalLink]:
    links: List[PhysicalLink] = []
    for (src, dst), (bandwidth_bps, delay_s) in sorted(topo.edges.items()):
        links.append(
            PhysicalLink(
                src=int(src),
                dst=int(dst),
                bandwidth_bps=float(bandwidth_bps),
                delay_s=float(delay_s),
            )
        )
    return links


def write_json(path: str, payload: Any) -> None:
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_placement_txt(path: str, stage2dc: Sequence[int]) -> None:
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"stage2dc: {list(map(int, stage2dc))}\n")


def write_summary_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    import csv

    ensure_dir(str(Path(path).parent))
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def placement_run_folder(base_out_dir: str, placement_id: str) -> str:
    return str(Path(base_out_dir) / "replay_inputs" / placement_id)

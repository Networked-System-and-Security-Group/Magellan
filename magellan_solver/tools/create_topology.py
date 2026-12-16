#!/usr/bin/env python3
"""Create concrete topology + placement folders.

This script generates a folder under:
  <this_dir>/<topology_type>/<bandwidth+latency>/

And writes:
  - topology.txt (and also toplogy.txt for compatibility with typos)
  - placement.txt

File formats match the existing magellan_solver/topologies tooling.
"""


from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


# Topology type -> undirected edges (u, v). The order here is the write order.
TOPOLOGY_EDGES: dict[str, list[tuple[int, int]]] = {
	# DC5 star-like topology (links: 0-1, 1-2, 1-3, 1-4):
	"DC5_stars": [(0, 1), (1, 2), (1, 3), (1, 4)],
	"linear_5": [(0, 1), (1, 2), (2, 3), (3, 4)],
}


_BW_RE = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[a-zA-Z]+)?\s*$")
_LAT_RE = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[a-zA-Z]+)?\s*$")


def _format_float_compact(value: float) -> str:
	# Keep stable, compact formatting (e.g., 0.01 not 0.0100000)
	return f"{value:.12g}"


def parse_bandwidth_to_bps(text: str) -> int:
	"""Parse bandwidth like '100Gbps' into integer bps."""
	match = _BW_RE.match(text)
	if not match:
		raise ValueError(f"Invalid bandwidth: {text!r}")

	number = float(match.group("num"))
	unit = (match.group("unit") or "bps").strip().lower()

	# Normalize a few common shorthands.
	unit = unit.replace("bit", "b").replace("bits", "b")

	multipliers = {
		"bps": 1,
		"kbps": 10**3,
		"mbps": 10**6,
		"gbps": 10**9,
		"tbps": 10**12,
		# Shorthand without 'ps'
		"k": 10**3,
		"m": 10**6,
		"g": 10**9,
		"t": 10**12,
	}
	if unit not in multipliers:
		raise ValueError(
			f"Unsupported bandwidth unit: {unit!r}. Example: '100Gbps', '25Gbps', '1Tbps'."
		)

	bps = int(round(number * multipliers[unit]))
	if bps <= 0:
		raise ValueError(f"Bandwidth must be positive, got {text!r}")
	return bps


def parse_latency_to_seconds(text: str) -> float:
	"""Parse latency like '0.01s' into seconds (float)."""
	match = _LAT_RE.match(text)
	if not match:
		raise ValueError(f"Invalid latency: {text!r}")

	number = float(match.group("num"))
	unit = (match.group("unit") or "s").strip().lower()

	multipliers = {
		"s": 1.0,
		"sec": 1.0,
		"secs": 1.0,
		"second": 1.0,
		"seconds": 1.0,
		"ms": 1e-3,
		"us": 1e-6,
		"ns": 1e-9,
	}
	if unit not in multipliers:
		raise ValueError(
			f"Unsupported latency unit: {unit!r}. Example: '0.01s', '10ms'."
		)
	seconds = number * multipliers[unit]
	if seconds < 0:
		raise ValueError(f"Latency must be non-negative, got {text!r}")
	return seconds


def _sanitize_folder_component(text: str) -> str:
	value = text.strip().replace(" ", "")
	# Avoid path separators and shell-sensitive chars.
	value = value.replace("/", "_").replace("\\", "_")
	value = re.sub(r"[^0-9A-Za-z._+=-]", "_", value)
	return value


@dataclass(frozen=True)
class PlacementSpec:
	raw_text: str


def load_default_placement_text() -> str:
	# Default placement is magellan_solver/Motivation/placement.txt
	# this_dir = .../magellan_solver/Motivation/Topology
	this_dir = Path(__file__).resolve().parent
	default_path = this_dir.parent / "placement.txt"
	if not default_path.exists():
		raise FileNotFoundError(
			f"Default placement file not found: {default_path}. Use --placement-file or --stage2dc."
		)
	return default_path.read_text(encoding="utf-8").strip() + "\n"


def parse_stage2dc(stage2dc_csv: str) -> str:
	parts = [p.strip() for p in stage2dc_csv.split(",") if p.strip()]
	if not parts:
		raise ValueError("--stage2dc must be a comma-separated list of integers")
	values: list[int] = []
	for p in parts:
		try:
			values.append(int(p))
		except ValueError as e:
			raise ValueError(f"Invalid stage2dc value: {p!r}") from e
	return f"stage2dc: {values}\n"


def write_topology_txt(path: Path, seed: int, edges: Iterable[tuple[int, int]], bandwidth_bps: int, delay_s: float) -> None:
	lines = [f"seed: {seed}"]
	delay_str = _format_float_compact(delay_s)
	for u, v in edges:
		lines.append(f"link {u} {v} bandwidth={bandwidth_bps} delay={delay_str}")
	path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(
		description="Generate a concrete topology+placement folder under Topology/<type>/...",
	)
	parser.add_argument("--type", required=True, dest="topo_type", help="Topology type, e.g. DC5_stars")
	parser.add_argument("--bandwidth", required=True, help="Link bandwidth, e.g. 100Gbps")
	parser.add_argument("--latency", required=True, help="Link latency, e.g. 0.01s")
	parser.add_argument("--seed", type=int, default=0, help="Seed value written into topology.txt")

	placement_group = parser.add_mutually_exclusive_group()
	placement_group.add_argument(
		"--placement-file",
		type=str,
		help="Copy placement from this file (format: 'stage2dc: [...]'). Defaults to Motivation/placement.txt",
	)
	placement_group.add_argument(
		"--stage2dc",
		type=str,
		help="Comma-separated integers to generate placement.txt (overrides default placement file)",
	)

	parser.add_argument(
		"--out-name",
		type=str,
		default=None,
		help="Optional output folder name under Topology/<type>/ (defaults to bw+latency)",
	)
	parser.add_argument(
		"--force",
		action="store_true",
		help="Overwrite existing output folder if it already exists",
	)

	args = parser.parse_args(argv)

	if args.topo_type not in TOPOLOGY_EDGES:
		known = ", ".join(sorted(TOPOLOGY_EDGES.keys()))
		raise SystemExit(f"Unknown topology type: {args.topo_type!r}. Known: {known}")

	bandwidth_bps = parse_bandwidth_to_bps(args.bandwidth)
	delay_s = parse_latency_to_seconds(args.latency)

	if args.stage2dc:
		placement_text = parse_stage2dc(args.stage2dc)
	elif args.placement_file:
		placement_text = Path(args.placement_file).read_text(encoding="utf-8").strip() + "\n"
	else:
		placement_text = load_default_placement_text()

	this_dir = Path(__file__).resolve().parent
	topo_dir = this_dir / args.topo_type

	if not topo_dir.exists():
		topo_dir.mkdir(parents=True, exist_ok=True)

	if args.out_name is not None:
		out_name = _sanitize_folder_component(args.out_name)
	else:
		out_name = _sanitize_folder_component(f"bw_{args.bandwidth}_lat_{args.latency}")

	out_dir = topo_dir / out_name
	if out_dir.exists() and args.force:
		shutil.rmtree(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	edges = TOPOLOGY_EDGES[args.topo_type]
	topology_path = out_dir / "topology.txt"
	write_topology_txt(topology_path, args.seed, edges, bandwidth_bps, delay_s)

	(out_dir / "placement.txt").write_text(placement_text, encoding="utf-8")

	print(f"[OK] Wrote: {topology_path}")
	print(f"[OK] Wrote: {out_dir / 'placement.txt'}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

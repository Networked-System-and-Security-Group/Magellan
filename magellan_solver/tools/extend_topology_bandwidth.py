#!/usr/bin/env python3
"""Generate bandwidth-randomized topology variants with fixed total bandwidth.

Given an existing topology folder containing:
  - topology.txt  (lines: 'seed: <int>' then 'link u v bandwidth=<int> delay=<float>')
  - placement.txt

This script creates N sibling folders under the same parent directory:
  <base_name>_random_extend_1..N

Each variant:
  - copies placement.txt unchanged
  - keeps the same link endpoints and delays
  - picks each link bandwidth within [min_factor, max_factor] * original
  - preserves the total bandwidth sum across links (exactly, as integers)

This is intended to extend the existing magellan_solver/topologies library.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import random


_LINK_RE = re.compile(
    r"^\s*link\s+(?P<u>\d+)\s+(?P<v>\d+)\s+bandwidth=(?P<bw>\d+)\s+delay=(?P<delay>[0-9.eE+-]+)\s*$"
)
_SEED_RE = re.compile(r"^\s*seed\s*:\s*(?P<seed>-?\d+)\s*$")


@dataclass(frozen=True)
class LinkLine:
    u: int
    v: int
    bw: int
    delay: str


def _format_float_compact(value: float) -> str:
    return f"{value:.12g}"


def _read_topology_txt(path: Path) -> Tuple[Optional[int], List[LinkLine]]:
    seed: Optional[int] = None
    links: List[LinkLine] = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        m = _SEED_RE.match(raw)
        if m is not None:
            seed = int(m.group("seed"))
            continue
        m = _LINK_RE.match(raw)
        if m is None:
            raise ValueError(f"Unrecognized topology line in {path}: {raw!r}")
        links.append(
            LinkLine(
                u=int(m.group("u")),
                v=int(m.group("v")),
                bw=int(m.group("bw")),
                delay=_format_float_compact(float(m.group("delay"))),
            )
        )

    if not links:
        raise ValueError(f"No link lines found in {path}")
    return seed, links


def _waterfill_to_sum(values: List[float], lower: List[float], upper: List[float], target_sum: float) -> List[float]:
    # Project onto box constraints with a fixed sum using iterative proportional adjustment.
    # Works well for moderate-sized vectors.
    if len(values) != len(lower) or len(values) != len(upper):
        raise ValueError("dimension mismatch")

    v = [min(max(values[i], lower[i]), upper[i]) for i in range(len(values))]

    for _ in range(64):
        cur = sum(v)
        diff = target_sum - cur
        if abs(diff) <= 1e-9 * max(1.0, target_sum):
            break

        if diff > 0:
            slack = [upper[i] - v[i] for i in range(len(v))]
        else:
            slack = [v[i] - lower[i] for i in range(len(v))]

        total_slack = sum(s for s in slack if s > 0)
        if total_slack <= 0:
            break

        # Distribute diff proportionally to available slack.
        for i in range(len(v)):
            if slack[i] <= 0:
                continue
            delta = diff * (slack[i] / total_slack)
            v[i] = min(max(v[i] + delta, lower[i]), upper[i])

    # Final clamp.
    return [min(max(v[i], lower[i]), upper[i]) for i in range(len(v))]


def _round_int_preserve_sum(
    floats: List[float],
    *,
    lower: List[int],
    upper: List[int],
    target_sum: int,
    rng: random.Random,
) -> List[int]:
    # Start with floor rounding to avoid exceeding upper.
    ints = [int(x) for x in floats]
    ints = [min(max(ints[i], int(lower[i])), int(upper[i])) for i in range(len(ints))]

    cur = sum(ints)
    diff = int(target_sum - cur)

    if diff == 0:
        return ints

    if diff > 0:
        # Need to add diff units, respecting upper.
        room = [int(upper[i] - ints[i]) for i in range(len(ints))]
        idxs = [i for i in range(len(ints)) if room[i] > 0]
        rng.shuffle(idxs)
        while diff > 0 and idxs:
            progressed = False
            for i in list(idxs):
                if diff <= 0:
                    break
                if ints[i] < upper[i]:
                    ints[i] += 1
                    diff -= 1
                    progressed = True
                if ints[i] >= upper[i] and i in idxs:
                    # keep list consistent
                    pass
            idxs = [i for i in idxs if ints[i] < upper[i]]
            if not progressed:
                break
    else:
        # Need to subtract -diff units, respecting lower.
        diff = -diff
        room = [int(ints[i] - lower[i]) for i in range(len(ints))]
        idxs = [i for i in range(len(ints)) if room[i] > 0]
        rng.shuffle(idxs)
        while diff > 0 and idxs:
            progressed = False
            for i in list(idxs):
                if diff <= 0:
                    break
                if ints[i] > lower[i]:
                    ints[i] -= 1
                    diff -= 1
                    progressed = True
            idxs = [i for i in idxs if ints[i] > lower[i]]
            if not progressed:
                break

    if sum(ints) != target_sum:
        raise RuntimeError(
            "Could not round bandwidths to exact target sum within bounds. "
            f"sum={sum(ints)} target={target_sum}"
        )
    return ints


def _sample_fixedsum_bandwidths(
    base_bws: List[int],
    *,
    min_factor: float,
    max_factor: float,
    rng: random.Random,
) -> List[int]:
    if min_factor <= 0 or max_factor <= 0 or min_factor > max_factor:
        raise ValueError("invalid factor range")

    lower_f = [float(b) * float(min_factor) for b in base_bws]
    upper_f = [float(b) * float(max_factor) for b in base_bws]
    target = float(sum(base_bws))

    if sum(lower_f) - 1e-6 > target or sum(upper_f) + 1e-6 < target:
        raise ValueError("infeasible: target sum not within [sum(lower), sum(upper)]")

    init = [rng.uniform(lower_f[i], upper_f[i]) for i in range(len(base_bws))]
    proj = _waterfill_to_sum(init, lower_f, upper_f, target)

    lower_i = [int(round(lower_f[i])) for i in range(len(base_bws))]
    upper_i = [int(round(upper_f[i])) for i in range(len(base_bws))]

    # Ensure integer bounds are inclusive and feasible.
    for i in range(len(base_bws)):
        lower_i[i] = min(lower_i[i], base_bws[i])
        upper_i[i] = max(upper_i[i], base_bws[i])

    out = _round_int_preserve_sum(
        proj,
        lower=lower_i,
        upper=upper_i,
        target_sum=int(sum(base_bws)),
        rng=rng,
    )

    # Final sanity checks.
    for i, b in enumerate(out):
        if not (float(base_bws[i]) * min_factor - 1 <= b <= float(base_bws[i]) * max_factor + 1):
            raise RuntimeError("sample out of factor bounds")
    if sum(out) != sum(base_bws):
        raise RuntimeError("sum constraint violated")

    return out


def _write_topology_txt(path: Path, *, seed: int, links: List[LinkLine], new_bws: List[int]) -> None:
    lines = [f"seed: {int(seed)}"]
    for line, bw in zip(links, new_bws):
        lines.append(f"link {line.u} {line.v} bandwidth={int(bw)} delay={line.delay}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Randomly extend a topology by perturbing bandwidths with fixed total.")
    ap.add_argument("--base-folder", type=str, required=True, help="Existing topology folder containing topology.txt and placement.txt")
    ap.add_argument("--count", type=int, required=True, help="How many variants to generate")
    ap.add_argument("--seed", type=int, default=None, help="Base RNG seed (default: current time)")
    ap.add_argument("--min-factor", type=float, default=0.5)
    ap.add_argument("--max-factor", type=float, default=2.0)
    ap.add_argument("--force", action="store_true", help="Overwrite existing output folders if present")

    args = ap.parse_args(argv)

    base_folder = Path(args.base_folder).resolve()
    topo_path = base_folder / "topology.txt"
    placement_path = base_folder / "placement.txt"
    if not topo_path.exists():
        raise SystemExit(f"Missing topology.txt: {topo_path}")
    if not placement_path.exists():
        raise SystemExit(f"Missing placement.txt: {placement_path}")

    base_seed_in_file, links = _read_topology_txt(topo_path)
    placement_text = placement_path.read_text(encoding="utf-8")

    base_name = base_folder.name
    parent = base_folder.parent

    base_seed = int(args.seed) if args.seed is not None else int(time.time())

    base_bws = [int(x.bw) for x in links]
    total_bw = sum(base_bws)

    print(f"[info] base_folder={base_folder}")
    print(f"[info] base_name={base_name}")
    print(f"[info] links={len(links)} total_bw={total_bw}")
    if base_seed_in_file is not None:
        print(f"[info] base topology seed line: {base_seed_in_file}")
    print(f"[info] rng base_seed={base_seed}")

    for i in range(1, int(args.count) + 1):
        out_dir = parent / f"{base_name}_random_extend_{i}"
        if out_dir.exists():
            if not args.force:
                raise SystemExit(f"Output already exists (use --force to overwrite): {out_dir}")
            # Remove files inside but keep directory semantics simple.
            for child in out_dir.iterdir():
                if child.is_file():
                    child.unlink()
                else:
                    # Best-effort recursive delete.
                    import shutil

                    shutil.rmtree(child)
        out_dir.mkdir(parents=True, exist_ok=True)

        rng = random.Random(base_seed + i)
        new_bws = _sample_fixedsum_bandwidths(
            base_bws,
            min_factor=float(args.min_factor),
            max_factor=float(args.max_factor),
            rng=rng,
        )

        (out_dir / "placement.txt").write_text(placement_text, encoding="utf-8")
        _write_topology_txt(out_dir / "topology.txt", seed=base_seed + i, links=links, new_bws=new_bws)

    print(f"[OK] Generated {args.count} variants under: {parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

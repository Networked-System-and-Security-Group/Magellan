from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


def _default_batch_out_dir() -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path("magellan_solver") / "outputs" / "placement_batch" / f"batch_{stamp}"


def _sanitize_relpath(path: Path) -> str:
    text = str(path).replace("/", "__")
    return text.replace("\\", "__")


def _discover_topologies(root: Path) -> List[Path]:
    return sorted(path.resolve() for path in root.rglob("topology.txt"))


def _write_summary(batch_out_dir: Path, rows: List[Dict[str, object]]) -> None:
    batch_out_dir.mkdir(parents=True, exist_ok=True)
    json_path = batch_out_dir / "batch_summary.json"
    csv_path = batch_out_dir / "batch_summary.csv"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "topology_txt",
        "status",
        "exit_code",
        "output_dir",
        "stdout_log",
        "stderr_log",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Batch-run magellan_solver.placement.search over all topology.txt files under a folder.")
    ap.add_argument("--topology-root", type=str, required=True, help="Root folder to recursively search for topology.txt files")
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--microbatches", type=int, required=True)
    ap.add_argument("--comm-bytes", type=float, required=True)
    ap.add_argument("--mem", type=int, required=True)
    ap.add_argument("--time-limit", type=float, required=True)
    ap.add_argument("--t-fwd-s", type=float, required=True)
    ap.add_argument("--dc-stage-capacities", type=str, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--path-policy", type=str, default="widest", choices=["widest", "shortest_hop"])
    ap.add_argument("--experiments", type=str, default="opt_sim")
    ap.add_argument("--python-executable", type=str, default=sys.executable, help="Python interpreter used to invoke magellan_solver.placement.search")
    ap.add_argument("--batch-out-dir", type=str, default=None, help="Folder for batch summary and per-topology logs")
    ap.add_argument("--continue-on-error", action="store_true", help="Continue running remaining topologies if one fails")
    ap.add_argument("--write-flow-breakdown-md", dest="write_flow_breakdown_md", action="store_true")
    ap.add_argument("--skip-cp-sat-when-lp-infeasible", dest="skip_cp_sat_when_lp_infeasible", action="store_true")
    ap.add_argument("--no-render-html", dest="render_html", action="store_false")
    ap.add_argument("--render-html", dest="render_html", action="store_true", default=True)
    ap.add_argument("--no-optimize-r-save", dest="optimize_r_save", action="store_false")
    ap.add_argument("--optimize-r-save", dest="optimize_r_save", action="store_true", default=True)
    ap.add_argument("--no-sat-link-exclusive", dest="sat_link_exclusive", action="store_false")
    ap.add_argument("--sat-link-exclusive", dest="sat_link_exclusive", action="store_true", default=True)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()

    topology_root = Path(args.topology_root).resolve()
    batch_out_dir = Path(args.batch_out_dir).resolve() if args.batch_out_dir else _default_batch_out_dir().resolve()
    batch_out_dir.mkdir(parents=True, exist_ok=True)

    topologies = _discover_topologies(topology_root)
    if not topologies:
        print(f"No topology.txt found under: {topology_root}", file=sys.stderr)
        return 1

    rows: List[Dict[str, object]] = []
    for topology_txt in topologies:
        relative_parent = topology_txt.parent.relative_to(topology_root)
        run_key = _sanitize_relpath(relative_parent)
        run_dir = batch_out_dir / run_key
        run_dir.mkdir(parents=True, exist_ok=True)
        stdout_log = run_dir / "stdout.txt"
        stderr_log = run_dir / "stderr.txt"
        per_topology_out_dir = run_dir / "search_outputs"

        cmd = [
            str(args.python_executable),
            "-m",
            "magellan_solver.placement.search",
            "--topology-txt",
            str(topology_txt),
            "--stages",
            str(int(args.stages)),
            "--microbatches",
            str(int(args.microbatches)),
            "--comm-bytes",
            str(float(args.comm_bytes)),
            "--mem",
            str(int(args.mem)),
            "--time-limit",
            str(float(args.time_limit)),
            "--t-fwd-s",
            str(float(args.t_fwd_s)),
            "--dc-stage-capacities",
            str(args.dc_stage_capacities),
            "--k",
            str(int(args.k)),
            "--path-policy",
            str(args.path_policy),
            "--experiments",
            str(args.experiments),
            "--out-dir",
            str(per_topology_out_dir),
        ]
        if bool(args.write_flow_breakdown_md):
            cmd.append("--write-flow-breakdown-md")
        if bool(args.skip_cp_sat_when_lp_infeasible):
            cmd.append("--skip-cp-sat-when-lp-infeasible")
        if bool(args.optimize_r_save):
            cmd.append("--optimize-r-save")
        if bool(args.render_html):
            cmd.append("--render-html")
        else:
            cmd.append("--no-render-html")
        if bool(args.sat_link_exclusive):
            cmd.append("--sat-link-exclusive")
        else:
            cmd.append("--no-sat-link-exclusive")

        proc = subprocess.run(cmd, capture_output=True, text=True)
        stdout_log.write_text(proc.stdout, encoding="utf-8")
        stderr_log.write_text(proc.stderr, encoding="utf-8")

        row = {
            "topology_txt": str(topology_txt),
            "status": "ok" if proc.returncode == 0 else "failed",
            "exit_code": int(proc.returncode),
            "output_dir": str(per_topology_out_dir),
            "stdout_log": str(stdout_log),
            "stderr_log": str(stderr_log),
        }
        rows.append(row)
        print(f"[{row['status']}] {topology_txt}")

        if proc.returncode != 0 and not bool(args.continue_on_error):
            _write_summary(batch_out_dir, rows)
            return int(proc.returncode)

    _write_summary(batch_out_dir, rows)
    print(f"Batch summary written to: {batch_out_dir}")
    return 0 if all(int(row["exit_code"]) == 0 for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
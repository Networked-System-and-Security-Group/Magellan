from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .io_utils import ensure_dir, write_placement_txt
from .models import PlacementEvaluation, SearchInputs


def _default_replay_script() -> str:
    here = Path(__file__).resolve()
    return str(here.parents[1] / "core" / "cp_sat_replay.py")


def _summary_json_path(run_out_dir: str, experiments: str) -> str:
    first_experiment = str(experiments).split(",")[0].split()[0]
    return str(Path(run_out_dir) / f"exp_{first_experiment}" / "experiment.summary.json")


def _sat_debug_json_path(run_out_dir: str, experiments: str) -> str:
    first_experiment = str(experiments).split(",")[0].split()[0]
    return str(Path(run_out_dir) / f"exp_{first_experiment}" / "debug.sat_solution.json")


def run_replay_for_placement(
    *,
    search_inputs: SearchInputs,
    topology_txt: str,
    base_out_dir: str,
    evaluation: PlacementEvaluation,
) -> PlacementEvaluation:
    replay_script = search_inputs.replay_script or _default_replay_script()
    python_executable = search_inputs.python_executable or sys.executable

    placement_input_dir = Path(base_out_dir) / "replay_inputs" / evaluation.placement_id
    ensure_dir(str(placement_input_dir))

    topology_dst = placement_input_dir / "topology.txt"
    if not topology_dst.exists():
        topology_dst.write_text(Path(topology_txt).read_text(encoding="utf-8"), encoding="utf-8")
    write_placement_txt(str(placement_input_dir / "placement.txt"), evaluation.stage2dc)

    run_out_dir = Path(base_out_dir) / "replay_runs" / evaluation.placement_id
    ensure_dir(str(run_out_dir))

    cmd: List[str] = [
        str(python_executable),
        str(replay_script),
        "--topo-folder",
        str(placement_input_dir),
        "--microbatches",
        str(int(search_inputs.microbatches)),
        "--stages",
        str(int(search_inputs.stages)),
        "--comm-bytes",
        str(float(search_inputs.comm_bytes)),
        "--mem",
        str(int(search_inputs.mem)),
        "--time-limit",
        str(float(search_inputs.time_limit)),
        "--t-fwd-s",
        str(float(search_inputs.t_fwd_s)),
        "--experiments",
        str(search_inputs.experiments),
        "--out-dir",
        str(run_out_dir),
        "--path-policy",
        str(search_inputs.path_policy),
    ]
    if bool(search_inputs.optimize_r_save):
        cmd.append("--optimize-r-save")
    if bool(search_inputs.render_html):
        cmd.append("--render-html")
    if bool(search_inputs.sat_link_exclusive):
        cmd.append("--sat-link-exclusive")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    (run_out_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (run_out_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

    replay_makespan_s: Optional[float] = None
    sat_makespan_s: Optional[float] = None
    cp_sat_solve_time_s: Optional[float] = None
    summary_json = Path(_summary_json_path(str(run_out_dir), search_inputs.experiments))
    sat_debug_json = Path(_sat_debug_json_path(str(run_out_dir), search_inputs.experiments))
    if proc.returncode == 0 and summary_json.exists():
        payload = json.loads(summary_json.read_text(encoding="utf-8"))
        replay_value = payload.get("replay_makespan_s")
        sat_value = payload.get("sat_makespan_s")
        replay_makespan_s = None if replay_value is None else float(replay_value)
        sat_makespan_s = None if sat_value is None else float(sat_value)
    if proc.returncode == 0 and sat_debug_json.exists():
        payload = json.loads(sat_debug_json.read_text(encoding="utf-8"))
        solver_payload = payload.get("solver", {}) if isinstance(payload, dict) else {}
        wall_time_value = solver_payload.get("wall_time_s") if isinstance(solver_payload, dict) else None
        cp_sat_solve_time_s = None if wall_time_value is None else float(wall_time_value)

    return PlacementEvaluation(
        placement_id=evaluation.placement_id,
        stage2dc=evaluation.stage2dc,
        dc_pair_estimate_s=evaluation.dc_pair_estimate_s,
        link_level_estimate_s=evaluation.link_level_estimate_s,
        compute_limit_estimate_s=evaluation.compute_limit_estimate_s,
        dc_pair_bottleneck_key=evaluation.dc_pair_bottleneck_key,
        link_level_bottleneck_key=evaluation.link_level_bottleneck_key,
        compute_limit_bottleneck_key=evaluation.compute_limit_bottleneck_key,
        dc_pair_rank=evaluation.dc_pair_rank,
        link_level_rank=evaluation.link_level_rank,
        sat_makespan_s=sat_makespan_s,
        replay_makespan_s=replay_makespan_s,
        lp_bound_t_s=evaluation.lp_bound_t_s,
        lp_feasible_at_bound=evaluation.lp_feasible_at_bound,
        lp_solve_time_s=evaluation.lp_solve_time_s,
        cp_sat_solve_time_s=cp_sat_solve_time_s,
        cp_sat_skipped_by_lp=evaluation.cp_sat_skipped_by_lp,
        replay_exit_code=int(proc.returncode),
        replay_out_dir=str(run_out_dir),
        selected_by=evaluation.selected_by,
    )

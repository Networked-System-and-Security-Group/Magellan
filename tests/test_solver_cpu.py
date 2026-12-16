"""CPU-only black-box acceptance tests for the cleaned MAGELLAN solver and repo structure."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PARENT = REPO_ROOT.parent
ORIG_MAGELLAN = WORKSPACE_PARENT / "MAGELLAN"
ORIG_CROSS_DC = WORKSPACE_PARENT / "MAGELLAN_Cross-DC"
CLEANED_MAGELLAN = REPO_ROOT / "magellan_solver"

DEMO_TOPOLOGY_TXT = (
    CLEANED_MAGELLAN
    / "topologies"
    / "demo"
    / "RAND_N4_E3_demo"
    / "topo_0000"
    / "bw_300Gbps_lat_0.01s"
    / "topology.txt"
)
DC4_STARS_TOPO_FOLDER = (
    CLEANED_MAGELLAN / "topologies" / "benchmarks" / "DC4_stars" / "bw_300Gbps_lat_0.01s"
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    return env


@pytest.mark.parametrize("orig_dir", [ORIG_MAGELLAN, ORIG_CROSS_DC])
def test_originals_have_clean_git_status(orig_dir: Path) -> None:
    assert orig_dir.is_dir(), f"Original directory missing: {orig_dir}"
    proc = subprocess.run(
        ["git", "-C", str(orig_dir), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git status failed for {orig_dir}: {proc.stderr}"
    assert proc.stdout.strip() == "", (
        f"Original directory {orig_dir} is dirty:\n{proc.stdout}"
    )


def test_cleaned_magellan_excludes_bloat_and_artifacts() -> None:
    assert CLEANED_MAGELLAN.is_dir()

    forbidden_suffixes = {".html", ".log", ".out", ".err", ".png"}
    bad_files = [
        str(p.relative_to(CLEANED_MAGELLAN))
        for p in CLEANED_MAGELLAN.rglob("*")
        if p.is_file() and p.suffix.lower() in forbidden_suffixes
    ]
    assert bad_files == [], f"Found forbidden artifact files in magellan_solver/: {bad_files[:20]}"

    forbidden_paths = [
        CLEANED_MAGELLAN / ".git",
        CLEANED_MAGELLAN / "Motivation",
        CLEANED_MAGELLAN / "Methods",
        CLEANED_MAGELLAN / "Solver",
        CLEANED_MAGELLAN / "Topos",
        CLEANED_MAGELLAN / "Topology",
        CLEANED_MAGELLAN / "draft_for_motivation",
        CLEANED_MAGELLAN / "outputs",
        CLEANED_MAGELLAN / "schedulers" / "result",
    ]
    present = [str(p.relative_to(CLEANED_MAGELLAN)) for p in forbidden_paths if p.exists()]
    assert present == [], f"Found forbidden directories in magellan_solver/: {present}"


def test_top_level_and_solver_readmes_have_required_sections() -> None:
    top_readme_path = REPO_ROOT / "README.md"
    solver_readme_path = CLEANED_MAGELLAN / "README.md"
    license_path = REPO_ROOT / "LICENSE"

    assert top_readme_path.is_file()
    assert solver_readme_path.is_file()
    assert license_path.is_file()

    top_text = top_readme_path.read_text(encoding="utf-8")
    for required in (
        "Towards Optimal Execution Plan for Cross-DC LLM Training",
        "MAGELLAN",
        "magellan_solver",
        "cross_DC_runtime",
        "bridge",
        "CrossPipe",
        "```bibtex",
        "INFOCOMM",
        "2027",
        "Zhang, Menghao",
        "Yang, Yuan",
    ):
        assert required in top_text, f"Top-level README.md missing {required!r}"

    solver_text = solver_readme_path.read_text(encoding="utf-8")
    for required in (
        "magellan_solver.placement.search",
        "cp_sat_replay.py",
        "ortools",
        "replay.order.json",
        "experiment.summary.json",
        "debug.sat_solution.json",
    ):
        assert required in solver_text, f"magellan_solver/README.md missing {required!r}"


def test_search_placements_runs_on_cpu_and_writes_artifacts(tmp_path: Path) -> None:
    assert DEMO_TOPOLOGY_TXT.is_file()
    out_dir = tmp_path / "solver_search_out"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "magellan_solver.placement.search",
            "--topology-txt",
            str(DEMO_TOPOLOGY_TXT),
            "--stages",
            "4",
            "--microbatches",
            "4",
            "--comm-bytes",
            "75000000",
            "--mem",
            "2",
            "--time-limit",
            "30",
            "--t-fwd-s",
            "0.01",
            "--dc-stage-capacities",
            "1,1,1,1",
            "--k",
            "1",
            "--no-render-html",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"search_placements failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    results_jsonl = out_dir / "placement_results.jsonl"
    results_csv = out_dir / "placement_results.csv"
    assert results_jsonl.is_file()
    assert results_csv.is_file()

    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    eligible = [r for r in rows if r.get("replay_exit_code") == 0 and r.get("replay_out_dir")]
    assert len(eligible) >= 1, f"No eligible replay rows in {results_jsonl}: {rows}"

    chosen = eligible[0]
    placement_id = chosen["placement_id"]
    placement_txt = out_dir / "replay_inputs" / placement_id / "placement.txt"
    assert placement_txt.is_file()
    assert "stage2dc:" in placement_txt.read_text(encoding="utf-8")

    exp_dir = Path(chosen["replay_out_dir"]) / "exp_opt_sim"
    order_json = exp_dir / "replay.order.json"
    summary_json = exp_dir / "experiment.summary.json"
    debug_json = exp_dir / "debug.sat_solution.json"

    for artifact in (order_json, summary_json, debug_json):
        assert artifact.is_file(), f"Missing solver artifact: {artifact}"

    order = json.loads(order_json.read_text(encoding="utf-8"))
    assert order["version"] == 1
    assert set(order["compute"].keys()) == {f"stage_{s}" for s in range(4)}

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert "r_save" in summary
    assert len(summary["r_save"]) == 4
    assert all(0.0 <= float(r) <= 1.0 for r in summary["r_save"])
    assert summary["replay_makespan_s"] is not None

    debug = json.loads(debug_json.read_text(encoding="utf-8"))
    assert "r_save_scaled" in debug
    assert len(debug["r_save_scaled"]) == 4


def test_standalone_replay_cp_sat_on_cpu(tmp_path: Path) -> None:
    assert DC4_STARS_TOPO_FOLDER.is_dir()
    out_dir = tmp_path / "standalone_replay_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(CLEANED_MAGELLAN / "core" / "cp_sat_replay.py"),
            "--topo-folder",
            str(DC4_STARS_TOPO_FOLDER),
            "--stages",
            "4",
            "--microbatches",
            "4",
            "--comm-bytes",
            "75000000",
            "--mem",
            "2",
            "--time-limit",
            "30",
            "--t-fwd-s",
            "0.01",
            "--experiments",
            "opt_sim",
            "--optimize-r-save",
            "--sat-link-exclusive",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"replay_cp_sat_on_topology failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    exp_dir = out_dir / "exp_opt_sim"
    assert (exp_dir / "replay.order.json").is_file()
    assert (exp_dir / "experiment.summary.json").is_file()
    assert (exp_dir / "debug.sat_solution.json").is_file()

    summary = json.loads((exp_dir / "experiment.summary.json").read_text(encoding="utf-8"))
    assert len(summary["r_save"]) == 4
    assert float(summary["sat_makespan_s"]) > 0.0
    assert float(summary["replay_makespan_s"]) > 0.0

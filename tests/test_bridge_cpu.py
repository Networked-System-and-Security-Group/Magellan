"""CPU-only black-box acceptance tests for the solver-to-Megatron bridge."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import pytest

from bridge import export_schedule


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_TOPOLOGY_TXT = (
    REPO_ROOT
    / "magellan_solver"
    / "topologies"
    / "demo"
    / "RAND_N4_E3_demo"
    / "topo_0000"
    / "bw_300Gbps_lat_0.01s"
    / "topology.txt"
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    return env


def _make_1f1b_order(pp_size: int = 4, num_microbatches: int = 4) -> Dict[str, Any]:
    compute: Dict[str, List[str]] = {}
    for s in range(pp_size):
        # Deterministic valid schedule: all forwards then all backwards on stage s
        compute[f"stage_{s}"] = (
            [f"F_{m}_{s}" for m in range(num_microbatches)]
            + [f"B_{m}_{s}" for m in range(num_microbatches)]
        )
    comm: Dict[str, List[str]] = {}
    for s in range(pp_size - 1):
        comm[f"F_{s}_{s + 1}"] = [f"Comm_F_{m}_{s}_{s + 1}" for m in range(num_microbatches)]
        comm[f"B_{s + 1}_{s}"] = [f"Comm_B_{m}_{s + 1}_{s}" for m in range(num_microbatches)]
    return {"version": 1, "compute": compute, "comm": comm}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def real_solver_search_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("real_solver_search")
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
    assert proc.returncode == 0, f"Solver fixture failed:\n{proc.stdout}\n{proc.stderr}"
    return out_dir


def test_bridge_cli_and_api_on_real_search_dir(
    real_solver_search_dir: Path, tmp_path: Path
) -> None:
    cli_out = tmp_path / "bridge_cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bridge.export_schedule",
            "--search-dir",
            str(real_solver_search_dir),
            "--out-dir",
            str(cli_out),
            "--total-layers",
            "24",
            "--recompute-mode",
            "auto",
        ],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bridge CLI failed:\n{proc.stdout}\n{proc.stderr}"

    for fname in (
        "replay.order.json",
        "comm_dependency.json",
        "recompute_config.json",
        "schedule_manifest.json",
    ):
        assert (cli_out / fname).is_file(), f"Missing bridged output: {fname}"

    manifest_cli = json.loads((cli_out / "schedule_manifest.json").read_text(encoding="utf-8"))
    assert manifest_cli["version"] == 1
    assert manifest_cli["pp_size"] == 4
    assert manifest_cli["num_microbatches"] == 4
    assert isinstance(manifest_cli["stage2dc"], list) and len(manifest_cli["stage2dc"]) == 4
    assert len(manifest_cli["canonical_sha256"]) == 64

    api_out = tmp_path / "bridge_api_out"
    manifest_api = export_schedule(
        search_dir=real_solver_search_dir,
        out_dir=api_out,
        total_layers=24,
        recompute_mode="auto",
    )
    assert manifest_api["canonical_sha256"] == manifest_cli["canonical_sha256"]
    assert (api_out / "replay.order.json").read_text() == (cli_out / "replay.order.json").read_text()
    assert (api_out / "comm_dependency.json").read_text() == (cli_out / "comm_dependency.json").read_text()


def test_bridge_solver_exp_dir_with_and_without_placement_and_absent_deps(
    tmp_path: Path,
) -> None:
    exp_dir = tmp_path / "replay_runs" / "p_0-1-2-3" / "exp_opt_sim"
    _write_json(exp_dir / "replay.order.json", _make_1f1b_order(4, 4))
    _write_json(
        exp_dir / "experiment.summary.json",
        {
            "r_save": [1.0, 0.75, 0.5, 1.0],
            "sat_makespan_s": 0.10,
            "replay_makespan_s": 0.11,
            "notification_replay_makespan_s": 0.11,
        },
    )
    _write_json(
        exp_dir / "debug.sat_solution.json",
        {"r_save_scaled": [100, 75, 50, 100], "ls": None, "total_layers": None},
    )

    # 1. No placement.txt anywhere -> stage2dc must be null; absent notification file -> edge_count: 0
    out_no_place = tmp_path / "out_no_place"
    manifest = export_schedule(solver_exp_dir=exp_dir, out_dir=out_no_place)
    assert manifest["stage2dc"] is None
    recomp = json.loads((out_no_place / "recompute_config.json").read_text(encoding="utf-8"))
    assert recomp["stage2dc"] is None
    deps = json.loads((out_no_place / "comm_dependency.json").read_text(encoding="utf-8"))
    assert deps == {"edge_count": 0, "edges": []}

    # 2. Parent replay_runs/<id> directory + explicit placement.txt
    placement_txt = tmp_path / "custom_placement.txt"
    placement_txt.write_text("stage2dc: [3, 2, 1, 0]\n", encoding="utf-8")
    out_with_place = tmp_path / "out_with_place"
    manifest2 = export_schedule(
        solver_exp_dir=exp_dir.parent,
        out_dir=out_with_place,
        placement_txt=placement_txt,
    )
    assert manifest2["stage2dc"] == [3, 2, 1, 0]
    recomp2 = json.loads((out_with_place / "recompute_config.json").read_text(encoding="utf-8"))
    assert recomp2["stage2dc"] == [3, 2, 1, 0]


def test_bridge_notify_two_hop_proxy_collapsing_and_dedup(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_opt_sim"
    _write_json(exp_dir / "replay.order.json", _make_1f1b_order(4, 4))
    _write_json(exp_dir / "experiment.summary.json", {"r_save": [1.0, 1.0, 1.0, 1.0]})
    _write_json(
        exp_dir / "replay.notification.no_competition.notification_deps.json",
        {
            "edge_count": 4,
            "edges": [
                {
                    "directed_link": "dcdir_0_1",
                    "from_op": "Comm_F_0_0_1",
                    "to_op": "Comm_F_1_0_1",
                    "reason": "serialize_same_src_dc_on_directed_link",
                },
                {
                    "directed_link": "dcdir_1_2",
                    "from_op": "Comm_F_2_1_2",
                    "to_op": "Notify_proxy_1",
                    "reason": "insert_notify_delay_op",
                },
                {
                    "directed_link": "dcdir_1_2",
                    "from_op": "Notify_proxy_1",
                    "to_op": "Comm_B_0_3_2",
                    "reason": "insert_notify_delay_op",
                },
                {
                    "directed_link": "dcdir_2_3",
                    "from_op": "Comm_F_3_2_3",
                    "to_op": "Notify_proxy_2",
                    "trigger_comm": "Comm_F_3_2_3",
                    "target_comm": "Comm_B_1_2_1",
                    "reason": "insert_notify_delay_op",
                },
            ],
        },
    )

    out_dir = tmp_path / "out_notify"
    export_schedule(solver_exp_dir=exp_dir, out_dir=out_dir)
    deps = json.loads((out_dir / "comm_dependency.json").read_text(encoding="utf-8"))

    assert deps["edge_count"] == 3
    assert deps["edges"] == [
        {
            "from_op": "Comm_F_0_0_1",
            "to_op": "Comm_F_1_0_1",
            "directed_link": "dcdir_0_1",
            "reason": "serialize_same_src_dc_on_directed_link",
        },
        {
            "from_op": "Comm_F_2_1_2",
            "to_op": "Comm_B_0_3_2",
            "directed_link": "dcdir_1_2",
            "reason": "insert_notify_delay_op",
        },
        {
            "from_op": "Comm_F_3_2_3",
            "to_op": "Comm_B_1_2_1",
            "directed_link": "dcdir_2_3",
            "reason": "insert_notify_delay_op",
        },
    ]
    assert all(not e["from_op"].startswith("Notify_") and not e["to_op"].startswith("Notify_") for e in deps["edges"])


@pytest.mark.parametrize("recompute_mode", ["auto", "layer", "microbatch"])
def test_bridge_recompute_modes_with_and_without_num_layers(
    tmp_path: Path, recompute_mode: str
) -> None:
    order = _make_1f1b_order(4, 4)
    # Reorder stage_1 so microbatch 2 appears earliest to verify deterministic earliest-appearance ordering
    order["compute"]["stage_1"] = [
        "F_2_1",
        "F_0_1",
        "F_1_1",
        "F_3_1",
        "B_2_1",
        "B_0_1",
        "B_1_1",
        "B_3_1",
    ]
    exp_dir = tmp_path / f"exp_{recompute_mode}"
    _write_json(exp_dir / "replay.order.json", order)
    _write_json(
        exp_dir / "experiment.summary.json",
        {"r_save": [1.0, 0.75, 0.5, 0.25]},
    )

    # Case A: num_layers is None
    out_none = tmp_path / f"out_{recompute_mode}_none"
    export_schedule(
        solver_exp_dir=exp_dir,
        out_dir=out_none,
        recompute_mode=recompute_mode,
    )
    cfg_none = json.loads((out_none / "recompute_config.json").read_text(encoding="utf-8"))
    assert cfg_none["recompute_mode"] == recompute_mode

    s0 = cfg_none["stages"]["stage_0"]
    assert s0["r_save"] == 1.0
    assert s0["recompute_ratio"] == 0.0
    assert s0["recompute_granularity"] is None
    assert s0["recompute_method"] is None
    assert s0["recompute_num_layers"] == 0
    assert s0["checkpoint_microbatches"] == []

    s1 = cfg_none["stages"]["stage_1"]
    assert s1["num_layers"] is None
    assert s1["checkpoint_microbatches"] == [2]
    if recompute_mode in ("auto", "microbatch"):
        assert s1["recompute_granularity"] == "full"
        assert s1["recompute_method"] == "block"
        assert s1["recompute_num_layers"] == 1
    else:
        assert s1["recompute_granularity"] is None
        assert s1["recompute_method"] is None
        assert s1["recompute_num_layers"] == 0

    # Case B: num_layers known (6 layers per stage via --total-layers 24)
    out_known = tmp_path / f"out_{recompute_mode}_known"
    export_schedule(
        solver_exp_dir=exp_dir,
        out_dir=out_known,
        total_layers=24,
        recompute_mode=recompute_mode,
    )
    cfg_known = json.loads((out_known / "recompute_config.json").read_text(encoding="utf-8"))
    k0 = cfg_known["stages"]["stage_0"]
    assert k0["recompute_granularity"] is None
    assert k0["recompute_num_layers"] == 0
    assert k0["checkpoint_microbatches"] == []

    k1 = cfg_known["stages"]["stage_1"]
    assert k1["num_layers"] == 6
    assert k1["recompute_granularity"] == "full"
    assert k1["recompute_method"] == "block"
    assert k1["checkpoint_microbatches"] == [2]
    if recompute_mode in ("auto", "layer"):
        assert k1["recompute_num_layers"] == round(0.25 * 6)
    else:
        assert k1["recompute_num_layers"] == 6

    k2 = cfg_known["stages"]["stage_2"]
    assert k2["checkpoint_microbatches"] == [0, 1]
    assert k2["recompute_num_layers"] == (3 if recompute_mode in ("auto", "layer") else 6)


def test_bridge_microbatch_mode_empty_checkpoint_microbatches(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_empty_ckpt"
    _write_json(exp_dir / "replay.order.json", _make_1f1b_order(pp_size=2, num_microbatches=2))
    _write_json(exp_dir / "experiment.summary.json", {"r_save": [0.75, 1.0]})

    out_dir = tmp_path / "out_empty_ckpt"
    export_schedule(
        solver_exp_dir=exp_dir,
        out_dir=out_dir,
        total_layers=8,
        recompute_mode="microbatch",
    )
    cfg = json.loads((out_dir / "recompute_config.json").read_text(encoding="utf-8"))
    s0 = cfg["stages"]["stage_0"]
    assert s0["r_save"] == 0.75
    assert s0["checkpoint_microbatches"] == []
    assert s0["recompute_granularity"] is None
    assert s0["recompute_method"] is None
    assert s0["recompute_num_layers"] == 0


def test_bridge_rejects_invalid_schedules_and_cycles(tmp_path: Path) -> None:
    # 1. Invalid version / missing stage
    bad_ver_dir = tmp_path / "bad_ver"
    bad_order = _make_1f1b_order(4, 4)
    bad_order["version"] = 99
    _write_json(bad_ver_dir / "replay.order.json", bad_order)
    with pytest.raises(ValueError, match="version"):
        export_schedule(solver_exp_dir=bad_ver_dir, out_dir=tmp_path / "out_bad_ver")

    # 2. Missing operation on stage_2
    bad_ops_dir = tmp_path / "bad_ops"
    bad_ops = _make_1f1b_order(4, 4)
    bad_ops["compute"]["stage_2"].pop()
    _write_json(bad_ops_dir / "replay.order.json", bad_ops)
    with pytest.raises(ValueError):
        export_schedule(solver_exp_dir=bad_ops_dir, out_dir=tmp_path / "out_bad_ops")

    # 3. Cyclic communication dependency (backward comm depends on forward comm -> creates cycle with pipeline dataflow)
    # Wait: Comm_F_0_0_1 -> ... -> B_0_0, and Comm_B_0_1_0 depends on Comm_F_0_0_1 is valid,
    # whereas Comm_F_0_0_1 depending on Comm_B_0_1_0 creates a cycle:
    # F_0_0 -> Comm_F_0_0_1 -> F_0_1 -> ... -> B_0_1 -> Comm_B_0_1_0 -> Comm_F_0_0_1
    cyc_dir = tmp_path / "cyclic_deps"
    _write_json(cyc_dir / "replay.order.json", _make_1f1b_order(4, 4))
    _write_json(
        cyc_dir / "replay.notification.no_competition.notification_deps.json",
        {
            "edge_count": 1,
            "edges": [
                {
                    "from_op": "Comm_B_0_1_0",
                    "to_op": "Comm_F_0_0_1",
                    "directed_link": "dcdir_1_0",
                    "reason": "test_cycle",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="cycle"):
        export_schedule(solver_exp_dir=cyc_dir, out_dir=tmp_path / "out_cyc")

    # 4. Local cycle on a stage's outgoing communication
    local_cyc_dir = tmp_path / "local_cyclic_deps"
    _write_json(local_cyc_dir / "replay.order.json", _make_1f1b_order(4, 4))
    _write_json(
        local_cyc_dir / "replay.notification.no_competition.notification_deps.json",
        {
            "edge_count": 1,
            "edges": [
                {
                    "from_op": "Comm_F_1_0_1",
                    "to_op": "Comm_F_0_0_1",
                    "directed_link": "dcdir_0_1",
                    "reason": "test_local_cycle",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="cycle"):
        export_schedule(solver_exp_dir=local_cyc_dir, out_dir=tmp_path / "out_local_cyc")

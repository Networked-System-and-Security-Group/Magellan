"""CPU-only tests for Evaluation CFS, CFRA, joint placement solver, and bridge."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import pytest

from bridge import export_schedule


REPO_ROOT = Path(__file__).resolve().parents[1]
MAGELLAN_ROOT = REPO_ROOT / "magellan_solver"


def _write_star_topology(topo_path: Path) -> Path:
    topo_path.write_text(
        "\n".join(
            [
                "seed: 0",
                "link 0 2 bandwidth=300000000000 delay=0.01",
                "link 1 2 bandwidth=300000000000 delay=0.01",
                "link 3 2 bandwidth=300000000000 delay=0.01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return topo_path


def test_solver_package_imports_and_no_bloat() -> None:
    modules = [
        "magellan_solver",
        "magellan_solver.schedulers",
        "magellan_solver.schedulers.cfs",
        "magellan_solver.schedulers.cfra",
        "magellan_solver.schedulers.joint",
        "magellan_solver.baselines",
        "magellan_solver.baselines.cross_pipe",
        "magellan_solver.baselines.one_f_one_b",
        "magellan_solver.tools.bottleneck_breakdown",
        "magellan_solver.core.pipeline_model",
        "magellan_solver.core.cp_sat_replay",
        "magellan_solver.core.capacities",
    ]
    for mod in modules:
        importlib.import_module(mod)

    assert not (MAGELLAN_ROOT / "schedulers" / "result").exists()
    bad_files = [
        p
        for p in MAGELLAN_ROOT.rglob("*")
        if p.is_file() and p.suffix in {".html", ".log", ".out", ".err", ".png", ".svg"}
    ]
    assert bad_files == []


def test_cfs_cfra_joint_solver_and_bridge_cpu(tmp_path: Path) -> None:
    from magellan_solver.schedulers.cfs import run_contention_free_schedule
    from magellan_solver.schedulers.cfra import (
        run_contention_free_with_rate_allocation,
    )
    from magellan_solver.schedulers.joint import run_placement_schedule_search
    from magellan_solver.core.pipeline_model import (
        build_physical_topology_from_topology_and_stage2dc,
    )
    from magellan_solver.core.cp_sat_replay import _read_topology_txt

    topo_path = _write_star_topology(tmp_path / "topology.txt")
    (tmp_path / "capacities.txt").write_text("1,1,1,1\n", encoding="utf-8")
    stage2dc = {0: 0, 1: 1, 2: 2, 3: 3}
    topo_obj = _read_topology_txt(str(topo_path))
    phys_topo = build_physical_topology_from_topology_and_stage2dc(
        topo=topo_obj,
        stages=4,
        stage2dc=stage2dc,
        path_policy="widest",
    )

    # 1. Standalone CFS (§III-B)
    cfs_dir = tmp_path / "cfs_out"
    cfs_meta = run_contention_free_schedule(
        physical_topology=phys_topo,
        stage2dc=stage2dc,
        stages=4,
        microbatches=2,
        comm_bytes=750_000_000.0,
        t_fwd_s=0.01,
        mem_gb=[20.0, 20.0, 20.0, 20.0],
        per_microbatch_act_mem_gb=1.0,
        per_stage_para_mem_gb=2.0,
        time_limit_s=15.0,
        workers=2,
        optimize_r_save=True,
        render_html=False,
        out_dir=str(cfs_dir),
    )
    assert (cfs_dir / "schedule.json").is_file()
    assert (cfs_dir / "summary.json").is_file()
    assert len(cfs_meta["r_save"]) == 4

    # Bridge direct CFS dir (with topology -> link_delay_config.json)
    (cfs_dir / "placement.txt").write_text("stage2dc: [0, 1, 2, 3]\n", encoding="utf-8")
    bridge_cfs = tmp_path / "bridge_cfs"
    m_cfs = export_schedule(
        solver_exp_dir=cfs_dir,
        out_dir=bridge_cfs,
        topology_txt=topo_path,
        comm_bytes=750_000_000.0,
        export_link_delays=True,
    )
    assert m_cfs["solver_method"] == "cfs"
    assert (bridge_cfs / "replay.order.json").is_file()
    assert (bridge_cfs / "link_delay_config.json").is_file()
    ld_cfs = json.loads((bridge_cfs / "link_delay_config.json").read_text(encoding="utf-8"))
    assert ld_cfs["pp_size"] == 4
    assert ld_cfs["channels"]["F_0_1"]["latency_ms"] == pytest.approx(20.0)
    assert ld_cfs["channels"]["F_0_1"]["tx_ms"] == pytest.approx(20.0)

    # 2. Standalone CFRA (§III-C Algorithm 1)
    cfra_dir = tmp_path / "cfra_out"
    cfra_meta = run_contention_free_with_rate_allocation(
        physical_topology=phys_topo,
        stage2dc=stage2dc,
        stages=4,
        microbatches=2,
        comm_bytes=750_000_000.0,
        t_fwd_s=0.01,
        mem_gb=[20.0, 20.0, 20.0, 20.0],
        per_microbatch_act_mem_gb=1.0,
        per_stage_para_mem_gb=2.0,
        workers=2,
        step1_time_limit_s=15.0,
        step3_time_limit_s=15.0,
        enable_step4=True,
        out_dir=str(cfra_dir),
    )
    assert (cfra_dir / "step1_baseline").is_dir()
    assert (cfra_dir / "step3_fixed_rate").is_dir()
    assert (cfra_dir / "step4_rate_boost" / "replay.order.json").is_file()
    assert (cfra_dir / "step4_rate_boost" / "final_rates_all.txt").is_file()
    assert cfra_meta["step4"]["makespan_s"] is not None

    # Bridge direct CFRA root dir
    bridge_cfra = tmp_path / "bridge_cfra"
    m_cfra = export_schedule(
        solver_exp_dir=cfra_dir,
        out_dir=bridge_cfra,
        placement_txt=cfs_dir / "placement.txt",
        topology_txt=topo_path,
        comm_bytes=750_000_000.0,
    )
    assert m_cfra["solver_method"] == "cfra"
    assert isinstance(m_cfra["flow_rates_gbps"], dict) and len(m_cfra["flow_rates_gbps"]) > 0
    assert (bridge_cfra / "replay.order.json").is_file()
    assert (bridge_cfra / "link_delay_config.json").is_file()

    # 3. Joint placement + CFS/CFRA search
    joint_dir = tmp_path / "joint_out"
    run_placement_schedule_search(
        topology_txt=str(topo_path),
        stages=4,
        microbatches=2,
        comm_bytes=750_000_000.0,
        t_fwd_s=0.01,
        dc_stage_capacities=[1, 1, 1, 1],
        mem_gb=[20.0],
        per_microbatch_act_mem_gb=1.0,
        per_stage_para_mem_gb=2.0,
        schedule_time_limit_s=15.0,
        rate_step1_time_limit_s=15.0,
        rate_step3_time_limit_s=15.0,
        workers=2,
        k=1,
        out_dir=str(joint_dir),
    )
    assert (joint_dir / "final_best_by_magellan.json").is_file()
    assert (joint_dir / "placement_results.jsonl").is_file()

    best_info = json.loads((joint_dir / "final_best_by_magellan.json").read_text(encoding="utf-8"))
    assert best_info["valid_best_found"] is True
    pid = best_info["best"]["placement_id"]
    assert (joint_dir / "replay_runs" / pid / "schedule").is_dir()
    assert (joint_dir / "replay_runs" / pid / "rate_allocation").is_dir()

    # Bridge joint search dir with auto, cfs, and cfra
    for method in ("auto", "cfs", "cfra"):
        out_m = tmp_path / f"bridge_joint_{method}"
        m = export_schedule(
            search_dir=joint_dir,
            out_dir=out_m,
            schedule_method=method,
            total_layers=16,
        )
        assert m["pp_size"] == 4
        assert m["num_microbatches"] == 2
        assert (out_m / "replay.order.json").is_file()
        assert (out_m / "comm_dependency.json").is_file()
        assert (out_m / "recompute_config.json").is_file()
        assert (out_m / "link_delay_config.json").is_file()
        if method == "cfs":
            assert m["solver_method"] == "cfs"
        elif method == "cfra":
            assert m["solver_method"] == "cfra"

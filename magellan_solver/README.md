# MAGELLAN Solver (`magellan_solver/`)

Standalone cross-DC execution-plan solver for **MAGELLAN** (*Towards Optimal Execution Plan for Cross-DC LLM Training*, IEEE INFOCOMM 2027). It jointly optimizes contiguous stage-to-DC placement, forward/backward operation scheduling, link-exclusive communication dependencies, rate allocation, and per-stage activation retention ($r_s \in [0, 1]$) using only open-source Python packages (`ortools`, `numpy`, `networkx`, `matplotlib`).

## Package Structure

```text
magellan_solver/
├── schedulers/      # Main solvers: joint.py (§III-A/B/C), cfs.py (§III-B), cfra.py (§III-C Algorithm 1)
├── placement/       # Two-stage placement enumeration, estimators, GLOP LP pruning, and replay runner
├── core/            # Physical topology parser, WAN simulator, CP-SAT replay (cp_sat_replay.py), visualizer
├── baselines/       # CrossPipe (cross_pipe.py) and 1F1B (one_f_one_b.py) baselines
├── topologies/      # Reference, demo, and benchmark WAN topologies
├── tools/           # Topology generators and bottleneck breakdown post-processing
├── config/          # Default model configuration (default_model.json)
└── docs/            # Formulations and output format guides
```

### Guides

- [Schedulers (`schedulers/README.md`)](schedulers/README.md): Joint placement+schedule solver, standalone **CFS**, and standalone **CFRA** CLI/API usage.
- [Placement Search (`placement/README.md`)](placement/README.md): Placement enumeration, critical-path/link estimators, GLOP LP feasibility pruning, and batch search.
- [Topologies (`topologies/README.md`)](topologies/README.md): Included WAN topologies and `topology.txt` / `placement.txt` / `capacities.txt` file formats.
- Formulation notes: [`docs/formulation.md`](docs/formulation.md), [`docs/optional_interval_encoding.md`](docs/optional_interval_encoding.md), [`docs/flow_level_constraints.md`](docs/flow_level_constraints.md), [`docs/cp_sat_replay_guide.md`](docs/cp_sat_replay_guide.md), [`docs/cfra_output_guide.md`](docs/cfra_output_guide.md).

## Quickstart (CPU-Only)

Run all module commands from the repository root (`Magellan_CameraReady/`) with `PYTHONPATH=.`:

### 1. Joint Placement + CFS/CFRA Search (Recommended)

```bash
PYTHONPATH=. python -m magellan_solver.schedulers.joint \
  --topology-txt magellan_solver/topologies/reference/bw_300Gbps_lat_0.01s/topology.txt \
  --stages 4 \
  --microbatches 4 \
  --comm-bytes 75000000 \
  --t-fwd-s 0.01 \
  --dc-stage-capacities 1,1,1,1 \
  --mem-gb 2 \
  --per-microbatch-act-mem-gb 0.5 \
  --per-stage-para-mem-gb 0.5 \
  --k 1 \
  --out-dir /tmp/magellan_joint_out
```

### 2. Two-Stage Placement Search + Standalone CP-SAT Replay

```bash
PYTHONPATH=. python -m magellan_solver.placement.search \
  --topology-txt magellan_solver/topologies/demo/RAND_N4_E3_demo/topo_0000/bw_300Gbps_lat_0.01s/topology.txt \
  --stages 4 \
  --microbatches 4 \
  --comm-bytes 75000000 \
  --mem 2 \
  --time-limit 30 \
  --t-fwd-s 0.01 \
  --dc-stage-capacities 1,1,1,1 \
  --k 1 \
  --no-render-html \
  --out-dir /tmp/magellan_search_out
```

### 3. Export Solver Outputs for Megatron

```bash
PYTHONPATH=. python -m bridge.export_schedule \
  --search-dir /tmp/magellan_joint_out \
  --out-dir /tmp/magellan_bridge_out
```

## Key Output Artifacts

| File | Description |
| :--- | :--- |
| `placement_results.csv`, `placement_results.jsonl` | Per-placement estimator bounds, ranks, LP pruning status, and solver makespans |
| `final_best_by_magellan.json` | Best placement/strategy summary written by `magellan_solver.schedulers.joint` |
| `replay.order.json` / `schedule.json` | Canonical per-stage compute (`F_m_s`, `B_m_s`) and per-channel comm (`Comm_*`) orderings |
| `replay.added_deps.txt` / `*.notification_deps.json` | Extra cross-stage communication dependencies enforcing contention-free execution |
| `final_rates_all.txt` | Per-flow rate allocations emitted by CFRA (`step4_rate_boost/`) |
| `experiment.summary.json` | Per-stage `r_save` retention ratios and SAT / replay makespan metrics |
| `debug.sat_solution.json` | Quantized `r_save_scaled`, optional layer allocation `ls`, and schedule digest |

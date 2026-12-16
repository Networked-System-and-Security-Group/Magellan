# Placement Search (`magellan_solver/placement/`)

Enumerates contiguous stage-to-DC placements over a heterogeneous WAN topology, ranks candidates via analytical estimators, prunes dominated placements with OR-Tools GLOP flow-feasibility lower bounds, and invokes full CP-SAT + simulator replay (`magellan_solver/core/cp_sat_replay.py`) on the top-$k$ candidates.

## Modules

| Module | Role |
| :--- | :--- |
| `search.py` | Main CLI orchestrating enumeration, ranking, LP pruning, and top-$k$ replay |
| `batch_search.py` | Recursively discovers `topology.txt` under a root directory and invokes `search.py` |
| `enumeration.py` | Contiguous stage-to-DC placement enumeration under per-DC capacity constraints |
| `routing.py` | Shortest-hop and widest-bottleneck path routing across inter-DC links |
| `estimators.py` | Stage-pair aggregate competition, link-level contention, and compute-bound estimators |
| `lp_feasibility.py` | OR-Tools GLOP linear-program flow feasibility check (`>= T_best` pruning) |
| `replay_runner.py` | Subprocess launcher for `magellan_solver/core/cp_sat_replay.py` |
| `models.py`, `io_utils.py`, `plotting.py` | Shared dataclasses, topology/CSV/JSON I/O helpers, and rank-vs-makespan scatter plots |

## CLI Usage

Run from the repository root (`Magellan_CameraReady/`) with `PYTHONPATH=.`:

### Single Topology Search

```bash
PYTHONPATH=. python -m magellan_solver.placement.search \
  --topology-txt magellan_solver/topologies/demo/RAND_N4_E3_demo/topo_0000/bw_300Gbps_lat_0.01s/topology.txt \
  --stages 4 --microbatches 24 --comm-bytes 6421479424 --mem 8 \
  --time-limit 4000 --t-fwd-s 0.071 --dc-stage-capacities 1,1,1,1 --k 4
```

### Batch Search Across Topologies

```bash
PYTHONPATH=. python -m magellan_solver.placement.batch_search \
  --topology-root magellan_solver/topologies/demo/RAND_N4_E3_demo \
  --stages 4 --microbatches 24 --comm-bytes 6421479424 --mem 8 \
  --time-limit 4000 --t-fwd-s 0.071 --dc-stage-capacities 1,1,1,1 --k 4
```

Pass `--skip-cp-sat-when-lp-infeasible` to skip candidates whose GLOP LP feasibility bound already exceeds the best prior makespan. Outputs default to `magellan_solver/outputs/placement/` (or `magellan_solver/outputs/placement_batch/`) unless `--out-dir` / `--batch-out-dir` is given.

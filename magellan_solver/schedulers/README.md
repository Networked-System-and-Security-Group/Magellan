# MAGELLAN Schedulers (`magellan_solver/schedulers/`)

Core scheduling algorithms from **Section III-A/B/C** of *Towards Optimal Execution Plan for Cross-DC LLM Training* (IEEE INFOCOMM 2027). Baseline implementations (`cross_pipe.py` and `one_f_one_b.py`) live in [`../baselines/`](../baselines/).

## Modules

| Module | Paper Section | Description |
| :--- | :--- | :--- |
| `joint.py` | §III-A/B/C | Two-stage placement search + lower-bound pruning that runs both CFS and CFRA per candidate placement and records `final_best_by_magellan.json`. |
| `cfs.py` | §III-B | Contention-free CP-SAT scheduler (`sat_link_exclusive`, GB-level activation memory modeling, selective per-stage `r_save`). |
| `cfra.py` | §III-C (Alg. 1) | Four-step CFRA solver: baseline → initial rate scaling → fixed-rate CP-SAT → time-window rate boosting (`step4_rate_boost/`). |

## CLI Usage

Run all commands from the repository root (`Magellan_CameraReady/`) with `PYTHONPATH=.`:

### Joint Placement + CFS/CFRA Search

```bash
PYTHONPATH=. python -m magellan_solver.schedulers.joint \
  --topology-txt magellan_solver/topologies/reference/bw_300Gbps_lat_0.01s/topology.txt \
  --stages 4 --microbatches 4 --comm-bytes 75000000 --t-fwd-s 0.01 \
  --dc-stage-capacities 1,1,1,1 \
  --mem-gb 2 --per-microbatch-act-mem-gb 0.5 --per-stage-para-mem-gb 0.5 \
  --k 1 --out-dir /tmp/magellan_joint_out
```

### Standalone CFS (§III-B)

```bash
PYTHONPATH=. python -m magellan_solver.schedulers.cfs \
  --topo-folder magellan_solver/topologies/reference/bw_300Gbps_lat_0.01s \
  --stages 8 --microbatches 8 --comm-bytes 6421479424 --t-fwd-s 0.071 \
  --mem 80 --per-microbatch-act-mem 1.0 --per-stage-para-mem 20.0 \
  --optimize-r-save --no-render-html --out-dir /tmp/magellan_cfs_out
```

### Standalone CFRA (§III-C, Algorithm 1)

```bash
PYTHONPATH=. python -m magellan_solver.schedulers.cfra \
  --topo-folder magellan_solver/topologies/reference/bw_300Gbps_lat_0.01s \
  --stages 8 --microbatches 8 --comm-bytes 6421479424 --t-fwd-s 0.071 \
  --mem 80 --per-microbatch-act-mem 1.0 --per-stage-para-mem 20.0 \
  --step1-time-limit 30 --step3-time-limit 30 --out-dir /tmp/magellan_cfra_out
```

## Python API

```python
from magellan_solver import (
    run_contention_free_schedule,
    run_contention_free_with_rate_allocation,
    run_placement_schedule_search,
)
```

For CFRA output layout details and the CP-SAT mathematical model, see [`../docs/cfra_output_guide.md`](../docs/cfra_output_guide.md) and [`../docs/formulation.md`](../docs/formulation.md). Export any scheduler output directory to Megatron via `python -m bridge.export_schedule --schedule-method {auto,cfs,cfra}`.

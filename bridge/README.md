# Solver-to-Megatron Bridge (`bridge`)

The `bridge` package translates MAGELLAN solver outputs (`magellan_solver/placement/search.py`, `magellan_solver/core/cp_sat_replay.py`, and `magellan_solver/schedulers/` `cfs.py`/`cfra.py`/`joint.py`) into validated, Megatron-consumable schedule, communication-dependency, recomputation, optional per-channel WAN delay, and manifest JSON files.

It is standalone (requires only the Python standard library) and enforces the same validation contract as `megatron.core.pipeline_parallel.cdc_scheduler.custom_schedule.load_custom_schedule()`.

---

## CLI Usage

Invoke either via `python -m bridge` or `python -m bridge.export_schedule`:

```bash
python -m bridge.export_schedule \
  (--search-dir <DIR> [--placement-id <ID>] | --solver-exp-dir <EXP_DIR>) \
  --out-dir <OUTPUT_DIR> \
  [--experiment opt_sim] \
  [--schedule-method {auto,cfs,cfra}] \
  [--placement-txt <PATH>] \
  [--topology-txt <PATH>] \
  [--comm-bytes <BYTES>] \
  [--path-policy {widest,shortest_hop}] \
  [--delay-backend {auto,crosspipe,host,none}] \
  [--export-link-delays] \
  [--num-layers-per-stage <L_s> | --total-layers <L>] \
  [--recompute-mode {auto,layer,microbatch}]
```

### CLI Options

| Option | Description |
| --- | --- |
| `--search-dir <DIR>` | Directory produced by `magellan_solver/placement/search.py` or `magellan_solver/schedulers/joint.py` (contains `placement_results.jsonl` or `placement_results.csv`, `replay_inputs/`, and `replay_runs/`). Mutually exclusive with `--solver-exp-dir`. |
| `--placement-id <ID>` | Placement ID to export from `--search-dir` (e.g., `p_0-1-2-3`). If omitted, selects the minimum-makespan eligible placement. |
| `--solver-exp-dir <EXP_DIR>` | Directory produced by `magellan_solver/core/cp_sat_replay.py`. Accepts either `exp_<experiment>/` directly (containing `replay.order.json`) or its parent `replay_runs/<placement_id>/` directory. Mutually exclusive with `--search-dir`. |
| `--out-dir <OUTPUT_DIR>` | Required output directory where all 4 bridged JSON artifacts are written. |
| `--experiment <NAME>` | Experiment subdirectory suffix (`exp_<NAME>`, default: `opt_sim`). |
| `--schedule-method {auto,cfs,cfra}` | Select CFS (`schedule/`) or CFRA (`rate_allocation/step4_rate_boost/`) when exporting `magellan_solver/schedulers/` outputs (default: `auto`). |
| `--placement-txt <PATH>` | Optional `placement.txt` containing `stage2dc: [...]`. Overrides automatic discovery; if omitted and no adjacent `placement.txt` exists, `stage2dc` is emitted as `null`. |
| `--topology-txt <PATH>` | Optional `topology.txt` used to compute per-channel WAN delays (`link_delay_config.json`) and early-notify chunk ratios. |
| `--comm-bytes <BYTES>` | Optional activation/gradient transfer size in bytes for computing `tx_ms` in `link_delay_config.json`. |
| `--path-policy {widest,shortest_hop}` | Inter-DC routing policy for `link_delay_config.json` (default: `widest`). |
| `--delay-backend {auto,crosspipe,host,none}` | Delay backend hint written to `link_delay_config.json` (default: `auto`). |
| `--export-link-delays` | Require writing `link_delay_config.json` (automatically written whenever `topology.txt` and `stage2dc` are available). |
| `--num-layers-per-stage <L_s>` | Fallback per-stage transformer layer count when `debug.sat_solution.json:ls` is `null`. Mutually exclusive with `--total-layers`. |
| `--total-layers <L>` | Fallback total transformer layer count split evenly across `pp_size` stages when `debug.sat_solution.json:ls` is `null`. Mutually exclusive with `--num-layers-per-stage`. |
| `--recompute-mode {auto,layer,microbatch}` | Mapping policy from per-stage `r_save` to Megatron recomputation controls (default: `auto`). |

### Python API

```python
from bridge import export_schedule

manifest = export_schedule(
    search_dir="/tmp/magellan_solver_test",
    out_dir="/tmp/magellan_bridge_out",
    total_layers=24,
    recompute_mode="auto",
)
```

---

## Placement Selection & Validation Behavior

1. **Selection (`--search-dir`)**:
   - Reads `placement_results.jsonl` (falling back to `placement_results.csv`).
   - Filters to rows with `replay_exit_code == 0` and non-null `replay_out_dir`.
   - If `--placement-id` is given, selects that placement (raising `ValueError` if missing or unsuccessful).
   - Otherwise selects the row minimizing `(replay_makespan_s, sat_makespan_s, dc_pair_rank)`.
   - Resolves `<replay_out_dir>/exp_<experiment>/` and `<search_dir>/replay_inputs/<placement_id>/placement.txt`.

2. **Schedule & Dependency Validation**:
   - Verifies `replay.order.json` has `version == 1`, contiguous stages `stage_0 .. stage_{pp_size-1}` (`pp_size >= 2`), exact `F`/`B` microbatch permutations (`0 .. num_microbatches-1`) per stage, and exact adjacent forward/backward communication channels (`F_{s}_{s+1}`, `B_{s+1}_{s}`).
   - Verifies the combined compute, intra-channel, pipeline dataflow, and control-plane communication-dependency graph is acyclic (including local per-stage send ordering and cross-rank control-plane blocking edges). Raises `ValueError` on any violation.

---

## Output JSON Schemas

All 4 files are written to `--out-dir`:

### 1. `replay.order.json`

Validated canonical execution order:

```json
{
  "version": 1,
  "compute": {
    "stage_0": ["F_0_0", "F_1_0", "F_2_0", "F_3_0", "B_0_0", "B_1_0", "B_2_0", "B_3_0"],
    "stage_1": ["..."]
  },
  "comm": {
    "B_1_0": ["Comm_B_0_1_0", "Comm_B_1_1_0", "Comm_B_2_1_0", "Comm_B_3_1_0"],
    "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1", "Comm_F_2_0_1", "Comm_F_3_0_1"]
  }
}
```

### 2. `comm_dependency.json`

Normalized communication dependency graph derived from `replay.notification.no_competition.notification_deps.json`. Two-hop `Notify_*` proxy pairs (`from_op -> Notify_* -> to_op` with `trigger_comm` and `target_comm`) are collapsed into single direct edges, deduplicated by `(from_op, to_op)`, and sorted deterministically. If the solver emitted no notification dependency file, `{"edge_count": 0, "edges": []}` is written.

```json
{
  "edge_count": 4,
  "edges": [
    {
      "from_op": "Comm_F_0_0_1",
      "to_op": "Comm_F_1_0_1",
      "directed_link": "dcdir_0_1",
      "reason": "serialize_same_src_dc_on_directed_link"
    },
    {
      "from_op": "Comm_F_3_1_2",
      "to_op": "Comm_B_0_3_2",
      "directed_link": "dcdir_1_2",
      "reason": "insert_notify_delay_op"
    }
  ]
}
```

### 3. `recompute_config.json`

Per-stage recomputation controls derived from `r_save[s]` (`experiment.summary.json:r_save`, falling back to `debug.sat_solution.json:r_save_scaled / 100.0`, or `1.0` if absent):

```json
{
  "version": 1,
  "pp_size": 4,
  "num_microbatches": 4,
  "stage2dc": [0, 1, 2, 3],
  "recompute_mode": "auto",
  "stages": {
    "stage_0": {
      "r_save": 1.0,
      "recompute_ratio": 0.0,
      "num_layers": 6,
      "recompute_granularity": null,
      "recompute_method": null,
      "recompute_num_layers": 0,
      "checkpoint_microbatches": []
    },
    "stage_1": {
      "r_save": 0.75,
      "recompute_ratio": 0.25,
      "num_layers": 6,
      "recompute_granularity": "full",
      "recompute_method": "block",
      "recompute_num_layers": 2,
      "checkpoint_microbatches": [0]
    }
  }
}
```

Derivation rules per stage `s`:
- `recompute_ratio = round(1.0 - r_s, 6)`.
- `checkpoint_microbatches`: earliest `round((1.0 - r_s) * num_microbatches)` microbatch IDs ordered by first appearance in `compute["stage_{s}"]`.
- `num_layers`: taken from `debug.sat_solution.json:ls[s]` if non-null, else `--num-layers-per-stage`, else `total_layers // pp_size`, else `null`.
- When `r_s >= 1.0`: `recompute_granularity = null`, `recompute_method = null`, `recompute_num_layers = 0`, `checkpoint_microbatches = []`.
- When `r_s < 1.0`:
  - `layer_recompute_count = round((1.0 - r_s) * num_layers)` (or `0` when `num_layers` is `null`).
  - `layer` mode: uses `("full", "block", layer_recompute_count)` if `layer_recompute_count > 0`, else `(null, null, 0)`.
  - `microbatch` mode when `checkpoint_microbatches` is non-empty, or `auto` mode when `layer_recompute_count == 0` and `checkpoint_microbatches` is non-empty: uses `("full", "block", num_layers if num_layers is not None else 1)`; otherwise `(null, null, 0)`.
  - `auto` mode with `layer_recompute_count > 0`: uses `("full", "block", layer_recompute_count)`.

### 4. `schedule_manifest.json`

Provenance metadata and artifact locations:

```json
{
  "version": 1,
  "source_dir": "/path/to/replay_runs/p_0-1-2-3/exp_opt_sim",
  "search_dir": "/path/to/search_dir",
  "experiment": "opt_sim",
  "placement_id": "p_0-1-2-3",
  "stage2dc": [0, 1, 2, 3],
  "pp_size": 4,
  "num_microbatches": 4,
  "recompute_mode": "auto",
  "canonical_sha256": "...",
  "sat_makespan_s": 0.09,
  "replay_makespan_s": 0.095,
  "notification_replay_makespan_s": 0.096,
  "files": {
    "replay_order": "replay.order.json",
    "comm_dependency": "comm_dependency.json",
    "recompute_config": "recompute_config.json",
    "link_delay_config": "link_delay_config.json"
  },
  "paths": {
    "replay_order": "/path/to/out_dir/replay.order.json",
    "comm_dependency": "/path/to/out_dir/comm_dependency.json",
    "recompute_config": "/path/to/out_dir/recompute_config.json",
    "link_delay_config": "/path/to/out_dir/link_delay_config.json"
  }
}
```

### 5. `link_delay_config.json` (exported when `topology.txt` + `stage2dc` are available)

Per-channel heterogeneous WAN latency/transmission durations, inter-DC control-plane RTTs, and derived early-notify chunk split ratios (`early_notify_ratios[op] = clamp(1 - one_way_ctrl_ms / trigger_tx_ms, 0.05, 0.95)`) consumed by `--custom-link-delay-config` and `--enable-early-notify`.

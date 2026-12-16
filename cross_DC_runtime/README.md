# MAGELLAN Cross-DC Runtime (`cross_DC_runtime`)

`cross_DC_runtime` is the distributed Megatron-Core training runtime for **MAGELLAN** (*Towards Optimal Execution Plan for Cross-DC LLM Training*, IEEE INFOCOMM 2027). It is built on **Megatron-Core `0.9.0rc0`** and **CrossPipe** ([`spcl/crosspipe`](https://github.com/spcl/crosspipe), USENIX ATC '25), refactored to execute solver-generated cross-DC pipeline schedules with arbitrary pipeline/tensor/data parallelism, deadlock-free communication dependency enforcement, and per-stage/microbatch activation recomputation control.

## CrossPipe Attribution & PyTorch Support

- **Base stack**: Forked from Megatron-Core `0.9.0rc0` with CrossPipe's `CDCPPScheduler`, `ExecutionPlanner`, and isolated `_PIPELINE_EXTRA_GROUP` pipeline P2P communicators.
- **Standard PyTorch works out of the box**:
  - Real multi-DC deployments (no synthetic delay injection),
  - Zero-delay validation (`--cdc_latency_bandwidth_delay_as_F_stage 0,0` or omitted), and
  - CPU-only simulation and automated testing using the `gloo` backend.
- **Optional custom PyTorch for single-cluster WAN delay emulation**:
  - CrossPipe's synthetic WAN delay injection (`delay > 0`, using `wait_with_lat_delay_in_ms` and `tag=bandwidth_delay_ms`) requires the [`C-TC/pytorch`](https://github.com/C-TC/pytorch/tree/lat_bw_inject_2410) (`lat_bw_inject_2410` branch) fork.
  - Only when `delay > 0` is configured on GPU does `CDCPPScheduler` require `wait_with_lat_delay_in_ms`. To fetch the CrossPipe reference and custom PyTorch fork on demand, run `../scripts/fetch_crosspipe_pytorch.sh` from the repository root.

## Architecture Summary

1. **Schedule Parsing & Validation (`cdc_scheduler/custom_schedule.py`)**:
   - Loads `replay.order.json` (`compute` and `comm` channel orders), optional `comm_dependency.json`, and optional `recompute_config.json` (`CustomRecomputeSpec`).
   - Normalizes operations, collapses `Notify_*` proxy pairs, rejects missing/duplicate operations or cycles in the combined compute+communication DAG, and verifies digest consistency across ranks.
2. **Deadlock-Free Data & Control Planes (`parallel_state.py`, `cdc_scheduler/comm_dependency.py`, `cdc_scheduler/execution_planner.py`)**:
   - **Data plane**: Allocates `2 * pp_size` directed `_PIPELINE_EXTRA_GROUP` communicators per pipeline group (`extra_groups[2*s]` for `s -> (s+1)%pp_size`, `extra_groups[2*s+1]` for `(s+1)%pp_size -> s`) with sequential per-edge eager initialization, supporting any `pp_size >= 2` (including odd `PP >= 3`), `TP >= 1`, `DP >= 1`, and `virtual_pipeline_model_parallel_size in (None, 1)`.
   - **Control plane**: Enforces cross-stage dependencies out-of-band over CPU/Gloo (`_PIPELINE_CONTROL_GROUP`), using pre-posted Gloo `irecv`s (`prepare_iteration()`) and a reusable `ThreadPoolExecutor` (`finish_iteration()`, `close()`).
   - **Safe shared-receiver ordering**: `ExecutionPlanner._insert_custom_recv_events` topologically orders intra-channel and shared-receiver edges on each stage and hoists trigger receives rather than pushing target receives past their consumers.
3. **Recomputation Control, Per-Channel Delays & Early-Notify Segmentation (`cdc_scheduler/pp_scheduler.py`, `delay_config.py`, `custom_schedule_trace.py`, `schedules.py`, `pretrain_gpt.py`)**:
   - Supports `--custom-recompute-config <recompute_config.json>` (bridged from solver `r_save`) with precedence over CLI flags, plus standard Megatron `--recompute-granularity` / `--recompute-method` / `--recompute-num-layers` fallback, clamped to `[0, stage_num_layers]`.
   - Applies per-microbatch recomputation state cleanly via a config context manager and signature-safe `checkpoint_activations_microbatch` forwarding in `schedules.py:forward_step` and `pretrain_gpt.py:forward_step`.
   - Supports heterogeneous per-channel WAN delays via `--custom-link-delay-config <link_delay_config.json>` and `--custom-delay-backend {auto,crosspipe,host,none}` (where `host` uses async wall-clock timers on standard PyTorch with zero custom PyTorch build required).
   - Implements paper Section IV-D **early-notify chunked sends** (`--enable-early-notify`, `--custom-early-notify-ratio`): splits tensors with active remote outgoing dependencies into zero-copy head/tail views and fires the Gloo control signal as soon as the head chunk completes, hiding control-message propagation latency.
   - Records `recompute`, `segmented`, `head_numel`, and `early_notify` metadata in per-rank JSONL traces (`--custom-schedule-trace-dir`).

## Repository Layout

| Path | Role |
| --- | --- |
| `megatron/core/pipeline_parallel/cdc_scheduler/` | Custom schedule/recompute loader, `ExecutionPlanner`, `CommDependencyController`, `CDCPPScheduler`, `CustomScheduleTrace`, `delay_config.py`, `ExperimentManager`. |
| `megatron/core/parallel_state.py` | Generalized `2 * pp_size` `_PIPELINE_EXTRA_GROUP` allocation/init, `_PIPELINE_CONTROL_GROUP` (Gloo), and embedding/stage-rank helpers. |
| `megatron/core/pipeline_parallel/schedules.py` | Scheduler selection and signature-safe `forward_step()` forwarding. |
| `megatron/training/arguments.py` | CLI flags (`--custom-pipeline-schedule`, `--custom-comm-dependency`, `--custom-recompute-config`, `--custom-schedule-trace-dir`) and generalized validation. |
| `pretrain_gpt.py` | GPT training entry point compatible with `checkpoint_activations_microbatch`. |
| `tests/unit_tests/pipeline_parallel/` | Unit tests and schedule/dependency fixtures. |

## CLI Usage

Pass the files produced by `bridge/export_schedule.py` to your Megatron launch command:

```text
--custom-pipeline-schedule /path/to/replay.order.json
--custom-comm-dependency /path/to/comm_dependency.json
--custom-recompute-config /path/to/recompute_config.json
--custom-link-delay-config /path/to/link_delay_config.json
--custom-delay-backend host
--enable-early-notify
--custom-schedule-trace-dir /path/to/trace_dir
```

- `--custom-pipeline-schedule` automatically enables `--enable_cdcpp_scheduler` and cannot be combined with `--static_schedule` or `--dynamic_schedule`.
- `--custom-comm-dependency`, `--custom-recompute-config`, `--custom-link-delay-config`, `--enable-early-notify`, `--custom-early-notify-ratio`, and `--custom-schedule-trace-dir` are optional and require `--custom-pipeline-schedule`.
- When `--custom-recompute-config` is omitted, standard Megatron `--recompute-granularity`, `--recompute-method`, and `--recompute-num-layers` flags apply per stage.

## Running CPU Unit Tests

```bash
PYTHONPATH=/path/to/Magellan_CameraReady/cross_DC_runtime \
pytest tests/unit_tests/pipeline_parallel/test_custom_schedule.py \
       tests/unit_tests/pipeline_parallel/test_custom_schedule_delay.py \
       tests/unit_tests/pipeline_parallel/test_custom_schedule_trace.py
```

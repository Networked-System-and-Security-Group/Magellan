<p align="center">
    <h1 align="center">MAGELLAN</h1>
</p>
<p align="center">
    A cross-DC pipeline-parallel LLM training framework that co-optimizes stage placement, contention-free and rate-allocated execution schedules, and selective activation recomputation across heterogeneous WAN topologies.
</p>

<p align="center">
    <img src=".assets/overview.png" alt="MAGELLAN workflow overview." width="75%" />
</p>

## Features

- 🧭 **Two-Stage Placement Search** enumerates contiguous stage-to-DC placements over heterogeneous WAN topologies and accelerates exploration with critical-path lower-bound pruning and GLOP flow-feasibility checks before running full scheduling.
- 🔀 **CFS & CFRA Scheduling** jointly optimizes forward/backward execution order, inter-DC communication dependencies, and selective per-stage activation retention via OR-Tools CP-SAT—eliminating shared-link contention with strict non-overlap (CFS) and applying fixed-rate allocation (CFRA, Algorithm 1) when individual flows cannot saturate bottleneck links.
- ⚡ **Cross-DC Megatron Runtime** executes bridged solver schedules, communication dependencies, and per-stage/microbatch recomputation plans on refactored Megatron-Core (`0.9.0rc0`) and CrossPipe with arbitrary `PP >= 2`, `TP >= 1`, `DP >= 1`, isolated directed P2P communicators, deadlock-free out-of-band CPU/Gloo dependency notifications (with optional chunked early-notify signaling), and per-channel WAN delay emulation (host timers on standard PyTorch or the optional CrossPipe PyTorch fork).

## Usage

Install the shared Python dependencies (Python 3.10+; standard PyTorch works out of the box):

```bash
pip install -r requirements.txt
```

See each component's README for detailed setup and usage instructions:

- [MAGELLAN Solver](magellan_solver/README.md): Standalone two-stage placement search, CFS/CFRA schedulers, baselines, and WAN simulator (see [schedulers](magellan_solver/schedulers/README.md) and [placement](magellan_solver/placement/README.md) for CLI details).
- [Solver-to-Megatron Bridge](bridge/README.md): Validates solver outputs and exports schedule, dependency, recomputation, and per-channel link-delay configs for Megatron.
- [MAGELLAN Cross-DC Runtime](cross_DC_runtime/README.md): Refactored Megatron-Core + CrossPipe distributed training runtime (an optional CrossPipe custom PyTorch fork can be fetched via [fetch_crosspipe_pytorch.sh](scripts/fetch_crosspipe_pytorch.sh)).

To run the CPU-only verification suite (solver, bridge, and multi-process CPU/Gloo runtime):

```bash
PYTHONPATH=.:cross_DC_runtime pytest tests
```

## Cite

Your citations are greatly appreciated. 🥰

- IEEE Reference
    > Haotian Deng, Xuebin Song, Menghao Zhang, Yuan Yang, and Junhao Dong. "Towards Optimal Execution Plan for Cross-DC LLM Training," in Proceedings of the 46th IEEE International Conference on Computer Communications (INFOCOMM), Honolulu, Hawaii, USA, May 24–27, 2027.
- Bibtex
    ```bibtex
    @inproceedings{magellan2027,
        author    = {Deng, Haotian and Song, Xuebin and Zhang, Menghao and Yang, Yuan and Dong, Junhao},
        title     = {Towards Optimal Execution Plan for {Cross-DC} {LLM} Training},
        booktitle = {Proceedings of the 46th IEEE International Conference on Computer Communications (INFOCOMM)},
        address   = {Honolulu, Hawaii, USA},
        month     = may,
        year      = {2027}
    }
    ```

## License

Original solver, bridge, and cross-DC scheduling extensions are released under the MIT License; see [LICENSE](LICENSE) for third-party notices (NVIDIA Megatron-LM/Megatron-Core and SPCL CrossPipe/PyTorch).

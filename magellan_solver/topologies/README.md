# Topologies (`magellan_solver/topologies/`)

WAN topology suites and helpers for MAGELLAN placement search, scheduling, and network emulation.

## Directory Layout

- `reference/` — 4-DC star reference topologies (`bw_300Gbps_lat_0.01s`, `bw_1Tbps_lat_0.01s`, `bw_300Gbps_lat_0`, `bw_300Gbps_debug`) containing `topology.txt`, `placement.txt`, and `capacities.txt` for `schedulers/`.
- `demo/` — Minimal `RAND_N4_E3_demo` random 4-DC topologies used by the CPU quickstarts and automated verification tests.
- `benchmarks/` — Topology families used in paper evaluations (`DC4_stars`, `DC5_stars`, `linear_4`, `linear_5`, `RAND_N5_E_4`, `RAND_N5_E_5`).

## File Formats

- **`topology.txt`**: Bidirectional WAN links (speed in bps, propagation delay in seconds):
  ```text
  seed: 0
  link 0 2 bandwidth=300000000000 delay=0.01
  link 1 2 bandwidth=300000000000 delay=0.01
  link 3 2 bandwidth=300000000000 delay=0.01
  ```
- **`placement.txt`**: Stage-to-DC mapping list (`stage2dc[stage_id] = dc_id`):
  ```text
  stage2dc: [0, 0, 1, 1, 2, 2, 3, 3]
  ```
- **`capacities.txt`**: Comma-separated per-DC stage slot capacities:
  ```text
  2,2,2,2
  ```

To generate new topology folders or bandwidth-randomized sweeps, use `python -m magellan_solver.tools.create_topology --help` and `python -m magellan_solver.tools.extend_topology_bandwidth --help`.

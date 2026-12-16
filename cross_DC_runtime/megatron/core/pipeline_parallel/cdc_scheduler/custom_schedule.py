"""Load and validate Magellan custom pipeline schedules.

This module deliberately has no torch dependency.  JSON files are normalized
and checked before the distributed runtime starts issuing communication.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import os
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


_COMPUTE_RE = re.compile(r"^(F|B)_(\d+)_(\d+)$")
_COMM_RE = re.compile(r"^Comm_(F|B)_(\d+)_(\d+)_(\d+)$")
_FORWARD_CHANNEL_RE = re.compile(r"^F_(\d+)_(\d+)$")
_BACKWARD_CHANNEL_RE = re.compile(r"^B_(\d+)_(\d+)$")


@dataclass(frozen=True, order=True)
class ComputeOpId:
    """A one-chunk forward or backward compute operation."""

    direction: str
    microbatch: int
    stage: int

    def __post_init__(self) -> None:
        if self.direction not in ("F", "B"):
            raise ValueError(f"unsupported compute direction {self.direction!r}")
        if self.microbatch < 0 or self.stage < 0:
            raise ValueError(f"negative compute operation index: {self}")

    @property
    def name(self) -> str:
        return f"{self.direction}_{self.microbatch}_{self.stage}"


@dataclass(frozen=True, order=True)
class CommOpId:
    """An adjacent-stage one-chunk pipeline communication operation."""

    direction: str
    microbatch: int
    src_stage: int
    dst_stage: int

    def __post_init__(self) -> None:
        if self.direction not in ("F", "B"):
            raise ValueError(f"unsupported communication direction {self.direction!r}")
        if min(self.microbatch, self.src_stage, self.dst_stage) < 0:
            raise ValueError(f"negative communication operation index: {self}")

    @property
    def name(self) -> str:
        return (
            f"Comm_{self.direction}_{self.microbatch}_"
            f"{self.src_stage}_{self.dst_stage}"
        )

    @property
    def channel(self) -> str:
        return f"{self.direction}_{self.src_stage}_{self.dst_stage}"


@dataclass(frozen=True)
class CommDependency:
    """A normalized communication completion-to-submission dependency."""

    dependency_id: int
    trigger: CommOpId
    target: CommOpId
    reason: str
    directed_link: Optional[str]
    is_remote: bool


@dataclass(frozen=True)
class CustomScheduleSpec:
    """Normalized, immutable custom schedule consumed by CrossPipe."""

    version: int
    pp_size: int
    num_microbatches: int
    compute_order: Tuple[Tuple[ComputeOpId, ...], ...]
    comm_order: Mapping[str, Tuple[CommOpId, ...]]
    comm_positions: Mapping[CommOpId, int]
    local_predecessors: Mapping[CommOpId, Tuple[CommOpId, ...]]
    remote_predecessors: Mapping[CommOpId, Tuple[CommDependency, ...]]
    dependencies: Tuple[CommDependency, ...]
    canonical_sha256: str
    schedule_path: str
    dependency_path: Optional[str]

    def predecessors_for(self, op: CommOpId) -> Tuple[CommOpId, ...]:
        """Return local completion predecessors for ``op``."""

        return self.local_predecessors.get(op, ())

    def remote_dependencies_for(
        self, op: CommOpId
    ) -> Tuple[CommDependency, ...]:
        """Return remote Gloo dependencies that gate ``op``."""

        return self.remote_predecessors.get(op, ())

    def comm_position(self, op: CommOpId) -> int:
        try:
            return self.comm_positions[op]
        except KeyError as exc:
            raise ValueError(f"communication operation is not in schedule: {op.name}") from exc


@dataclass(frozen=True)
class StageRecomputeSpec:
    """Per-stage recomputation policy parsed from recompute_config.json."""

    stage: int
    r_save: float
    recompute_ratio: float
    num_layers: Optional[int]
    recompute_granularity: Optional[str]
    recompute_method: Optional[str]
    recompute_num_layers: int
    checkpoint_microbatches: Tuple[int, ...]


@dataclass(frozen=True)
class CustomRecomputeSpec:
    """Normalized per-stage recomputation specification."""

    version: int
    pp_size: int
    num_microbatches: int
    recompute_mode: str
    stages: Tuple[StageRecomputeSpec, ...]
    config_path: str
    stage2dc: Optional[Tuple[int, ...]] = None

    def stage_spec(self, stage: int) -> StageRecomputeSpec:
        if stage < 0 or stage >= len(self.stages):
            raise ValueError(
                f"recompute stage {stage} is out of range for pp_size={self.pp_size}"
            )
        return self.stages[stage]


def load_custom_recompute_config(
    config_path: str,
    *,
    pp_size: int,
    num_microbatches: int,
) -> CustomRecomputeSpec:
    """Load and validate a bridged recompute_config.json file."""

    if pp_size <= 1:
        raise ValueError(f"custom recompute config requires PP > 1, got {pp_size}")
    if num_microbatches <= 0:
        raise ValueError(
            f"custom recompute config requires microbatches > 0, got {num_microbatches}"
        )

    raw_cfg, normalized_path = _read_json(config_path, "custom recompute config")
    if not isinstance(raw_cfg, dict):
        raise ValueError("custom recompute config must contain a JSON object")

    version = raw_cfg.get("version")
    if version != 1:
        raise ValueError(f"unsupported recompute_config.json version: {version!r}")

    cfg_pp_size = raw_cfg.get("pp_size")
    if cfg_pp_size != pp_size:
        raise ValueError(
            f"recompute_config pp_size={cfg_pp_size!r} does not match runtime pp_size={pp_size}"
        )

    cfg_num_microbatches = raw_cfg.get("num_microbatches")
    if cfg_num_microbatches != num_microbatches:
        raise ValueError(
            f"recompute_config num_microbatches={cfg_num_microbatches!r} does not match "
            f"runtime num_microbatches={num_microbatches}"
        )

    recompute_mode = raw_cfg.get("recompute_mode", "auto")
    if recompute_mode not in ("auto", "layer", "microbatch"):
        raise ValueError(f"unsupported recompute_mode: {recompute_mode!r}")

    raw_stage2dc = raw_cfg.get("stage2dc")
    stage2dc: Optional[Tuple[int, ...]] = None
    if raw_stage2dc is not None:
        raw_stage2dc_list = _require_list(raw_stage2dc, "recompute_config.stage2dc")
        if len(raw_stage2dc_list) != pp_size:
            raise ValueError(
                f"recompute_config.stage2dc length {len(raw_stage2dc_list)} != pp_size {pp_size}"
            )
        stage2dc = tuple(int(dc) for dc in raw_stage2dc_list)

    raw_stages = raw_cfg.get("stages")
    if not isinstance(raw_stages, dict):
        raise ValueError("recompute_config.stages must be a JSON object")

    expected_keys = {f"stage_{stage}" for stage in range(pp_size)}
    actual_keys = set(raw_stages)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"recompute_config.stages mismatch: missing={missing}, extra={extra}"
        )

    stage_specs: List[StageRecomputeSpec] = []
    for stage in range(pp_size):
        key = f"stage_{stage}"
        entry = raw_stages[key]
        if not isinstance(entry, dict):
            raise ValueError(f"recompute_config.stages.{key} must be a JSON object")
        if "r_save" not in entry:
            raise ValueError(f"recompute_config.stages.{key} missing 'r_save'")
        r_save = float(entry["r_save"])
        if not (0.0 <= r_save <= 1.0):
            raise ValueError(
                f"recompute_config.stages.{key}.r_save={r_save} must be in [0.0, 1.0]"
            )
        recompute_ratio = float(entry.get("recompute_ratio", round(1.0 - r_save, 6)))
        num_layers = entry.get("num_layers")
        if num_layers is not None:
            if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 0:
                raise ValueError(
                    f"recompute_config.stages.{key}.num_layers must be a non-negative integer or null"
                )
        recompute_granularity = entry.get("recompute_granularity")
        if recompute_granularity not in (None, "full", "selective"):
            raise ValueError(
                f"recompute_config.stages.{key}.recompute_granularity={recompute_granularity!r} is invalid"
            )
        recompute_method = entry.get("recompute_method")
        if recompute_method not in (None, "uniform", "block"):
            raise ValueError(
                f"recompute_config.stages.{key}.recompute_method={recompute_method!r} is invalid"
            )
        recompute_num_layers = entry.get("recompute_num_layers", 0)
        if isinstance(recompute_num_layers, bool) or not isinstance(recompute_num_layers, int) or recompute_num_layers < 0:
            raise ValueError(
                f"recompute_config.stages.{key}.recompute_num_layers must be a non-negative integer"
            )
        raw_ckpts = _require_list(
            entry.get("checkpoint_microbatches", []),
            f"recompute_config.stages.{key}.checkpoint_microbatches",
        )
        checkpoint_microbatches = tuple(int(mb) for mb in raw_ckpts)
        if len(set(checkpoint_microbatches)) != len(checkpoint_microbatches):
            raise ValueError(
                f"recompute_config.stages.{key}.checkpoint_microbatches contains duplicates"
            )
        for mb in checkpoint_microbatches:
            if mb < 0 or mb >= num_microbatches:
                raise ValueError(
                    f"recompute_config.stages.{key}.checkpoint_microbatches contains out-of-range microbatch {mb}"
                )
        stage_specs.append(
            StageRecomputeSpec(
                stage=stage,
                r_save=r_save,
                recompute_ratio=recompute_ratio,
                num_layers=num_layers,
                recompute_granularity=recompute_granularity,
                recompute_method=recompute_method,
                recompute_num_layers=recompute_num_layers,
                checkpoint_microbatches=checkpoint_microbatches,
            )
        )

    return CustomRecomputeSpec(
        version=version,
        pp_size=pp_size,
        num_microbatches=num_microbatches,
        recompute_mode=recompute_mode,
        stages=tuple(stage_specs),
        config_path=normalized_path,
        stage2dc=stage2dc,
    )


def parse_compute_op(name: str) -> ComputeOpId:
    match = _COMPUTE_RE.fullmatch(str(name))
    if match is None:
        raise ValueError(f"invalid compute operation name: {name!r}")
    direction, microbatch, stage = match.groups()
    return ComputeOpId(direction, int(microbatch), int(stage))


def parse_comm_op(name: str) -> CommOpId:
    match = _COMM_RE.fullmatch(str(name))
    if match is None:
        raise ValueError(f"invalid communication operation name: {name!r}")
    direction, microbatch, src_stage, dst_stage = match.groups()
    return CommOpId(
        direction,
        int(microbatch),
        int(src_stage),
        int(dst_stage),
    )


def _read_json(path: str, label: str):
    normalized_path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(normalized_path):
        raise ValueError(f"{label} file does not exist: {normalized_path}")
    try:
        with open(normalized_path, "r", encoding="utf-8") as stream:
            return json.load(stream), normalized_path
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {label} file {normalized_path}: {exc}"
        ) from exc


def _require_list(value, description: str) -> List:
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a JSON array")
    return value


def _expected_comm_channels(pp_size: int) -> Tuple[str, ...]:
    channels: List[str] = []
    for stage in range(pp_size - 1):
        channels.append(f"F_{stage}_{stage + 1}")
        channels.append(f"B_{stage + 1}_{stage}")
    return tuple(channels)


def _parse_channel_key(key: str) -> Tuple[str, int, int]:
    forward = _FORWARD_CHANNEL_RE.fullmatch(key)
    backward = _BACKWARD_CHANNEL_RE.fullmatch(key)
    match = forward or backward
    if match is None:
        raise ValueError(f"invalid communication channel key: {key!r}")
    direction = "F" if forward is not None else "B"
    src_stage, dst_stage = (int(value) for value in match.groups())
    return direction, src_stage, dst_stage


def _normalize_compute_order(
    raw_compute,
    *,
    pp_size: int,
    num_microbatches: int,
) -> Tuple[Tuple[ComputeOpId, ...], ...]:
    if not isinstance(raw_compute, dict):
        raise ValueError("compute must be a JSON object")

    expected_keys = {f"stage_{stage}" for stage in range(pp_size)}
    actual_keys = set(raw_compute)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"compute stage mismatch: missing={missing}, extra={extra}")

    normalized: List[Tuple[ComputeOpId, ...]] = []
    for stage in range(pp_size):
        key = f"stage_{stage}"
        names = _require_list(raw_compute[key], f"compute.{key}")
        parsed = tuple(parse_compute_op(name) for name in names)
        if len(parsed) != 2 * num_microbatches:
            raise ValueError(
                f"{key} has {len(parsed)} operations; expected "
                f"{2 * num_microbatches}"
            )
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"{key} contains duplicate compute operations")
        wrong_stage = [op.name for op in parsed if op.stage != stage]
        if wrong_stage:
            raise ValueError(f"{key} contains operations for another stage: {wrong_stage}")

        expected = {
            ComputeOpId(direction, microbatch, stage)
            for direction in ("F", "B")
            for microbatch in range(num_microbatches)
        }
        actual = set(parsed)
        if actual != expected:
            missing = sorted(op.name for op in expected - actual)
            extra = sorted(op.name for op in actual - expected)
            raise ValueError(
                f"{key} operation mismatch: missing={missing}, extra={extra}"
            )
        normalized.append(parsed)

    return tuple(normalized)


def _normalize_comm_order(
    raw_comm,
    *,
    pp_size: int,
    num_microbatches: int,
) -> Tuple[Dict[str, Tuple[CommOpId, ...]], Dict[CommOpId, int]]:
    if not isinstance(raw_comm, dict):
        raise ValueError("comm must be a JSON object")

    expected_keys = set(_expected_comm_channels(pp_size))
    actual_keys = set(raw_comm)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"communication channel mismatch: missing={missing}, extra={extra}"
        )

    normalized: Dict[str, Tuple[CommOpId, ...]] = {}
    positions: Dict[CommOpId, int] = {}
    all_ops = set()
    for key in _expected_comm_channels(pp_size):
        direction, src_stage, dst_stage = _parse_channel_key(key)
        if abs(src_stage - dst_stage) != 1:
            raise ValueError(f"non-adjacent communication channel: {key}")
        if direction == "F" and dst_stage != src_stage + 1:
            raise ValueError(f"invalid forward communication channel: {key}")
        if direction == "B" and dst_stage != src_stage - 1:
            raise ValueError(f"invalid backward communication channel: {key}")

        names = _require_list(raw_comm[key], f"comm.{key}")
        parsed = tuple(parse_comm_op(name) for name in names)
        if len(parsed) != num_microbatches:
            raise ValueError(
                f"comm.{key} has {len(parsed)} operations; expected "
                f"{num_microbatches}"
            )
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"comm.{key} contains duplicate operations")
        for index, op in enumerate(parsed):
            if (
                op.direction != direction
                or op.src_stage != src_stage
                or op.dst_stage != dst_stage
            ):
                raise ValueError(
                    f"comm.{key} contains operation for another channel: {op.name}"
                )
            if op.microbatch >= num_microbatches:
                raise ValueError(
                    f"comm.{key} contains out-of-range microbatch: {op.name}"
                )
            positions[op] = index

        expected = {
            CommOpId(direction, microbatch, src_stage, dst_stage)
            for microbatch in range(num_microbatches)
        }
        actual = set(parsed)
        if actual != expected:
            missing = sorted(op.name for op in expected - actual)
            extra = sorted(op.name for op in actual - expected)
            raise ValueError(
                f"comm.{key} operation mismatch: missing={missing}, extra={extra}"
            )
        overlap = all_ops.intersection(actual)
        if overlap:
            raise ValueError(
                "communication operation appears in multiple channels: "
                f"{sorted(op.name for op in overlap)}"
            )
        all_ops.update(actual)
        normalized[key] = parsed

    return normalized, positions


def _normalize_dependency_edges(
    raw_dependency,
    *,
    comm_ops: Iterable[CommOpId],
    dependency_path: str,
) -> Tuple[Tuple[CommOpId, CommOpId, str, Optional[str]], ...]:
    if not isinstance(raw_dependency, dict):
        raise ValueError(f"dependency file must contain an object: {dependency_path}")
    edges = _require_list(raw_dependency.get("edges"), "dependency edges")
    declared_count = raw_dependency.get("edge_count")
    if declared_count is not None and declared_count != len(edges):
        raise ValueError(
            f"dependency edge_count={declared_count} but file contains {len(edges)} edges"
        )

    known = {op.name: op for op in comm_ops}
    normalized: Dict[
        Tuple[CommOpId, CommOpId],
        Tuple[CommOpId, CommOpId, str, Optional[str]],
    ] = {}
    notify_pairs = set()

    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            raise ValueError(f"dependency edge {index} must be an object")
        reason = str(edge.get("reason", ""))
        directed_link = edge.get("directed_link")
        if directed_link is not None:
            directed_link = str(directed_link)

        trigger_name = edge.get("trigger_comm")
        target_name = edge.get("target_comm")
        if trigger_name is not None or target_name is not None:
            if trigger_name is None or target_name is None:
                raise ValueError(
                    f"dependency edge {index} must provide both trigger_comm and "
                    "target_comm"
                )
            if trigger_name not in known or target_name not in known:
                raise ValueError(
                    f"dependency edge {index} references unknown communication: "
                    f"{trigger_name!r} -> {target_name!r}"
                )
            pair = (known[trigger_name], known[target_name])
            notify_pairs.add(pair)
            normalized[pair] = (
                pair[0],
                pair[1],
                reason or "insert_notify_delay_op",
                directed_link,
            )
            continue

        from_name = edge.get("from_op")
        to_name = edge.get("to_op")
        if from_name not in known or to_name not in known:
            raise ValueError(
                f"dependency edge {index} must be communication-to-communication "
                f"or provide trigger_comm/target_comm: {from_name!r} -> {to_name!r}"
            )
        pair = (known[from_name], known[to_name])
        if pair in normalized and pair not in notify_pairs:
            raise ValueError(
                f"duplicate communication dependency: {pair[0].name} -> "
                f"{pair[1].name}"
            )
        normalized[pair] = (
            pair[0],
            pair[1],
            reason or "explicit_comm_dependency",
            directed_link,
        )

    result = []
    for trigger, target, reason, directed_link in normalized.values():
        if trigger == target:
            raise ValueError(f"self communication dependency: {trigger.name}")
        result.append((trigger, target, reason, directed_link))
    return tuple(
        sorted(
            result,
            key=lambda item: (
                item[0].name,
                item[1].name,
                item[2],
                item[3] or "",
            ),
        )
    )


def _add_edge(
    adjacency: Dict[str, set],
    indegree: Dict[str, int],
    source: str,
    target: str,
) -> None:
    if target not in adjacency[source]:
        adjacency[source].add(target)
        indegree[target] += 1


def _validate_acyclic(
    compute_order: Sequence[Sequence[ComputeOpId]],
    comm_order: Mapping[str, Sequence[CommOpId]],
    dependencies: Sequence[Tuple[CommOpId, CommOpId, str, Optional[str]]],
    *,
    pp_size: int,
    num_microbatches: int,
) -> None:
    compute_ops = [op for stage in compute_order for op in stage]
    comm_ops = [op for channel in comm_order.values() for op in channel]
    nodes = {op.name for op in compute_ops}
    nodes.update(op.name for op in comm_ops)
    adjacency: Dict[str, set] = {name: set() for name in nodes}
    indegree = {name: 0 for name in nodes}

    for stage_order in compute_order:
        for previous, current in zip(stage_order[:-1], stage_order[1:]):
            _add_edge(adjacency, indegree, previous.name, current.name)

    for channel_order in comm_order.values():
        for previous, current in zip(channel_order[:-1], channel_order[1:]):
            _add_edge(adjacency, indegree, previous.name, current.name)

    for microbatch in range(num_microbatches):
        for stage in range(pp_size - 1):
            forward_compute = ComputeOpId("F", microbatch, stage)
            forward_comm = CommOpId("F", microbatch, stage, stage + 1)
            next_forward = ComputeOpId("F", microbatch, stage + 1)
            _add_edge(adjacency, indegree, forward_compute.name, forward_comm.name)
            _add_edge(adjacency, indegree, forward_comm.name, next_forward.name)

            backward_compute = ComputeOpId("B", microbatch, stage + 1)
            backward_comm = CommOpId("B", microbatch, stage + 1, stage)
            next_backward = ComputeOpId("B", microbatch, stage)
            _add_edge(adjacency, indegree, backward_compute.name, backward_comm.name)
            _add_edge(adjacency, indegree, backward_comm.name, next_backward.name)

        _add_edge(
            adjacency,
            indegree,
            ComputeOpId("F", microbatch, pp_size - 1).name,
            ComputeOpId("B", microbatch, pp_size - 1).name,
        )

    for trigger, target, _reason, _directed_link in dependencies:
        _add_edge(adjacency, indegree, trigger.name, target.name)

    # The target sender performs dependency waits on its CPU scheduler thread.
    # Model that blocking edge to the first compute that follows the target's
    # eventual send-event placement, so a cross-rank control-plane deadlock is
    # rejected before distributed execution.
    compute_indices = {
        operation: index
        for stage_order in compute_order
        for index, operation in enumerate(stage_order)
    }
    channel_predecessors = defaultdict(list)
    for channel_order in comm_order.values():
        for previous, current in zip(channel_order[:-1], channel_order[1:]):
            channel_predecessors[current].append(previous)

    extra_local_predecessors = defaultdict(list)
    extra_remote_predecessors = defaultdict(list)
    for trigger, target, _reason, _directed_link in dependencies:
        if trigger.src_stage == target.src_stage:
            extra_local_predecessors[target].append(trigger)
        else:
            extra_remote_predecessors[target].append(trigger)

    emission_indices = {}
    for stage in range(pp_size):
        stage_operations = [
            operation
            for channel_order in comm_order.values()
            for operation in channel_order
            if operation.src_stage == stage
        ]
        successors = {operation: set() for operation in stage_operations}
        local_indegree = {operation: 0 for operation in stage_operations}
        for target in stage_operations:
            for predecessor in (
                channel_predecessors[target]
                + extra_local_predecessors[target]
            ):
                if target not in successors[predecessor]:
                    successors[predecessor].add(target)
                    local_indegree[target] += 1

        ready_operations = sorted(
            (
                operation
                for operation, degree in local_indegree.items()
                if degree == 0
            ),
            key=lambda operation: operation.name,
        )
        ordered_operations = []
        while ready_operations:
            operation = ready_operations.pop(0)
            ordered_operations.append(operation)
            for successor in sorted(
                successors[operation],
                key=lambda item: item.name,
            ):
                local_indegree[successor] -= 1
                if local_indegree[successor] == 0:
                    ready_operations.append(successor)
                    ready_operations.sort(key=lambda item: item.name)
        if len(ordered_operations) != len(stage_operations):
            raise ValueError(
                f"custom communication dependencies contain a local cycle "
                f"on stage {stage}"
            )

        for operation in ordered_operations:
            producer = ComputeOpId(
                operation.direction,
                operation.microbatch,
                operation.src_stage,
            )
            emission_index = compute_indices[producer]
            for predecessor in (
                channel_predecessors[operation]
                + extra_local_predecessors[operation]
            ):
                emission_index = max(
                    emission_index,
                    emission_indices[predecessor],
                )
            emission_indices[operation] = emission_index

    for target in comm_ops:
        blocking_predecessors = (
            channel_predecessors[target]
            + extra_local_predecessors[target]
            + extra_remote_predecessors[target]
        )
        if not blocking_predecessors:
            continue
        stage_order = compute_order[target.src_stage]
        next_index = emission_indices[target] + 1
        if next_index >= len(stage_order):
            continue
        next_compute = stage_order[next_index]
        for predecessor in blocking_predecessors:
            _add_edge(
                adjacency,
                indegree,
                predecessor.name,
                next_compute.name,
            )

    ready = deque(sorted(name for name, degree in indegree.items() if degree == 0))
    visited = []
    while ready:
        current = ready.popleft()
        visited.append(current)
        for target in sorted(adjacency[current]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)

    if len(visited) != len(nodes):
        cyclic = sorted(name for name, degree in indegree.items() if degree > 0)
        raise ValueError(
            "custom schedule dependency graph contains a cycle involving: "
            f"{cyclic[:16]}"
        )


def load_custom_schedule(
    schedule_path: str,
    dependency_path: Optional[str],
    *,
    pp_size: int,
    num_microbatches: int,
) -> CustomScheduleSpec:
    """Load, normalize, and validate Magellan schedule files."""

    if pp_size <= 1:
        raise ValueError(f"custom pipeline schedule requires PP > 1, got {pp_size}")
    if num_microbatches <= 0:
        raise ValueError(
            f"custom pipeline schedule requires microbatches > 0, got "
            f"{num_microbatches}"
        )

    raw_schedule, normalized_schedule_path = _read_json(
        schedule_path, "custom pipeline schedule"
    )
    if not isinstance(raw_schedule, dict):
        raise ValueError("custom pipeline schedule must contain a JSON object")
    version = raw_schedule.get("version")
    if version != 1:
        raise ValueError(f"unsupported replay.order.json version: {version!r}")

    compute_order = _normalize_compute_order(
        raw_schedule.get("compute"),
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )
    comm_order, comm_positions = _normalize_comm_order(
        raw_schedule.get("comm"),
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )
    all_comm_ops = tuple(op for order in comm_order.values() for op in order)

    normalized_dependency_path = None
    raw_dependencies: Tuple[
        Tuple[CommOpId, CommOpId, str, Optional[str]], ...
    ] = ()
    if dependency_path is not None:
        raw_dependency, normalized_dependency_path = _read_json(
            dependency_path, "custom communication dependency"
        )
        raw_dependencies = _normalize_dependency_edges(
            raw_dependency,
            comm_ops=all_comm_ops,
            dependency_path=normalized_dependency_path,
        )

    channel_edges = {
        (previous, current)
        for order in comm_order.values()
        for previous, current in zip(order[:-1], order[1:])
    }
    extra_dependencies = tuple(
        dependency
        for dependency in raw_dependencies
        if (dependency[0], dependency[1]) not in channel_edges
    )

    _validate_acyclic(
        compute_order,
        comm_order,
        extra_dependencies,
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )

    normalized_dependencies: List[CommDependency] = []
    local_predecessors = defaultdict(list)
    remote_predecessors = defaultdict(list)

    for previous, current in sorted(
        channel_edges, key=lambda pair: (pair[1].name, pair[0].name)
    ):
        local_predecessors[current].append(previous)

    for dependency_id, (
        trigger,
        target,
        reason,
        directed_link,
    ) in enumerate(extra_dependencies):
        is_remote = trigger.src_stage != target.src_stage
        dependency = CommDependency(
            dependency_id=dependency_id,
            trigger=trigger,
            target=target,
            reason=reason,
            directed_link=directed_link,
            is_remote=is_remote,
        )
        normalized_dependencies.append(dependency)
        if is_remote:
            remote_predecessors[target].append(dependency)
        else:
            local_predecessors[target].append(trigger)

    canonical_object = {
        "version": version,
        "pp_size": pp_size,
        "num_microbatches": num_microbatches,
        "compute": {
            f"stage_{stage}": [op.name for op in order]
            for stage, order in enumerate(compute_order)
        },
        "comm": {
            channel: [op.name for op in order]
            for channel, order in sorted(comm_order.items())
        },
        "dependencies": [
            {
                "dependency_id": dependency.dependency_id,
                "trigger": dependency.trigger.name,
                "target": dependency.target.name,
                "reason": dependency.reason,
                "directed_link": dependency.directed_link,
                "is_remote": dependency.is_remote,
            }
            for dependency in normalized_dependencies
        ],
    }
    canonical = json.dumps(
        canonical_object,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return CustomScheduleSpec(
        version=version,
        pp_size=pp_size,
        num_microbatches=num_microbatches,
        compute_order=compute_order,
        comm_order=comm_order,
        comm_positions=comm_positions,
        local_predecessors={
            target: tuple(sorted(predecessors))
            for target, predecessors in local_predecessors.items()
        },
        remote_predecessors={
            target: tuple(
                sorted(
                    dependencies,
                    key=lambda dependency: dependency.dependency_id,
                )
            )
            for target, dependencies in remote_predecessors.items()
        },
        dependencies=tuple(normalized_dependencies),
        canonical_sha256=digest,
        schedule_path=normalized_schedule_path,
        dependency_path=normalized_dependency_path,
    )

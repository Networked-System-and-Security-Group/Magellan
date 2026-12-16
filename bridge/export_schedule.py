"""Bridge MAGELLAN solver outputs into Megatron-consumable schedule files.

This module is standalone (no torch or Megatron dependency required) while
enforcing the exact validation contract of
``megatron.core.pipeline_parallel.cdc_scheduler.custom_schedule``.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


R_SAVE_SCALE = 100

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
class ValidatedSchedule:
    """Validated canonical schedule and normalized dependencies."""

    version: int
    pp_size: int
    num_microbatches: int
    compute_order: Tuple[Tuple[ComputeOpId, ...], ...]
    comm_order: Mapping[str, Tuple[CommOpId, ...]]
    dependencies: Tuple[CommDependency, ...]
    canonical_sha256: str


def _parse_compute_op(name: Any) -> ComputeOpId:
    if not isinstance(name, str):
        raise ValueError(f"compute operation name must be a string: {name!r}")
    match = _COMPUTE_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid compute operation name: {name!r}")
    direction, microbatch, stage = match.groups()
    return ComputeOpId(direction, int(microbatch), int(stage))


def _parse_comm_op(name: Any) -> CommOpId:
    if not isinstance(name, str):
        raise ValueError(f"communication operation name must be a string: {name!r}")
    match = _COMM_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid communication operation name: {name!r}")
    direction, microbatch, src_stage, dst_stage = match.groups()
    return CommOpId(direction, int(microbatch), int(src_stage), int(dst_stage))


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


def _read_json(path: Path, label: str) -> Any:
    if not path.is_file():
        raise ValueError(f"{label} file does not exist: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {label} file {path}: {exc}") from exc


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _require_list(value: Any, description: str) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a JSON array")
    return value


def _infer_schedule_dimensions(raw_schedule: Mapping[str, Any]) -> Tuple[int, int]:
    raw_compute = raw_schedule.get("compute")
    if not isinstance(raw_compute, dict) or not raw_compute:
        raise ValueError("compute must be a non-empty JSON object")

    pp_size = len(raw_compute)
    if pp_size <= 1:
        raise ValueError(f"custom pipeline schedule requires PP > 1, got {pp_size}")

    expected_keys = {f"stage_{stage}" for stage in range(pp_size)}
    actual_keys = set(raw_compute.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"compute stage mismatch: missing={missing}, extra={extra}")

    stage0 = _require_list(raw_compute["stage_0"], "compute.stage_0")
    if len(stage0) < 2 or len(stage0) % 2 != 0:
        raise ValueError(
            f"compute.stage_0 has {len(stage0)} operations; expected a positive even count (2 * num_microbatches)"
        )
    num_microbatches = len(stage0) // 2
    return pp_size, num_microbatches


def _normalize_compute_order(
    raw_compute: Any,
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
        parsed = tuple(_parse_compute_op(name) for name in names)
        if len(parsed) != 2 * num_microbatches:
            raise ValueError(
                f"{key} has {len(parsed)} operations; expected {2 * num_microbatches}"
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
            raise ValueError(f"{key} operation mismatch: missing={missing}, extra={extra}")
        normalized.append(parsed)

    return tuple(normalized)


def _normalize_comm_order(
    raw_comm: Any,
    *,
    pp_size: int,
    num_microbatches: int,
) -> Dict[str, Tuple[CommOpId, ...]]:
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
        parsed = tuple(_parse_comm_op(name) for name in names)
        if len(parsed) != num_microbatches:
            raise ValueError(
                f"comm.{key} has {len(parsed)} operations; expected {num_microbatches}"
            )
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"comm.{key} contains duplicate operations")
        for op in parsed:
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

        expected = {
            CommOpId(direction, microbatch, src_stage, dst_stage)
            for microbatch in range(num_microbatches)
        }
        actual = set(parsed)
        if actual != expected:
            missing = sorted(op.name for op in expected - actual)
            extra = sorted(op.name for op in actual - expected)
            raise ValueError(f"comm.{key} operation mismatch: missing={missing}, extra={extra}")
        overlap = all_ops.intersection(actual)
        if overlap:
            raise ValueError(
                "communication operation appears in multiple channels: "
                f"{sorted(op.name for op in overlap)}"
            )
        all_ops.update(actual)
        normalized[key] = parsed

    return normalized


def normalize_comm_dependencies(
    raw_dependency: Optional[Mapping[str, Any]],
    *,
    known_comm_names: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Normalize solver notification_deps.json into canonical comm_dependency.json.

    Collapses ``Notify_*`` two-hop proxy pairs (``from_op -> Notify_* -> to_op``)
    into single direct edges ``{"from_op", "to_op", "directed_link", "reason"}``,
    deduplicates by ``(from_op, to_op)``, and sorts deterministically.
    """

    if raw_dependency is None:
        return {"edge_count": 0, "edges": []}

    if not isinstance(raw_dependency, dict):
        raise ValueError("notification dependency file must contain a JSON object")

    raw_edges = _require_list(raw_dependency.get("edges"), "dependency edges")
    declared_count = raw_dependency.get("edge_count")
    if declared_count is not None and declared_count != len(raw_edges):
        raise ValueError(
            f"dependency edge_count={declared_count} but file contains {len(raw_edges)} edges"
        )

    known_set = None if known_comm_names is None else set(known_comm_names)
    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    proxy_in: Dict[str, List[Tuple[str, Optional[str], str]]] = defaultdict(list)
    proxy_out: Dict[str, List[Tuple[str, Optional[str], str]]] = defaultdict(list)

    def _record_edge(
        from_op: str,
        to_op: str,
        *,
        directed_link: Optional[str],
        reason: str,
    ) -> None:
        if from_op == to_op:
            raise ValueError(f"self communication dependency: {from_op}")
        if known_set is not None and (from_op not in known_set or to_op not in known_set):
            raise ValueError(
                f"dependency references unknown communication: {from_op!r} -> {to_op!r}"
            )
        pair = (from_op, to_op)
        if pair not in deduped:
            deduped[pair] = {
                "from_op": from_op,
                "to_op": to_op,
                "directed_link": directed_link,
                "reason": reason,
            }
        elif deduped[pair]["directed_link"] is None and directed_link is not None:
            deduped[pair]["directed_link"] = directed_link

    for index, edge in enumerate(raw_edges):
        if not isinstance(edge, dict):
            raise ValueError(f"dependency edge {index} must be an object")

        raw_reason = edge.get("reason")
        reason = "" if raw_reason is None else str(raw_reason)
        directed_link = edge.get("directed_link")
        if directed_link is not None:
            directed_link = str(directed_link)

        trigger_name = edge.get("trigger_comm")
        target_name = edge.get("target_comm")
        if trigger_name is not None or target_name is not None:
            if trigger_name is None or target_name is None:
                raise ValueError(
                    f"dependency edge {index} must provide both trigger_comm and target_comm"
                )
            _record_edge(
                str(trigger_name),
                str(target_name),
                directed_link=directed_link,
                reason=reason or "insert_notify_delay_op",
            )
            continue

        from_name = edge.get("from_op")
        to_name = edge.get("to_op")
        if not isinstance(from_name, str) or not isinstance(to_name, str):
            raise ValueError(
                f"dependency edge {index} must provide string from_op and to_op: {edge!r}"
            )

        if to_name.startswith("Notify_") and not from_name.startswith("Notify_"):
            proxy_in[to_name].append(
                (from_name, directed_link, reason or "insert_notify_delay_op")
            )
            continue
        if from_name.startswith("Notify_") and not to_name.startswith("Notify_"):
            proxy_out[from_name].append(
                (to_name, directed_link, reason or "insert_notify_delay_op")
            )
            continue
        if from_name.startswith("Notify_") and to_name.startswith("Notify_"):
            raise ValueError(
                f"dependency edge {index} chains Notify_* without trigger_comm/target_comm: "
                f"{from_name!r} -> {to_name!r}"
            )

        _record_edge(
            from_name,
            to_name,
            directed_link=directed_link,
            reason=reason or "explicit_comm_dependency",
        )

    all_proxies = set(proxy_in.keys()) | set(proxy_out.keys())
    for proxy_name in sorted(all_proxies):
        ins = proxy_in.get(proxy_name, [])
        outs = proxy_out.get(proxy_name, [])
        if not ins or not outs:
            raise ValueError(
                f"incomplete Notify_* proxy pair for {proxy_name!r} "
                f"(incoming={len(ins)}, outgoing={len(outs)})"
            )
        for from_op, in_link, in_reason in ins:
            for to_op, out_link, out_reason in outs:
                _record_edge(
                    from_op,
                    to_op,
                    directed_link=in_link if in_link is not None else out_link,
                    reason=in_reason or out_reason or "insert_notify_delay_op",
                )

    sorted_edges = sorted(
        deduped.values(),
        key=lambda item: (
            item["from_op"],
            item["to_op"],
            item["reason"],
            item["directed_link"] or "",
        ),
    )
    return {
        "edge_count": len(sorted_edges),
        "edges": sorted_edges,
    }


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

    emission_indices: Dict[CommOpId, int] = {}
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
                channel_predecessors[target] + extra_local_predecessors[target]
            ):
                if target not in successors[predecessor]:
                    successors[predecessor].add(target)
                    local_indegree[target] += 1

        ready_operations = sorted(
            (op for op, degree in local_indegree.items() if degree == 0),
            key=lambda op: op.name,
        )
        ordered_operations = []
        while ready_operations:
            operation = ready_operations.pop(0)
            ordered_operations.append(operation)
            for successor in sorted(successors[operation], key=lambda item: item.name):
                local_indegree[successor] -= 1
                if local_indegree[successor] == 0:
                    ready_operations.append(successor)
                    ready_operations.sort(key=lambda item: item.name)
        if len(ordered_operations) != len(stage_operations):
            raise ValueError(
                f"custom communication dependencies contain a local cycle on stage {stage}"
            )

        for operation in ordered_operations:
            producer = ComputeOpId(
                operation.direction, operation.microbatch, operation.src_stage
            )
            emission_index = compute_indices[producer]
            for predecessor in (
                channel_predecessors[operation] + extra_local_predecessors[operation]
            ):
                emission_index = max(emission_index, emission_indices[predecessor])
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
            _add_edge(adjacency, indegree, predecessor.name, next_compute.name)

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
            f"custom schedule dependency graph contains a cycle involving: {cyclic[:16]}"
        )


def validate_schedule_and_dependencies(
    raw_schedule: Any,
    raw_dependency: Optional[Mapping[str, Any]],
) -> Tuple[ValidatedSchedule, Dict[str, Any], Dict[str, Any]]:
    """Validate schedule and normalize communication dependencies.

    Returns ``(validated_spec, canonical_order_json, normalized_comm_dep_json)``.
    """

    if not isinstance(raw_schedule, dict):
        raise ValueError("custom pipeline schedule must contain a JSON object")
    version = raw_schedule.get("version")
    if version != 1:
        raise ValueError(f"unsupported replay.order.json version: {version!r}")

    pp_size, num_microbatches = _infer_schedule_dimensions(raw_schedule)
    compute_order = _normalize_compute_order(
        raw_schedule.get("compute"),
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )
    comm_order = _normalize_comm_order(
        raw_schedule.get("comm"),
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )

    all_comm_ops = tuple(op for order in comm_order.values() for op in order)
    known_comm = {op.name: op for op in all_comm_ops}

    normalized_dep_json = normalize_comm_dependencies(
        raw_dependency,
        known_comm_names=known_comm.keys(),
    )

    channel_edges = {
        (previous, current)
        for order in comm_order.values()
        for previous, current in zip(order[:-1], order[1:])
    }

    raw_dep_tuples: List[Tuple[CommOpId, CommOpId, str, Optional[str]]] = []
    for edge in normalized_dep_json["edges"]:
        trigger = known_comm[edge["from_op"]]
        target = known_comm[edge["to_op"]]
        if (trigger, target) not in channel_edges:
            raw_dep_tuples.append(
                (trigger, target, edge["reason"], edge["directed_link"])
            )

    _validate_acyclic(
        compute_order,
        comm_order,
        raw_dep_tuples,
        pp_size=pp_size,
        num_microbatches=num_microbatches,
    )

    normalized_dependencies = tuple(
        CommDependency(
            dependency_id=dep_id,
            trigger=trigger,
            target=target,
            reason=reason,
            directed_link=directed_link,
            is_remote=(trigger.src_stage != target.src_stage),
        )
        for dep_id, (trigger, target, reason, directed_link) in enumerate(raw_dep_tuples)
    )

    canonical_order_json = {
        "version": version,
        "compute": {
            f"stage_{stage}": [op.name for op in order]
            for stage, order in enumerate(compute_order)
        },
        "comm": {
            channel: [op.name for op in order]
            for channel, order in sorted(comm_order.items())
        },
    }

    canonical_object = {
        "version": version,
        "pp_size": pp_size,
        "num_microbatches": num_microbatches,
        "compute": canonical_order_json["compute"],
        "comm": canonical_order_json["comm"],
        "dependencies": [
            {
                "dependency_id": dep.dependency_id,
                "trigger": dep.trigger.name,
                "target": dep.target.name,
                "reason": dep.reason,
                "directed_link": dep.directed_link,
                "is_remote": dep.is_remote,
            }
            for dep in normalized_dependencies
        ],
    }
    digest = hashlib.sha256(
        json.dumps(canonical_object, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    spec = ValidatedSchedule(
        version=version,
        pp_size=pp_size,
        num_microbatches=num_microbatches,
        compute_order=compute_order,
        comm_order=comm_order,
        dependencies=normalized_dependencies,
        canonical_sha256=digest,
    )
    return spec, canonical_order_json, normalized_dep_json


def _read_stage2dc_from_placement_txt(placement_path: Path) -> List[int]:
    if not placement_path.is_file():
        raise ValueError(f"placement.txt not found: {placement_path}")
    for raw in placement_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("stage2dc:"):
            continue
        payload = line.split(":", 1)[1].strip()
        if payload.startswith("["):
            parsed = ast.literal_eval(payload)
            if not isinstance(parsed, (list, tuple)):
                raise ValueError(f"invalid stage2dc list in {placement_path}: {payload!r}")
            return [int(x) for x in parsed]
        return [int(x.strip()) for x in payload.split(",") if x.strip()]
    raise ValueError(f"stage2dc not found in {placement_path}")


def _parse_optional_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"unexpected boolean for integer field: {val!r}")
    if isinstance(val, int):
        return val
    text = str(val).strip()
    if text == "" or text.lower() in ("none", "null", "nan"):
        return None
    return int(float(text))


def _parse_optional_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"unexpected boolean for float field: {val!r}")
    text = str(val).strip()
    if text == "" or text.lower() in ("none", "null", "nan"):
        return None
    parsed = float(text)
    if math.isnan(parsed):
        return None
    return parsed


def _parse_optional_stage2dc(val: Any) -> Optional[List[int]]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    text = str(val).strip()
    if text == "" or text.lower() in ("none", "null"):
        return None
    if text.startswith("["):
        parsed = ast.literal_eval(text)
        return [int(x) for x in parsed]
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _load_placement_results(search_dir: Path) -> List[Dict[str, Any]]:
    jsonl_path = search_dir / "placement_results.jsonl"
    csv_path = search_dir / "placement_results.csv"

    rows: List[Dict[str, Any]] = []
    if jsonl_path.is_file():
        for line_no, raw in enumerate(
            jsonl_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_no} of {jsonl_path}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(f"row {line_no} in {jsonl_path} must be a JSON object")
            rows.append(obj)
        return rows

    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(
                    {
                        "placement_id": row.get("placement_id"),
                        "stage2dc": _parse_optional_stage2dc(row.get("stage2dc")),
                        "dc_pair_rank": _parse_optional_int(row.get("dc_pair_rank")),
                        "sat_makespan_s": _parse_optional_float(row.get("sat_makespan_s")),
                        "replay_makespan_s": _parse_optional_float(
                            row.get("replay_makespan_s")
                        ),
                        "replay_exit_code": _parse_optional_int(
                            row.get("replay_exit_code")
                        ),
                        "replay_out_dir": (
                            None
                            if not row.get("replay_out_dir")
                            or str(row.get("replay_out_dir")).strip().lower()
                            in ("none", "null")
                            else str(row.get("replay_out_dir")).strip()
                        ),
                    }
                )
        return rows

    raise ValueError(
        f"neither placement_results.jsonl nor placement_results.csv found in {search_dir}"
    )


def _select_placement_row(
    rows: Sequence[Dict[str, Any]],
    *,
    search_dir: Path,
    placement_id: Optional[str],
) -> Dict[str, Any]:
    eligible: List[Dict[str, Any]] = []
    for row in rows:
        exit_code = _parse_optional_int(row.get("replay_exit_code"))
        out_dir = row.get("replay_out_dir")
        has_magellan_best = (
            _parse_optional_float(row.get("magellan_best_makespan_s")) is not None
            or _parse_optional_float(row.get("schedule_makespan_s")) is not None
            or _parse_optional_float(row.get("rate_step4_makespan_s")) is not None
        )
        if (exit_code == 0 or (exit_code is None and has_magellan_best)) and out_dir is not None and str(out_dir).strip() != "":
            eligible.append(row)

    if placement_id is not None:
        for row in eligible:
            if row.get("placement_id") == placement_id:
                return row
        for row in rows:
            if row.get("placement_id") == placement_id:
                raise ValueError(
                    f"placement_id {placement_id!r} in {search_dir} is not eligible "
                    f"(replay_exit_code={row.get('replay_exit_code')!r}, "
                    f"replay_out_dir={row.get('replay_out_dir')!r})"
                )
        raise ValueError(f"placement_id {placement_id!r} not found in {search_dir}")

    if not eligible:
        raise ValueError(
            f"no successful placement with valid makespan and replay_out_dir in {search_dir}"
        )

    def _rank_key(row: Dict[str, Any]) -> Tuple[float, float, float, float, str]:
        mag_ms = _parse_optional_float(row.get("magellan_best_makespan_s"))
        replay_ms = _parse_optional_float(row.get("replay_makespan_s"))
        sat_ms = _parse_optional_float(row.get("sat_makespan_s"))
        if sat_ms is None:
            sat_ms = _parse_optional_float(row.get("contention-free-schedule_sat_makespan_s"))
        dc_rank = _parse_optional_int(row.get("dc_pair_rank"))
        return (
            float("inf") if mag_ms is None else mag_ms,
            float("inf") if replay_ms is None else replay_ms,
            float("inf") if sat_ms is None else sat_ms,
            float("inf") if dc_rank is None else float(dc_rank),
            str(row.get("placement_id") or ""),
        )

    return min(eligible, key=_rank_key)


def _resolve_replay_out_dir(
    raw_replay_out_dir: str,
    search_dir: Path,
    placement_id: Optional[str],
) -> Path:
    candidate = Path(raw_replay_out_dir)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
    else:
        rel_to_search = search_dir / candidate
        if rel_to_search.exists():
            return rel_to_search.resolve()
        if candidate.exists():
            return candidate.resolve()
    if placement_id:
        relocated = search_dir / "replay_runs" / placement_id
        if relocated.exists() and Path(raw_replay_out_dir).name == placement_id:
            return relocated.resolve()
    return candidate if candidate.is_absolute() else (search_dir / candidate)


def _resolve_cfra_step_dir(rate_root: Path) -> Optional[Path]:
    for step_name in ("step4_rate_boost", "step3_fixed_rate"):
        step_dir = rate_root / step_name
        if (step_dir / "replay.order.json").is_file() or (step_dir / "schedule.json").is_file():
            return step_dir
    return None


def _resolve_method_dir(
    base_dir: Path,
    *,
    schedule_method: str,
    experiment: str,
    preferred_method_hint: Optional[str] = None,
) -> Tuple[Path, str]:
    """Resolve an experiment/solver directory into ``(resolved_dir, solver_kind)``."""

    if schedule_method not in ("auto", "cfs", "cfra"):
        raise ValueError(
            f"schedule_method must be one of ('auto', 'cfs', 'cfra'), got {schedule_method!r}"
        )

    if schedule_method == "cfra":
        if (base_dir / "replay.order.json").is_file() and (
            (base_dir / "final_rates_all.txt").is_file()
            or (base_dir / "comm_rates.step4_boost.txt").is_file()
            or base_dir.name in ("step4_rate_boost", "step3_fixed_rate")
        ):
            return base_dir, "cfra"
        for rate_candidate in (base_dir, base_dir / "rate_allocation"):
            step_dir = _resolve_cfra_step_dir(rate_candidate)
            if step_dir is not None:
                return step_dir, "cfra"
        raise ValueError(f"CFRA output directory not found under {base_dir}")

    if schedule_method == "cfs":
        for cfs_candidate in (base_dir / "schedule", base_dir, base_dir / f"exp_{experiment}"):
            if (cfs_candidate / "replay.order.json").is_file() or (
                cfs_candidate / "schedule.json"
            ).is_file():
                return cfs_candidate, "cfs"
        raise ValueError(f"CFS output directory not found under {base_dir}")

    # auto mode: check direct step/order files first, then joint placement_schedule_solver layout,
    # then CFRA root, then legacy exp_<experiment>.
    if (base_dir / "replay.order.json").is_file():
        kind = (
            "cfra"
            if (
                (base_dir / "final_rates_all.txt").is_file()
                or (base_dir / "comm_rates.step4_boost.txt").is_file()
                or base_dir.name in ("step4_rate_boost", "step3_fixed_rate")
            )
            else ("cfs" if (base_dir / "summary.json").is_file() else "legacy")
        )
        return base_dir, kind

    if (base_dir / "schedule.json").is_file():
        return base_dir, "cfs"

    hint = (preferred_method_hint or "").lower()
    if "rate" in hint or "cfra" in hint or "step4" in hint or "step3" in hint:
        step_dir = _resolve_cfra_step_dir(base_dir / "rate_allocation")
        if step_dir is not None:
            return step_dir, "cfra"

    if (base_dir / "schedule" / "schedule.json").is_file() or (
        base_dir / "schedule" / "replay.order.json"
    ).is_file():
        return base_dir / "schedule", "cfs"

    step_dir = _resolve_cfra_step_dir(base_dir)
    if step_dir is not None:
        return step_dir, "cfra"

    step_dir = _resolve_cfra_step_dir(base_dir / "rate_allocation")
    if step_dir is not None:
        return step_dir, "cfra"

    legacy_dir = base_dir / f"exp_{experiment}"
    if (legacy_dir / "replay.order.json").is_file():
        return legacy_dir, "legacy"

    raise ValueError(
        f"no solver schedule found under {base_dir} (looked for replay.order.json, schedule.json, "
        f"schedule/, rate_allocation/, step4_rate_boost/, step3_fixed_rate/, exp_{experiment}/)"
    )


def _resolve_exp_dir(
    *,
    search_dir: Optional[Path],
    placement_id: Optional[str],
    solver_exp_dir: Optional[Path],
    experiment: str,
    placement_txt: Optional[Path],
    schedule_method: str = "auto",
) -> Tuple[Path, Optional[Path], Optional[str], Optional[List[int]], str]:
    if search_dir is not None and solver_exp_dir is not None:
        raise ValueError("specify only one of search_dir or solver_exp_dir")
    if search_dir is None and solver_exp_dir is None:
        raise ValueError("must specify either search_dir or solver_exp_dir")

    if search_dir is not None:
        resolved_search_dir = search_dir.expanduser().resolve()
        if not resolved_search_dir.is_dir():
            raise ValueError(f"search_dir does not exist: {resolved_search_dir}")
        rows = _load_placement_results(resolved_search_dir)
        selected = _select_placement_row(
            rows, search_dir=resolved_search_dir, placement_id=placement_id
        )
        chosen_id = str(selected.get("placement_id") or "") or None
        raw_replay_dir = str(selected["replay_out_dir"])
        replay_out_dir = _resolve_replay_out_dir(
            raw_replay_dir, resolved_search_dir, chosen_id
        )
        if not replay_out_dir.exists() and chosen_id:
            alt = resolved_search_dir / "replay_runs" / chosen_id
            if alt.exists():
                replay_out_dir = alt.resolve()

        hint = selected.get("magellan_best_method")
        if hint is None:
            best_json_path = resolved_search_dir / "final_best_by_magellan.json"
            if best_json_path.is_file():
                best_payload = _read_json(best_json_path, "final_best_by_magellan.json")
                best_obj = best_payload.get("best") if isinstance(best_payload, dict) else None
                if isinstance(best_obj, dict) and best_obj.get("placement_id") == chosen_id:
                    hint = best_obj.get("magellan_best_method")

        exp_dir, solver_kind = _resolve_method_dir(
            replay_out_dir,
            schedule_method=schedule_method,
            experiment=experiment,
            preferred_method_hint=None if hint is None else str(hint),
        )

        stage2dc: Optional[List[int]] = None
        if placement_txt is not None:
            stage2dc = _read_stage2dc_from_placement_txt(placement_txt.expanduser().resolve())
        elif chosen_id is not None:
            candidate_placement = (
                resolved_search_dir / "replay_inputs" / chosen_id / "placement.txt"
            )
            if candidate_placement.is_file():
                stage2dc = _read_stage2dc_from_placement_txt(candidate_placement)
            else:
                stage2dc = _parse_optional_stage2dc(selected.get("stage2dc"))
        else:
            stage2dc = _parse_optional_stage2dc(selected.get("stage2dc"))

        return exp_dir, resolved_search_dir, chosen_id, stage2dc, solver_kind

    assert solver_exp_dir is not None
    if placement_id is not None:
        raise ValueError("--placement-id is only valid with --search-dir")
    resolved_input = solver_exp_dir.expanduser().resolve()
    if not resolved_input.is_dir():
        raise ValueError(f"solver_exp_dir does not exist: {resolved_input}")

    exp_dir, solver_kind = _resolve_method_dir(
        resolved_input,
        schedule_method=schedule_method,
        experiment=experiment,
    )

    stage2dc = None
    if placement_txt is not None:
        stage2dc = _read_stage2dc_from_placement_txt(placement_txt.expanduser().resolve())
    else:
        for candidate in (
            exp_dir / "placement.txt",
            exp_dir.parent / "placement.txt",
            exp_dir.parent.parent / "placement.txt",
            resolved_input / "placement.txt",
        ):
            if candidate.is_file():
                stage2dc = _read_stage2dc_from_placement_txt(candidate)
                break

    inferred_placement_id: Optional[str] = None
    for ancestor in (exp_dir.parent, exp_dir.parent.parent, resolved_input):
        if ancestor.parent.name == "replay_runs" or ancestor.name.startswith("p_"):
            inferred_placement_id = ancestor.name
            break
    if inferred_placement_id is None and stage2dc is not None:
        inferred_placement_id = "p_" + "-".join(str(dc) for dc in stage2dc)

    return exp_dir, None, inferred_placement_id, stage2dc, solver_kind


def _schedule_json_to_replay_order(schedule_json_path: Path) -> Dict[str, Any]:
    """Convert CFS ``schedule.json`` list entries into canonical ``replay.order.json``."""

    entries = _read_json(schedule_json_path, "schedule.json")
    if not isinstance(entries, list):
        raise ValueError(f"schedule.json must contain a JSON array: {schedule_json_path}")

    compute_items: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    comm_items: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)

    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"schedule.json entry {idx} must be an object")
        op_name = str(item.get("op", ""))
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))

        comp_match = _COMPUTE_RE.fullmatch(op_name)
        if comp_match is not None:
            _direction, _mb, stage = comp_match.groups()
            compute_items[f"stage_{int(stage)}"].append((start, end, op_name))
            continue

        comm_match = _COMM_RE.fullmatch(op_name)
        if comm_match is not None:
            direction, _mb, src, dst = comm_match.groups()
            channel = f"{direction}_{int(src)}_{int(dst)}"
            comm_items[channel].append((start, end, op_name))

    return {
        "version": 1,
        "compute": {
            stage_key: [name for _s, _e, name in sorted(ops)]
            for stage_key, ops in sorted(compute_items.items(), key=lambda kv: int(kv[0].split("_")[1]))
        },
        "comm": {
            channel: [name for _s, _e, name in sorted(ops)]
            for channel, ops in sorted(comm_items.items())
        },
    }


def _parse_added_deps_txt(added_deps_path: Path) -> Dict[str, Any]:
    """Convert ``replay.added_deps.txt`` pairs into ``notification_deps`` dict format."""

    edges: List[Dict[str, Any]] = []
    for raw in added_deps_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        src_op, dst_op = parts[0], parts[1]
        if not (src_op.startswith("Comm_") and dst_op.startswith("Comm_")):
            continue
        edges.append(
            {
                "from_op": src_op,
                "to_op": dst_op,
                "reason": "replay_added_dep",
            }
        )
    return {"edge_count": len(edges), "edges": edges}


def _parse_final_rates_txt(rates_path: Path) -> Dict[str, float]:
    rates: Dict[str, float] = {}
    for raw in rates_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                rates[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return rates


def _parse_topology_txt(topology_path: Path) -> Dict[int, List[Tuple[int, float, float]]]:
    """Parse ``link u v bandwidth=<bps> delay=<sec>`` into bidirectional adjacency lists."""

    adj: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    for raw in topology_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("seed:"):
            continue
        parts = line.split()
        if len(parts) < 3 or parts[0] != "link":
            continue
        u = int(parts[1])
        v = int(parts[2])
        bw_bps = None
        delay_s = 0.0
        for tok in parts[3:]:
            if tok.startswith("bandwidth="):
                bw_bps = float(tok.split("=", 1)[1])
            elif tok.startswith("delay="):
                delay_s = float(tok.split("=", 1)[1])
        if bw_bps is None or bw_bps <= 0:
            raise ValueError(f"invalid link bandwidth in {topology_path}: {line!r}")
        if delay_s < 0:
            raise ValueError(f"negative link delay in {topology_path}: {line!r}")
        adj[u].append((v, bw_bps, delay_s))
        adj[v].append((u, bw_bps, delay_s))
    if not adj:
        raise ValueError(f"no links found in topology file: {topology_path}")
    return adj


def _find_dc_path(
    adj: Mapping[int, Sequence[Tuple[int, float, float]]],
    src_dc: int,
    dst_dc: int,
    *,
    path_policy: str = "widest",
) -> Tuple[List[int], float, float]:
    """Return ``(node_path, bottleneck_bw_bps, total_delay_s)`` between two DCs."""

    if src_dc == dst_dc:
        return [src_dc], float("inf"), 0.0

    if path_policy not in ("widest", "shortest_hop"):
        raise ValueError(f"unsupported path_policy: {path_policy!r}")

    if path_policy == "widest":
        # Maximize bottleneck bandwidth, tie-break by minimum delay then hop count.
        best: Dict[int, Tuple[float, float, int]] = {src_dc: (float("inf"), 0.0, 0)}
        parent: Dict[int, Optional[int]] = {src_dc: None}
        pq: List[Tuple[float, float, int, int]] = [(-float("inf"), 0.0, 0, src_dc)]
        while pq:
            neg_bw, delay_s, hops, u = heapq.heappop(pq)
            cur_bw = -neg_bw
            if best.get(u) != (cur_bw, delay_s, hops):
                continue
            if u == dst_dc:
                break
            for v, edge_bw, edge_delay in adj.get(u, ()):
                cand_bw = min(cur_bw, edge_bw)
                cand_delay = delay_s + edge_delay
                cand_hops = hops + 1
                prev = best.get(v)
                is_better = prev is None or (
                    (cand_bw, -cand_delay, -cand_hops) > (prev[0], -prev[1], -prev[2])
                )
                if is_better:
                    best[v] = (cand_bw, cand_delay, cand_hops)
                    parent[v] = u
                    heapq.heappush(pq, (-cand_bw, cand_delay, cand_hops, v))
    else:
        best = {src_dc: (0, 0.0, float("inf"))}  # type: ignore[assignment]
        parent = {src_dc: None}
        pq_h: List[Tuple[int, float, float, int]] = [(0, 0.0, -float("inf"), src_dc)]
        while pq_h:
            hops, delay_s, neg_bw, u = heapq.heappop(pq_h)
            cur_bw = -neg_bw
            if best.get(u) != (hops, delay_s, cur_bw):  # type: ignore[comparison-overlap]
                continue
            if u == dst_dc:
                break
            for v, edge_bw, edge_delay in adj.get(u, ()):
                cand_hops = hops + 1
                cand_delay = delay_s + edge_delay
                cand_bw = min(cur_bw, edge_bw)
                prev = best.get(v)
                is_better = prev is None or (
                    (cand_hops, cand_delay, -cand_bw) < (prev[0], prev[1], -prev[2])
                )
                if is_better:
                    best[v] = (cand_hops, cand_delay, cand_bw)  # type: ignore[assignment]
                    parent[v] = u
                    heapq.heappush(pq_h, (cand_hops, cand_delay, -cand_bw, v))

    if dst_dc not in parent:
        raise ValueError(f"no path between DC {src_dc} and DC {dst_dc} in topology")

    path: List[int] = []
    cur: Optional[int] = dst_dc
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    edge_bw_lookup: Dict[Tuple[int, int], float] = {}
    edge_delay_lookup: Dict[Tuple[int, int], float] = {}
    for u, nbrs in adj.items():
        for v, bw, dly in nbrs:
            prev_bw = edge_bw_lookup.get((u, v))
            if prev_bw is None or bw > prev_bw:
                edge_bw_lookup[(u, v)] = bw
                edge_delay_lookup[(u, v)] = dly

    bottleneck = min(edge_bw_lookup[(u, v)] for u, v in zip(path[:-1], path[1:]))
    total_delay = sum(edge_delay_lookup[(u, v)] for u, v in zip(path[:-1], path[1:]))
    return path, bottleneck, total_delay


def _discover_topology_txt(
    *,
    explicit_topology: Optional[Path],
    exp_dir: Path,
    resolved_search_dir: Optional[Path],
    chosen_id: Optional[str],
) -> Optional[Path]:
    if explicit_topology is not None:
        topo = explicit_topology.expanduser().resolve()
        if not topo.is_file():
            raise ValueError(f"topology.txt not found: {topo}")
        return topo

    candidates: List[Path] = [
        exp_dir / "topology.txt",
        exp_dir.parent / "topology.txt",
        exp_dir.parent.parent / "topology.txt",
    ]
    if resolved_search_dir is not None:
        if chosen_id is not None:
            candidates.append(resolved_search_dir / "replay_inputs" / chosen_id / "topology.txt")
        search_inputs_path = resolved_search_dir / "search_inputs.json"
        if search_inputs_path.is_file():
            si = _read_json(search_inputs_path, "search_inputs.json")
            if isinstance(si, dict) and si.get("topology_txt"):
                candidates.append(Path(str(si["topology_txt"])))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _discover_comm_bytes(
    *,
    explicit_comm_bytes: Optional[float],
    exp_dir: Path,
    resolved_search_dir: Optional[Path],
    summary_json: Optional[Mapping[str, Any]],
) -> Optional[float]:
    if explicit_comm_bytes is not None:
        val = float(explicit_comm_bytes)
        if val < 0:
            raise ValueError(f"--comm-bytes must be non-negative, got {val}")
        return val

    for obj in (summary_json,):
        if isinstance(obj, Mapping) and obj.get("comm_bytes") is not None:
            return float(obj["comm_bytes"])

    for candidate in (
        exp_dir / "inputs.json",
        exp_dir.parent / "inputs.json",
        exp_dir.parent.parent / "inputs.json",
        *([] if resolved_search_dir is None else [resolved_search_dir / "search_inputs.json"]),
    ):
        if candidate.is_file():
            payload = _read_json(candidate, candidate.name)
            if isinstance(payload, dict) and payload.get("comm_bytes") is not None:
                return float(payload["comm_bytes"])
    return None


def _build_link_delay_config(
    *,
    spec: ValidatedSchedule,
    stage2dc: Sequence[int],
    topology_path: Path,
    comm_bytes: Optional[float],
    path_policy: str,
    delay_backend: str,
) -> Dict[str, Any]:
    adj = _parse_topology_txt(topology_path)
    channels: Dict[str, Any] = {}
    for ch_name in _expected_comm_channels(spec.pp_size):
        direction, src_stage, dst_stage = _parse_channel_key(ch_name)
        src_dc = int(stage2dc[src_stage])
        dst_dc = int(stage2dc[dst_stage])
        if src_dc == dst_dc:
            channels[ch_name] = {
                "direction": direction,
                "src_stage": src_stage,
                "dst_stage": dst_stage,
                "src_dc": src_dc,
                "dst_dc": dst_dc,
                "is_inter_dc": False,
                "latency_ms": 0.0,
                "bandwidth_gbps": None,
                "tx_ms": 0.0,
                "directed_links": [],
            }
        else:
            path, bottleneck_bps, total_delay_s = _find_dc_path(
                adj, src_dc, dst_dc, path_policy=path_policy
            )
            tx_ms = (
                (float(comm_bytes) * 8.0 / bottleneck_bps) * 1000.0
                if comm_bytes is not None and comm_bytes > 0
                else 0.0
            )
            channels[ch_name] = {
                "direction": direction,
                "src_stage": src_stage,
                "dst_stage": dst_stage,
                "src_dc": src_dc,
                "dst_dc": dst_dc,
                "is_inter_dc": True,
                "latency_ms": round(total_delay_s * 1000.0, 6),
                "bandwidth_gbps": round(bottleneck_bps / 1e9, 6),
                "tx_ms": round(tx_ms, 6),
                "directed_links": [f"dcdir_{u}_{v}" for u, v in zip(path[:-1], path[1:])],
            }

    control_rtt_ms: Dict[str, float] = {}
    early_notify_ratios: Dict[str, float] = {}
    for dep in spec.dependencies:
        if not dep.is_remote:
            continue
        trig = dep.trigger
        tgt = dep.target
        src_dc = int(stage2dc[trig.src_stage])
        dst_dc = int(stage2dc[tgt.src_stage])
        if src_dc == dst_dc:
            one_way_ms = 0.0
        else:
            _p, _bw, delay_s = _find_dc_path(adj, src_dc, dst_dc, path_policy=path_policy)
            one_way_ms = delay_s * 1000.0
        control_rtt_ms[f"{trig.src_stage}->{tgt.src_stage}"] = round(2.0 * one_way_ms, 6)

        trig_tx_ms = float(channels[trig.channel]["tx_ms"])
        if trig_tx_ms > 0.0 and one_way_ms > 0.0:
            # Send control signal half an RTT (one-way control latency) before scheduled completion.
            ratio = round(min(0.95, max(0.05, 1.0 - (one_way_ms / trig_tx_ms))), 4)
            prev = early_notify_ratios.get(trig.name)
            early_notify_ratios[trig.name] = ratio if prev is None else min(prev, ratio)

    return {
        "version": 1,
        "pp_size": spec.pp_size,
        "stage2dc": [int(x) for x in stage2dc],
        "comm_bytes": None if comm_bytes is None else float(comm_bytes),
        "path_policy": path_policy,
        "delay_backend": delay_backend,
        "channels": channels,
        "control_rtt_ms": control_rtt_ms,
        "early_notify_ratios": early_notify_ratios,
    }


def _resolve_r_save(
    *,
    pp_size: int,
    summary_json: Optional[Mapping[str, Any]],
    sat_debug_json: Optional[Mapping[str, Any]],
) -> List[float]:
    if summary_json is not None and summary_json.get("r_save") is not None:
        raw_r = _require_list(summary_json["r_save"], "experiment.summary.json:r_save")
        if len(raw_r) != pp_size:
            raise ValueError(
                f"experiment.summary.json:r_save has length {len(raw_r)}, expected pp_size={pp_size}"
            )
        return [float(x) for x in raw_r]

    if sat_debug_json is not None and sat_debug_json.get("r_save_scaled") is not None:
        raw_scaled = _require_list(
            sat_debug_json["r_save_scaled"], "debug.sat_solution.json:r_save_scaled"
        )
        if len(raw_scaled) != pp_size:
            raise ValueError(
                f"debug.sat_solution.json:r_save_scaled has length {len(raw_scaled)}, expected pp_size={pp_size}"
            )
        return [float(x) / float(R_SAVE_SCALE) for x in raw_scaled]

    return [1.0] * pp_size


def _resolve_stage_num_layers(
    *,
    pp_size: int,
    sat_debug_json: Optional[Mapping[str, Any]],
    num_layers_per_stage: Optional[int],
    total_layers: Optional[int],
) -> List[Optional[int]]:
    if num_layers_per_stage is not None and total_layers is not None:
        raise ValueError("specify only one of --num-layers-per-stage or --total-layers")

    if sat_debug_json is not None and sat_debug_json.get("ls") is not None:
        raw_ls = _require_list(sat_debug_json["ls"], "debug.sat_solution.json:ls")
        if len(raw_ls) != pp_size:
            raise ValueError(
                f"debug.sat_solution.json:ls has length {len(raw_ls)}, expected pp_size={pp_size}"
            )
        parsed = [int(x) for x in raw_ls]
        if any(x <= 0 for x in parsed):
            raise ValueError(f"stage layer counts must be positive, got {parsed}")
        return parsed

    if num_layers_per_stage is not None:
        if int(num_layers_per_stage) <= 0:
            raise ValueError(
                f"--num-layers-per-stage must be positive, got {num_layers_per_stage}"
            )
        return [int(num_layers_per_stage)] * pp_size

    if total_layers is not None:
        if int(total_layers) <= 0:
            raise ValueError(f"--total-layers must be positive, got {total_layers}")
        if int(total_layers) % pp_size != 0:
            raise ValueError(
                f"--total-layers ({total_layers}) must be divisible by pp_size ({pp_size})"
            )
        per_stage = int(total_layers) // pp_size
        return [per_stage] * pp_size

    return [None] * pp_size


def _earliest_microbatches_for_stage(
    stage_ops: Sequence[ComputeOpId],
) -> List[int]:
    seen = set()
    ordered: List[int] = []
    for op in stage_ops:
        if op.microbatch not in seen:
            seen.add(op.microbatch)
            ordered.append(op.microbatch)
    return ordered


def _build_recompute_config(
    *,
    spec: ValidatedSchedule,
    stage2dc: Optional[List[int]],
    r_save: Sequence[float],
    stage_num_layers: Sequence[Optional[int]],
    recompute_mode: str,
) -> Dict[str, Any]:
    if recompute_mode not in ("auto", "layer", "microbatch"):
        raise ValueError(
            f"recompute_mode must be one of ('auto', 'layer', 'microbatch'), got {recompute_mode!r}"
        )

    stages_payload: Dict[str, Any] = {}
    for stage in range(spec.pp_size):
        r_s = float(r_save[stage])
        if r_s < 0.0 or r_s > 1.0:
            raise ValueError(f"r_save[{stage}] must be in [0.0, 1.0], got {r_s}")
        recompute_ratio = round(1.0 - r_s, 6)
        num_layers = stage_num_layers[stage]

        if r_s >= 1.0 or recompute_ratio <= 0.0:
            granularity = None
            method = None
            recompute_num_layers = 0
            checkpoint_mbs: List[int] = []
        else:
            mb_order = _earliest_microbatches_for_stage(spec.compute_order[stage])
            ckpt_count = max(
                0,
                min(
                    spec.num_microbatches,
                    int(round((1.0 - r_s) * spec.num_microbatches)),
                ),
            )
            checkpoint_mbs = mb_order[:ckpt_count]
            layer_recompute_count = (
                max(0, min(num_layers, int(round((1.0 - r_s) * num_layers))))
                if num_layers is not None
                else 0
            )

            if recompute_mode == "layer":
                if layer_recompute_count > 0:
                    granularity = "full"
                    method = "block"
                    recompute_num_layers = layer_recompute_count
                else:
                    granularity = None
                    method = None
                    recompute_num_layers = 0
            elif len(checkpoint_mbs) > 0 and (
                recompute_mode == "microbatch"
                or (recompute_mode == "auto" and layer_recompute_count == 0)
            ):
                granularity = "full"
                method = "block"
                recompute_num_layers = num_layers if num_layers is not None else 1
            elif recompute_mode == "auto" and layer_recompute_count > 0:
                granularity = "full"
                method = "block"
                recompute_num_layers = layer_recompute_count
            else:
                granularity = None
                method = None
                recompute_num_layers = 0

        stages_payload[f"stage_{stage}"] = {
            "r_save": r_s,
            "recompute_ratio": recompute_ratio,
            "num_layers": num_layers,
            "recompute_granularity": granularity,
            "recompute_method": method,
            "recompute_num_layers": recompute_num_layers,
            "checkpoint_microbatches": checkpoint_mbs,
        }

    return {
        "version": 1,
        "pp_size": spec.pp_size,
        "num_microbatches": spec.num_microbatches,
        "stage2dc": stage2dc,
        "recompute_mode": recompute_mode,
        "stages": stages_payload,
    }


def export_schedule(
    *,
    out_dir: str | Path,
    search_dir: Optional[str | Path] = None,
    placement_id: Optional[str] = None,
    solver_exp_dir: Optional[str | Path] = None,
    experiment: str = "opt_sim",
    placement_txt: Optional[str | Path] = None,
    num_layers_per_stage: Optional[int] = None,
    total_layers: Optional[int] = None,
    recompute_mode: str = "auto",
    schedule_method: str = "auto",
    topology_txt: Optional[str | Path] = None,
    comm_bytes: Optional[float] = None,
    path_policy: str = "widest",
    delay_backend: str = "auto",
    export_link_delays: bool = False,
) -> Dict[str, Any]:
    """Export and validate Megatron-consumable schedule files from solver outputs."""

    exp_dir, resolved_search_dir, resolved_placement_id, stage2dc, solver_kind = _resolve_exp_dir(
        search_dir=None if search_dir is None else Path(search_dir),
        placement_id=placement_id,
        solver_exp_dir=None if solver_exp_dir is None else Path(solver_exp_dir),
        experiment=experiment,
        placement_txt=None if placement_txt is None else Path(placement_txt),
        schedule_method=schedule_method,
    )

    order_path = exp_dir / "replay.order.json"
    if order_path.is_file():
        raw_schedule = _read_json(order_path, "replay.order.json")
        if (
            isinstance(raw_schedule, dict)
            and "version" not in raw_schedule
            and solver_kind in ("cfs", "cfra")
        ):
            raw_schedule = dict(raw_schedule)
            raw_schedule["version"] = 1
    elif (exp_dir / "schedule.json").is_file():
        raw_schedule = _schedule_json_to_replay_order(exp_dir / "schedule.json")
    else:
        raise ValueError(f"neither replay.order.json nor schedule.json found in {exp_dir}")

    notif_path = exp_dir / "replay.notification.no_competition.notification_deps.json"
    added_deps_path = exp_dir / "replay.added_deps.txt"
    if notif_path.is_file():
        raw_notif = _read_json(notif_path, "notification_deps.json")
    elif added_deps_path.is_file():
        raw_notif = _parse_added_deps_txt(added_deps_path)
    else:
        raw_notif = None

    spec, canonical_order_json, normalized_dep_json = validate_schedule_and_dependencies(
        raw_schedule, raw_notif
    )

    if stage2dc is not None and len(stage2dc) != spec.pp_size:
        raise ValueError(
            f"stage2dc length ({len(stage2dc)}) does not match pp_size ({spec.pp_size})"
        )

    summary_json: Optional[Dict[str, Any]] = None
    for summary_candidate in (
        exp_dir / "experiment.summary.json",
        exp_dir / "summary.json",
        exp_dir.parent / "summary.json",
    ):
        if summary_candidate.is_file():
            loaded = _read_json(summary_candidate, summary_candidate.name)
            if not isinstance(loaded, dict):
                raise ValueError(f"{summary_candidate.name} must be a JSON object: {summary_candidate}")
            summary_json = loaded
            break

    sat_debug_path = exp_dir / "debug.sat_solution.json"
    sat_debug_json = (
        _read_json(sat_debug_path, "debug.sat_solution.json")
        if sat_debug_path.is_file()
        else None
    )
    if sat_debug_json is not None and not isinstance(sat_debug_json, dict):
        raise ValueError(
            f"debug.sat_solution.json must be a JSON object: {sat_debug_path}"
        )

    r_save = _resolve_r_save(
        pp_size=spec.pp_size,
        summary_json=summary_json,
        sat_debug_json=sat_debug_json,
    )
    stage_num_layers = _resolve_stage_num_layers(
        pp_size=spec.pp_size,
        sat_debug_json=sat_debug_json,
        num_layers_per_stage=num_layers_per_stage,
        total_layers=total_layers,
    )
    recompute_config = _build_recompute_config(
        spec=spec,
        stage2dc=stage2dc,
        r_save=r_save,
        stage_num_layers=stage_num_layers,
        recompute_mode=recompute_mode,
    )

    resolved_out_dir = Path(out_dir).expanduser().resolve()
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    order_out_path = resolved_out_dir / "replay.order.json"
    dep_out_path = resolved_out_dir / "comm_dependency.json"
    recompute_out_path = resolved_out_dir / "recompute_config.json"
    manifest_out_path = resolved_out_dir / "schedule_manifest.json"
    link_delay_out_path = resolved_out_dir / "link_delay_config.json"

    rates_path = exp_dir / "final_rates_all.txt"
    flow_rates_gbps = _parse_final_rates_txt(rates_path) if rates_path.is_file() else None

    discovered_topo = _discover_topology_txt(
        explicit_topology=None if topology_txt is None else Path(topology_txt),
        exp_dir=exp_dir,
        resolved_search_dir=resolved_search_dir,
        chosen_id=resolved_placement_id,
    )
    link_delay_payload: Optional[Dict[str, Any]] = None
    if export_link_delays or topology_txt is not None or (
        discovered_topo is not None and stage2dc is not None
    ):
        if discovered_topo is None:
            raise ValueError(
                "--export-link-delays requested, but topology.txt was not provided or discovered"
            )
        if stage2dc is None:
            raise ValueError(
                "--export-link-delays requested, but stage2dc placement could not be resolved (pass --placement-txt)"
            )
        resolved_comm_bytes = _discover_comm_bytes(
            explicit_comm_bytes=comm_bytes,
            exp_dir=exp_dir,
            resolved_search_dir=resolved_search_dir,
            summary_json=summary_json,
        )
        link_delay_payload = _build_link_delay_config(
            spec=spec,
            stage2dc=stage2dc,
            topology_path=discovered_topo,
            comm_bytes=resolved_comm_bytes,
            path_policy=path_policy,
            delay_backend=delay_backend,
        )

    sat_makespan_s = (
        None
        if summary_json is None
        else _parse_optional_float(
            summary_json.get("sat_makespan_s")
            if summary_json.get("sat_makespan_s") is not None
            else summary_json.get("makespan_s")
        )
    )
    replay_makespan_s = (
        None
        if summary_json is None
        else _parse_optional_float(summary_json.get("replay_makespan_s"))
    )
    if replay_makespan_s is None and summary_json is not None:
        step4_info = summary_json.get("step4")
        if isinstance(step4_info, dict):
            replay_makespan_s = _parse_optional_float(step4_info.get("makespan_s"))

    files_entry: Dict[str, str] = {
        "replay_order": order_out_path.name,
        "comm_dependency": dep_out_path.name,
        "recompute_config": recompute_out_path.name,
    }
    paths_entry: Dict[str, str] = {
        "replay_order": str(order_out_path),
        "comm_dependency": str(dep_out_path),
        "recompute_config": str(recompute_out_path),
    }
    if link_delay_payload is not None:
        files_entry["link_delay_config"] = link_delay_out_path.name
        paths_entry["link_delay_config"] = str(link_delay_out_path)

    manifest = {
        "version": 1,
        "solver_method": solver_kind,
        "source_dir": str(exp_dir),
        "search_dir": None if resolved_search_dir is None else str(resolved_search_dir),
        "experiment": experiment,
        "placement_id": resolved_placement_id,
        "stage2dc": stage2dc,
        "pp_size": spec.pp_size,
        "num_microbatches": spec.num_microbatches,
        "recompute_mode": recompute_mode,
        "canonical_sha256": spec.canonical_sha256,
        "sat_makespan_s": sat_makespan_s,
        "replay_makespan_s": replay_makespan_s,
        "notification_replay_makespan_s": (
            None
            if summary_json is None
            else _parse_optional_float(
                summary_json.get("notification_replay_makespan_s")
            )
        ),
        "flow_rates_gbps": flow_rates_gbps,
        "files": files_entry,
        "paths": paths_entry,
    }

    _write_json(order_out_path, canonical_order_json)
    _write_json(dep_out_path, normalized_dep_json)
    _write_json(recompute_out_path, recompute_config)
    if link_delay_payload is not None:
        _write_json(link_delay_out_path, link_delay_payload)
    _write_json(manifest_out_path, manifest)

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export validated MAGELLAN solver schedules for Megatron Cross-DC."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--search-dir",
        type=str,
        default=None,
        help="Output directory produced by magellan_solver/placement/search.py or magellan_solver/schedulers/joint.py",
    )
    source_group.add_argument(
        "--solver-exp-dir",
        type=str,
        default=None,
        help="Solver exp_<experiment>, CFS, CFRA, or replay_runs/<placement_id> directory",
    )
    parser.add_argument(
        "--placement-id",
        type=str,
        default=None,
        help="Optional placement_id to select from --search-dir (defaults to best makespan)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Destination directory for Megatron schedule artifacts",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="opt_sim",
        help="Solver experiment subdirectory name suffix (default: opt_sim)",
    )
    parser.add_argument(
        "--schedule-method",
        type=str,
        choices=["auto", "cfs", "cfra"],
        default="auto",
        help="Select solver schedule variant when both CFS and CFRA exist (default: auto)",
    )
    parser.add_argument(
        "--placement-txt",
        type=str,
        default=None,
        help="Optional path to placement.txt providing stage2dc",
    )
    parser.add_argument(
        "--topology-txt",
        type=str,
        default=None,
        help="Optional path to topology.txt to emit link_delay_config.json",
    )
    parser.add_argument(
        "--comm-bytes",
        type=float,
        default=None,
        help="Optional activation/gradient tensor bytes per transfer for tx_ms calculation",
    )
    parser.add_argument(
        "--path-policy",
        type=str,
        choices=["widest", "shortest_hop"],
        default="widest",
        help="Inter-DC routing policy when computing link_delay_config.json (default: widest)",
    )
    parser.add_argument(
        "--delay-backend",
        type=str,
        choices=["auto", "crosspipe", "host", "none"],
        default="auto",
        help="Delay backend hint written into link_delay_config.json (default: auto)",
    )
    parser.add_argument(
        "--export-link-delays",
        action="store_true",
        help="Require exporting link_delay_config.json (auto-enabled when topology.txt + stage2dc exist)",
    )
    layers_group = parser.add_mutually_exclusive_group(required=False)
    layers_group.add_argument(
        "--num-layers-per-stage",
        type=int,
        default=None,
        help="Number of transformer layers per pipeline stage (fallback if ls is null)",
    )
    layers_group.add_argument(
        "--total-layers",
        type=int,
        default=None,
        help="Total transformer layers split evenly across stages (fallback if ls is null)",
    )
    parser.add_argument(
        "--recompute-mode",
        type=str,
        choices=["auto", "layer", "microbatch"],
        default="auto",
        help="How per-stage r_save maps to Megatron recomputation controls (default: auto)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = export_schedule(
        out_dir=args.out_dir,
        search_dir=args.search_dir,
        placement_id=args.placement_id,
        solver_exp_dir=args.solver_exp_dir,
        experiment=args.experiment,
        placement_txt=args.placement_txt,
        num_layers_per_stage=args.num_layers_per_stage,
        total_layers=args.total_layers,
        recompute_mode=args.recompute_mode,
        schedule_method=args.schedule_method,
        topology_txt=args.topology_txt,
        comm_bytes=args.comm_bytes,
        path_policy=args.path_policy,
        delay_backend=args.delay_backend,
        export_link_delays=args.export_link_delays,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

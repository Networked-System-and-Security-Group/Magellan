from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

from megatron.core.pipeline_parallel.cdc_scheduler.pp_generator.pipeline import (
    Pipeline,
    TaskNode,
    get_default_static_schedule,
)
from megatron.core.pipeline_parallel.cdc_scheduler.pp_generator.subpipeline import SubPipeline
from megatron.core.pipeline_parallel.cdc_scheduler.custom_schedule import CommOpId


@dataclass
class TaskEvent:
    pass


class CommEventType(Enum):
    POST_SEND_NEXT = auto()
    POST_RECV_NEXT = auto()
    POST_SEND_PREV = auto()
    POST_RECV_PREV = auto()
    WAIT_SEND_NEXT = auto()
    WAIT_RECV_NEXT = auto()
    WAIT_SEND_PREV = auto()
    WAIT_RECV_PREV = auto()
    LOCAL_COPY = auto()


@dataclass
class CommEvent(TaskEvent):
    type: CommEventType
    src_dev_id: int
    dst_dev_id: int
    task_type: str
    chunk_id: int
    mb_id: int
    prev_task_chunk_id: int = -1  # only used for local copy
    op_id: Optional[CommOpId] = None

    def __post_init__(self):
        if self.op_id is None and self.type != CommEventType.LOCAL_COPY:
            self.op_id = CommOpId(
                self.task_type,
                self.mb_id,
                self.src_dev_id,
                self.dst_dev_id,
            )

    def __hash__(self) -> int:
        return hash(
            (
                self.type,
                self.src_dev_id,
                self.dst_dev_id,
                self.task_type,
                self.chunk_id,
                self.mb_id,
                self.prev_task_chunk_id,
                self.op_id,
            )
        )
    
    def __str__(self):
        return f'{self.__class__.__name__}.{self.type.name} {self.src_dev_id} -> {self.dst_dev_id} {self.task_type} c{self.chunk_id} mb{self.mb_id}'


@dataclass
class ComputeTaskDesc:
    type: str
    dev_id: int
    mb_id: int
    chunk_id: int
    subpart_start: int = 0
    subpart_end: int = 1
    num_subparts: int = 1


class ComputeTask:
    def __init__(self, task_desc: ComputeTaskDesc, start_time: int, end_time: int):
        self.task_desc = task_desc
        self.start_time = start_time
        self.end_time = end_time
        self.pre_events: List[TaskEvent] = []
        self.post_events: List[TaskEvent] = []
        self.send_event: CommEvent = None  # send the output of this task
        self.prev_mb_task: ComputeTask = None  # the previous task in the mb
        self.recv_event: CommEvent = None  # recv the input of this task
        self.next_mb_task: ComputeTask = None  # the next task in the mb
        self.wait_recv_event: CommEvent = None  # wait for the input of this task


class ExecutionPlanner:
    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.is_subpipeline = isinstance(pipeline, SubPipeline)
        if self.is_subpipeline:
            for dev in range(len(pipeline.device_scheduled_tasks)):
                assert all([task.num_subparts == pipeline.num_subparts for task in pipeline.device_scheduled_tasks[dev]])
        self.execution_plan: List[List[ComputeTask]] = [
            [] for _ in range(len(pipeline.device_scheduled_tasks))
        ]

    @staticmethod
    def _comm_op(
        task_type: str,
        mb_id: int,
        src_dev_id: int,
        dst_dev_id: int,
    ) -> CommOpId:
        return CommOpId(task_type, mb_id, src_dev_id, dst_dev_id)

    def _plan_custom_send_events(
        self,
        dev_id: int,
        send_pairs: List[Tuple[TaskNode, TaskNode, CommEventType]],
        tasknode_to_computetask: Dict[TaskNode, ComputeTask],
    ):
        """Compute custom per-channel/local-dependency send placements on dev_id."""

        custom_spec = self.pipeline.custom_schedule_spec
        device_tasks = self.pipeline.device_scheduled_tasks[dev_id]
        task_indices = {task: index for index, task in enumerate(device_tasks)}
        event_by_op = {}
        producer_by_op = {}

        for destination_task, producer_task, event_type in send_pairs:
            operation = self._comm_op(
                producer_task.task_type,
                producer_task.microbatch_id,
                producer_task.device_id,
                destination_task.device_id,
            )
            event_by_op[operation] = CommEvent(
                type=event_type,
                src_dev_id=producer_task.device_id,
                dst_dev_id=destination_task.device_id,
                task_type=producer_task.task_type,
                chunk_id=tasknode_to_computetask[
                    producer_task
                ].task_desc.chunk_id,
                mb_id=producer_task.microbatch_id,
            )
            producer_by_op[operation] = producer_task

        expected = {
            operation
            for channel_order in custom_spec.comm_order.values()
            for operation in channel_order
            if operation.src_stage == dev_id
        }
        actual = set(event_by_op)
        if actual != expected:
            missing = sorted(operation.name for operation in expected - actual)
            extra = sorted(operation.name for operation in actual - expected)
            raise ValueError(
                f"custom send event mismatch on stage {dev_id}: "
                f"missing={missing}, extra={extra}"
            )

        successors = {operation: set() for operation in actual}
        indegree = {operation: 0 for operation in actual}
        for target in actual:
            for predecessor in custom_spec.predecessors_for(target):
                if predecessor.src_stage != dev_id:
                    continue
                if predecessor not in actual:
                    raise ValueError(
                        f"missing local predecessor {predecessor.name} for "
                        f"{target.name}"
                    )
                if target not in successors[predecessor]:
                    successors[predecessor].add(target)
                    indegree[target] += 1

        ready = sorted(
            (operation for operation, degree in indegree.items() if degree == 0),
            key=lambda operation: (
                task_indices[producer_by_op[operation]],
                operation.name,
            ),
        )
        ordered = []
        while ready:
            operation = ready.pop(0)
            ordered.append(operation)
            for successor in sorted(
                successors[operation], key=lambda item: item.name
            ):
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.append(successor)
                    ready.sort(
                        key=lambda item: (
                            task_indices[producer_by_op[item]],
                            item.name,
                        )
                    )
        if len(ordered) != len(actual):
            raise ValueError(
                f"custom send dependencies contain a cycle on stage {dev_id}"
            )

        emission_index = {}
        for operation in ordered:
            index = task_indices[producer_by_op[operation]]
            for predecessor in custom_spec.predecessors_for(operation):
                if predecessor.src_stage == dev_id:
                    index = max(index, emission_index[predecessor])
            emission_index[operation] = index

            if operation.direction == "F":
                backward_index = task_indices[
                    next(
                        task
                        for task in device_tasks
                        if task.task_type == "B"
                        and task.microbatch_id == operation.microbatch
                    )
                ]
                if index >= backward_index:
                    raise ValueError(
                        f"custom communication order delays {operation.name} "
                        "until its forward tensor has entered backward"
                    )

        return ordered, emission_index, event_by_op, producer_by_op

    def _plan_custom_recv_events(
        self,
        dev_id: int,
        recv_pairs: List[Tuple[TaskNode, TaskNode, CommEventType]],
    ):
        """Compute initial receive placements on dev_id in custom order."""

        if not recv_pairs:
            return [], {}, {}, {}, {}, {}
        custom_spec = self.pipeline.custom_schedule_spec
        device_tasks = self.pipeline.device_scheduled_tasks[dev_id]
        task_indices = {
            task: index for index, task in enumerate(device_tasks)
        }

        op_info: Dict[CommOpId, Tuple[TaskNode, TaskNode, CommEventType]] = {}
        consumer_index: Dict[CommOpId, int] = {}
        desired_index: Dict[CommOpId, int] = {}
        by_channel: Dict[str, List[CommOpId]] = {}

        for sender_task, consumer_task, event_type in recv_pairs:
            operation = self._comm_op(
                consumer_task.task_type,
                consumer_task.microbatch_id,
                sender_task.device_id,
                consumer_task.device_id,
            )
            op_info[operation] = (sender_task, consumer_task, event_type)
            consumer_index[operation] = task_indices[consumer_task]
            task_to_insert = consumer_task
            while (
                task_to_insert.start_time > sender_task.completion_time
                and task_to_insert.prev_device_task is not None
            ):
                task_to_insert = task_to_insert.prev_device_task
            desired_index[operation] = task_indices[task_to_insert]
            by_channel.setdefault(operation.channel, []).append(operation)

        successors: Dict[CommOpId, set] = {op: set() for op in op_info}
        channel_predecessors: Dict[CommOpId, List[CommOpId]] = {
            op: [] for op in op_info
        }
        channel_successors: Dict[CommOpId, set] = {op: set() for op in op_info}
        shared_successors: Dict[CommOpId, set] = {op: set() for op in op_info}
        shared_predecessors: Dict[CommOpId, List[CommOpId]] = {
            op: [] for op in op_info
        }
        indegree: Dict[CommOpId, int] = {op: 0 for op in op_info}

        for ops in by_channel.values():
            ops.sort(key=custom_spec.comm_position)
            for prev_op, next_op in zip(ops[:-1], ops[1:]):
                channel_predecessors[next_op].append(prev_op)
                channel_successors[prev_op].add(next_op)
                if next_op not in successors[prev_op]:
                    successors[prev_op].add(next_op)
                    indegree[next_op] += 1

        for dependency in custom_spec.dependencies:
            if not dependency.is_remote:
                continue
            if dependency.trigger in op_info and dependency.target in op_info:
                trigger = dependency.trigger
                target = dependency.target
                shared_successors[trigger].add(target)
                shared_predecessors[target].append(trigger)
                if target not in successors[trigger]:
                    successors[trigger].add(target)
                    indegree[target] += 1

        ready = sorted(
            (op for op, degree in indegree.items() if degree == 0),
            key=lambda op: (op.channel, custom_spec.comm_position(op), op.name),
        )
        topo_order: List[CommOpId] = []
        while ready:
            current = ready.pop(0)
            topo_order.append(current)
            for nxt in sorted(
                successors[current],
                key=lambda op: (
                    op.channel,
                    custom_spec.comm_position(op),
                    op.name,
                ),
            ):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(
                        key=lambda op: (
                            op.channel,
                            custom_spec.comm_position(op),
                            op.name,
                        )
                    )
        if len(topo_order) != len(op_info):
            raise ValueError(
                f"custom receive dependencies contain a cycle on stage {dev_id}"
            )

        shared_max_insertion: Dict[CommOpId, Optional[int]] = {
            op: None for op in op_info
        }
        for op in reversed(topo_order):
            bound: Optional[int] = None
            for target in shared_successors[op]:
                target_bound = (
                    consumer_index[target]
                    if shared_max_insertion[target] is None
                    else min(
                        consumer_index[target], shared_max_insertion[target]
                    )
                )
                bound = target_bound if bound is None else min(bound, target_bound)
            for nxt in channel_successors[op]:
                if shared_max_insertion[nxt] is not None:
                    nxt_bound = min(
                        consumer_index[nxt], shared_max_insertion[nxt]
                    )
                    bound = nxt_bound if bound is None else min(bound, nxt_bound)
            if bound is not None:
                shared_max_insertion[op] = bound

        last_insertion_by_channel: Dict[str, int] = {}
        insertion_index_by_op: Dict[CommOpId, int] = {}
        for operation in topo_order:
            lower = last_insertion_by_channel.get(operation.channel, 0)
            for pred in shared_predecessors[operation]:
                lower = max(lower, insertion_index_by_op[pred])

            target_idx = desired_index[operation]
            upper = shared_max_insertion[operation]
            if upper is not None:
                target_idx = min(target_idx, upper)

            insertion_index = max(target_idx, lower)
            if insertion_index > consumer_index[operation]:
                raise ValueError(
                    f"custom communication order places receive for "
                    f"{operation.name} after its consumer"
                )

            insertion_index_by_op[operation] = insertion_index
            last_insertion_by_channel[operation.channel] = insertion_index

        return (
            topo_order,
            insertion_index_by_op,
            consumer_index,
            op_info,
            channel_predecessors,
            shared_predecessors,
        )

    @staticmethod
    def _nontrivial_sccs(adj: Dict[object, List[object]]) -> List[List[object]]:
        """Iterative Tarjan's SCC returning components with size > 1 or self-loops."""
        index_counter = 0
        indices: Dict[object, int] = {}
        lowlink: Dict[object, int] = {}
        stack: List[object] = []
        on_stack = set()
        result: List[List[object]] = []

        for start in adj:
            if start in indices:
                continue
            call_stack: List[Tuple[object, int]] = [(start, 0)]
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            stack.append(start)
            on_stack.add(start)

            while call_stack:
                node, neighbor_idx = call_stack[-1]
                neighbors = adj.get(node, ())
                if neighbor_idx < len(neighbors):
                    call_stack[-1] = (node, neighbor_idx + 1)
                    nxt = neighbors[neighbor_idx]
                    if nxt not in indices:
                        indices[nxt] = lowlink[nxt] = index_counter
                        index_counter += 1
                        stack.append(nxt)
                        on_stack.add(nxt)
                        call_stack.append((nxt, 0))
                    elif nxt in on_stack:
                        if indices[nxt] < lowlink[node]:
                            lowlink[node] = indices[nxt]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[node] < lowlink[parent]:
                            lowlink[parent] = lowlink[node]
                    if lowlink[node] == indices[node]:
                        scc = []
                        while True:
                            w = stack.pop()
                            on_stack.remove(w)
                            scc.append(w)
                            if w == node:
                                break
                        if len(scc) > 1 or (
                            len(scc) == 1 and scc[0] in adj.get(scc[0], ())
                        ):
                            result.append(scc)
        return result

    def _resolve_custom_recv_deadlocks(
        self,
        *,
        pp_size: int,
        ordered_sends_by_stage: Dict[int, List[CommOpId]],
        send_idx: Dict[CommOpId, int],
        recv_idx: Dict[CommOpId, int],
        consumer_idx: Dict[CommOpId, int],
        channel_predecessors: Dict[CommOpId, List[CommOpId]],
        shared_predecessors: Dict[CommOpId, List[CommOpId]],
    ) -> None:
        """Break cross-stage runtime POST_RECV/POST_SEND cycles via greedy hoisting."""

        custom_spec = self.pipeline.custom_schedule_spec
        deferred_targets = set()
        shared_triggers_for_target: Dict[CommOpId, List[CommOpId]] = {}
        for dep in custom_spec.dependencies:
            if (
                dep.is_remote
                and dep.trigger.dst_stage == dep.target.dst_stage
                and dep.target in recv_idx
            ):
                deferred_targets.add(dep.target)
                shared_triggers_for_target.setdefault(dep.target, []).append(
                    dep.trigger
                )

        deferred_channel_prev: Dict[CommOpId, CommOpId] = {}
        for channel_ops in custom_spec.comm_order.values():
            seen_deferred = False
            for idx, op in enumerate(channel_ops):
                if op in deferred_targets:
                    if seen_deferred and idx > 0:
                        deferred_channel_prev[op] = channel_ops[idx - 1]
                    seen_deferred = True
                elif seen_deferred and op in recv_idx:
                    deferred_targets.add(op)
                    deferred_channel_prev[op] = channel_ops[idx - 1]

        all_ops = list(send_idx.keys())
        while True:
            adj: Dict[object, List[object]] = {}
            for s in range(pp_size):
                num_tasks = len(self.pipeline.device_scheduled_tasks[s])
                for i in range(num_tasks):
                    pre_node = ("pre", s, i)
                    comp_node = ("compute", s, i)
                    post_node = ("post_done", s, i)
                    adj.setdefault(pre_node, []).append(comp_node)
                    adj.setdefault(comp_node, []).append(post_node)
                    if i + 1 < num_tasks:
                        adj.setdefault(post_node, []).append(("pre", s, i + 1))

                # Same-stage post_events ordering at identical send_idx
                last_at_idx: Dict[int, CommOpId] = {}
                for op in ordered_sends_by_stage[s]:
                    idx = send_idx[op]
                    if idx in last_at_idx:
                        adj.setdefault(
                            ("send_posted", last_at_idx[idx]), []
                        ).append(("send_posted", op))
                    last_at_idx[idx] = op

            for op in all_ops:
                s = op.src_stage
                d = op.dst_stage
                send_node = ("send_posted", op)
                recv_node = ("recv_posted", op)
                comp_node = ("comm_complete", op)

                adj.setdefault(("compute", s, send_idx[op]), []).append(send_node)
                adj.setdefault(send_node, []).append(("post_done", s, send_idx[op]))
                for pred in custom_spec.predecessors_for(op):
                    adj.setdefault(("comm_complete", pred), []).append(send_node)
                for dep in custom_spec.remote_dependencies_for(op):
                    adj.setdefault(("comm_complete", dep.trigger), []).append(
                        send_node
                    )

                if op in deferred_targets:
                    c_idx = consumer_idx[op]
                    adj.setdefault(("pre", d, c_idx), []).append(recv_node)
                    adj.setdefault(recv_node, []).append(("compute", d, c_idx))
                    for trig in shared_triggers_for_target.get(op, ()):
                        adj.setdefault(("comm_complete", trig), []).append(recv_node)
                    prev_ch = deferred_channel_prev.get(op)
                    if prev_ch is not None:
                        adj.setdefault(("recv_posted", prev_ch), []).append(
                            recv_node
                        )
                else:
                    r_idx = recv_idx[op]
                    adj.setdefault(("pre", d, r_idx), []).append(recv_node)
                    adj.setdefault(recv_node, []).append(("compute", d, r_idx))

                adj.setdefault(send_node, []).append(comp_node)
                adj.setdefault(recv_node, []).append(comp_node)
                adj.setdefault(comp_node, []).append(
                    ("compute", d, consumer_idx[op])
                )

            sccs = self._nontrivial_sccs(adj)
            if not sccs:
                return

            candidates = [
                node[1]
                for scc in sccs
                for node in scc
                if isinstance(node, tuple)
                and node[0] == "recv_posted"
                and node[1] not in deferred_targets
                and recv_idx[node[1]] > 0
            ]
            if not candidates:
                raise ValueError(
                    "custom schedule communication order contains an "
                    "unresolvable cross-stage deadlock cycle involving: "
                    f"{[str(node) for node in sccs[0][:8]]}"
                )

            chosen = max(candidates, key=lambda op: (recv_idx[op], op.name))
            target_k = recv_idx[chosen] - 1
            queue = [chosen]
            while queue:
                cur = queue.pop(0)
                if recv_idx[cur] <= target_k:
                    continue
                recv_idx[cur] = target_k
                for pred in channel_predecessors.get(cur, ()):
                    if recv_idx[pred] > target_k:
                        queue.append(pred)
                for pred in shared_predecessors.get(cur, ()):
                    if recv_idx[pred] > target_k:
                        queue.append(pred)

    def generate_execution_plan(self):
        device_task_lists = self.pipeline.device_scheduled_tasks
        pp_size = len(device_task_lists)

        tasknode_to_computetask: Dict[TaskNode, ComputeTask] = {}
        for dev_id, dev_task_list in enumerate(device_task_lists):
            # compute tasks
            for task in dev_task_list:
                chunk_id = getattr(task, "chunk_id", 0)

                self.execution_plan[dev_id].append(
                    ComputeTask(
                        task_desc=ComputeTaskDesc(
                            type=task.task_type,
                            dev_id=dev_id,
                            mb_id=task.microbatch_id,
                            chunk_id=chunk_id,
                            subpart_start=task.subpart_start,
                            subpart_end=task.subpart_end,
                            num_subparts=task.num_subparts,
                        ),
                        start_time=task.start_time,
                        end_time=task.completion_time,
                    )
                )
                tasknode_to_computetask[task] = self.execution_plan[dev_id][-1]

                if (
                    task.prev_microbatch_task is not None
                    and task.prev_microbatch_task in tasknode_to_computetask
                ):
                    tasknode_to_computetask[
                        task
                    ].prev_mb_task = tasknode_to_computetask[task.prev_microbatch_task]
                    tasknode_to_computetask[
                        task.prev_microbatch_task
                    ].next_mb_task = tasknode_to_computetask[task]

                if (
                    task.next_microbatch_task is not None
                    and task.next_microbatch_task in tasknode_to_computetask
                ):
                    tasknode_to_computetask[
                        task
                    ].next_mb_task = tasknode_to_computetask[task.next_microbatch_task]
                    tasknode_to_computetask[
                        task.next_microbatch_task
                    ].prev_mb_task = tasknode_to_computetask[task]

        custom_spec = getattr(self.pipeline, "custom_schedule_spec", None)
        custom_send_ordered: Dict[int, List[CommOpId]] = {}
        custom_send_idx: Dict[CommOpId, int] = {}
        custom_send_event: Dict[CommOpId, CommEvent] = {}
        custom_send_producer: Dict[CommOpId, TaskNode] = {}
        custom_recv_ordered: Dict[int, List[CommOpId]] = {}
        custom_recv_idx: Dict[CommOpId, int] = {}
        custom_consumer_idx: Dict[CommOpId, int] = {}
        custom_recv_info: Dict[CommOpId, Tuple[TaskNode, TaskNode, CommEventType]] = {}
        custom_channel_preds: Dict[CommOpId, List[CommOpId]] = {}
        custom_shared_preds: Dict[CommOpId, List[CommOpId]] = {}
        stage_recv_pairs: Dict[
            int, Tuple[List[Tuple[TaskNode, TaskNode]], List[Tuple[TaskNode, TaskNode]]]
        ] = {}

        for dev_id, dev_task_list in enumerate(device_task_lists):
            # (prev/next, cur task)
            recv_prev_dev_tasks: List[Tuple[TaskNode, TaskNode]] = []
            recv_next_dev_tasks: List[Tuple[TaskNode, TaskNode]] = []
            send_prev_dev_tasks: List[Tuple[TaskNode, TaskNode]] = []
            send_next_dev_tasks: List[Tuple[TaskNode, TaskNode]] = []
            local_copy_tasks: List[Tuple[TaskNode, TaskNode]] = []

            next_rank = (dev_id + 1) % pp_size
            prev_rank = (dev_id - 1 + pp_size) % pp_size
            for dev_task in dev_task_list:
                prev_mb_task = dev_task.prev_microbatch_task
                next_mb_task = dev_task.next_microbatch_task
                if prev_mb_task is not None and prev_mb_task.device_id == dev_id and prev_mb_task.subpart_end == prev_mb_task.num_subparts:
                    if prev_mb_task.task_type == dev_task.task_type:
                        local_copy_tasks.append((prev_mb_task, dev_task))

                if prev_mb_task is not None and prev_mb_task.device_id != dev_id and prev_mb_task.subpart_end == prev_mb_task.num_subparts:
                    assert prev_mb_task.device_id in [prev_rank, next_rank]
                    if self.pipeline.is_send_to_next_rank(prev_mb_task, dev_task) > 0:
                        assert prev_mb_task.device_id == prev_rank
                        recv_prev_dev_tasks.append((prev_mb_task, dev_task))
                    elif self.pipeline.is_send_to_next_rank(prev_mb_task, dev_task) < 0:
                        assert prev_mb_task.device_id == next_rank
                        recv_next_dev_tasks.append((prev_mb_task, dev_task))
                if next_mb_task is not None and next_mb_task.device_id != dev_id and dev_task.subpart_end == dev_task.num_subparts:
                    assert next_mb_task.device_id in [prev_rank, next_rank]
                    if self.pipeline.is_send_to_next_rank(dev_task, next_mb_task) > 0:
                        assert next_mb_task.device_id == next_rank
                        send_next_dev_tasks.append((next_mb_task, dev_task))
                    elif self.pipeline.is_send_to_next_rank(dev_task, next_mb_task) < 0:
                        assert next_mb_task.device_id == prev_rank
                        send_prev_dev_tasks.append((next_mb_task, dev_task))

            recv_prev_dev_tasks.sort(key=lambda x: x[0].completion_time)
            recv_next_dev_tasks.sort(key=lambda x: x[0].completion_time)
            stage_recv_pairs[dev_id] = (recv_prev_dev_tasks, recv_next_dev_tasks)

            # insert local copies
            for prev_mb_task, cur_task in local_copy_tasks:
                compute_task = tasknode_to_computetask[cur_task]
                assert prev_mb_task.device_id == dev_id
                assert prev_mb_task.task_type == cur_task.task_type
                assert prev_mb_task.microbatch_id == cur_task.microbatch_id
                assert (
                    tasknode_to_computetask[prev_mb_task].task_desc.chunk_id
                    != tasknode_to_computetask[cur_task].task_desc.chunk_id
                )
                compute_task.pre_events.append(
                    CommEvent(
                        type=CommEventType.LOCAL_COPY,
                        src_dev_id=dev_id,
                        dst_dev_id=dev_id,
                        task_type=cur_task.task_type,
                        chunk_id=tasknode_to_computetask[cur_task].task_desc.chunk_id,
                        mb_id=cur_task.microbatch_id,
                        prev_task_chunk_id=tasknode_to_computetask[
                            prev_mb_task
                        ].task_desc.chunk_id,
                    )
                )

            if custom_spec is not None:
                s_ord, s_idx, s_evt, s_prod = self._plan_custom_send_events(
                    dev_id,
                    [
                        (
                            destination_task,
                            producer_task,
                            CommEventType.POST_SEND_PREV,
                        )
                        for destination_task, producer_task in send_prev_dev_tasks
                    ]
                    + [
                        (
                            destination_task,
                            producer_task,
                            CommEventType.POST_SEND_NEXT,
                        )
                        for destination_task, producer_task in send_next_dev_tasks
                    ],
                    tasknode_to_computetask,
                )
                custom_send_ordered[dev_id] = s_ord
                custom_send_idx.update(s_idx)
                custom_send_event.update(s_evt)
                custom_send_producer.update(s_prod)

                (
                    r_ord,
                    r_idx,
                    c_idx,
                    r_info,
                    ch_preds,
                    sh_preds,
                ) = self._plan_custom_recv_events(
                    dev_id,
                    [
                        (
                            sender_task,
                            consumer_task,
                            CommEventType.POST_RECV_PREV,
                        )
                        for sender_task, consumer_task in recv_prev_dev_tasks
                    ]
                    + [
                        (
                            sender_task,
                            consumer_task,
                            CommEventType.POST_RECV_NEXT,
                        )
                        for sender_task, consumer_task in recv_next_dev_tasks
                    ],
                )
                custom_recv_ordered[dev_id] = r_ord
                custom_recv_idx.update(r_idx)
                custom_consumer_idx.update(c_idx)
                custom_recv_info.update(r_info)
                custom_channel_preds.update(ch_preds)
                custom_shared_preds.update(sh_preds)
            else:
                # insert sends
                for send_task, cur_task in send_prev_dev_tasks:
                    compute_task = tasknode_to_computetask[cur_task]
                    assert send_task.device_id == prev_rank
                    assert send_task.task_type == cur_task.task_type
                    assert send_task.microbatch_id == cur_task.microbatch_id

                    compute_task.post_events.append(
                        CommEvent(
                            type=CommEventType.POST_SEND_PREV,
                            src_dev_id=dev_id,
                            dst_dev_id=prev_rank,
                            chunk_id=tasknode_to_computetask[
                                cur_task
                            ].task_desc.chunk_id,
                            task_type=cur_task.task_type,
                            mb_id=cur_task.microbatch_id,
                        )
                    )
                    compute_task.send_event = compute_task.post_events[-1]

                for send_task, cur_task in send_next_dev_tasks:
                    compute_task = tasknode_to_computetask[cur_task]
                    assert send_task.device_id == next_rank
                    assert send_task.task_type == cur_task.task_type
                    assert send_task.microbatch_id == cur_task.microbatch_id

                    compute_task.post_events.append(
                        CommEvent(
                            type=CommEventType.POST_SEND_NEXT,
                            src_dev_id=dev_id,
                            dst_dev_id=next_rank,
                            task_type=cur_task.task_type,
                            chunk_id=tasknode_to_computetask[
                                cur_task
                            ].task_desc.chunk_id,
                            mb_id=cur_task.microbatch_id,
                        )
                    )
                    compute_task.send_event = compute_task.post_events[-1]

                # insert recvs(sorted) before the start of corresponding send
                for recv_task, cur_task in recv_prev_dev_tasks:
                    task_to_insert_post = cur_task
                    while (
                        task_to_insert_post.start_time > recv_task.completion_time
                        and task_to_insert_post.prev_device_task is not None
                    ):
                        task_to_insert_post = task_to_insert_post.prev_device_task
                    compute_task = tasknode_to_computetask[task_to_insert_post]
                    compute_task.pre_events.append(
                        CommEvent(
                            type=CommEventType.POST_RECV_PREV,
                            src_dev_id=prev_rank,
                            dst_dev_id=dev_id,
                            task_type=cur_task.task_type,
                            chunk_id=tasknode_to_computetask[
                                cur_task
                            ].task_desc.chunk_id,
                            mb_id=cur_task.microbatch_id,
                        )
                    )
                    tasknode_to_computetask[
                        cur_task
                    ].recv_event = compute_task.pre_events[-1]

                for recv_task, cur_task in recv_next_dev_tasks:
                    task_to_insert_post = cur_task
                    while (
                        task_to_insert_post.start_time > recv_task.completion_time
                        and task_to_insert_post.prev_device_task is not None
                    ):
                        task_to_insert_post = task_to_insert_post.prev_device_task
                    compute_task = tasknode_to_computetask[task_to_insert_post]
                    compute_task.pre_events.append(
                        CommEvent(
                            type=CommEventType.POST_RECV_NEXT,
                            src_dev_id=next_rank,
                            dst_dev_id=dev_id,
                            task_type=cur_task.task_type,
                            chunk_id=tasknode_to_computetask[
                                cur_task
                            ].task_desc.chunk_id,
                            mb_id=cur_task.microbatch_id,
                        )
                    )
                    tasknode_to_computetask[
                        cur_task
                    ].recv_event = compute_task.pre_events[-1]

        if custom_spec is not None:
            self._resolve_custom_recv_deadlocks(
                pp_size=pp_size,
                ordered_sends_by_stage=custom_send_ordered,
                send_idx=custom_send_idx,
                recv_idx=custom_recv_idx,
                consumer_idx=custom_consumer_idx,
                channel_predecessors=custom_channel_preds,
                shared_predecessors=custom_shared_preds,
            )
            for dev_id in range(pp_size):
                for operation in custom_send_ordered[dev_id]:
                    event = custom_send_event[operation]
                    self.execution_plan[dev_id][
                        custom_send_idx[operation]
                    ].post_events.append(event)
                    tasknode_to_computetask[
                        custom_send_producer[operation]
                    ].send_event = event

                for operation in custom_recv_ordered[dev_id]:
                    sender_task, consumer_task, event_type = custom_recv_info[
                        operation
                    ]
                    event = CommEvent(
                        type=event_type,
                        src_dev_id=sender_task.device_id,
                        dst_dev_id=consumer_task.device_id,
                        task_type=consumer_task.task_type,
                        chunk_id=tasknode_to_computetask[
                            consumer_task
                        ].task_desc.chunk_id,
                        mb_id=consumer_task.microbatch_id,
                    )
                    self.execution_plan[dev_id][
                        custom_recv_idx[operation]
                    ].pre_events.append(event)
                    tasknode_to_computetask[consumer_task].recv_event = event

        for dev_id in range(pp_size):
            recv_prev_dev_tasks, recv_next_dev_tasks = stage_recv_pairs[dev_id]
            # insert wait recvs
            for recv_task, cur_task in recv_prev_dev_tasks:
                compute_task = tasknode_to_computetask[cur_task]
                compute_task.pre_events.append(
                    CommEvent(
                        type=CommEventType.WAIT_RECV_PREV,
                        src_dev_id=recv_task.device_id,
                        dst_dev_id=dev_id,
                        task_type=cur_task.task_type,
                        chunk_id=tasknode_to_computetask[cur_task].task_desc.chunk_id,
                        mb_id=cur_task.microbatch_id,
                    )
                )
                compute_task.wait_recv_event = compute_task.pre_events[-1]

            for recv_task, cur_task in recv_next_dev_tasks:
                compute_task = tasknode_to_computetask[cur_task]
                compute_task.pre_events.append(
                    CommEvent(
                        type=CommEventType.WAIT_RECV_NEXT,
                        src_dev_id=recv_task.device_id,
                        dst_dev_id=dev_id,
                        task_type=cur_task.task_type,
                        chunk_id=tasknode_to_computetask[cur_task].task_desc.chunk_id,
                        mb_id=cur_task.microbatch_id,
                    )
                )
                compute_task.wait_recv_event = compute_task.pre_events[-1]

            # no need to insert wait sends.


    def print_execution_plan(self) -> str:
        output = []
        output.append("Execution Plan:")
        output.append("=" * 120)
        for dev_id, dev_task_list in enumerate(self.execution_plan):
            output.append("")
            output.append(f"Device {dev_id}:")
            for task in dev_task_list:
                output.append("-" * 60)
                output.append("  Prev Events:")
                for event in task.pre_events:
                    output.append(f"    {event}")

                output.append("  Compute Task:")                
                subpart = (
                    f"({task.task_desc.subpart_start}-{task.task_desc.subpart_end}/{task.task_desc.num_subparts})"
                    if task.task_desc.subpart_start != 0 or task.task_desc.subpart_end != task.task_desc.num_subparts
                    else ""
                )
                output.append(
                    f"    {task.task_desc.type} mb{task.task_desc.mb_id} chunk{task.task_desc.chunk_id} {subpart} start{task.start_time} end{task.end_time}"
                )

                output.append("  Post Events:")
                for event in task.post_events:
                    output.append(f"    {event}")
            output.append("=" * 120)
            output.append("")

        return "\n".join(output)


if "__main__" == __name__:
    pipeline = get_default_static_schedule(
        pipeline_name="Interleaved1F1B", num_devices=2, num_microbatches=8
    )
    planner = ExecutionPlanner(pipeline)
    planner.generate_execution_plan()
    # planner.print_dependency_graph()
    print(planner.print_execution_plan())

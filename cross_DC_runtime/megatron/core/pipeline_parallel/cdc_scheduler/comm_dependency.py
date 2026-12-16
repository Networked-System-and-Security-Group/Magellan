"""CPU control-plane enforcement for custom communication dependencies."""

from __future__ import annotations

from collections import defaultdict
import concurrent.futures
from datetime import timedelta
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .custom_schedule import CommDependency, CommOpId, CustomScheduleSpec


_SIGNAL_TAG_BASE = 31000


class IdempotentWork:
    """Thread-safe wrapper ensuring underlying Work.wait() runs at most once."""

    def __init__(self, work: dist.Work) -> None:
        self._work = work
        self._lock = threading.Lock()
        self._done = False
        self._result = None
        self._error: Optional[BaseException] = None

    def wait(self, *args, **kwargs):
        with self._lock:
            if not self._done:
                try:
                    try:
                        self._result = self._work.wait(*args, **kwargs)
                    except TypeError:
                        if "timeout" in kwargs:
                            fallback_kwargs = dict(kwargs)
                            fallback_kwargs.pop("timeout")
                            self._result = self._work.wait(*args, **fallback_kwargs)
                        else:
                            raise
                except BaseException as exc:
                    self._error = exc
                    self._done = True
                    raise
                self._done = True
            if self._error is not None:
                raise self._error
            return self._result

    def is_completed(self) -> bool:
        if self._done:
            return self._error is None
        if hasattr(self._work, "is_completed"):
            return self._work.is_completed()
        return False

    def __getattr__(self, name: str):
        return getattr(self._work, name)


class _DelayedWork:
    """Standard-PyTorch host-timer delay wrapper around an async dist.Work."""

    def __init__(
        self,
        work: dist.Work,
        delay_seconds: float,
        *,
        deadline_monotonic: Optional[float] = None,
    ) -> None:
        self._work = work
        self._delay_seconds = max(0.0, float(delay_seconds))
        self._deadline = (
            time.monotonic() + self._delay_seconds
            if deadline_monotonic is None
            else float(deadline_monotonic)
        )
        self._lock = threading.Lock()
        self._done = False
        self._result = None
        self._error: Optional[BaseException] = None

    def _wait_underlying(self, *args, **kwargs):
        try:
            return self._work.wait(*args, **kwargs)
        except TypeError:
            if "timeout" in kwargs:
                fallback = dict(kwargs)
                fallback.pop("timeout")
                return self._work.wait(*args, **fallback)
            raise

    def wait(self, *args, **kwargs):
        with self._lock:
            if not self._done:
                try:
                    self._result = self._wait_underlying(*args, **kwargs)
                    remaining = self._deadline - time.monotonic()
                    if remaining > 0.0:
                        time.sleep(remaining)
                except BaseException as exc:
                    self._error = exc
                    self._done = True
                    raise
                self._done = True
            if self._error is not None:
                raise self._error
            return self._result

    def wait_with_lat_delay_in_ms(self, latency_delta=None, *args, **kwargs):
        if latency_delta is not None:
            extra_s = (
                latency_delta.total_seconds()
                if isinstance(latency_delta, timedelta)
                else float(latency_delta) / 1000.0
            )
            if extra_s > 0.0:
                self._deadline = max(self._deadline, time.monotonic() + extra_s)
        return self.wait(*args, **kwargs)

    def is_completed(self) -> bool:
        if time.monotonic() < self._deadline:
            return False
        if self._done:
            return self._error is None
        if hasattr(self._work, "is_completed"):
            return bool(self._work.is_completed())
        return True

    def __getattr__(self, name: str):
        return getattr(self._work, name)


class _ChunkedWork:
    """Composite Work handle for chunked early-notify P2P transfers."""

    def __init__(
        self,
        head_work: dist.Work,
        tail_work: dist.Work,
        *,
        keepalive: Tuple[torch.Tensor, ...] = (),
    ) -> None:
        self.head_work = head_work
        self.tail_work = tail_work
        self._keepalive = keepalive

    def wait(self, *args, **kwargs):
        self.head_work.wait(*args, **kwargs)
        result = self.tail_work.wait(*args, **kwargs)
        self._keepalive = ()
        return result

    def wait_with_lat_delay_in_ms(self, *args, **kwargs):
        self.head_work.wait()
        if not hasattr(self.tail_work, "wait_with_lat_delay_in_ms"):
            raise RuntimeError(
                "Synthetic WAN delay injection (delay > 0) requires the custom CrossPipe PyTorch fork "
                "(https://github.com/C-TC/pytorch/tree/lat_bw_inject_2410; see scripts/fetch_crosspipe_pytorch.sh)."
            )
        result = self.tail_work.wait_with_lat_delay_in_ms(*args, **kwargs)
        self._keepalive = ()
        return result

    def is_completed(self) -> bool:
        head_done = (
            self.head_work.is_completed()
            if hasattr(self.head_work, "is_completed")
            else False
        )
        tail_done = (
            self.tail_work.is_completed()
            if hasattr(self.tail_work, "is_completed")
            else False
        )
        return bool(head_done and tail_done)


class _DeferredRecvWork:
    """Materialize an NCCL receive only when its result is first awaited."""

    def __init__(self, launch: Callable[[], dist.Work]) -> None:
        self._launch = launch
        self._work: Optional[dist.Work] = None
        self._lock = threading.Lock()

    def materialize(self) -> dist.Work:
        if self._work is None:
            with self._lock:
                if self._work is None:
                    self._work = self._launch()
        return self._work

    def wait(self, *args, **kwargs):
        return self.materialize().wait(*args, **kwargs)

    def wait_with_lat_delay_in_ms(self, *args, **kwargs):
        work = self.materialize()
        if not hasattr(work, "wait_with_lat_delay_in_ms"):
            raise RuntimeError(
                "Synthetic WAN delay injection (delay > 0) requires the custom CrossPipe PyTorch fork "
                "(https://github.com/C-TC/pytorch/tree/lat_bw_inject_2410; see scripts/fetch_crosspipe_pytorch.sh)."
            )
        return work.wait_with_lat_delay_in_ms(*args, **kwargs)

    def is_completed(self) -> bool:
        if self._work is None:
            return False
        return self._work.is_completed()


class CommDependencyController:
    """Gate NCCL submissions using local Work waits and remote Gloo signals.

    Target senders block on the CPU after their tensor has been produced.  When
    a remote dependency's trigger and target share a receiving stage, that
    stage also defers the target recv until the trigger recv has completed. This
    prevents an unmatched early NCCL recv from blocking the trigger link.
    """

    def __init__(
        self,
        custom_schedule_spec: CustomScheduleSpec,
        *,
        pipeline_stage: int,
        control_group,
        pipeline_global_ranks: Sequence[int],
        timeout_seconds: float = 600.0,
        trace=None,
        poll_work_completion: Optional[bool] = None,
    ) -> None:
        self.spec = custom_schedule_spec
        self.pipeline_stage = pipeline_stage
        self.control_group = control_group
        self.pipeline_global_ranks = tuple(pipeline_global_ranks)
        self.timeout_seconds = timeout_seconds
        self.trace = trace
        self._poll_work_completion = (
            torch.cuda.is_available()
            if poll_work_completion is None
            else bool(poll_work_completion)
        )

        if len(self.pipeline_global_ranks) != self.spec.pp_size:
            raise ValueError(
                "pipeline control rank count does not match custom schedule: "
                f"{len(self.pipeline_global_ranks)} != {self.spec.pp_size}"
            )

        self._work_by_op: Dict[CommOpId, dist.Work] = {}
        self._recv_work_by_op: Dict[CommOpId, dist.Work] = {}
        self._remote_outgoing = defaultdict(list)
        self._dependency_by_pair = {}
        for dependency in self.spec.dependencies:
            self._dependency_by_pair[
                (dependency.trigger, dependency.target)
            ] = dependency
            if dependency.is_remote:
                self._remote_outgoing[dependency.trigger].append(dependency)

        self._preposted_recvs: Dict[
            int, Tuple[torch.Tensor, dist.Work, int]
        ] = {}
        self._futures: List[concurrent.futures.Future] = []
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=max(4, len(self._remote_outgoing)),
                thread_name_prefix=f"cdc-signal-s{self.pipeline_stage}",
            )
        )
        self._thread_errors: List[BaseException] = []
        self._lock = threading.Lock()
        self.enabled = True

    def set_enabled(self, enabled: bool) -> None:
        """Enable dependency enforcement for the current iteration."""

        self.enabled = bool(enabled)

    def prepare_iteration(self, *, forward_only: bool) -> None:
        """Pre-post Gloo irecvs for all active incoming remote dependencies."""

        if not self.enabled:
            return
        for dependency in self.spec.dependencies:
            if not dependency.is_remote:
                continue
            if dependency.target.src_stage != self.pipeline_stage:
                continue
            if not self._dependency_is_active(dependency, forward_only):
                continue
            if dependency.dependency_id in self._preposted_recvs:
                continue
            source_rank = self.pipeline_global_ranks[
                dependency.trigger.src_stage
            ]
            payload = torch.empty(1, dtype=torch.int64, device="cpu")
            signal_work = dist.irecv(
                payload,
                src=source_rank,
                group=self.control_group,
                tag=self._signal_tag(dependency),
            )
            self._preposted_recvs[dependency.dependency_id] = (
                payload,
                signal_work,
                source_rank,
            )

    @staticmethod
    def _wait_for_work_completion(
        work: dist.Work,
        operation: CommOpId,
        timeout_seconds: float = 600.0,
        *,
        poll_completion: bool = True,
    ) -> None:
        """Wait for actual completion (NCCL polling on CUDA, wait() on Gloo/CPU)."""

        if poll_completion and hasattr(work, "is_completed"):
            deadline = time.monotonic() + timeout_seconds
            while not work.is_completed():
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"timed out waiting for NCCL completion of "
                        f"{operation.name}"
                    )
                time.sleep(0.0001)
            return
        # On Gloo/CPU (and test Work objects), wait() is required to advance and
        # consume completion. Avoid Work.wait() in a worker thread for NCCL Work
        # because CUDA's current device is thread-local.
        try:
            completed = work.wait(timeout=timedelta(seconds=timeout_seconds))
        except TypeError:
            completed = work.wait()
        if completed is False:
            raise RuntimeError(
                f"timed out waiting for completion of {operation.name}"
            )

    def _record(self, event: str, **fields) -> None:
        if self.trace is not None:
            self.trace.record(event, **fields)

    @staticmethod
    def _dependency_is_active(
        dependency: CommDependency,
        forward_only: bool,
    ) -> bool:
        return not forward_only or (
            dependency.trigger.direction == "F"
            and dependency.target.direction == "F"
        )

    def _wait_for_signal(
        self,
        work: dist.Work,
        dependency: CommDependency,
    ) -> None:
        try:
            completed = work.wait(
                timeout=timedelta(seconds=self.timeout_seconds)
            )
        except TypeError:
            # Test and compatibility Work implementations may expose wait()
            # without the optional timeout argument.
            completed = work.wait()
        except RuntimeError as exc:
            raise RuntimeError(
                f"rank/stage {self.pipeline_stage} timed out waiting for "
                f"dependency {dependency.dependency_id} "
                f"{dependency.trigger.name} -> {dependency.target.name}"
            ) from exc

        if completed is False:
            raise RuntimeError(
                f"rank/stage {self.pipeline_stage} timed out waiting for "
                f"dependency {dependency.dependency_id} "
                f"{dependency.trigger.name} -> {dependency.target.name}"
            )

    def before_send(self, operation: CommOpId, *, forward_only: bool) -> None:
        """Wait for completion prerequisites before submitting ``operation``."""

        if not self.enabled:
            return
        if operation.src_stage != self.pipeline_stage:
            raise RuntimeError(
                f"stage {self.pipeline_stage} cannot submit {operation.name}"
            )

        for predecessor in self.spec.predecessors_for(operation):
            if forward_only and predecessor.direction != "F":
                continue
            dependency = self._dependency_by_pair.get(
                (predecessor, operation)
            )
            dependency_id = (
                dependency.dependency_id if dependency is not None else None
            )
            try:
                work = self._work_by_op[predecessor]
            except KeyError as exc:
                raise RuntimeError(
                    f"local communication predecessor {predecessor.name} was "
                    f"not submitted before {operation.name}"
                ) from exc
            self._record(
                "comm_dependency_wait_start",
                dependency_kind="local",
                dependency_id=dependency_id,
                trigger=predecessor.name,
                target=operation.name,
            )
            self._wait_for_work_completion(
                work,
                predecessor,
                self.timeout_seconds,
                poll_completion=self._poll_work_completion,
            )
            self._record(
                "comm_complete",
                operation=predecessor.name,
                dependency_ids=(
                    [dependency_id] if dependency_id is not None else []
                ),
            )
            self._record(
                "comm_dependency_wait_end",
                dependency_kind="local",
                dependency_id=dependency_id,
                trigger=predecessor.name,
                target=operation.name,
            )

        for dependency in self.spec.remote_dependencies_for(operation):
            if not self._dependency_is_active(dependency, forward_only):
                continue
            preposted = self._preposted_recvs.pop(
                dependency.dependency_id, None
            )
            if preposted is not None:
                payload, signal_work, source_rank = preposted
                self._record(
                    "signal_wait_start",
                    dependency_id=dependency.dependency_id,
                    trigger=dependency.trigger.name,
                    target=dependency.target.name,
                    peer_rank=source_rank,
                )
            else:
                source_rank = self.pipeline_global_ranks[
                    dependency.trigger.src_stage
                ]
                payload = torch.empty(1, dtype=torch.int64, device="cpu")
                self._record(
                    "signal_wait_start",
                    dependency_id=dependency.dependency_id,
                    trigger=dependency.trigger.name,
                    target=dependency.target.name,
                    peer_rank=source_rank,
                )
                signal_work = dist.irecv(
                    payload,
                    src=source_rank,
                    group=self.control_group,
                    tag=self._signal_tag(dependency),
                )
            self._wait_for_signal(signal_work, dependency)
            received_id = int(payload.item())
            if received_id != dependency.dependency_id:
                raise RuntimeError(
                    f"received dependency signal {received_id}, expected "
                    f"{dependency.dependency_id}"
                )
            self._record(
                "signal_recv",
                dependency_id=dependency.dependency_id,
                trigger=dependency.trigger.name,
                target=dependency.target.name,
                peer_rank=source_rank,
            )

    def dependency_ids_for_target(
        self,
        operation: CommOpId,
        *,
        forward_only: bool,
    ) -> List[int]:
        if not self.enabled:
            return []
        return [
            dependency.dependency_id
            for dependency in self.spec.dependencies
            if dependency.target == operation
            and self._dependency_is_active(dependency, forward_only)
        ]

    def has_active_remote_outgoing(
        self,
        operation: CommOpId,
        *,
        forward_only: bool,
    ) -> bool:
        """Return True when ``operation`` triggers at least one active remote dependency."""

        if not self.enabled:
            return False
        return any(
            self._dependency_is_active(dependency, forward_only)
            for dependency in self._remote_outgoing.get(operation, ())
        )

    def early_notify_split_numel(
        self,
        operation: CommOpId,
        numel: int,
        *,
        forward_only: bool,
        ratio: Optional[float],
    ) -> Optional[int]:
        """Compute the head-chunk element count for early-notify segmentation."""

        if ratio is None or int(numel) < 2:
            return None
        if not self.has_active_remote_outgoing(operation, forward_only=forward_only):
            return None
        ratio_f = float(ratio)
        if not (0.0 < ratio_f < 1.0):
            raise ValueError(f"early_notify ratio must be in (0.0, 1.0), got {ratio_f}")
        return max(1, min(int(numel) - 1, int(round(int(numel) * ratio_f))))

    def post_recv(
        self,
        operation: CommOpId,
        launch_recv: Callable[[], dist.Work],
        *,
        forward_only: bool,
    ) -> dist.Work:
        """Post or safely defer a target recv on a shared receiving stage."""

        shared_receiver_dependencies = [
            dependency
            for dependency in self.spec.dependencies
            if self.enabled
            and dependency.is_remote
            and dependency.target == operation
            and dependency.trigger.dst_stage == self.pipeline_stage
            and dependency.target.dst_stage == self.pipeline_stage
            and self._dependency_is_active(dependency, forward_only)
        ]

        channel_ops = self.spec.comm_order.get(operation.channel, ())
        pos = self.spec.comm_positions.get(operation)
        channel_prev = (
            channel_ops[pos - 1]
            if self.enabled and pos is not None and pos > 0
            else None
        )
        deferred_channel_prev = (
            self._recv_work_by_op.get(channel_prev)
            if channel_prev is not None
            else None
        )
        if not isinstance(deferred_channel_prev, _DeferredRecvWork):
            deferred_channel_prev = None

        if shared_receiver_dependencies or deferred_channel_prev is not None:
            work = _DeferredRecvWork(
                lambda: self._launch_recv_after_shared_predecessors(
                    operation,
                    launch_recv,
                    shared_receiver_dependencies,
                    deferred_channel_prev=deferred_channel_prev,
                )
            )
        else:
            raw_work = launch_recv()
            work = (
                raw_work
                if (self._poll_work_completion or isinstance(raw_work, IdempotentWork))
                else IdempotentWork(raw_work)
            )
        self._recv_work_by_op[operation] = work
        return work

    def _launch_recv_after_shared_predecessors(
        self,
        operation: CommOpId,
        launch_recv: Callable[[], dist.Work],
        dependencies: Sequence[CommDependency],
        *,
        deferred_channel_prev: Optional[_DeferredRecvWork] = None,
    ) -> dist.Work:
        if deferred_channel_prev is not None:
            deferred_channel_prev.materialize()
        for dependency in dependencies:
            try:
                predecessor_work = self._recv_work_by_op[
                    dependency.trigger
                ]
            except KeyError as exc:
                raise RuntimeError(
                    f"shared receiver stage {self.pipeline_stage} reached "
                    f"{operation.name} before trigger recv "
                    f"{dependency.trigger.name} was posted"
                ) from exc
            if isinstance(predecessor_work, _DeferredRecvWork):
                predecessor_work = predecessor_work.materialize()
            self._record(
                "recv_dependency_wait_start",
                dependency_id=dependency.dependency_id,
                trigger=dependency.trigger.name,
                target=operation.name,
            )
            self._wait_for_work_completion(
                predecessor_work,
                dependency.trigger,
                self.timeout_seconds,
                poll_completion=self._poll_work_completion,
            )
            self._record(
                "recv_dependency_wait_end",
                dependency_id=dependency.dependency_id,
                trigger=dependency.trigger.name,
                target=operation.name,
            )
        if dependencies:
            self._record(
                "recv_deferred_submit",
                operation=operation.name,
                dependency_ids=[
                    dependency.dependency_id for dependency in dependencies
                ],
            )
        raw_work = launch_recv()
        if not self._poll_work_completion and not isinstance(raw_work, IdempotentWork):
            return IdempotentWork(raw_work)
        return raw_work

    def register_send(
        self,
        operation: CommOpId,
        work: dist.Work,
        *,
        forward_only: bool,
        notify_work: Optional[dist.Work] = None,
    ) -> None:
        """Register an issued NCCL send and start any remote notifications."""

        if not self.enabled:
            return
        if operation.src_stage != self.pipeline_stage:
            raise RuntimeError(
                f"stage {self.pipeline_stage} cannot register {operation.name}"
            )
        if operation in self._work_by_op:
            raise RuntimeError(
                f"communication operation submitted more than once: "
                f"{operation.name}"
            )
        if not self._poll_work_completion and not isinstance(
            work, (IdempotentWork, _DelayedWork, _ChunkedWork)
        ):
            work = IdempotentWork(work)
        self._work_by_op[operation] = work

        outgoing = [
            dependency
            for dependency in self._remote_outgoing.get(operation, ())
            if self._dependency_is_active(dependency, forward_only)
        ]
        if not outgoing:
            return

        early_notify = notify_work is not None and notify_work is not work
        signal_trigger_work = work if notify_work is None else notify_work
        if not self._poll_work_completion and not isinstance(
            signal_trigger_work, (IdempotentWork, _DelayedWork, _ChunkedWork)
        ):
            signal_trigger_work = IdempotentWork(signal_trigger_work)

        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(4, len(self._remote_outgoing)),
                thread_name_prefix=f"cdc-signal-s{self.pipeline_stage}",
            )
        future = self._executor.submit(
            self._wait_and_signal,
            operation,
            signal_trigger_work,
            tuple(outgoing),
            early_notify,
        )
        self._futures.append(future)

    def _wait_and_signal(
        self,
        operation: CommOpId,
        work: dist.Work,
        dependencies: Iterable[CommDependency],
        early_notify: bool = False,
    ) -> None:
        try:
            self._record("comm_complete_wait_start", operation=operation.name)
            self._wait_for_work_completion(
                work,
                operation,
                self.timeout_seconds,
                poll_completion=self._poll_work_completion,
            )
            self._record(
                "comm_complete",
                operation=operation.name,
                early_notify=bool(early_notify),
                dependency_ids=[
                    dependency.dependency_id
                    for dependency in dependencies
                ],
            )
            pending_signals = []
            for dependency in dependencies:
                target_rank = self.pipeline_global_ranks[
                    dependency.target.src_stage
                ]
                payload = torch.tensor(
                    [dependency.dependency_id],
                    dtype=torch.int64,
                    device="cpu",
                )
                self._record(
                    "signal_send_start",
                    dependency_id=dependency.dependency_id,
                    trigger=dependency.trigger.name,
                    target=dependency.target.name,
                    peer_rank=target_rank,
                    early_notify=bool(early_notify),
                )
                signal_work = dist.isend(
                    payload,
                    dst=target_rank,
                    group=self.control_group,
                    tag=self._signal_tag(dependency),
                )
                # Retain the CPU tensor until Gloo has consumed it. Posting all
                # target signals before waiting avoids head-of-line deadlocks
                # when one trigger releases multiple target ranks.
                pending_signals.append(
                    (dependency, target_rank, payload, signal_work)
                )

            for (
                dependency,
                target_rank,
                _payload,
                signal_work,
            ) in pending_signals:
                signal_work.wait()
                self._record(
                    "signal_send_end",
                    dependency_id=dependency.dependency_id,
                    trigger=dependency.trigger.name,
                    target=dependency.target.name,
                    peer_rank=target_rank,
                )
        except BaseException as exc:
            with self._lock:
                self._thread_errors.append(exc)

    @staticmethod
    def _signal_tag(dependency: CommDependency) -> int:
        return _SIGNAL_TAG_BASE + dependency.dependency_id

    def finish_iteration(self, timeout_seconds: Optional[float] = None) -> None:
        """Wait for signal workers and reset operation state for the next iteration."""

        timeout_seconds = (
            self.timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        try:
            deadline = time.monotonic() + timeout_seconds
            for future in self._futures:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    future.result(timeout=remaining)
                except concurrent.futures.TimeoutError as exc:
                    raise RuntimeError(
                        "timed out waiting for communication signal worker"
                    ) from exc
            if self._thread_errors:
                errors = self._thread_errors
                self._thread_errors = []
                raise RuntimeError(
                    "communication signal worker failed: "
                    + "; ".join(repr(error) for error in errors)
                )
        finally:
            self._futures.clear()
            self._work_by_op.clear()
            self._recv_work_by_op.clear()

    def close(self) -> None:
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._executor = None
        preposted = getattr(self, "_preposted_recvs", None)
        if preposted is not None:
            preposted.clear()

    def __del__(self) -> None:
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)
            self._executor = None

"""
简单事件驱动的模拟器，支持两类操作：CompOp 和 CommOp。
- CompOp: 属于某个 stage,DC，类型 F/B，具有内存影响 x（F -> +x, B -> -x），执行固定时长 duration，依赖 dependency 列表
- CommOp: 源/目的 DC、剩余数据 remaining_bytes、路径（DC id 列表）、当前带宽（初始带宽仅用于链路定义处），依赖 dependency 列表
- 拓扑：以双向链路表示，每个方向带宽和时延
- 流量速率：每个链路上的并发流数量决定该链路给每条流的带宽份额；一条流的发送速率为其路径上份额的最小值；传播时延为路径上时延之和
- 事件驱动：comp/comm 的开始/结束通过事件队列推进；每次流开始或结束，都会刷新所有正在发送流的剩余数据、发送速率和结束时间
- 代码尽量鲁棒，关键处有 try/except 并输出日志
"""
from dataclasses import dataclass, field
import heapq
import itertools
import logging
import re
from typing import List, Dict, Optional, Tuple

sim_logger = logging.getLogger("simulator")
vis_logger = logging.getLogger("visualizer")


# ---------------------------
# 基本数据结构（重构：DC 与 Stage 分离）
# ---------------------------
@dataclass
class CompOp:
    name: str               # 全局唯一，如 "F_0_1"（F_{microbatch}_{stage}）
    dc: int                 # 所属 DC id（计算所在的数据中心）
    stage: int              # 所属 Stage id（stage 调度单元）
    op_type: str            # "F" 或 "B"
    mem_delta: float        # 执行时对 stage 内存的影响（F:+x, B:-x）
    duration: float         # 固定执行时间
    dependencies: List[str] = field(default_factory=list)
    started: bool = False
    finished: bool = False


@dataclass
class CommOp:
    name: str
    src: int                 # src DC id
    dst: int                 # dst DC id
    src_stage: int           # 源 stage id（新增）
    dst_stage: int           # 目标 stage id（新增）
    remaining_bytes: float
    path: List[int]          # DC 层级的路径列表
    dependencies: List[str] = field(default_factory=list)
    started: bool = False
    finished: bool = False
    last_update: float = 0.0
    send_rate: float = 0.0
    prop_delay: float = 0.0
    finish_time: Optional[float] = None
    intra_DC: bool = False
    
@dataclass
class DelayOp:
    name: str
    src: int
    dst: int
    src_stage: int
    dst_stage: int
    duration: Optional[float] = None  # s；如果为 None，add_delay 会基于 path 和 self.links 计算
    path: List[int] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    started: bool = False
    finished: bool = False
    start_time: Optional[float] = None
    finish_time: Optional[float] = None


@dataclass
class Link:
    src: int
    dst: int
    bandwidth: float   # bps
    delay: float       # s


@dataclass
class DC:
    dc_id: int
    # DC 不保存调度队列或内存，通信按 DC 层面计算


@dataclass
class Stage:
    stage_id: int
    dc_id: int
    mem_capacity: float
    mem_used: float = 0.0
    peak_mem_used: float = 0.0
    current_comp: Optional[str] = None
    wait_queue: List[str] = field(default_factory=list)
    comm_wait_queue: List[str] = field(default_factory=list)  # comm 等待队列
    current_comms_out: Dict[int, str] = field(default_factory=dict)  # {dst_stage: comm_name}，记录当前到各目标 stage 的 comm
    # 调度限制：可并行的“前向计数”上限（默认无限），当前计数
    schedule_limit: Optional[int] = None
    schedule_count: int = 0


# ---------------------------
# 模拟器（使用 DC 与 Stage）
# ---------------------------
class Simulator:
    def __init__(self, visual_log = None):
        self.comps: Dict[str, CompOp] = {}
        self.comms: Dict[str, CommOp] = {}
        self.delays: Dict[str, DelayOp] = {}   # 新增
        # DC 与 Stage 分离
        self.dcs: Dict[int, DC] = {}
        self.stages: Dict[int, Stage] = {}
        # DC 层面的链路
        self.links: Dict[Tuple[int, int], Link] = {}

        # event queue: (time, counter, event_type, op_name)
        self.event_q: List[Tuple[float, int, str, str]] = []
        self._counter = itertools.count()

        self.active_comms: List[str] = []
        self.last_comm_update_time: float = 0.0
        self.dependents: Dict[str, List[str]] = {}
        self.now: float = 0.0
        self.intra_DC_bandwidth: float = 400e9  # default bps
        # visual_log: allow passing a dedicated logger; otherwise fall back to module-level vis_logger
        self.visual_log = visual_log if visual_log is not None else vis_logger

        # Optional: compute op priority (smaller rank => earlier in queue).
        # When set, it is used to order newly-ready compute ops when enqueuing,
        # without creating hard precedence constraints.
        self.comp_priority: Dict[str, int] = {}

        # Compute selection policy on each stage when multiple ready ops exist.
        # - "queue": scan stage.wait_queue in order (current behavior)
        # - "dep_ready": pick op whose dependencies completed earlier (ready_time);
        #                tie-break: backward before forward; within type smaller microbatch id.
        self.comp_pick_policy: str = "queue"

        # Record when a compute op became ready (enqueued). Only used by dep_ready policy.
        self.comp_ready_time: Dict[str, float] = {}

        # Optional: fixed comm send-rate overrides in bps, keyed by comm op name.
        # When present for a comm op, the comm is sent at that fixed rate (best-effort),
        # instead of the dynamic fair-share rate derived from concurrent flows.
        self.comm_rate_overrides_bps: Dict[str, float] = {}

    

    def set_intra_DC_bandwidth(self, bandwidth: float):
        self.intra_DC_bandwidth = bandwidth

    def set_comp_priority(self, priority: Dict[str, int]):
        """Set a global priority rank for compute ops.

        This affects only how newly-ready compute ops are enqueued into per-stage
        wait queues; it does NOT add any dependencies.
        """
        try:
            self.comp_priority = {str(k): int(v) for k, v in (priority or {}).items()}
        except Exception as e:
            sim_logger.exception("error in set_comp_priority: %s", e)
            self.comp_priority = {}

    def set_comp_pick_policy(self, policy: str):
        """Set compute picking policy.

        Supported: "queue" (default), "dep_ready".
        """
        p = str(policy or "queue").strip().lower()
        if p not in ("queue", "dep_ready"):
            raise ValueError(f"unknown comp_pick_policy: {policy}")
        self.comp_pick_policy = p

    @staticmethod
    def _parse_microbatch_id(op_name: str) -> int:
        """Best-effort parse microbatch id from names like F_15_0 / B_3_2."""
        try:
            m = re.match(r"^[FB]_(\d+)_\d+$", str(op_name))
            if m:
                return int(m.group(1))
        except Exception:
            pass
        return 1_000_000_000

    # ---------- topology & setup ----------
    def add_dc(self, dc_id: int):
        self.dcs[dc_id] = DC(dc_id)

    def add_stage(self, stage_id: int, dc_id: int, mem_capacity: float, mem_used: float = 0.0, schedule_limit: Optional[int] = None):
        if dc_id not in self.dcs:
            self.dcs[dc_id] = DC(dc_id)
        st = Stage(stage_id, dc_id, mem_capacity, mem_used, peak_mem_used=float(mem_used), schedule_limit=schedule_limit)
        self.stages[stage_id] = st

    def set_comm_rate_overrides(self, overrides_bps: Optional[Dict[str, float]]):
        """Set per-comm fixed send-rate overrides.

        Args:
            overrides_bps: mapping {comm_op_name: rate_bps}.
              - rate_bps <= 0 disables the override for that op.
              - when empty/None, all overrides are cleared.
        """
        if not overrides_bps:
            self.comm_rate_overrides_bps = {}
            return
        out: Dict[str, float] = {}
        for k, v in dict(overrides_bps).items():
            try:
                rr = float(v)
            except Exception:
                continue
            if rr <= 0.0:
                continue
            out[str(k)] = float(rr)
        self.comm_rate_overrides_bps = out

    def set_stage_schedule_limit(self, stage_id: int, limit: Optional[int]):
        st = self.stages.get(stage_id)
        if st is None:
            raise ValueError(f"unknown stage {stage_id} for schedule limit")
        st.schedule_limit = limit

    def add_link(self, src: int, dst: int, bandwidth: float, delay: float):
        self.links[(src, dst)] = Link(src, dst, bandwidth, delay)

    def add_comp(self, comp: CompOp):
        # comp.dc 和 comp.stage 必须存在
        if comp.stage not in self.stages:
            raise ValueError(f"unknown stage {comp.stage} for comp {comp.name}")
        if comp.dc not in self.dcs:
            raise ValueError(f"unknown dc {comp.dc} for comp {comp.name}")
        self.comps[comp.name] = comp
        for dep in comp.dependencies:
            self.dependents.setdefault(dep, []).append(comp.name)

    def add_comm(self, comm: CommOp):
        # 计算传播时延（基于 DC 层面的 path）
        # 校验 stage 存在
        if comm.src_stage not in self.stages:
            raise ValueError(f"unknown src_stage {comm.src_stage} for comm {comm.name}")
        if comm.dst_stage not in self.stages:
            raise ValueError(f"unknown dst_stage {comm.dst_stage} for comm {comm.name}")
        if comm.src == comm.dst:
            comm.intra_DC = True
            comm.prop_delay = 0.0
        else:
            comm.intra_DC = False
            prop = 0.0
            for a, b in zip(comm.path[:-1], comm.path[1:]):
                ln = self.links.get((a, b))
                if ln is None:
                    raise ValueError(f"no link {a}->{b} for comm {comm.name}")
                prop += ln.delay
            comm.prop_delay = prop
        # 校验 DC 存在
        if comm.src not in self.dcs or comm.dst not in self.dcs:
            raise ValueError(f"comm {comm.name} refers to unknown DC")
        self.comms[comm.name] = comm
        for dep in comm.dependencies:
            self.dependents.setdefault(dep, []).append(comm.name)
            
    def add_delay(self, delay: DelayOp):
        # 校验 stage 存在
        if delay.src_stage not in self.stages:
            raise ValueError(f"unknown src_stage {delay.src_stage} for delay {delay.name}")
        if delay.dst_stage not in self.stages:
            raise ValueError(f"unknown dst_stage {delay.dst_stage} for delay {delay.name}")
        # 计算传播时延（基于 DC 层面的 path）仅在 duration 为 None 时
        if delay.duration is None:
            if delay.src == delay.dst:
                delay.duration = 0.0
            else:
                prop = 0.0
                for a, b in zip(delay.path[:-1], delay.path[1:]):
                    ln = self.links.get((a, b))
                    if ln is None:
                        raise ValueError(f"no link {a}->{b} for delay {delay.name}")
                    prop += ln.delay
                delay.duration = prop
        self.delays[delay.name] = delay
        for dep in delay.dependencies:
            self.dependents.setdefault(dep, []).append(delay.name)
            
    def add_op_list(self, ops):
        for op in ops:
            if op["type"] == "comp":
                comp = CompOp(
                    name=op["name"],
                    dc=op["dc"],
                    stage=op["stage"],
                    op_type=op["op_type"],
                    mem_delta=op["mem_delta"],
                    duration=op["duration"],
                    dependencies=op["dependencies"],
                )
                self.add_comp(comp)
            elif op["type"] == "comm":
                comm = CommOp(
                    name=op["name"],
                    src=op["src"],
                    dst=op["dst"],
                    src_stage=op["src_stage"],
                    dst_stage=op["dst_stage"],
                    remaining_bytes=op["remaining_bytes"],
                    path=op["path"],
                    dependencies=op["dependencies"],
                )
                self.add_comm(comm)
            elif op["type"] == "delay":
                delay = DelayOp(
                    name=op["name"],
                    src=op["src"],
                    dst=op["dst"],
                    src_stage=op["src_stage"],
                    dst_stage=op["dst_stage"],
                    duration=op["duration"],
                    path=op["path"],
                    dependencies=op["dependencies"],
                )
                self.add_delay(delay)
            else:
                raise ValueError(f"unknown operation type: {op['type']}")

    # ---------- event helpers ----------
    def push_event(self, time: float, event_type: str, op_name: str):
        cnt = next(self._counter)
        heapq.heappush(self.event_q, (time, cnt, event_type, op_name))
        sim_logger.debug("push_event: %s @%s type=%s", op_name, time, event_type)

    def pop_event(self):
        return heapq.heappop(self.event_q) if self.event_q else None
    
    def _rebuild_event_queue_for_comms(self):
        """
        重建 event_q：
        1. 移除所有 comm_finish 事件
        2. 重新添加所有 active 且未 finished 的 comm 的 finish 事件
        3. 检查确保所有应该在队列中的 comm 都被添加
        """
        try:
            # 1. 移除所有 comm_finish 事件，保留其他事件
            new_q = []
            removed_comm_finishes = set()
            for item in self.event_q:
                time, cnt, etype, name = item
                if etype == "comm_finish":
                    removed_comm_finishes.add(name)
                else:
                    new_q.append(item)
            
            sim_logger.debug("removed %d comm_finish events from queue", len(removed_comm_finishes))
            
            # 2. 重新构建堆
            heapq.heapify(new_q)
            self.event_q = new_q
            
            # 3. 收集所有应该添加 finish 事件的 comm
            comms_to_add = []
            for cname in self.active_comms:
                comm = self.comms[cname]
                if not comm.finished and comm.finish_time is not None:
                    comms_to_add.append(cname)
            
            # 4. 添加所有 active 且未 finished 的 comm
            for cname in comms_to_add:
                comm = self.comms[cname]
                self.push_event(comm.finish_time, "comm_finish", cname)
                sim_logger.debug("re-added comm_finish event for %s at %.3f", cname, comm.finish_time)
            
            # 5. 验证检查：确保所有 active 且未 finished 且有 finish_time 的 comm 都在队列中
            expected_comms = set()
            for cname in self.active_comms:
                comm = self.comms[cname]
                if not comm.finished and comm.finish_time is not None:
                    expected_comms.add(cname)
            
            actual_comms = set()
            for item in self.event_q:
                time, cnt, etype, name = item
                if etype == "comm_finish":
                    actual_comms.add(name)
            
            missing_comms = expected_comms - actual_comms
            if missing_comms:
                sim_logger.error("MISSING comm_finish events in queue: %s", missing_comms)
                # 补救：添加缺失的事件
                for cname in missing_comms:
                    comm = self.comms[cname]
                    self.push_event(comm.finish_time, "comm_finish", cname)
                    sim_logger.warning("added missing comm_finish event for %s", cname)
            else:
                sim_logger.debug("verification passed: all expected comm_finish events are in queue")
                
        except Exception as e:
            sim_logger.exception("error in _rebuild_event_queue_for_comms: %s", e)


    # ---------- comm flow 速率/更新（仍基于 DC 层链路） ----------
    def _count_flows_on_link(self) -> Dict[Tuple[int, int], int]:
        counts: Dict[Tuple[int, int], int] = {}
        for cname in self.active_comms:
            comm = self.comms[cname]
            if comm.intra_DC:
                continue
            if comm.finished or comm.remaining_bytes <= 0:
                continue
            for a, b in zip(comm.path[:-1], comm.path[1:]):
                counts[(a, b)] = counts.get((a, b), 0) + 1
        return counts

    def _compute_send_rates(self) -> Dict[str, float]:
        rates: Dict[str, float] = {}

        # Separate fixed-rate comms vs dynamic comms.
        fixed = dict(getattr(self, "comm_rate_overrides_bps", {}) or {})

        # Sum fixed-rate usage per directed link (best-effort accounting).
        fixed_sum_by_link: Dict[Tuple[int, int], float] = {}
        dyn_count_by_link: Dict[Tuple[int, int], int] = {}

        for cname in self.active_comms:
            comm = self.comms[cname]
            if comm.finished or comm.remaining_bytes <= 0:
                continue
            if comm.intra_DC:
                continue
            is_fixed = str(cname) in fixed
            for a, b in zip(comm.path[:-1], comm.path[1:]):
                key = (int(a), int(b))
                if is_fixed:
                    fixed_sum_by_link[key] = float(fixed_sum_by_link.get(key, 0.0)) + float(fixed[str(cname)])
                else:
                    dyn_count_by_link[key] = int(dyn_count_by_link.get(key, 0)) + 1

        # Compute dynamic per-link share from remaining capacity.
        dyn_share_by_link: Dict[Tuple[int, int], float] = {}
        for (a, b), link in self.links.items():
            cap = float(link.bandwidth)
            used = float(fixed_sum_by_link.get((int(a), int(b)), 0.0))
            if used > cap + 1e-9:
                sim_logger.warning(
                    "fixed-rate comm overrides oversubscribe link %s->%s (used=%.3f bps > cap=%.3f bps)",
                    int(a), int(b), used, cap,
                )
            rem = max(0.0, cap - used)
            k = int(dyn_count_by_link.get((int(a), int(b)), 0))
            dyn_share_by_link[(int(a), int(b))] = float(rem / float(k)) if k > 0 else float(rem)

        for cname in self.active_comms:
            comm = self.comms[cname]
            if comm.intra_DC:
                # Intra-DC: treat as huge bandwidth unless overridden.
                rr = fixed.get(str(cname))
                rates[cname] = float(rr) if rr is not None else float(self.intra_DC_bandwidth)
                continue
            if comm.finished or comm.remaining_bytes <= 0:
                rates[cname] = 0.0
                continue

            rr = fixed.get(str(cname))
            if rr is not None:
                # Fixed rate: best-effort clamp to the min physical link capacity on its path.
                path_caps = []
                valid = True
                for a, b in zip(comm.path[:-1], comm.path[1:]):
                    link = self.links.get((int(a), int(b)))
                    if link is None:
                        valid = False
                        break
                    path_caps.append(float(link.bandwidth))
                if not valid or not path_caps:
                    rates[cname] = 0.0
                    continue
                cap_bn = min(path_caps)
                if float(rr) > float(cap_bn) + 1e-9:
                    sim_logger.warning(
                        "fixed-rate override %.3f bps exceeds bottleneck cap %.3f bps for comm %s; clamping",
                        float(rr), float(cap_bn), str(cname),
                    )
                rates[cname] = float(min(float(rr), float(cap_bn)))
                continue

            # Dynamic fair-share on remaining capacity.
            per_link_shares = []
            valid = True
            for a, b in zip(comm.path[:-1], comm.path[1:]):
                key = (int(a), int(b))
                if (int(a), int(b)) not in dyn_share_by_link:
                    # Missing link metadata => cannot compute.
                    link = self.links.get((int(a), int(b)))
                    if link is None:
                        valid = False
                        break
                    per_link_shares.append(float(link.bandwidth))
                else:
                    per_link_shares.append(float(dyn_share_by_link[key]))
            rates[cname] = min(per_link_shares) if valid and per_link_shares else 0.0

        return rates

    def _update_comm_progress_and_rates(self, current_time: float):
        """
        更新所有 active comm 的进度、速率和 finish_time
        只在以下时机调用：
        1. comp/comm 操作结束后
        2. 有新的 comm 依赖就绪并全部确定后
        """
        try:
            # 1. 更新进度（基于上次更新后的时间流逝）
            elapsed = max(0.0, current_time - self.last_comm_update_time)
            if elapsed > 0 and self.active_comms:
                for cname in list(self.active_comms):
                    comm = self.comms[cname]
                    if comm.finished:
                        continue
                    # send_rate is bps, remaining_bytes is bytes => convert
                    consumed_bytes = comm.send_rate * elapsed / 8.0
                    comm.remaining_bytes = max(0.0, comm.remaining_bytes - consumed_bytes)
                    sim_logger.debug("update %s consumed=%.3f rem=%.3f", cname, consumed_bytes, comm.remaining_bytes)

            # 2. 重新计算所有 active comm 的速率
            new_rates = self._compute_send_rates()
            
            # 3. 更新每个 comm 的状态
            for cname in list(self.active_comms):
                comm = self.comms[cname]
                comm.last_update = current_time
                old_rate = comm.send_rate
                new_rate = new_rates.get(cname, 0.0)
                
                # 记录速率变化
                if abs(old_rate - new_rate) > 1e-9:
                    self.visual_log.info("COMM_RATE_CHANGE %s %.3f %.3f", cname, current_time, new_rate)
                    sim_logger.debug("rate change %s: %.3f -> %.3f", cname, old_rate, new_rate)
                
                comm.send_rate = new_rate
                
                # 4. 重新计算 finish_time
                if comm.remaining_bytes <= 0.0:
                    # 已传完数据：comm_finish 语义为“发送完成（send-finish）”，不包含传播时延。
                    # 传播/到达应通过单独的 DelayOp 建模。
                    comm.finish_time = current_time
                elif new_rate > 0.0:
                    comm.finish_time = current_time + (comm.remaining_bytes * 8.0 / new_rate)
                else:
                    # 速率为 0，无法完成
                    comm.finish_time = None
                
                sim_logger.debug("recalc %s rate=%.3f finish=%s rem=%.3f bytes", 
                               cname, comm.send_rate, 
                               comm.finish_time if comm.finish_time is not None else "None", 
                               comm.remaining_bytes)
            
            self.last_comm_update_time = current_time
            
        except Exception as e:
            sim_logger.exception("error in _update_comm_progress_and_rates: %s", e)
            
    def _try_start_comm_from_stage(self, stage: Stage):
        """
        尝试从 stage 的 comm 等待队列中启动一个 comm
        条件：该 comm 的目标 stage 方向上当前没有正在进行的 comm
        """
        try:
            for idx, cname in enumerate(list(stage.comm_wait_queue)):
                comm = self.comms.get(cname)
                if comm is None or comm.started or comm.finished:
                    stage.comm_wait_queue.pop(idx)
                    continue
                
                dst_stage = comm.dst_stage
                
                # 检查是否该方向上已有 comm 在进行
                if dst_stage in stage.current_comms_out:
                    sim_logger.debug("stage %s -> %s already has comm %s, cannot start %s", 
                                   stage.stage_id, dst_stage, stage.current_comms_out[dst_stage], cname)
                    continue
                
                # 可以启动
                stage.comm_wait_queue.pop(idx)
                stage.current_comms_out[dst_stage] = cname
                comm.started = True
                comm.last_update = self.now
                comm.send_rate = 0.0
                self.active_comms.append(cname)
                self.visual_log.info("COMM_START %s %.3f", cname, self.now)
                sim_logger.info("start comm %s from stage %s to stage %s at %.3f (remaining=%.3f)", 
                              cname, stage.stage_id, dst_stage, self.now, comm.remaining_bytes)
                return True  # 启动了一个，返回
            
            return False  # 没有启动任何 comm
            
        except Exception as e:
            sim_logger.exception("error in _try_start_comm_from_stage: %s", e)
            return False
    # ---------- comp 启动（基于 Stage） ----------
    def _try_start_comp_on_stage(self, stage: Stage):
        try:
            if stage.current_comp is not None:
                return

            # Policy: dep_ready (work-conserving) vs legacy queue scanning.
            if str(getattr(self, "comp_pick_policy", "queue")) == "dep_ready":
                # Clean invalid entries; then pick the best admissible op.
                to_remove = []
                candidates: List[Tuple[float, int, int, str]] = []
                for name in list(stage.wait_queue):
                    comp = self.comps.get(name)
                    if comp is None or comp.started or comp.finished:
                        to_remove.append(name)
                        continue

                    # Memory constraint: limit the number of started forwards not yet "freed" by backward.
                    if comp.op_type == "F":
                        lim = stage.schedule_limit
                        if lim is not None and stage.schedule_count + 1 > lim:
                            continue

                    new_mem = stage.mem_used + comp.mem_delta
                    if new_mem < -1e-9:
                        sim_logger.warning(
                            "stage %s mem would go negative by comp %s (mem_used=%.3f delta=%.3f)",
                            stage.stage_id, name, stage.mem_used, comp.mem_delta
                        )
                    if new_mem > stage.mem_capacity + 1e-9:
                        continue

                    ready_t = float(self.comp_ready_time.get(str(name), self.now))
                    type_pri = 0 if str(comp.op_type) == "B" else 1
                    mb = int(self._parse_microbatch_id(str(name)))
                    candidates.append((ready_t, type_pri, mb, str(name)))

                # Remove stale names.
                if to_remove:
                    stage.wait_queue = [n for n in stage.wait_queue if n not in set(to_remove)]

                if not candidates:
                    return

                _rt, _tp, _mb, chosen = min(candidates)
                comp = self.comps.get(chosen)
                if comp is None or comp.started or comp.finished:
                    return

                # Start chosen.
                try:
                    stage.wait_queue.remove(chosen)
                except ValueError:
                    return

                new_mem = stage.mem_used + comp.mem_delta
                stage.current_comp = comp.name
                stage.mem_used = new_mem
                stage.peak_mem_used = max(float(stage.peak_mem_used), float(stage.mem_used))
                if str(comp.op_type) == "F":
                    stage.schedule_count += 1
                else:
                    stage.schedule_count = max(0, stage.schedule_count - 1)
                comp.started = True
                start_time = self.now
                finish_time = start_time + comp.duration
                self.push_event(finish_time, "comp_finish", comp.name)
                self.visual_log.info("COMP_START %s %.3f", comp.name, start_time)
                sim_logger.info(
                    "start comp %s on stage %s(dc=%s) at %.3f finish=%.3f mem_used=%.1f mem_cap=%.1f",
                    comp.name, stage.stage_id, stage.dc_id, start_time, finish_time, stage.mem_used, stage.mem_capacity
                )
                return

            # Legacy: scan queue with "B then F".
            for pass_type in ("B", "F"):
                for idx, name in enumerate(list(stage.wait_queue)):
                    comp = self.comps.get(name)
                    if comp is None or comp.started or comp.finished:
                        stage.wait_queue.pop(idx)
                        continue
                    if comp.op_type != pass_type:
                        continue
                    # 调度限制：前向开始前检查（F:+1，B:-1）
                    if pass_type == "F":
                        lim = stage.schedule_limit
                        if lim is not None and stage.schedule_count + 1 > lim:
                            # 超过上限，跳过此前向，尝试队列中其他
                            continue
                    new_mem = stage.mem_used + comp.mem_delta
                    if new_mem < -1e-9:
                        sim_logger.warning(
                            "stage %s mem would go negative by comp %s (mem_used=%.3f delta=%.3f)",
                            stage.stage_id, name, stage.mem_used, comp.mem_delta
                        )
                    if new_mem <= stage.mem_capacity + 1e-9:
                        stage.wait_queue.pop(idx)
                        stage.current_comp = comp.name
                        stage.mem_used = new_mem
                        stage.peak_mem_used = max(float(stage.peak_mem_used), float(stage.mem_used))
                        # 更新调度计数：F 开始 +1；B 开始 -1（不为负）
                        if pass_type == "F":
                            stage.schedule_count += 1
                        else:  # "B"
                            stage.schedule_count = max(0, stage.schedule_count - 1)
                        comp.started = True
                        start_time = self.now
                        finish_time = start_time + comp.duration
                        self.push_event(finish_time, "comp_finish", comp.name)
                        self.visual_log.info("COMP_START %s %.3f", comp.name, start_time)
                        sim_logger.info(
                            "start comp %s on stage %s(dc=%s) at %.3f finish=%.3f mem_used=%.1f mem_cap=%.1f",
                            comp.name, stage.stage_id, stage.dc_id, start_time, finish_time, stage.mem_used, stage.mem_capacity
                        )
                        return
        except Exception as e:
            sim_logger.exception("error in _try_start_comp_on_stage: %s", e)

    def _maybe_start_comms_and_comps(self, new_ready_ops: List[str]):
        """
        处理新就绪的操作：
        1. 启动所有就绪的 comm
        2. 将所有就绪的 comp 加入对应 stage 的等待队列
        3. 如果有 comm 启动，则更新速率并重建事件队列
        """
        try:
            comms_to_enqueue = [n for n in new_ready_ops if n in self.comms]
            comps_to_enqueue = [n for n in new_ready_ops if n in self.comps]
            delays_to_enqueue = [n for n in new_ready_ops if n in self.delays]

            # 处理 comm 入队
            comm_started = False
            for cname in comms_to_enqueue:
                comm = self.comms[cname]
                if comm.started or comm.finished:
                    continue
                src_stage = self.stages.get(comm.src_stage)
                if src_stage is None:
                    sim_logger.error("comm %s refers to unknown src_stage %s", comm.name, comm.src_stage)
                    continue
                if cname not in src_stage.comm_wait_queue:
                    src_stage.comm_wait_queue.append(cname)
                    sim_logger.info("enqueue comm %s to stage %s comm_wait_queue", cname, comm.src_stage)

            # 尝试启动各 stage 的 comm
            for stage in self.stages.values():
                if self._try_start_comm_from_stage(stage):
                    comm_started = True

            # 如果有 comm 启动，更新速率和重建事件队列
            if comm_started:
                self._update_comm_progress_and_rates(self.now)
                self._rebuild_event_queue_for_comms()

            # 处理 delay：delay 不占带宽，准备就绪则立即开始（创建 delay_finish 事件）
            for dname in delays_to_enqueue:
                d = self.delays[dname]
                if d.started or d.finished:
                    continue
                d.started = True
                d.start_time = self.now
                if d.duration is None:
                    sim_logger.error("delay %s has no duration set", dname)
                    continue
                d.finish_time = self.now + d.duration
                self.push_event(d.finish_time, "delay_finish", dname)
                self.visual_log.info("DELAY_START %s %.3f", dname, self.now)
                sim_logger.info("start delay %s from stage %s->%s at %.3f dur=%.3f", dname, d.src_stage, d.dst_stage, self.now, d.duration)
                
            # 处理 comp 入队
            if str(getattr(self, "comp_pick_policy", "queue")) == "queue" and self.comp_priority:
                comps_to_enqueue = sorted(
                    list(comps_to_enqueue),
                    key=lambda n: (self.comp_priority.get(str(n), 1_000_000_000), str(n)),
                )
            for cname in comps_to_enqueue:
                comp = self.comps[cname]
                if comp.started or comp.finished:
                    continue
                stage = self.stages.get(comp.stage)
                if stage is None:
                    sim_logger.error("comp %s refers to unknown stage %s", comp.name, comp.stage)
                    continue
                # Record when this comp became ready (all deps satisfied).
                if str(cname) not in self.comp_ready_time:
                    self.comp_ready_time[str(cname)] = float(self.now)
                if cname not in stage.wait_queue:
                    stage.wait_queue.append(cname)
                    sim_logger.info("enqueue comp %s to stage %s", cname, comp.stage)

            # 尝试在每个 stage 上启动 comp
            for stage in self.stages.values():
                self._try_start_comp_on_stage(stage)
                
        except Exception as e:
            sim_logger.exception("error in _maybe_start_comms_and_comps: %s", e)

    # ---------- initialize / run / handlers （保持逻辑，使用 stage 替换 rack） ----------
    def initialize(self):
        # 统计 comp 和 comm 的数量并记录到日志与实例属性
        num_comps = len(self.comps)
        num_comms = len(self.comms)
        num_delays = len(self.delays)
        self.num_comps = num_comps
        self.num_comms = num_comms
        self.num_delays = num_delays
        self.visual_log.info("INIT_COUNTS COMPS %d COMMS %d DELAYS %d", num_comps, num_comms, num_delays)
        try:
            ready = []
            for name, comp in self.comps.items():
                if not comp.dependencies:
                    ready.append(name)
            for name, comm in self.comms.items():
                if not comm.dependencies:
                    ready.append(name)
            self.now = 0.0
            self.last_comm_update_time = 0.0
            self._maybe_start_comms_and_comps(ready)
            sim_logger.debug("initialize done with ready ops: %s", ready)
            sim_logger.debug("topology links: %s", self.links)
        except Exception as e:
            sim_logger.exception("error in initialize: %s", e)

    def run(self, until: Optional[float] = None):
        processed_comp_count = 0
        processed_comm_count = 0
        processed_delay_count = 0
        try:
            while self.event_q:
                time, _, event_type, op_name = heapq.heappop(self.event_q)
                
                if event_type == "comm_finish":
                    comm = self.comms.get(op_name)
                    # 如果 comm 不存在或已标记 finished，或者其当前 finish_time 与事件时间不匹配 -> 忽略
                    if comm is None:
                        sim_logger.debug("ignore comm_finish for unknown %s", op_name)
                        continue
                    if getattr(comm, "finished", False):
                        sim_logger.debug("ignore comm_finish for already finished %s", op_name)
                        continue

                if event_type == "comp_finish":
                    comp = self.comps.get(op_name)
                    if comp is None:
                        sim_logger.debug("ignore comp_finish for unknown %s", op_name)
                        continue
                    # 如果 comp 已经被标记 finished（可由重复事件造成），忽略
                    if getattr(comp, "finished", False):
                        sim_logger.debug("ignore duplicate comp_finish for %s", op_name)
                        continue
                
                if until is not None and time > until:
                    sim_logger.info("reached until time %.3f stopping", until)
                    break
                
                self.now = time
                sim_logger.info("pop event %s type=%s at %.3f", op_name, event_type, time)
                
                if event_type == "comp_finish":
                    self._handle_comp_finish(op_name)
                    self.visual_log.info("COMP_FINISH %s %.3f", op_name, time)
                    processed_comp_count += 1
                elif event_type == "comm_finish":
                    self._handle_comm_finish(op_name)
                    self.visual_log.info("COMM_FINISH %s %.3f", op_name, time)
                    processed_comm_count += 1
                elif event_type == "delay_finish":
                    self._handle_delay_finish(op_name)
                    self.visual_log.info("DELAY_FINISH %s %.3f", op_name, time)
                    processed_delay_count += 1
                else:
                    sim_logger.warning("unknown event type %s for %s", event_type, op_name)
                    
            sim_logger.info("Successfully processed %d COMP operations", processed_comp_count)
            sim_logger.info("Successfully processed %d COMM operations", processed_comm_count)
            sim_logger.info("Successfully processed %d DELAY operations", processed_delay_count)

        except Exception as e:
            sim_logger.exception("error in run loop: %s", e)

    def _handle_comp_finish(self, name: str):
        try:
            comp = self.comps.get(name)
            if comp is None:
                sim_logger.error("unknown comp finished: %s", name)
                return
            comp.finished = True
            stage = self.stages.get(comp.stage)
            if stage and stage.current_comp == name:
                stage.current_comp = None
            sim_logger.info("comp %s finished at %.3f", name, self.now)

            new_ready = []
            for dep_name in self.dependents.get(name, []):
                if self._is_ready(dep_name):
                    new_ready.append(dep_name)
            if new_ready: 
                self._maybe_start_comms_and_comps(new_ready)
            
            if stage:
                self._try_start_comp_on_stage(stage)
        except Exception as e:
            sim_logger.exception("error in _handle_comp_finish: %s", e)

    def _handle_comm_finish(self, name: str):
        try:
            comm = self.comms.get(name)
            if comm is None:
                sim_logger.error("unknown comm finished: %s", name)
                return
            comm.finished = True
            if name in self.active_comms:
                self.active_comms.remove(name)
            sim_logger.info("comm %s finished at %.3f", name, self.now)


            # 释放源 stage 对应方向的 comm 占用
            src_stage = self.stages.get(comm.src_stage)
            if src_stage and comm.dst_stage in src_stage.current_comms_out:
                if src_stage.current_comms_out[comm.dst_stage] == name:
                    del src_stage.current_comms_out[comm.dst_stage]
                    sim_logger.debug("released comm slot on stage %s -> %s", comm.src_stage, comm.dst_stage)
            
            sim_logger.info("comm %s finished at %.3f", name, self.now)

            # 收集依赖于此 comm 的就绪操作
            new_ready = []
            for dep_name in self.dependents.get(name, []):
                if self._is_ready(dep_name):
                    new_ready.append(dep_name)


            # 如果有新就绪的操作，启动它们
            if new_ready:
                self._maybe_start_comms_and_comps(new_ready)
            else:
                # 尝试启动源 stage 上等待的 comm
                comm_started = False
                if src_stage:
                    if self._try_start_comm_from_stage(src_stage):
                        comm_started = True
                if comm_started:
                    # 即使没有新操作和新启动的 comm，comm 结束也会影响其他 comm 的速率
                    self._update_comm_progress_and_rates(self.now)
                    self._rebuild_event_queue_for_comms()
                
        except Exception as e:
            sim_logger.exception("error in _handle_comm_finish: %s", e)

    def _handle_delay_finish(self, name: str):
        try:
            d = self.delays.get(name)
            if d is None:
                sim_logger.error("unknown delay finished: %s", name)
                return
            d.finished = True
            sim_logger.info("delay %s finished at %.3f", name, self.now)

            # 收集依赖于此 delay 的就绪操作（通常为下一个 comp）
            new_ready = []
            for dep_name in self.dependents.get(name, []):
                if self._is_ready(dep_name):
                    new_ready.append(dep_name)

            if new_ready:
                self._maybe_start_comms_and_comps(new_ready)
        except Exception as e:
            sim_logger.exception("error in _handle_delay_finish: %s", e)

    def _is_ready(self, op_name: str) -> bool:
        try:
            op = self.comps.get(op_name) or self.comms.get(op_name) or self.delays.get(op_name)
            if op is None:
                sim_logger.error("check ready for unknown op %s", op_name)
                return False
            for dep in getattr(op, "dependencies", []):
                dep_op = self.comps.get(dep) or self.comms.get(dep) or self.delays.get(dep)
                if dep_op is None or not getattr(dep_op, "finished", False):
                    return False
            return True
        except Exception as e:
            sim_logger.exception("error in _is_ready(%s): %s", op_name, e)
            return False


# ---------------------------
# 小示例：使用 DC 与 Stage
# ---------------------------
if __name__ == "__main__":
    sim = Simulator()
    sim.add_dc(0)
    sim.add_dc(1)
    sim.add_stage(0, dc_id=0, mem_capacity=100.0)
    sim.add_stage(1, dc_id=1, mem_capacity=100.0)
    # DC 层链路
    sim.add_link(0, 1, bandwidth=100.0, delay=0.1)
    sim.add_link(1, 0, bandwidth=100.0, delay=0.1)

    # comp: 属于 stage 0, dc 0
    sim.add_comp(CompOp(name="F_0_0", dc=0, stage=0, op_type="F", mem_delta=10.0, duration=1.0, dependencies=[]))
    sim.add_comp(CompOp(name="B_0_0", dc=0, stage=0, op_type="B", mem_delta=-10.0, duration=1.0, dependencies=["F_0_0"]))

    sim.add_comm(
        CommOp(
            name="C0",
            src=0,
            dst=1,
            src_stage=0,
            dst_stage=1,
            remaining_bytes=100.0,
            path=[0, 1],
            dependencies=["F_0_0"],
        )
    )

    sim.initialize()
    sim.run()
    sim_logger.info("simulation done, now=%.3f", sim.now)
# replay_cp_sat_on_topology.py 指令说明（参数含义 + 结果解读 + HTML/notification 查看）

本文面向这条命令：

```bash
python -m magellan_solver.core.cp_sat_replay \
  --topo-folder magellan_solver/topologies/benchmarks/DC5_stars/bw_300Gbps_lat_0.01s \
  --microbatches 24 \
  --stages 10 \
  --comm-bytes 6421479424 \
  --mem 15 \
  --time-limit 2400 \
  --t-fwd-s 0.071 \
  --render-html \
  --experiments opt_sim \
  --sat-link-exclusive
```

> 注意：你给的原始命令里写的是 `--microbatch`（单数）以及 `--render-html e`。
> - 脚本实际参数名是 `--microbatches`（复数）。
> - `--render-html` 是开关参数（`store_true`），后面不应跟值。

---

## 1) 这条命令在做什么（两阶段）

`replay_cp_sat_on_topology.py` 做的是“先理论求解（CP-SAT），再在真实拓扑竞争模型里重放（replay）”：

1. **CP-SAT 求解（no_competition / theory）**
   - 输出一个满足依赖与资源约束的 pipeline schedule。
2. **Replay 重放（competition）**
   - 把 CP-SAT 解出来的“每个资源上的操作顺序”转成额外依赖链，交给 simulator 在真实链路共享带宽的模型下执行。

当你加上 `--sat-link-exclusive` 时，CP-SAT 阶段会使用更严格的通信建模：
- 把每条 **有向物理链路** 当作独占资源（NoOverlap）。
- 一次端到端通信会“同时占用路径上的所有 hop 链路”，且不中断。
- 通信时长仍按 `bits / bottleneck_bandwidth`（不把传播时延算进通信时长；传播时延由 DelayOp 单独建模）。

并且在 replay 阶段会额外生成一条 **notification replay**：
- 用 `Notify_*` 的 DelayOp 把“同一条 directed link 上相邻通信的顺序”显式串起来，必要时插入通知传播（不竞争带宽）。

---

## 2) 参数逐项含义

### 拓扑与规模

- `--topo-folder <PATH>`
  - 拓扑输入目录；要求包含：
    - `topology.txt`：DC 之间的有向链路（带宽/时延）。
    - `placement.txt`：`stage2dc: [...]`，stage 映射到 DC。

- `--microbatches 24`
  - microbatch 数 N。

- `--stages 10`
  - pipeline stage 数 S。
  - 若不提供，脚本会从 `placement.txt` 的 `stage2dc` 长度推断。

### 通信建模（必须二选一）

脚本要求二选一：`--comm-bytes` 或 `--comm-units`（互斥且必填）。你这条命令用的是 bytes。

- `--comm-bytes 6421479424`
  - 每次相邻 stage-pair 的一次通信（activation 或 gradient transfer）的字节数。
  - CP-SAT 阶段会结合拓扑与路由策略，把 bytes 换算为通信时长（单位会归一化到 `t_fwd`，最终日志/HTML 乘回 `t-fwd-s` 变成秒）。

（本命令未用）
- `--comm-units <float>`
  - 直接指定“相邻 stage-pair 通信时长”，单位是 `t_fwd`（即 `comm_time_s = comm_units * t_fwd_s`）。

### 时间尺度

- `--t-fwd-s 0.071`
  - 每个 stage、每个 microbatch 的 forward compute 时间（秒）。
  - CP-SAT 内部把 `t_fwd = 1` 做归一化；写出的 visual log / HTML 会乘回 `t-fwd-s`，所以横轴是秒。

- `--time-limit 2400`
  - CP-SAT 求解 time limit（秒）。

### 内存

- `--mem 15`
  - 每个 stage 的内存上限（activation units 语义）。
  - 允许两种写法：
    - 只给 1 个值：复制到所有 stage；
    - 或给 S 个值：分别指定每个 stage。

### 实验与输出

- `--experiments opt_sim`
  - 选择实验分支。
  - 常用值：`opt_sim` / `pess_sim` / `opt_sim_refine` / `pess_sim_refine`。
  - 你这里明确指定 `opt_sim`，输出会落到 `exp_opt_sim/` 子目录。

- `--render-html`
  - 生成 pipeline HTML（以及一些 merged 对比 HTML、link-view HTML）。

### `--sat-link-exclusive`（本命令关键）

- `--sat-link-exclusive`
  - 启用“有向物理链路独占”的 CP-SAT 通信约束（更强的理论模型）。
  - 附带效果：在 replay 阶段会额外跑一遍 notification replay，并生成 notification 的 HTML/JSON。

---

## 3) 输出目录在哪里？怎么找到？

如果你不传 `--out-dir`，脚本默认会在：

- `magellan_solver/Motivation/motivation_example/single_schedule_test/` 下创建一个带时间戳的目录

目录名形如：

- `replay_<topo_tag>_S10_N24_bytes..._mem15_..._tYYYYMMDD_HHMMSS_xxxxxx/`

每个 experiment 在该目录下有自己的子目录，例如：
- `exp_opt_sim/`

运行结束时 stdout 也会打印 root outputs 路径（用它最省事）。

---

## 4) 怎么看“各个 stage 的计算调度顺序”？

最推荐看 **结构化顺序文件**：

- `exp_opt_sim/replay.order.json`

其中：
- `compute.stage_0` ... `compute.stage_9`
  - 每个数组就是该 stage 的 compute 操作顺序（操作名形如 `F_<m>_<s>`、`B_<m>_<s>`）。

你也可以从日志复原：
- `exp_opt_sim/sat.visual.log`：CP-SAT 的理论 schedule（无竞争）
- `exp_opt_sim/replay.simulator.visual.log`：带带宽竞争的 replay schedule

如果你只关心某个 stage 的 compute 顺序：
- 在 `replay.simulator.visual.log` 里过滤 `COMP_START` + `_<stage>` 后缀（例如 `_3`）并按时间排序即可。

---

## 5) pipeline HTML 在哪里看？

在 `exp_opt_sim/` 下（你开启了 `--render-html`）：

- `no_competition.pipeline.html`
  - CP-SAT 理论（无竞争）对应的 pipeline。

- `competition.pipeline.html`
  - replay（真实链路共享带宽竞争）对应的 pipeline。

- `merged.pipeline.html`
  - 把上面两张叠加对比（x 轴共享）。

打开方式：直接用浏览器打开对应 HTML 文件即可（VS Code 里也可以点开并用内置预览/外部浏览器打开）。

---

## 6) notification 怎么看？（`--sat-link-exclusive` 专属）

当 `--sat-link-exclusive` 开启时，`exp_opt_sim/` 里通常会出现一套 notification replay 输出：

### 6.1 notification 的 pipeline HTML

- `notification_no_competition.pipeline.html`
  - notification replay 的 pipeline（本质是 replay 里额外插入了 `Notify_*` DelayOp/依赖链的版本）。

- `merged.theory_vs_notification.pipeline.html`
  - 理论（no_competition） vs notification 的对比。

- `merged.notification_vs_competition.pipeline.html`
  - notification vs competition 的对比。

### 6.2 notification 的结构化 JSON（推荐看这个）

- `replay.notification.no_competition.notifications.json`
  - 每条 `Notify_*` 的详细信息：
    - `trigger_comm`：触发通知的 comm op
    - `target_comm`：被通知后才能继续的 comm op
    - `directed_link`：在哪条有向物理链路（dcdir_u_v）上产生的串行/通知
    - `path`：通知传播走的 DC path（由路由策略决定）
    - `start_time_s`/`finish_time_s`：在 simulator 里实际开始/结束时间

- `replay.notification.no_competition.notification_deps.json`
  - **新增依赖边列表**（from_op -> to_op），用于回答“哪些操作之间新增了 notification 依赖”。
  - `reason` 字段说明边的来源：
    - `insert_notify_delay_op`：插入了 `prev_comm -> Notify -> next_comm`
    - `serialize_same_src_dc_on_directed_link`：未插入 Notify，但强制 `prev_comm -> next_comm` 串行

如果你的关注点是“新增的 dependency 到底是哪两端”，优先看 `.notification_deps.json`。

---

## 7)（可选）link-view：按物理链路画通信占用

开启 `--render-html` 时，脚本还会尝试在 `exp_opt_sim/` 下生成 link-view HTML：
- `link_view.*.links.html`
- 以及对应的 overlap report JSON：`link_view.*.overlap_report.json`

用途：一条物理有向链路一行，把所有经过它的通信在时间轴上画出来，适合检查是否存在重叠/竞争。

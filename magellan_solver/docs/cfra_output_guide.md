# contention-free-with-rate-allocation（Step4 结果解读）

本页只讲 **Step4（`step4_rate_boost/`）** 的结果怎么看、对应文件在哪里。

## 0) 先找到 Step4 目录

一次运行的 solver 输出根目录记为 `<run_root>/`（也就是命令输出的 `out_dir=...`）。

- 直接路径：
  - `<run_root>/step4_rate_boost/`
- 如果你是从更上层的 demo_total / replay_runs 里进入，也常见形态：
  - `.../rate_allocation/step4_rate_boost/`

下面所有文件路径都以 `step4_rate_boost/` 为相对目录。

## 1) 怎么看每个 stage 上计算/通信的顺序（推荐）

Step4 的“顺序”统一从下面这个文件读：

- `replay.order.json`

它包含两部分：

1) **每个 stage 的计算顺序**（同一 stage 上的 COMP 串行顺序）：

```json
{
  "compute": {
    "stage_0": ["F_0_0", "F_1_0", "..."],
    "stage_1": ["F_0_1", "F_1_1", "..."],
    "...": []
  }
}
```

2) **每个 stage-pair 的通信顺序**（同一 stage-pair 的 COMM 串行顺序）：

```json
{
  "comm": {
    "F_0_1": ["Comm_F_0_0_1", "Comm_F_1_0_1", "..."],
    "B_3_2": ["Comm_B_0_3_2", "Comm_B_1_3_2", "..."]
  }
}
```

快速查看示例：

```bash
# stage 3 的前 10 个计算操作（按执行顺序）
python -c 'import json;print("\n".join(json.load(open("replay.order.json"))["compute"]["stage_3"][:10]))'

# stage-pair F_1_2 的前 10 个通信（按执行顺序）
python -c 'import json;print("\n".join(json.load(open("replay.order.json"))["comm"]["F_1_2"][:10]))'
```

> 备注：这个顺序也是 replay 注入 per-hop serialization 依赖时使用的顺序，因此一般不需要再从 `sat.visual.log` 反推顺序。

## 3) 怎么看“新增的依赖”（added deps）

- `replay.added_deps.txt`

文件格式：

- 每行两个 op：`A B`
- 含义：**新增依赖**，即 `B` 必须在 `A` 之后执行（`A -> B`）

头部也会注明格式：

```text
# Added replay dependencies (format: A B means B executes after A)
...
```

这份文件只统计“为了 replay / 窗口化约束而额外注入”的依赖，不是原始计算图依赖全集。

## 4) 怎么看每个通信操作的发送速率（rate）

Step4 的速率文件都在 `step4_rate_boost/`：

1) **最终每个 flow 的速率（Gbps）**：
- `final_rates_all.txt`
  - 列：`flow_name rate_final_gbps`

2) **等价的“bytes + duration”表示**（可反推速率）：
- `comm_rates.step4_boost.txt`
  - 列：`comm_name bytes duration_s`
  - 速率换算：$rate\_gbps = bytes * 8 / duration\_s / 1e9$

3) **把速率编码进 comm 名称的事件日志**（方便和时序对照）：
- `sat.visual.rate.log`
  - comm 名会长这样：`Comm_F_0_1_2__300.0Gbps`

## 5)（可选）怎么看链路是否超带宽、以及超在哪里

如果你想验证“Step4 的速率是否在链路容量内”：

- `sat.link_view.links.html`：按 **物理有向链路** 展示所有 comm 的占用时间线
- `sat.link_view.windows.json`：窗口化统计（包含每个窗口的 sum-rate、cap 等）
  - 字段：
    - `any_link_over_cap_1pct`：全局 bool（是否存在任意链路超 1%）
    - `links[*].windows[*].over_cap_1pct`：逐窗口 bool

replay 也有对应文件：
- `replay.link_view.links.html`
- `replay.link_view.overlap_report.json`
- `replay.link_view.windows.json`：replay 运行时的窗口化 sum-rate vs cap 验证（含 `over_cap_1pct`）

---

## Step4 文件速查表

位于：`step4_rate_boost/`

- 顺序（每个 stage 的 compute + 每个 stage-pair 的 comm）：`replay.order.json`
- 新增依赖：`replay.added_deps.txt`
- 通信速率：`final_rates_all.txt`、`comm_rates.step4_boost.txt`、`sat.visual.rate.log`
- Pipeline 可视化（可选）：`sat.pipeline.html`、`replay.pipeline.html`
- 物理链路视图：`sat.link_view.links.html`、`replay.link_view.links.html`
- 窗口化带宽验证：`sat.link_view.windows.json`、`replay.link_view.windows.json`

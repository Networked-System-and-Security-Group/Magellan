# Schedule/CP-SAT 量化（离散化）参数说明

本文档总结了当前 `segmented_rate_sharing` / `fixed_segment_rate_sharing`（以及 runner）里所有与“量化/离散化”直接相关的参数，并用一个具体输入例子把“速率、通信时间、计算时间、tick 数”之间的关系算清楚。

注意：`fixed_segment_rate_sharing` 已改为 **二速率模型**（每条 stage-pair 的速率集合为 `{cap, cap/2}`，其中 `cap` 为该 stage-pair 路径上的最小链路带宽），因此 **不再使用** `rate_unit_gbps` / `cap_units` 这一套带宽离散。文档中关于 `rate_unit_gbps` 的推导与示例主要对应 `segmented_rate_sharing`。

> 术语约定：
> - **unit**：建模里的“归一化时间单位”，定义为 `t_fwd = 1.0`。
> - **tick**：CP-SAT 内部使用的离散时间刻度（整数）。
> - **rate unit**：带宽离散化单位（整数速率档位）。

---

## 1. 时间离散：`cp_sat_scale`

- **参数名**：`cp_sat_scale`（CLI: `--cp-sat-scale`）
- **作用**：定义 1 个 time unit（即 `t_fwd=1.0`）被切成多少个 tick。

定义：
- `tick_scale = cp_sat_scale`（若不指定则用代码里的默认 `CP_SAT_SCALE`，目前是 1000）
- 每个 tick 对应的真实秒数：

$$
\text{tick}_s = \frac{t_{fwd,s}}{\text{tick\_scale}}
$$

影响：
- tick 越多（`cp_sat_scale` 越大），时间轴越细，模型更接近连续时间，但变量域更大、通常更慢。
- tick 越少（`cp_sat_scale` 越小），时间轴更粗，可能更快，但更容易失真（delay/comm 时长被粗量化）。

**重要约束**：
- 代码要求 `cp_sat_scale % r_save_scale == 0`（见下节），否则会报错。

---

## 2. `r_save` 离散：`r_save_scale`

- **参数名**：`r_save_scale`（CLI: `--r-save-scale`）
- **作用**：把连续的 `r_save∈[0,1]` 变成 CP-SAT 可处理的整数变量。

做法：
- 建模使用整数 $R_s \in [0, r\_save\_scale]$
- 并换算：

$$
 r\_save_s = \frac{R_s}{r\_save\_scale}
$$

默认：`r_save_scale = R_SAVE_SCALE = 100`（也就是 `r_save` 精度 0.01）。

为什么要求整除：
- 模型里需要把 `r_save` 的变化映射到 tick 上（代码里有 `r_to_time = tick_scale // r_scale`）。
- 因此必须保证：

$$
\text{tick\_scale} \bmod r\_save\_scale = 0
$$

---

## 3. 带宽离散：`rate_unit_gbps`

- **参数名**：`rate_unit_gbps`（CLI: `--rate-unit-gbps`）
- **适用范围**：`segmented_rate_sharing`（`fixed_segment_rate_sharing` 不再使用）
- **作用**：把连续带宽（Gbps）离散成整数速率档位。

定义：
- `rate_unit_bps = rate_unit_gbps * 1e9`
- 对每条物理链路（rid），把容量 `bw_bps` 换算成整数容量（以 rate unit 为单位）：

$$
\text{cap\_units} = \left\lfloor \frac{bw_{bps}}{rate\_unit_{bps}} \right\rfloor
$$

- 通信段选择的整数速率 $r$（单位：rate unit）对应真实速率：

$$
\text{rate}_{gbps} = r \cdot rate\_unit\_gbps
$$

影响：
- `rate_unit_gbps` 越大：速率档位更粗，变量域更小，可能更快，但精度更差。
- `rate_unit_gbps` 越小：速率更细，但更慢/更难。

## 3b. fixed 的二速率：`{cap, cap/2}`（不使用 `rate_unit_gbps`）

`fixed_segment_rate_sharing` 现在按每个 stage-pair 路径的物理容量直接给出两档速率：

- `rate_full_bps = path_cap_bps`
- `rate_half_bps = path_cap_bps / 2`

对每个通信 segment（数据量 `seg_bits`），在 tick 时间 `tick_s` 下，通信 ticks 由：

$$\tau = \left\lceil \frac{\text{seg\_bits}}{\text{rate\_bps} \cdot \text{tick\_s}} \right\rceil$$

其中 `rate_bps` 取 `rate_full_bps` 或 `rate_half_bps`。

---

## 4. 传播时延量化：`comm_round_decimals`

- **参数名**：`comm_round_decimals`（CLI: `--comm-round-decimals`）
- **作用**：在把传播时延（秒）映射成 tick 之前，先对“以 unit 表示的 delay”做小数舍入，减少噪声。

流程：
- 先算 unit 形式的 delay：

$$
\text{delay\_units} = \frac{\text{delay}_s}{t_{fwd,s}}
$$

- 如果 `comm_round_decimals >= 0`，做：

$$
\text{delay\_units} \leftarrow \text{round}(\text{delay\_units},\; comm\_round\_decimals)
$$

- 再换成 tick：

$$
\text{delay\_ticks} = \text{round}(\text{delay\_units} \cdot \text{tick\_scale})
$$

影响：
- 该 rounding 会改变最终的 `delay_ticks`，尤其当 `cp_sat_scale` 很小（tick 很粗）时影响更大。

---

## 5. 通信分段：`sat_comm_split_k`

- **参数名**：`sat_comm_split_k`（CLI: `--sat-comm-split-k`）
- **作用**：把每个通信 op 拆成 $K$ 个串行 segment（每段可拥有独立速率/时长），让模型有更多调度自由度。

影响：
- `K` 越大：变量更多，模型更大，通常更慢；但有时能更好地绕开冲突。
- `K=1`：不分段，变量更少。

---

## 6. `D_hat`（数据工作量单位）是什么

- **符号**：`D_hat`（代码中 `base_D_hat`）
- **作用**：把 `comm_bytes`（真实数据量）换算成“以 tick 和 rate unit 表示的离散工作量”。

定义：
- `bits = comm_bytes * 8`
- `tick_s = t_fwd_s / tick_scale`
- 则

$$
D_{hat} = \text{round}\left(\frac{bits}{rate\_unit_{bps} \cdot tick_s}\right)
$$

直觉：
- 分母 `rate_unit_bps * tick_s` 是“1 个 rate unit 在 1 个 tick 内可传的 bit 数”。
- 所以 `D_hat` 是“如果速率是 1 个 rate unit，需要多少个 tick 才能传完”。

通信段若选择速率 $r$（整数 rate unit），其 tick 时长常见近似：

$$
\text{comm\_ticks} \approx \left\lceil \frac{D_{hat}}{r} \right\rceil
$$

满速（fullspeed）时 $r = cap\_units$，所以：

$$
\text{fullspeed\_ticks} \approx \frac{D_{hat}}{cap\_units}
$$

---

## 7. 一个具体输入例子（你之前给的参数）

这里用如下输入（与我们之前对话中一致）：

- 链路带宽：`bw = 300 Gbps`
- 传播时延：`lat = 0.01 s`
- `t_fwd_s = 0.071 s`
- `comm_bytes = 6421479424` bytes
- `rate_unit_gbps = 10.0`
- `cp_sat_scale = 1000`
- `r_save_scale = 100`（默认）
- `comm_round_decimals = 2`

### 7.1 tick 对应多少秒

$$
\text{tick}_s = \frac{t_{fwd,s}}{cp\_sat\_scale} = \frac{0.071}{1000} = 7.1\times 10^{-5}s = 71\,\mu s
$$

### 7.2 计算时间对应的 tick

在这个建模里，`t_fwd=1.0 unit` 的计算被固定成 `tick_scale` 个 tick。

- 1 个 forward compute：

$$
\text{F\_ticks} = cp\_sat\_scale = 1000\;\text{ticks}
$$

对应真实时间：

$$
\text{F}_s = 1000 \cdot 71\,\mu s = 0.071s
$$

（这正是 `t_fwd_s`。）

### 7.3 链路容量（rate unit）与实际速率

- `rate_unit_bps = 10e9 bps`
- `cap_units = floor(300/10) = 30`

所以：
- 可选整数速率 $r$ 是以 10Gbps 为步长
- 满速对应 $r=30$，真实速率：

$$
\text{rate}_{gbps} = 30 \cdot 10 = 300\;Gbps
$$

### 7.4 传播时延对应的 tick（含 rounding）

先算单位化时延：

$$
\text{delay\_units} = \frac{0.01}{0.071} \approx 0.140845...
$$

`comm_round_decimals=2`：

$$
\text{delay\_units} \rightarrow 0.14
$$

再换成 tick：

$$
\text{delay\_ticks} = \text{round}(0.14 \cdot 1000) = 140\;ticks
$$

对应真实秒数：

$$
\text{delay}_s^{model} = 140 \cdot 71\,\mu s = 0.00994s
$$

（会比真实 0.01s 略小，这是 rounding 的结果。）

### 7.5 `D_hat`、满速通信时间、以及它们的关系

1) 先算每个 tick 在 1 个 rate unit 下能传的 bit：

$$
rate\_unit_{bps} \cdot tick_s = 10^{10} \cdot 7.1\times 10^{-5} = 7.1\times 10^5\;bits
$$

2) 总 bit 数：

$$
bits = 6421479424 \cdot 8 = 51371835392\;bits
$$

3) 所以

$$
D_{hat} = \text{round}\left(\frac{51371835392}{7.1\times 10^5}\right) \approx \text{round}(72354.70...) = 72355
$$

4) 满速（cap_units=30）通信 tick 数近似：

$$
\text{fullspeed\_ticks} \approx \frac{D_{hat}}{cap\_units} = \frac{72355}{30} \approx 2411.83\;ticks
$$

取整到最接近 tick（模型里最终一定是整数 tick），通常你会看到约 2412 ticks。

5) 对应真实秒数：

$$
\text{fullspeed}_s \approx 2412 \cdot 71\,\mu s = 0.171252s
$$

### 7.6 这些量之间最关键的“关系式”总结

给定：
- `tick_s = t_fwd_s / cp_sat_scale`
- `cap_units = floor(bw_gbps / rate_unit_gbps)`
- `D_hat = round(bits / (rate_unit_bps * tick_s))`

那么：
- 选择某个整数速率 $r$（单位：rate unit），通信时长 tick 近似：

$$
\text{comm\_ticks} \approx \left\lceil\frac{D_{hat}}{r}\right\rceil
$$

- 满速时 $r=cap\_units$：

$$
\text{fullspeed\_ticks} \approx \frac{D_{hat}}{cap\_units}
$$

- 真实秒数换算：

$$
\text{comm}_s \approx \text{comm\_ticks} \cdot tick_s
$$

### 7.7 同一输入下，不同 `cp_sat_scale` 的量化对比表

保持以下物理输入不变：
- `t_fwd_s=0.071`, `lat_s=0.01`, `comm_bytes=6421479424`
- `rate_unit_gbps=10`, `bw=300Gbps`（因此 `cap_units=30`）
- `comm_round_decimals=2`（因此 `delay_units` 先被 round 到 `0.14`）

注意合法性：代码要求 `cp_sat_scale % r_save_scale == 0`。
- 若保持默认 `r_save_scale=100`，则 **250 不合法**（250%100!=0）。
- 若想用 `cp_sat_scale=250`，需同时设置 `--r-save-scale 50`（或 25/10 等能整除 250 的值；但会改变 `r_save` 的精度）。

下表给出该输入下的数值（其中 250 行展示的是“数值会怎样”，但它在默认 `r_save_scale=100` 下不可直接运行）：

| cp_sat_scale | tick_s (s) | D_hat | cap_units | D_hat/cap_units (ticks) | round(fullspeed_ticks) | round(fullspeed_s) | delay_ticks | delay_s_model |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7.1e-05 | 72355 | 30 | 2411.833333 | 2412 | 0.171252000 | 140 | 0.009940000 |
| 500 | 1.42e-04 | 36177 | 30 | 1205.900000 | 1206 | 0.171252000 | 70 | 0.009940000 |
| 250 *(需 r_save_scale 可整除)* | 2.84e-04 | 18089 | 30 | 602.966667 | 603 | 0.171252000 | 35 | 0.009940000 |
| 200 | 3.55e-04 | 14471 | 30 | 482.366667 | 482 | 0.171110000 | 28 | 0.009940000 |
| 100 | 7.1e-04 | 7235 | 30 | 241.166667 | 241 | 0.171110000 | 14 | 0.009940000 |

读表要点：
- `tick_s` 变大（scale 变小）会让 `D_hat` 近似按比例变小（因为 `D_hat ∝ 1/tick_s ∝ cp_sat_scale`）。
- `D_hat/cap_units` 也近似按比例缩放，所以 **满速通信的“秒数”往往接近不变**；但由于必须落在整数 tick 上，`round(fullspeed_s)` 会出现小幅跳变（例如 200/100）。
- 在本例中 `delay_units` 被 round 到 0.14，因此 `delay_ticks = round(0.14 * cp_sat_scale)`，换算回秒后 `delay_s_model` 恰好保持 0.00994s 不变。

---

## 8. 实操建议（用来调速度 vs 精度）

- 如果你想通过降低 `cp_sat_scale` 提速，在默认 `r_save_scale=100` 下建议先试 **500/200/100**（以及基线 1000）。
- 如果你想试 250，需要同时把 `--r-save-scale` 设成能整除 250 的值（例如 50/25/10），否则会触发整除约束报错。
- 不建议直接降到 10：
  - 默认 `r_save_scale=100` 时会直接因整除约束报错；
  - 即使同时把 `r_save_scale` 降到 10，tick 粗到毫秒级，会让 delay/comm 时长量化误差变得非常大。

---

## 9. 相关 CLI 参数位置

- runner：`magellan_solver/Motivation/motivation_example/motivation_experiment_runner.py`
  - `--cp-sat-scale`
  - `--r-save-scale`
  - `--rate-unit-gbps`
  - `--sat-comm-split-k`
  - `--comm-round-decimals`

- schedule.py（simple_schedule 入口）：`magellan_solver/Motivation/motivation_example/schedule.py`
  - `--cp-sat-scale`
  - `--r-save-scale`
  - `--rate-unit-gbps`
  - `--sat-comm-split-k`
  - `--comm-round-decimals`

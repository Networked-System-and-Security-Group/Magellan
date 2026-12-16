# Optional Interval Encoding for Segmented Rate-Adjustable Transmission

## Overview

This document replaces the original **C4: Link-NoContention** constraint with a new
transmission model. Each transmission flow is split into $K$ serial segments; each segment
independently selects a transmission rate from a discrete candidate set. The key idea is
to encode the rate-selection as a choice among **Optional Intervals** with precomputed
constant durations, which eliminates all nonlinearity and yields a formulation that
CP-SAT can solve directly.

All other constraints (C1, C2, C3, C5) and the objective (Obj) remain unchanged.

---

## New Parameters

| Symbol | Meaning |
|--------|---------|
| $K$ | Number of serial segments each transmission flow is split into |
| $\mathcal{R} = \{r_1, \ldots, r_M\}$ | Discrete set of candidate transmission rates ($r_m > 0$) |
| $D$ | Total data size of one transmission (activation or gradient), unchanged |
| $\mathcal{F}$ | Set of all transmission flows; each flow $f$ corresponds to one original $T_{s,k}^{f/b}$ |
| $\mathcal{F}_l \subseteq \mathcal{F}$ | Flows whose route passes through link $l$ |

---

## Precomputed Segment Duration

Each segment transmits exactly $D/K$ data at a fixed chosen rate $r_m$. The duration is
therefore a **compile-time constant**:

$$\text{dur}_m = \frac{D/K}{r_m}, \qquad m = 1, \ldots, M$$

This is the property that eliminates nonlinearity: because $\text{dur}_m$ is a constant,
selecting a rate is equivalent to selecting a duration from a finite set of constants,
which CP-SAT handles natively via Optional Intervals.

---

## New Variables

For each flow $f \in \mathcal{F}$, segment index $i \in \{1, \ldots, K\}$, and rate option
$m \in \{1, \ldots, M\}$:

| Variable | Type | Meaning |
|----------|------|---------|
| $t_{f,i}$ | Integer $\geq 0$ | Start time of segment $i$ of flow $f$; shared across all rate options for $(f,i)$ |
| $\alpha_{f,i,m}$ | Boolean $\in \{0,1\}$ | Whether segment $i$ of flow $f$ selects rate $r_m$ |
| $e_{f,i}$ | Integer $\geq 0$ | End time of segment $i$ of flow $f$ (auxiliary, defined by C4b below) |
| $\text{itv}_{f,i,m}$ | Optional Interval | Interval with start $= t_{f,i}$, duration $= \text{dur}_m$ (constant), presence $= \alpha_{f,i,m}$ |

An Optional Interval $\text{itv}_{f,i,m}$ is **active** if and only if $\alpha_{f,i,m} = 1$.
When inactive ($\alpha_{f,i,m} = 0$), the interval is absent and contributes nothing to
any constraint it participates in.

---

## Constraints

### C4a — Exactly One Rate per Segment

$$\sum_{m=1}^{M} \alpha_{f,i,m} = 1, \qquad \forall\, f \in \mathcal{F},\; i \in \{1, \ldots, K\}$$

Each segment must select exactly one rate from $\mathcal{R}$.

---

### C4b — Segment End Time Definition

$$e_{f,i} = t_{f,i} + \sum_{m=1}^{M} \alpha_{f,i,m} \cdot \text{dur}_m, \qquad \forall\, f,\; i$$

This is a linear constraint: $\text{dur}_m$ are constants and exactly one $\alpha_{f,i,m}$
equals 1 (by C4a), so $e_{f,i}$ equals $t_{f,i}$ plus the duration of the selected rate option.

---

### C4c — Serial Ordering Within a Flow

$$t_{f,i+1} \geq e_{f,i}, \qquad \forall\, f,\; i \in \{1, \ldots, K-1\}$$

Segments of the same flow are executed one after another without overlap.

---

### C4d — Link Capacity (Cumulative)

For each link $l \in L$, collect all optional intervals from all flows passing through $l$,
across all segments and all rate options:

$$\text{Cumulative}\!\Bigl(
  \bigl[\,\text{itv}_{f,i,m} \;\Big|\; f \in \mathcal{F}_l,\; i \in \{1,\ldots,K\},\; m \in \{1,\ldots,M\}\bigr],
  \;\text{demands} = [r_m],
  \;\text{capacity} = B_l
\Bigr)$$

**Semantics:** at every time instant $\tau$, the sum of rates of all active intervals that
cover $\tau$ does not exceed $B_l$:

$$\sum_{\substack{f \in \mathcal{F}_l,\; i,\; m \\ \alpha_{f,i,m}=1,\; t_{f,i} \leq \tau < e_{f,i}}} r_m \;\leq\; B_l, \qquad \forall\, \tau$$

Inactive intervals ($\alpha_{f,i,m} = 0$) are automatically excluded by the Optional
Interval semantics and contribute zero demand.

---

### C4e — Integration with Dependency Constraint C1

The end time of the entire flow $f$ is $e_{f,K}$. In the original dependency DAG
$\mathcal{D}$, the transmission operation $T_{s,k}^{f/b}$ is replaced by its last
segment's end time. The propagation delay $P_{s,k}^{f/b}$ is unchanged.

For a forward transmission from stage $s$ to stage $s+1$ for microbatch $k$:

$$t_{F_{s+1,k}} \geq e_{T_{s,k}^f,\,K} + d_{P_{s,k}^f}$$

For a backward transmission from stage $s+1$ to stage $s$ for microbatch $k$:

$$t_{B_{s,k}} \geq e_{T_{s,k}^b,\,K} + d_{P_{s,k}^b}$$

where $d_{P_{s,k}^{f/b}} = \sum_{l \in R_f} \delta_l$ is the propagation delay along
the route (unchanged from the original formulation).

---

## Summary

The five constraints above together replace the original C4. The mapping is:

| Label | Constraint | Role |
|-------|-----------|------|
| C4a | $\sum_m \alpha_{f,i,m} = 1$ | Rate selection |
| C4b | $e_{f,i} = t_{f,i} + \sum_m \alpha_{f,i,m} \cdot \text{dur}_m$ | End time definition |
| C4c | $t_{f,i+1} \geq e_{f,i}$ | Intra-flow serial ordering |
| C4d | Cumulative over $\text{itv}_{f,i,m}$ with capacity $B_l$ | Link capacity |
| C4e | $t_{\text{next}} \geq e_{f,K} + d_P$ | Dependency integration |

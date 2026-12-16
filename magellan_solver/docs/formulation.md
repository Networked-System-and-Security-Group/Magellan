# Problem Formulation

## Notation

**Topology & Routing.** Given topology $G(V, L)$, where each link $l \in L$ has bandwidth $B_l$ and propagation delay $\delta_l$. Stage $s$ is placed on node $v_s \in V$. The route between adjacent stages $R_{s \to s+1}$ is an ordered list of links (asymmetric: $R_{s \to s+1} \neq R_{s+1 \to s}$ in general).

**Operations.** With $N$ stages and $m$ microbatches, define the operation set $\mathcal{O} = \mathcal{O}_c \cup \mathcal{O}_t$, where computation operations $\mathcal{O}_c = \{F_{s,k}, B_{s,k}\}_{s,k}$ and communication operations $\mathcal{O}_t = \{T_{s,k}^{f}, P_{s,k}^{f}, T_{s,k}^{b}, P_{s,k}^{b}\}_{s,k}$ ($T$: transmission, $P$: propagation). Each operation $o$ occupies time interval $[t_o,\, t_o + d_o)$.

## Formulation

**Decision Variables:**

$$\mathbf{x} = \Big(\{t_o\}_{o \in \mathcal{O}},\; \{l_s,\, r_s\}_{s=1}^{N}\Big)$$

where $t_o$ is the start time of operation $o$, $l_s$ is the number of layers assigned to stage $s$, and $r_s \in [0,1]$ is the activation saving ratio (recomputation control) of stage $s$.

**Objective:**

$$\min_{\mathbf{x}} \; \max_{o \in \mathcal{O}} \;(t_o + d_o) \tag{Obj}$$

**Subject to:**

$$t_o \geq t_{o'} + d_{o'}, \quad \forall (o', o) \in \mathcal{D} \tag{C1: Dependency}$$

$$[t_o, t_o + d_o) \cap [t_{o'}, t_{o'} + d_{o'}) = \emptyset, \quad \forall\, o \neq o' \in \mathcal{O}_c(s),\; \forall s \tag{C2: Compute-NoOverlap}$$

$$\sum_{o \in \mathcal{O}_c(s):\, t_o \leq \tau} \Delta\text{mem}(o) \leq M_s, \quad \forall s,\; \forall \tau \tag{C3: Memory}$$

$$[t_o, t_o + d_o) \cap [t_{o'}, t_{o'} + d_{o'}) = \emptyset, \quad \forall\, o \neq o' \in \mathcal{O}_t(l),\; \forall l \in L \tag{C4: Link-NoContention}$$

$$\sum_{s=1}^{N} l_s = \mathcal{L}, \quad l_s \geq 1 \tag{C5: Partition}$$

## Auxiliary Definitions

**Operation Duration $d_o$:**

| Operation | Duration |
|-----------|----------|
| $F_{s,k}$ (forward) | $a \cdot l_s$ |
| $B_{s,k}$ (backward) | $2a \cdot l_s \cdot (1 - r_s)$ |
| $T_{s,k}^{f/b}$ (transmission) | $D \;/\; \min_{l \in R} B_l$ |
| $P_{s,k}^{f/b}$ (propagation) | $\sum_{l \in R} \delta_l$ |

where $a$ is the per-layer computation coefficient and $D$ is the activation/gradient data size.

**Memory Delta $\Delta\text{mem}(o)$:**

$$\Delta\text{mem}(F_{s,k}) = +\, b \cdot l_s \cdot r_s, \qquad \Delta\text{mem}(B_{s,k}) = -\, b \cdot l_s \cdot r_s$$

where $b$ is the per-layer memory coefficient.

**Dependency DAG $\mathcal{D}$:** For each microbatch $k$, the dependency chain is:

- **Forward:** $F_{1,k} \to T_{1,k}^f \to P_{1,k}^f \to F_{2,k} \to \cdots \to F_{N,k}$
- **Backward:** $B_{N,k} \to T_{N-1,k}^b \to P_{N-1,k}^b \to B_{N-1,k} \to \cdots \to B_{1,k}$

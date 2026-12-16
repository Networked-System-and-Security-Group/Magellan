import heapq
import logging
from typing import Dict, List, Tuple, Optional, Any
import random
import itertools
from typing import List, Tuple, Set
import networkx as nx

Topo_logger = logging.getLogger("Topo")

class Topology:
    """
    双向拓扑；add_link 会同时在两个方向上加入相同带宽/时延。
    为每个节点维护一个 capacity（表示该节点能够容纳的 stage 数量），通过 add_node 来设置。
    get_path(src, dst)：
      - 若 src==dst 返回 [src]
      - 若 src 直连 dst（存在 (src,dst) 链路）则返回 [src, dst]
      - 否则返回“带宽最大的路径”（最大化路径瓶颈 = 各边最小带宽），若不可达返回 None
    """
    def __init__(self):
        # edges keyed by (u,v) -> (bandwidth, delay)
        self.edges: Dict[Tuple[int, int], Tuple[float, float]] = {}
        self.adj: Dict[int, List[int]] = {}
        # nodes keyed by node -> capacity (可容纳的 stage 数量)
        self.nodes: Dict[int, int] = {}

    def add_node(self, node: int, capacity = 0):
        """
        添加或更新节点的 capacity，同时确保节点出现在邻接表中。
        """
        try:
            self.nodes[node] = capacity
            self.adj.setdefault(node, [])
        except Exception as e:
            Topo_logger.exception("add_node error: %s", e)

    def get_capacity(self, node: int) -> Optional[int]:
        """返回节点的 capacity（不存在返回 None）"""
        return self.nodes.get(node)

    def add_link(self, a: int, b: int, bandwidth: float, delay: float):
        try:
            # 若节点尚未显式添加，则默认 capacity 为 0
            self.nodes.setdefault(a, 0)
            self.nodes.setdefault(b, 0)

            self.edges[(a, b)] = (bandwidth, delay)
            self.edges[(b, a)] = (bandwidth, delay)
            self.adj.setdefault(a, []).append(b)
            self.adj.setdefault(b, []).append(a)
        except Exception as e:
            Topo_logger.exception("add_link error: %s", e)

    def has_direct(self, a: int, b: int) -> bool:
        return (a, b) in self.edges

    def get_path(self, src: int, dst: int) -> Optional[List[int]]:
        """
        返回节点序列（包含 src 和 dst）。规则：
          - 若直连，返回 [src, dst]
          - 否则返回瓶颈带宽最大的路径（若多条，任取一条最大瓶颈路径）
        使用“最大最小路径（widest path）”算法（改造的 Dijkstra）。
        """
        try:
            if src == dst:
                return [src]
            if self.has_direct(src, dst):
                return [src, dst]

            # widest path: for each node store best_bottleneck (最大化)，以及 parent for path reconstruction
            best: Dict[int, float] = {src: float("inf")}
            parent: Dict[int, Optional[int]] = {src: None}
            # max-heap by bottleneck (use negative for heapq)
            heap = [(-best[src], src)]

            while heap:
                neg_b, u = heapq.heappop(heap)
                b = -neg_b
                # Early stop
                if u == dst:
                    break
                # If popped value worse than current best, skip
                if b < best.get(u, 0.0) - 1e-12:
                    continue
                for v in self.adj.get(u, []):
                    edge = self.edges.get((u, v))
                    if edge is None:
                        continue
                    edge_bw = edge[0]
                    # bottleneck for path src->...->u->v is min(b, edge_bw)
                    cand = min(b, edge_bw)
                    if cand > best.get(v, 0.0) + 1e-12:
                        best[v] = cand
                        parent[v] = u
                        heapq.heappush(heap, (-cand, v))

            if dst not in parent:
                return None
            # reconstruct path
            path = []
            cur = dst
            while cur is not None:
                path.append(cur)
                cur = parent.get(cur)
            path.reverse()
            return path
        except Exception as e:
            Topo_logger.exception("get_path error: %s", e)
            return None

    def get_path_widest_bottleneck(self, src: int, dst: int) -> Optional[List[int]]:
        """Return a path that (heuristically) maximizes the bottleneck bandwidth.

        This is an explicit, named wrapper around the legacy `get_path()` behavior.
        Keeping this method allows callers to opt into widest-path semantics while
        preserving backward compatibility for existing users of `get_path()`.
        """
        return self.get_path(int(src), int(dst))

    def get_path_shortest_hop(self, src: int, dst: int) -> Optional[List[int]]:
        """Return a hop-count shortest path (BFS) as a list of nodes.

        Rules are aligned with `get_path()`:
        - If src == dst: return [src]
        - If a direct link exists: return [src, dst]
        - Otherwise: BFS over the (unweighted) adjacency to minimize hop count.
        """
        try:
            src = int(src)
            dst = int(dst)
            if src == dst:
                return [src]
            if self.has_direct(src, dst):
                return [src, dst]

            from collections import deque

            q: deque[int] = deque([src])
            prev: Dict[int, Optional[int]] = {src: None}
            while q:
                u = q.popleft()
                for v in self.adj.get(u, []):
                    if v in prev:
                        continue
                    prev[v] = u
                    if v == dst:
                        q.clear()
                        break
                    q.append(v)

            if dst not in prev:
                return None

            path: List[int] = []
            cur: Optional[int] = dst
            while cur is not None:
                path.append(int(cur))
                cur = prev.get(cur)
            path.reverse()
            return path
        except Exception as e:
            Topo_logger.exception("get_path_shortest_hop error: %s", e)
            return None

    def get_path_by_policy(self, src: int, dst: int, *, policy: str) -> Optional[List[int]]:
        """Return a path using a specified routing policy.

        Supported policies:
        - 'widest': widest-bottleneck (legacy behavior)
        - 'shortest_hop': hop-count shortest (BFS)
        """
        p = str(policy)
        if p == "widest":
            return self.get_path_widest_bottleneck(int(src), int(dst))
        if p == "shortest_hop":
            return self.get_path_shortest_hop(int(src), int(dst))
        raise ValueError(f"unknown path policy: {policy}")
        
    def push_edges_to_simulator(self, sim) -> int:
        """
        将拓扑中的所有有向 edges 添加到给定的 Simulator 实例中。
        调用 sim.add_link(src, dst, bandwidth, delay)。
        返回添加的边数（条目数量）。
        注意：Topology 中存储的是双向边，因此会把两个方向都添加到 simulator。
        """
        try:
            count = 0
            for (a, b), (bw, delay) in self.edges.items():
                try:
                    sim.add_link(a, b, bw, delay)
                    count += 1
                except Exception:
                    # 单条添加出错不影响其余边的添加，记录并继续
                    Topo_logger.exception("failed to add link %s->%s to simulator", a, b)
            Topo_logger.info("pushed %d edges to simulator", count)
            return count
        except Exception as e:
            Topo_logger.exception("push_edges_to_simulator error: %s", e)
            return 0
    def write_topo(self, log_file:str):
        with open(log_file, "w", encoding="utf-8") as f:
            seen = set()  # 去重无向对
            for (a, b), (bw, delay) in self.edges.items():
                key = (min(a, b), max(a, b))
                if key in seen:
                    continue
                seen.add(key)
                f.write(f"link {a} {b} bandwidth={bw} delay={delay}\n")
        
    

def generate_unique_topology_shapes(num_nodes: int, num_edges: int) -> List[List[Tuple[int, int]]]:
    """
    从NetworkX图集中生成所有不同形状的连通图
    注意：仅支持节点数 ≤ 7
    
    Args:
        num_nodes: 节点数量 (必须 ≤ 7)
        num_edges: 边的数量
    
    Returns:
        所有不同形状的连通图的边集列表
    """
    if num_nodes > 7:
        print(f"错误：图集方案仅支持 ≤7 个节点，当前请求 {num_nodes} 个节点")
        print("建议：使用其他方案或减少节点数")
        return []
    
    if num_nodes < 1:
        return []
    
    # 检查边数是否合理
    min_edges = num_nodes - 1
    max_edges = num_nodes * (num_nodes - 1) // 2
    
    if num_edges < min_edges or num_edges > max_edges:
        print(f"警告: {num_nodes}个节点的连通图需要{min_edges}到{max_edges}条边")
        return []
    
    unique_graphs = []
    
    # 遍历图集中的所有图
    for g in nx.graph_atlas_g():
        # 筛选条件：
        # 1. 节点数匹配
        # 2. 边数匹配
        # 3. 必须连通
        if (g.number_of_nodes() == num_nodes and 
            g.number_of_edges() == num_edges and 
            nx.is_connected(g)):
            # 提取边集
            edges = list(g.edges())
            unique_graphs.append(edges)
    
    print(f"从图集找到 {len(unique_graphs)} 个不同形状的连通图 (节点数={num_nodes}, 边数={num_edges})")
    return unique_graphs


def assign_link_parameters(
    graph_edges: List[Tuple[int, int]],
    base_bandwidth: float,
    base_delay: float,
    num_samples: int = 1,
    DC_cap: List[int] = None
) -> List[Topology]:
    """
    为图的每条边分配带宽和时延参数，并将每个样本封装为 Topology 实例

    Args:
        graph_edges: 图的边集 [(node1, node2), ...]
        base_bandwidth: 基准带宽
        base_delay: 基准时延
        num_samples: 生成的样本数量

    Returns:
        多个 Topology 实例，每个实例包含带参数的有向（双向）边
    """
    topology_instances: List[Topology] = []


    for _ in range(num_samples):
        topo = Topology()
        for node in range(len(DC_cap)):
            topo.add_node(node, DC_cap[node])
        for (a, b) in graph_edges:
            # 在0.5-2.0倍范围内随机生成
            bw_mul = random.uniform(0.5, 2.0)
            delay_mul = random.uniform(0.5, 2.0)

            bandwidth = base_bandwidth * bw_mul
            delay = base_delay * delay_mul

            topo.add_link(a, b, bandwidth, delay)

        topology_instances.append(topo)

    return topology_instances


# 可选：组合函数，一次性生成所有拓扑变体
def generate_topology_variants(
    num_nodes: int,
    num_edges: int,
    base_bandwidth: float,
    base_delay: float,
    samples_per_graph: int = 5,
    DC_cap: List[int] = None
) -> List[Tuple[int, Topology]]:
    """
    生成所有可能的拓扑结构及其参数变体
    
    Args:
        num_nodes: 节点数量
        num_edges: 边的数量
        base_bandwidth: 基准带宽
        base_delay: 基准时延
        samples_per_graph: 每个图结构生成多少个参数变体
    
    Returns:
        [(原始边集, 带参数的边集), ...] 的列表
    """
    # 生成所有连通图
    all_graphs = generate_unique_topology_shapes(num_nodes, num_edges)
    if DC_cap is None:
        DC_cap = [2] * num_nodes  # 默认每个节点容量为2
    # 为每个图生成参数变体
    all_variants = []
    for idx, graph in enumerate(all_graphs):
        variants = assign_link_parameters(graph, base_bandwidth, base_delay, samples_per_graph, DC_cap)
        for variant in variants:
            all_variants.append((idx, variant))
    
    print(f"共生成 {len(all_variants)} 个拓扑变体")
    return all_variants


# 使用示例
if __name__ == "__main__":
    # 示例1: 生成所有5节点6边的连通图
    graphs = generate_unique_topology_shapes(num_nodes=5, num_edges=6)
    print(f"\n第一个图的边: {graphs[0]}")
    
    # 示例2: 为一个图生成3个参数变体
    if graphs:
        variants = assign_link_parameters(
            graphs[0], 
            base_bandwidth=1000,  # 1000 Mbps
            base_delay=10,         # 10 ms
            num_samples=3
        )
        print(f"\n第一个变体的参数:")
        for edge in variants[0]:
            print(f"  链路 {edge[0]}-{edge[1]}: 带宽={edge[2]:.2f}, 时延={edge[3]:.2f}")
    
    # 示例3: 一次性生成所有变体
    all_variants = generate_topology_variants(
        num_nodes=4,
        num_edges=4,
        base_bandwidth=1000,
        base_delay=10,
        samples_per_graph=2
    )
"""Topology-aware network features shared by Model 2 training and inference.

The topology model is deliberately deterministic and matches the topology definitions
used by TopologyPredictor v1.1:
  ring, star, bus, mesh, hybrid
with the special runtime cases none (n=1) and point_to_point (n=2).

For Model 2, topology affects the load-balancing simulation through a deterministic
per-node peer-communication delay. The delay is derived from shortest-path latency to
all other workers, using the same node bandwidths and topology construction rules used
by the topology selector. This gives the LB algorithms topology-dependent outcomes
without introducing a task-specific semantic assumption.
"""
from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass
from typing import Iterable

TOPOLOGIES = ("ring", "star", "bus", "mesh", "hybrid")
SPECIAL_N1 = "none"
SPECIAL_N2 = "point_to_point"
ALL_TOPOLOGIES = (SPECIAL_N1, SPECIAL_N2, *TOPOLOGIES)
FIXED_HOP_LATENCY_MS = 0.05


@dataclass(frozen=True)
class NetNode:
    node_id: str
    effective_capacity: float
    network_mbps: float
    ram_gb: float

    @property
    def bw_bps(self) -> float:
        return max(float(self.network_mbps), 0.0) * 1_000_000.0


@dataclass(frozen=True)
class Graph:
    name: str
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    shared_bus_mbps: float | None = None


def _edge(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _dedupe_edges(edges: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted({_edge(a, b) for a, b in edges if a != b}))


def _canonical_nodes(nodes: list[NetNode]) -> list[NetNode]:
    return sorted(nodes, key=lambda n: (-n.effective_capacity, -n.network_mbps, -n.ram_gb, n.node_id))


def _alternating(nodes: list[NetNode]) -> list[NetNode]:
    ordered = _canonical_nodes(nodes)
    out: list[NetNode] = []
    lo, hi = len(ordered) - 1, 0
    take_high = True
    while hi <= lo:
        if take_high:
            out.append(ordered[hi]); hi += 1
        else:
            out.append(ordered[lo]); lo -= 1
        take_high = not take_high
    return out


def build_graph(nodes: list[NetNode], topology: str) -> Graph:
    n = len(nodes)
    topo = str(topology)
    if n == 1:
        if topo not in {SPECIAL_N1, ""}: raise ValueError("n=1 accepts topology='none'")
        return Graph(SPECIAL_N1, (nodes[0].node_id,), ())
    if n == 2:
        if topo not in {SPECIAL_N2, ""}: raise ValueError("n=2 accepts topology='point_to_point'")
        ids = tuple(x.node_id for x in nodes)
        return Graph(SPECIAL_N2, ids, (_edge(ids[0], ids[1]),))
    if topo not in TOPOLOGIES:
        raise ValueError(f"n={n} requires one of {TOPOLOGIES}")

    if topo == "ring":
        ids = [x.node_id for x in _alternating(nodes)]
        return Graph("ring", tuple(ids), _dedupe_edges((ids[i], ids[(i + 1) % n]) for i in range(n)))
    if topo == "star":
        ids = [x.node_id for x in nodes]
        center = ids[0]
        return Graph("star", tuple(ids), _dedupe_edges((center, x) for x in ids[1:]))
    if topo == "bus":
        ordered = _canonical_nodes(nodes)
        ids = [""] * n
        positions = []
        mid_left = (n - 1) // 2
        mid_right = n // 2
        positions.append(mid_left)
        if mid_right != mid_left: positions.append(mid_right)
        step = 1
        while len(positions) < n:
            for pos in (mid_left - step, mid_right + step):
                if 0 <= pos < n and pos not in positions:
                    positions.append(pos)
                    if len(positions) == n: break
            step += 1
        for node, pos in zip(ordered, positions): ids[pos] = node.node_id
        return Graph("bus", tuple(ids), _dedupe_edges((ids[i], ids[i + 1]) for i in range(n - 1)), min(x.network_mbps for x in nodes))
    if topo == "mesh":
        ids = [x.node_id for x in nodes]
        return Graph("mesh", tuple(ids), _dedupe_edges((a, b) for i, a in enumerate(ids) for b in ids[i + 1:]))

    # Hybrid: grouped local stars connected through a ring of group centers.
    ids = [x.node_id for x in nodes]
    group_count = max(2, min(n // 2, int(round(math.sqrt(n)))))
    groups: list[list[NetNode]] = [[] for _ in range(group_count)]
    for i, node in enumerate(nodes):
        groups[i % group_count].append(node)
    edges: list[tuple[str, str]] = []
    centers: list[str] = []
    for group in groups:
        group = sorted(group, key=lambda x: (-x.effective_capacity, -x.network_mbps, x.node_id))
        center = group[0].node_id
        centers.append(center)
        edges.extend((center, leaf.node_id) for leaf in group[1:])
    if len(centers) == 2:
        edges.append((centers[0], centers[1]))
    elif len(centers) > 2:
        edges.extend((centers[i], centers[(i + 1) % len(centers)]) for i in range(len(centers)))
    return Graph("hybrid", tuple(ids), _dedupe_edges(edges))


def _adj(graph: Graph) -> dict[str, list[str]]:
    out = {n: [] for n in graph.nodes}
    for a, b in graph.edges:
        out[a].append(b); out[b].append(a)
    return out


def shortest_path(adj: dict[str, list[str]], src: str, dst: str) -> list[str]:
    if src == dst: return [src]
    q = deque([src]); parent: dict[str, str | None] = {src: None}
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v in parent: continue
            parent[v] = u
            if v == dst:
                path = [v]; cur = v
                while parent[cur] is not None:
                    cur = parent[cur]  # type: ignore[assignment]
                    path.append(cur)
                return list(reversed(path))
            q.append(v)
    raise RuntimeError(f"No path from {src} to {dst}")


def topology_metrics(nodes: list[dict], topology: str, payload_per_work_unit_kb: float, lam: float, is_bursty: int, burst_factor: float, parallelism: int = 1) -> dict:
    """Return deterministic topology/network features and per-node communication delays."""
    nn = [NetNode(str(x.get('node_id', f'node{i+1}')), float(x['effective_capacity']), float(x.get('network_mbps', x.get('bandwidth_mbps', 0.0))), float(x.get('ram_gb', float(x.get('ram_mb', 0.0))/1024.0))) for i, x in enumerate(nodes)]
    graph = build_graph(nn, topology)
    adj = _adj(graph)
    ids = list(graph.nodes)
    by_id = {n.node_id: n for n in nn}

    if len(ids) <= 1:
        return {
            'topology_edge_count': 0.0, 'topology_hop_mean': 0.0, 'topology_hop_max': 0.0,
            'topology_path_latency_mean_ms': 0.0, 'topology_path_latency_p95_ms': 0.0,
            'topology_max_link_utilization': 0.0, 'topology_overload_fraction': 0.0,
            'topology_avg_peer_delay_ms': [0.0],
        }

    ppu = max(float(payload_per_work_unit_kb), 0.0)
    peak_bps = max(float(lam), 0.0) * ppu * 1024.0 * 8.0 * (float(burst_factor) if is_bursty else 1.0)
    if parallelism > 1:
        peak_bps *= min(2.0, 1.0 + 0.10 * (parallelism - 1))

    pair_count = len(ids) * (len(ids) - 1) // 2
    pair_rate = peak_bps / max(pair_count, 1)
    edge_load = {e: 0.0 for e in graph.edges}
    shared_bus_load = 0.0
    path_lats: list[float] = []
    hops_list: list[int] = []
    node_delays = {node_id: [] for node_id in ids}

    for i, src in enumerate(ids):
        for dst in ids[i + 1:]:
            path = shortest_path(adj, src, dst)
            hops = len(path) - 1
            serial_ms = 0.0
            for a, b in zip(path, path[1:]):
                e = _edge(a, b); edge_load[e] += pair_rate
                bw_bps = max(min(by_id[a].bw_bps, by_id[b].bw_bps), 1.0)
                serial_ms += (ppu * 1024.0 * 8.0 / bw_bps) * 1000.0
            if graph.name == 'bus': shared_bus_load += pair_rate
            path_ms = serial_ms + hops * FIXED_HOP_LATENCY_MS
            path_lats.append(path_ms); hops_list.append(hops)
            # Both endpoints see peer-communication overhead for this pair.
            node_delays[src].append(path_ms)
            node_delays[dst].append(path_ms)

    resource_utils = []
    for e, load in edge_load.items():
        a, b = e
        cap_bps = max(min(by_id[a].bw_bps, by_id[b].bw_bps), 1.0)
        resource_utils.append(load / cap_bps)
    if graph.name == 'bus' and graph.shared_bus_mbps is not None:
        resource_utils.append(shared_bus_load / max(graph.shared_bus_mbps * 1_000_000.0, 1.0))
    for node in nn:
        incident = sum(load for e, load in edge_load.items() if node.node_id in e)
        resource_utils.append(incident / max(node.bw_bps, 1.0))

    max_u = max(resource_utils) if resource_utils else 0.0
    overload = sum(max(0.0, u - 1.0) for u in resource_utils) / len(resource_utils) if resource_utils else 0.0

    def pct(values: list[float], q: float) -> float:
        if not values: return 0.0
        s = sorted(values); pos = (len(s)-1)*q; lo = int(math.floor(pos)); hi = int(math.ceil(pos))
        return s[lo] if lo == hi else s[lo] * (1-(pos-lo)) + s[hi] * (pos-lo)

    peer_delays = [float(sum(node_delays[i]) / max(len(node_delays[i]), 1)) for i in ids]
    return {
        'topology_edge_count': float(len(graph.edges)),
        'topology_hop_mean': float(sum(hops_list)/len(hops_list)) if hops_list else 0.0,
        'topology_hop_max': float(max(hops_list)) if hops_list else 0.0,
        'topology_path_latency_mean_ms': float(sum(path_lats)/len(path_lats)) if path_lats else 0.0,
        'topology_path_latency_p95_ms': float(pct(path_lats, 0.95)),
        'topology_max_link_utilization': float(max_u),
        'topology_overload_fraction': float(overload),
        'topology_avg_peer_delay_ms': peer_delays,
    }

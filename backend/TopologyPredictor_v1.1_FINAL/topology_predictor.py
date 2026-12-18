"""
Topology predictor/selector for the Model-1 -> Topology -> Model-2 pipeline.

This component does NOT modify Model 1. It consumes a complete Model-1 JSON result,
constructs the topology options that are meaningful for the predicted cluster, evaluates
those candidates concurrently, and returns the selected topology.

Design decisions implemented here:
  * n == 1: no topology exists/required; return topology='none'.
  * n == 2: the five named topologies collapse to the same simple two-node link.
             Return topology='point_to_point' and do not waste five simulations.
  * n >= 3: evaluate Ring, Star, Bus, Mesh, Hybrid.
  * For small n where different named topologies generate the same graph, equivalent
    graphs are simulated once and their result is shared across the aliases.
  * Heterogeneous clusters are handled explicitly: topology construction uses the
    actual nodes from Model 1; the strongest effective-capacity node is preferred for
    central roles, and node-ordering is deterministic.
  * The five candidates are evaluated concurrently with ProcessPoolExecutor by default.

The current topology simulator is a network-level suitability simulator. It uses Model-1
lam, burst_factor, payload_per_work_unit_kb, and per-node network bandwidth. It evaluates:
  - mean path latency
  - p95 path latency
  - resource-load imbalance
  - overload fraction
and derives a weighted topology cost. This deliberately lives outside Model 2; Model 2
will later be made topology-aware using the selected topology and the same Model-1 input.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping


TOPOLOGIES = ("ring", "star", "bus", "mesh", "hybrid")
# Stable canonical representatives for physically equivalent small-n graphs.
# This prevents selection from depending on dictionary/process completion order.
CANONICAL_TOPOLOGY_PRIORITY = {name: i for i, name in enumerate(TOPOLOGIES)}
SPECIAL_N1 = "none"
SPECIAL_N2 = "point_to_point"

# Reuse the current Model-2 objective weights as the closest existing system objective,
# but the last term is an overload penalty rather than Model-2's current request drop rate.
W_LAT = 1.0
W_P95 = 0.5
W_IMB = 2.0
W_OVERLOAD = 5.0

DEFAULT_FIXED_HOP_LATENCY_MS = 0.05


@dataclass(frozen=True)
class Node:
    node_id: str
    node_type_id: str
    model: str
    effective_capacity: float
    network_mbps: float
    ram_gb: float
    capacity: float

    @property
    def bw_bps(self) -> float:
        return max(self.network_mbps, 0.0) * 1_000_000.0


@dataclass(frozen=True)
class TopologyGraph:
    name: str
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    shared_resources: tuple[tuple[str, float], ...] = ()
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class TopologyResult:
    topology: str
    equivalent_topologies: tuple[str, ...]
    feasible: bool
    mean_path_latency_ms: float
    p95_path_latency_ms: float
    resource_load_imbalance: float
    max_resource_utilization: float
    overload_fraction: float
    topology_cost: float
    edge_count: int
    hop_count_mean: float
    notes: tuple[str, ...]


def _require_mapping(obj: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"{name} must be a JSON object/dict")
    return obj


def _as_float(value: Any, field: str, default: float | None = None) -> float:
    if value is None:
        if default is not None:
            return float(default)
        raise ValueError(f"Missing numeric field: {field}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field {field}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"Non-finite numeric field {field}: {value!r}")
    return out


def _canonical_node_order(nodes: list[Node]) -> list[Node]:
    # Strongest nodes first. Ties are broken by stable ID so the topology is reproducible.
    return sorted(
        nodes,
        key=lambda n: (-n.effective_capacity, -n.network_mbps, -n.ram_gb, n.node_id),
    )


def _extract_model1(model1_output: Mapping[str, Any]) -> tuple[list[Node], float, int, float, float, int]:
    predicted_cluster = _require_mapping(model1_output.get("predicted_cluster"), "predicted_cluster")
    lb = _require_mapping(model1_output.get("load_balancer_input"), "load_balancer_input")
    raw_nodes = predicted_cluster.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("Model-1 predicted_cluster.nodes must be a non-empty list")

    lam = _as_float(lb.get("lam"), "load_balancer_input.lam")
    ppu = _as_float(lb.get("payload_per_work_unit_kb"), "load_balancer_input.payload_per_work_unit_kb")
    is_bursty = int(lb.get("is_bursty", 0))
    burst_factor = _as_float(lb.get("burst_factor", 1.0), "load_balancer_input.burst_factor", 1.0)
    if not is_bursty:
        burst_factor = 1.0

    try:
        parallelism = int(_as_float(model1_output.get("predicted_workload", {}).get("parallelism", 1), "parallelism", 1))
    except AttributeError:
        parallelism = 1
    parallelism = max(1, parallelism)

    nodes: list[Node] = []
    for i, raw in enumerate(raw_nodes, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"predicted_cluster.nodes[{i-1}] must be an object")
        node_id = str(raw.get("node_id") or f"pi{i}")
        node_type_id = str(raw.get("node_type_id") or raw.get("model") or f"node_{i}")
        model = str(raw.get("model") or node_type_id)
        eff = _as_float(raw.get("effective_capacity", raw.get("mu")), f"nodes[{i}].effective_capacity")
        bw = _as_float(raw.get("network_mbps"), f"nodes[{i}].network_mbps")
        ram = _as_float(raw.get("ram_gb"), f"nodes[{i}].ram_gb", 0.0)
        cap = _as_float(raw.get("capacity"), f"nodes[{i}].capacity", 0.0)
        if eff <= 0 or bw <= 0:
            raise ValueError(f"Node {node_id} must have positive effective_capacity and network_mbps")
        nodes.append(Node(node_id, node_type_id, model, eff, bw, ram, cap))

    # Validate that n is coherent with the node list. We use the actual list length as truth.
    n_reported = int(_as_float(lb.get("n", len(nodes)), "load_balancer_input.n", len(nodes)))
    if n_reported != len(nodes):
        raise ValueError(
            f"Model-1 schema mismatch: load_balancer_input.n={n_reported}, "
            f"predicted_cluster.nodes={len(nodes)}"
        )
    return _canonical_node_order(nodes), lam, is_bursty, burst_factor, ppu, parallelism


def _edge(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _dedupe_edges(edges: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted({_edge(a, b) for a, b in edges if a != b}))


def _capacity_alternating_order(nodes: list[Node]) -> list[Node]:
    ordered = _canonical_node_order(nodes)
    out: list[Node] = []
    lo, hi = len(ordered) - 1, 0
    take_high = True
    while hi <= lo:
        if take_high:
            out.append(ordered[hi])
            hi += 1
        else:
            out.append(ordered[lo])
            lo -= 1
        take_high = not take_high
    return out


def _build_ring(nodes: list[Node]) -> TopologyGraph:
    # Alternate strong and weak nodes so heterogeneous capacity is spread around the ring.
    ids = [n.node_id for n in _capacity_alternating_order(nodes)]
    return TopologyGraph("ring", tuple(ids), _dedupe_edges((ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))))


def _build_star(nodes: list[Node]) -> TopologyGraph:
    ids = [n.node_id for n in nodes]
    center = ids[0]
    return TopologyGraph("star", tuple(ids), _dedupe_edges((center, x) for x in ids[1:]))


def _build_bus(nodes: list[Node]) -> TopologyGraph:
    # Put stronger nodes toward the bus center and weaker nodes toward the ends.
    ordered = _canonical_node_order(nodes)
    ids = [""] * len(ordered)
    positions = []
    mid_left = (len(ordered) - 1) // 2
    mid_right = len(ordered) // 2
    positions.append(mid_left)
    if mid_right != mid_left:
        positions.append(mid_right)
    step = 1
    while len(positions) < len(ordered):
        for pos in (mid_left - step, mid_right + step):
            if 0 <= pos < len(ordered) and pos not in positions:
                positions.append(pos)
                if len(positions) == len(ordered):
                    break
        step += 1
    for node, pos in zip(ordered, positions):
        ids[pos] = node.node_id
    # Logical bus is represented by a backbone edge between consecutive nodes and a
    # shared bus resource. The shared resource is what captures the bus bottleneck.
    shared_bw = min(n.network_mbps for n in nodes)
    return TopologyGraph(
        "bus",
        tuple(ids),
        _dedupe_edges((ids[i], ids[i + 1]) for i in range(len(ids) - 1)),
        shared_resources=(("bus_backbone", shared_bw),),
    )


def _build_mesh(nodes: list[Node]) -> TopologyGraph:
    ids = [n.node_id for n in nodes]
    return TopologyGraph("mesh", tuple(ids), _dedupe_edges((a, b) for i, a in enumerate(ids) for b in ids[i + 1:]))


def _build_hybrid(nodes: list[Node]) -> TopologyGraph:
    """Deterministic grouped-star + ring-backbone hybrid.

    Nodes are split into 2 or more groups. Each group is a local star centered on its
    strongest node. Group centers are connected in a ring. This yields a reproducible
    scalable hybrid instead of an underspecified "hybrid" label.
    """
    ids = [n.node_id for n in nodes]
    if len(ids) < 4:
        # For n=3 there are only two non-isomorphic simple connected graphs; this hybrid
        # intentionally aliases the mesh (triangle) so we don't invent a third structure.
        return TopologyGraph("hybrid", tuple(ids), _build_mesh(nodes).edges, aliases=("mesh",))

    group_count = max(2, min(len(ids) // 2, int(round(math.sqrt(len(ids))))))
    groups: list[list[Node]] = [[] for _ in range(group_count)]
    # Round-robin assignment gives balanced group sizes while preserving the strength order.
    for i, node in enumerate(nodes):
        groups[i % group_count].append(node)

    edges: list[tuple[str, str]] = []
    centers: list[str] = []
    for group in groups:
        group = sorted(group, key=lambda n: (-n.effective_capacity, -n.network_mbps, n.node_id))
        center = group[0].node_id
        centers.append(center)
        edges.extend((center, leaf.node_id) for leaf in group[1:])
    if len(centers) > 2:
        edges.extend((centers[i], centers[(i + 1) % len(centers)]) for i in range(len(centers)))
    elif len(centers) == 2:
        edges.append((centers[0], centers[1]))
    return TopologyGraph("hybrid", tuple(ids), _dedupe_edges(edges))


def build_topology_graphs(nodes: list[Node]) -> dict[str, TopologyGraph]:
    n = len(nodes)
    if n < 3:
        return {}
    builders = {
        "ring": _build_ring,
        "star": _build_star,
        "bus": _build_bus,
        "mesh": _build_mesh,
        "hybrid": _build_hybrid,
    }
    return {name: builders[name](nodes) for name in TOPOLOGIES}


def _graph_adjacency(graph: TopologyGraph) -> dict[str, list[str]]:
    adj = {n: [] for n in graph.nodes}
    for a, b in graph.edges:
        adj[a].append(b)
        adj[b].append(a)
    return adj


def _shortest_path(adj: dict[str, list[str]], source: str, target: str) -> list[str]:
    if source == target:
        return [source]
    queue = [source]
    parent: dict[str, str | None] = {source: None}
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if v in parent:
                continue
            parent[v] = u
            if v == target:
                path = [v]
                cur = v
                while parent[cur] is not None:
                    cur = parent[cur]  # type: ignore[assignment]
                    path.append(cur)
                return list(reversed(path))
            queue.append(v)
    raise RuntimeError(f"No path from {source} to {target}")


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return math.inf
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def _simulate_one(args: tuple[TopologyGraph, tuple[Node, ...], float, int, float, float, int, float]) -> TopologyResult:
    graph, nodes_tuple, lam, is_bursty, burst_factor, ppu_kb, parallelism, fixed_hop_ms = args
    nodes = list(nodes_tuple)
    node_by_id = {n.node_id: n for n in nodes}
    adj = _graph_adjacency(graph)
    ids = list(graph.nodes)
    n = len(ids)

    # Equal pairwise traffic is a deliberately topology-neutral stress model. The goal is
    # to isolate network-structure effects from a particular load-balancer policy.
    pair_count = n * (n - 1) // 2
    mean_bps = max(lam, 0.0) * max(ppu_kb, 0.0) * 1024.0 * 8.0
    peak_bps = mean_bps * (burst_factor if is_bursty else 1.0)
    if parallelism > 1:
        # Parallel operations may require more inter-node communication; this is a mild,
        # bounded multiplier and is intentionally configurable by changing the coefficient here.
        peak_bps *= min(2.0, 1.0 + 0.10 * (parallelism - 1))

    link_load: dict[tuple[str, str], float] = {e: 0.0 for e in graph.edges}
    shared_load: dict[str, float] = {name: 0.0 for name, _ in graph.shared_resources}
    path_latencies_ms: list[float] = []
    hop_counts: list[int] = []

    pair_rate_bps = peak_bps / max(pair_count, 1)
    for i, src in enumerate(ids):
        for dst in ids[i + 1:]:
            path = _shortest_path(adj, src, dst)
            hops = max(0, len(path) - 1)
            hop_counts.append(hops)
            serial_ms = 0.0
            used_edges = []
            for a, b in zip(path, path[1:]):
                e = _edge(a, b)
                used_edges.append(e)
                link_load[e] += pair_rate_bps
                bw_bps = max(min(node_by_id[a].bw_bps, node_by_id[b].bw_bps), 1.0)
                serial_ms += (max(ppu_kb, 0.0) * 1024.0 * 8.0 / bw_bps) * 1000.0
            for resource_name in shared_load:
                if graph.name == "bus":
                    # One shared bus traversal per communicating pair, independent of hop count.
                    shared_load[resource_name] += pair_rate_bps
            path_latencies_ms.append(serial_ms + hops * fixed_hop_ms)

    # Add a bus shared resource utilization constraint.
    resource_utils: list[float] = []
    for e, load in link_load.items():
        a, b = e
        capacity_bps = max(min(node_by_id[a].bw_bps, node_by_id[b].bw_bps), 1.0)
        resource_utils.append(load / capacity_bps)
    for resource_name, bw_mbps in graph.shared_resources:
        capacity_bps = max(float(bw_mbps) * 1_000_000.0, 1.0)
        resource_utils.append(shared_load[resource_name] / capacity_bps)

    # Node NIC utilization is another shared resource in every topology.
    for node in nodes:
        incident_load = 0.0
        for e, load in link_load.items():
            if node.node_id in e:
                incident_load += load
        resource_utils.append(incident_load / max(node.bw_bps, 1.0))

    if resource_utils:
        mean_u = sum(resource_utils) / len(resource_utils)
        imbalance = math.sqrt(sum((u - mean_u) ** 2 for u in resource_utils) / len(resource_utils))
        max_u = max(resource_utils)
        overload_fraction = sum(max(0.0, u - 1.0) for u in resource_utils) / len(resource_utils)
    else:
        imbalance = 0.0
        max_u = 0.0
        overload_fraction = 0.0

    feasible = max_u < 1.0
    mean_lat = sum(path_latencies_ms) / len(path_latencies_ms) if path_latencies_ms else 0.0
    p95 = _percentile(path_latencies_ms, 0.95)
    mean_hops = sum(hop_counts) / len(hop_counts) if hop_counts else 0.0

    # Same weight pattern as current Model-2 cost, with overload replacing request-drop rate.
    cost = W_LAT * mean_lat + W_P95 * p95 + W_IMB * imbalance + W_OVERLOAD * overload_fraction
    if not feasible:
        cost = math.inf

    notes: list[str] = []
    if graph.name == "bus":
        notes.append("shared bus backbone modeled as a common bandwidth bottleneck")
    if graph.name == "star":
        notes.append("highest-capacity Pi selected as star center")
    if graph.name == "hybrid":
        notes.append("hybrid = grouped local stars with a ring-connected center backbone")

    return TopologyResult(
        topology=graph.name,
        equivalent_topologies=tuple(sorted({graph.name, *graph.aliases})),
        feasible=feasible,
        mean_path_latency_ms=float(mean_lat),
        p95_path_latency_ms=float(p95),
        resource_load_imbalance=float(imbalance),
        max_resource_utilization=float(max_u),
        overload_fraction=float(overload_fraction),
        topology_cost=float(cost),
        edge_count=len(graph.edges),
        hop_count_mean=float(mean_hops),
        notes=tuple(notes),
    )


def _deduplicate_graphs(graphs: dict[str, TopologyGraph]) -> list[tuple[TopologyGraph, tuple[str, ...]]]:
    groups: dict[tuple[tuple[tuple[str, str], ...], tuple[tuple[str, float], ...]], list[str]] = {}
    for name, graph in graphs.items():
        key = (tuple(sorted(graph.edges)), tuple(sorted(graph.shared_resources)))
        groups.setdefault(key, []).append(name)
    out: list[tuple[TopologyGraph, tuple[str, ...]]] = []
    for names in groups.values():
        representative = graphs[names[0]]
        out.append((representative, tuple(sorted(names))))
    return out


def _result_to_dict(r: TopologyResult) -> dict[str, Any]:
    return {
        "topology": r.topology,
        "equivalent_topologies": list(r.equivalent_topologies),
        "simulated": True,
        "feasible": r.feasible,
        "mean_path_latency_ms": r.mean_path_latency_ms,
        "p95_path_latency_ms": r.p95_path_latency_ms,
        "resource_load_imbalance": r.resource_load_imbalance,
        "max_resource_utilization": r.max_resource_utilization,
        "overload_fraction": r.overload_fraction,
        "topology_cost": r.topology_cost,
        "edge_count": r.edge_count,
        "hop_count_mean": r.hop_count_mean,
        "notes": list(r.notes),
    }


class TopologyPredictor:
    """Runtime topology analyzer/selector for complete Model-1 output."""

    def __init__(self, max_workers: int = 5, parallel: bool = True, executor: str = "process") -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if executor not in {"process", "thread"}:
            raise ValueError("executor must be 'process' or 'thread'")
        self.max_workers = max_workers
        self.parallel = parallel
        self.executor = executor

    def predict(self, model1_output: Mapping[str, Any]) -> dict[str, Any]:
        nodes, lam, is_bursty, burst_factor, ppu_kb, parallelism = _extract_model1(model1_output)
        n = len(nodes)

        base = {
            "input_validation": {
                "valid": True,
                "n": n,
                "node_count_matches_n": True,
                "topology_required": n >= 2,
            },
            "model1_reference": {
                "lam": lam,
                "is_bursty": is_bursty,
                "burst_factor": burst_factor,
                "payload_per_work_unit_kb": ppu_kb,
                "parallelism": parallelism,
            },
            "nodes": [
                {
                    "node_id": x.node_id,
                    "node_type_id": x.node_type_id,
                    "model": x.model,
                    "effective_capacity": x.effective_capacity,
                    "network_mbps": x.network_mbps,
                    "ram_gb": x.ram_gb,
                    "capacity": x.capacity,
                }
                for x in nodes
            ],
        }

        if n == 1:
            return {
                **base,
                "topology_required": False,
                "selected_topology": SPECIAL_N1,
                "selection_method": "single_node_special_case",
                "candidate_results": [],
                "topology_graph": {"nodes": [nodes[0].node_id], "edges": []},
                "explanation": "Only one Pi is present; no inter-Pi topology is required.",
            }

        if n == 2:
            ids = [x.node_id for x in nodes]
            # There is one physically meaningful two-node graph. Keep a single normalized
            # candidate entry so downstream Model 2 code sees one stable schema. The five
            # named labels are recorded only as equivalence metadata.
            point_to_point_result = {
                "topology": SPECIAL_N2,
                "equivalent_topologies": list(TOPOLOGIES),
                "feasible": True,
                "simulated": False,
                "topology_cost": 0.0,
                "mean_path_latency_ms": 0.0,
                "p95_path_latency_ms": 0.0,
                "resource_load_imbalance": 0.0,
                "max_resource_utilization": 0.0,
                "overload_fraction": 0.0,
                "edge_count": 1,
                "hop_count_mean": 1.0,
                "notes": ["Two-node topology is represented canonically as point_to_point."],
            }
            return {
                **base,
                "topology_required": True,
                "selected_topology": SPECIAL_N2,
                "selection_method": "two_node_special_case",
                "candidate_results": [point_to_point_result],
                "candidate_simulation_count": 0,
                "candidate_label_count": 1,
                "equivalent_named_topologies": list(TOPOLOGIES),
                "topology_graph": {"nodes": ids, "edges": [[ids[0], ids[1]]]},
                "simulation_assumptions": {
                    "topology_equivalence": "all five named families collapse to one simple two-node connection",
                },
                "explanation": (
                    "With two Pis, the five named simple topologies do not create distinct "
                    "simple graphs, so a dedicated point_to_point case is used."
                ),
            }

        graphs = build_topology_graphs(nodes)
        groups = _deduplicate_graphs(graphs)
        tasks = []
        for graph, aliases in groups:
            graph_with_aliases = TopologyGraph(
                graph.name, graph.nodes, graph.edges, graph.shared_resources, aliases=aliases,
            )
            tasks.append((
                graph_with_aliases,
                tuple(nodes),
                lam,
                is_bursty,
                burst_factor,
                ppu_kb,
                parallelism,
                DEFAULT_FIXED_HOP_LATENCY_MS,
            ))

        results: list[TopologyResult] = []
        if self.parallel and len(tasks) > 1:
            executor_cls = ProcessPoolExecutor if self.executor == "process" else ThreadPoolExecutor
            with executor_cls(max_workers=min(self.max_workers, len(tasks))) as ex:
                future_map = {ex.submit(_simulate_one, task): task[0].name for task in tasks}
                for fut in as_completed(future_map):
                    results.append(fut.result())
        else:
            results = [_simulate_one(task) for task in tasks]

        # First choose among unique physical graph groups, not among aliases. For n=3,
        # for example, star==bus and ring==mesh==hybrid under our definitions. Picking a
        # canonical representative prevents an arbitrary alias from winning a tie.
        physical_candidates: list[dict[str, Any]] = []
        graph_by_canonical: dict[str, TopologyGraph] = {}
        for r in results:
            item = _result_to_dict(r)
            aliases = list(r.equivalent_topologies or (r.topology,))
            canonical = min(aliases, key=lambda name: CANONICAL_TOPOLOGY_PRIORITY.get(name, 999))
            item["canonical_topology"] = canonical
            item["topology"] = canonical
            item["equivalent_topologies"] = aliases
            physical_candidates.append(item)
            graph_by_canonical[canonical] = graphs[canonical]

        physical_candidates.sort(
            key=lambda x: (
                math.inf if not math.isfinite(x["topology_cost"]) else x["topology_cost"],
                CANONICAL_TOPOLOGY_PRIORITY.get(x["canonical_topology"], 999),
            )
        )

        feasible = [x for x in physical_candidates if x["feasible"] and math.isfinite(x["topology_cost"])]
        if not feasible:
            selected = None
            status = "no_feasible_topology"
        else:
            selected = feasible[0]
            status = "selected"

        selected_name = selected["canonical_topology"] if selected else None
        selected_graph = graph_by_canonical.get(selected_name) if selected_name else None

        # Expand aliases only for reporting. The physical selection above is authoritative.
        expanded: list[dict[str, Any]] = []
        for item in physical_candidates:
            for name in item["equivalent_topologies"]:
                alias_item = dict(item)
                alias_item["topology"] = name
                alias_item["canonical_topology"] = item["canonical_topology"]
                alias_item["equivalent_topologies"] = item["equivalent_topologies"]
                alias_item["is_alias"] = name != item["canonical_topology"]
                expanded.append(alias_item)
        expanded.sort(
            key=lambda x: (
                math.inf if not math.isfinite(x["topology_cost"]) else x["topology_cost"],
                CANONICAL_TOPOLOGY_PRIORITY.get(x["topology"], 999),
            )
        )
        topology_graph = {
            "nodes": [n.node_id for n in nodes],
            "edges": [list(e) for e in (selected_graph.edges if selected_graph else ())],
            "shared_resources": [
                {"name": name, "bandwidth_mbps": bw} for name, bw in (selected_graph.shared_resources if selected_graph else ())
            ],
        }

        return {
            **base,
            "topology_required": True,
            "selection_method": "parallel_topology_simulation_and_min_cost_selection",
            "simulation_assumptions": {
                "traffic_model": "equal_pairwise_inter_node_traffic",
                "burst_scaling_uses_burst_factor": True,
                "network_payload_basis": "lam * payload_per_work_unit_kb",
                "fixed_hop_latency_ms": DEFAULT_FIXED_HOP_LATENCY_MS,
                "objective_weights": {
                    "mean_path_latency_ms": W_LAT,
                    "p95_path_latency_ms": W_P95,
                    "resource_load_imbalance": W_IMB,
                    "overload_fraction": W_OVERLOAD,
                },
                "small_n_equivalent_graphs_deduplicated": True,
                "hybrid_definition": "grouped local stars with a ring-connected center backbone",
            },
            "candidate_results": expanded,
            "candidate_simulation_count": len(groups),
            "candidate_physical_graph_count": len(groups),
            "candidate_label_count": len(TOPOLOGIES),
            "selected_topology_canonical": selected_name,
            "selection_status": status,
            "selected_topology": selected_name,
            "selection_status": status,
            "topology_graph": topology_graph,
            "explanation": (
                "All structurally distinct topology candidates were evaluated concurrently "
                "for this exact Model-1 output; the feasible candidate with the lowest topology cost was selected."
            ) if selected else "No topology candidate satisfied the network feasibility constraint.",
        }


__all__ = [
    "TopologyPredictor",
    "TopologyGraph",
    "TopologyResult",
    "build_topology_graphs",
    "TOPOLOGIES",
]

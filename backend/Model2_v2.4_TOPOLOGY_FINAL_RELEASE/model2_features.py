"""Shared Model-2 situation normalization, topology handling, and feature encoding."""
from __future__ import annotations
import json
import math
import numpy as np
from topology_network import ALL_TOPOLOGIES, TOPOLOGIES, SPECIAL_N1, SPECIAL_N2, topology_metrics

MAX_NODES = 20
QUEUE_BUDGET_FRACTION = 0.05
REQUEST_FOOTPRINT_KB = 200.0

BASE_FEATURES = [
    'cluster_mode', 'n', 'lam', 'is_bursty', 'burst_factor', 'payload_per_work_unit_kb',
    'target_effective_utilization', 'total_mu', 'total_effective_capacity',
    'total_queue_capacity', 'total_bandwidth_mbps',
    'topology_edge_count', 'topology_hop_mean', 'topology_hop_max',
    'topology_path_latency_mean_ms', 'topology_path_latency_p95_ms',
    'topology_max_link_utilization', 'topology_overload_fraction',
]
TOPOLOGY_ONE_HOT = [f'topology_{x}' for x in ALL_TOPOLOGIES]
STAT_FEATURES = []
for name in ['mu', 'effective_capacity', 'transfer_time', 'queue_capacity', 'bandwidth_mbps', 'ram_mb']:
    for stat in ['mean', 'std', 'min', 'max']:
        STAT_FEATURES.append(f'{name}_{stat}')
NODE_FIELDS = ['mu', 'effective_capacity', 'transfer_time', 'queue_capacity', 'bandwidth_mbps', 'ram_mb', 'topology_comm_delay_ms']
NODE_FEATURES = [f'node{i}_{field}' for i in range(1, MAX_NODES + 1) for field in NODE_FIELDS]
SITUATION_FEATURES = BASE_FEATURES + TOPOLOGY_ONE_HOT + STAT_FEATURES + NODE_FEATURES


def node_capacity(ram_mb: float) -> int:
    return max(2, int(float(ram_mb) * 1024 * QUEUE_BUDGET_FRACTION / REQUEST_FOOTPRINT_KB))


def transfer_time(payload_per_work_unit_kb: float, bandwidth_mbps: float) -> float:
    return (float(payload_per_work_unit_kb) * 8.0) / (float(bandwidth_mbps) * 1000.0)


def effective_capacity(mu: float, transfer_s: float) -> float:
    return min(float(mu), 1.0 / float(transfer_s)) if transfer_s > 0 else float(mu)


def enrich_node(node: dict, payload_per_work_unit_kb: float) -> dict:
    out = dict(node)
    if 'ram_mb' not in out and 'ram_gb' in out:
        out['ram_mb'] = float(out['ram_gb']) * 1024.0
    out['capacity'] = int(out.get('capacity') or node_capacity(out['ram_mb']))
    if 'bandwidth_mbps' not in out and 'network_mbps' in out:
        out['bandwidth_mbps'] = float(out['network_mbps'])
    out['transfer_time'] = float(out.get('transfer_time') or transfer_time(payload_per_work_unit_kb, out['bandwidth_mbps']))
    out['effective_capacity'] = float(out.get('effective_capacity') or effective_capacity(out['mu'], out['transfer_time']))
    return out


def canonicalize_cluster(nodes: list[dict]) -> list[dict]:
    return sorted(nodes, key=lambda x: (
        -float(x.get('effective_capacity', 0)),
        -float(x.get('mu', 0)),
        float(x.get('transfer_time', math.inf)),
        -float(x.get('capacity', 0)),
        -float(x.get('bandwidth_mbps', 0)),
        -float(x.get('ram_mb', 0)),
        str(x.get('node_type_id', '')),
    ))


def resolve_topology(topology: str | None, n: int) -> str:
    if n == 1:
        if topology in (None, '', SPECIAL_N1):
            return SPECIAL_N1
        raise ValueError("n=1 does not have an inter-Pi topology; use topology='none'")
    if n == 2:
        if topology in (None, '', SPECIAL_N2):
            return SPECIAL_N2
        raise ValueError("n=2 uses the canonical topology='point_to_point'")
    if topology is None or topology == '':
        raise ValueError(f'n={n} requires topology: {TOPOLOGIES}')
    topology = str(topology)
    if topology not in TOPOLOGIES:
        raise ValueError(f'Invalid topology {topology!r} for n={n}; expected one of {TOPOLOGIES}')
    return topology


def normalize_cluster_input(cluster) -> list[dict]:
    """Accept Model-1 load_balancer_input, a list of node dicts, or legacy homogeneous scalars."""
    if isinstance(cluster, dict):
        if 'nodes' in cluster:
            return canonicalize_cluster([dict(x) for x in cluster['nodes']])
        if 'cluster_nodes' in cluster:
            return canonicalize_cluster([dict(x) for x in cluster['cluster_nodes']])
        if 'mu' in cluster and isinstance(cluster['mu'], (list, tuple, np.ndarray)):
            mus = list(cluster['mu'])
            tts = list(cluster.get('transfer_time', [0.0] * len(mus)))
            caps = list(cluster.get('capacity', [2] * len(mus)))
            bws = list(cluster.get('bandwidth_mbps', [None] * len(mus)))
            rams = list(cluster.get('ram_mb', [None] * len(mus)))
            out = []
            for i, mu in enumerate(mus):
                out.append({
                    'node_type_id': f'input_node_{i+1}', 'mu': float(mu), 'transfer_time': float(tts[i]),
                    'capacity': int(caps[i]), 'bandwidth_mbps': float(bws[i] if bws[i] is not None else 0.0),
                    'ram_mb': float(rams[i] if rams[i] is not None else 0.0),
                    'effective_capacity': effective_capacity(float(mu), float(tts[i])),
                })
            return canonicalize_cluster(out)
    if isinstance(cluster, (list, tuple)):
        return canonicalize_cluster([dict(x) for x in cluster])
    raise TypeError('cluster must be a node list or a Model-1 load_balancer_input mapping')


def situation_feature_dict(nodes: list[dict], lam: float, payload_per_work_unit_kb: float, is_bursty: int, burst_factor: float = 1.0, topology: str | None = None, parallelism: int = 1) -> dict:
    nodes = canonicalize_cluster(nodes)
    topology = resolve_topology(topology, len(nodes))
    mu = np.asarray([float(x['mu']) for x in nodes], dtype=float)
    eff = np.asarray([float(x['effective_capacity']) for x in nodes], dtype=float)
    tt = np.asarray([float(x['transfer_time']) for x in nodes], dtype=float)
    cap = np.asarray([float(x['capacity']) for x in nodes], dtype=float)
    bw = np.asarray([float(x.get('bandwidth_mbps', 0.0)) for x in nodes], dtype=float)
    ram = np.asarray([float(x.get('ram_mb', 0.0)) for x in nodes], dtype=float)
    total_eff = float(eff.sum())
    signatures = {
        (round(float(x['mu']), 9), round(float(x['effective_capacity']), 9),
         round(float(x['transfer_time']), 12), int(x['capacity']),
         round(float(x.get('bandwidth_mbps', 0.0)), 6), round(float(x.get('ram_mb', 0.0)), 3))
        for x in nodes
    }
    topo = topology_metrics(nodes, topology, float(payload_per_work_unit_kb), float(lam), int(is_bursty), float(burst_factor if is_bursty else 1.0), int(parallelism))
    d = {
        'cluster_mode': int(len(signatures) > 1), 'n': len(nodes), 'lam': float(lam), 'is_bursty': int(is_bursty),
        'burst_factor': float(burst_factor if is_bursty else 1.0), 'payload_per_work_unit_kb': float(payload_per_work_unit_kb),
        'target_effective_utilization': float(lam / total_eff) if total_eff > 0 else float('inf'),
        'total_mu': float(mu.sum()), 'total_effective_capacity': total_eff,
        'total_queue_capacity': float(cap.sum()), 'total_bandwidth_mbps': float(bw.sum()),
        'topology_edge_count': float(topo['topology_edge_count']), 'topology_hop_mean': float(topo['topology_hop_mean']),
        'topology_hop_max': float(topo['topology_hop_max']), 'topology_path_latency_mean_ms': float(topo['topology_path_latency_mean_ms']),
        'topology_path_latency_p95_ms': float(topo['topology_path_latency_p95_ms']),
        'topology_max_link_utilization': float(topo['topology_max_link_utilization']),
        'topology_overload_fraction': float(topo['topology_overload_fraction']),
    }
    for x in ALL_TOPOLOGIES:
        d[f'topology_{x}'] = int(topology == x)
    for name, arr in [('mu', mu), ('effective_capacity', eff), ('transfer_time', tt), ('queue_capacity', cap), ('bandwidth_mbps', bw), ('ram_mb', ram)]:
        d[f'{name}_mean'] = float(arr.mean()); d[f'{name}_std'] = float(arr.std()); d[f'{name}_min'] = float(arr.min()); d[f'{name}_max'] = float(arr.max())
    delays = topo['topology_avg_peer_delay_ms']
    for i in range(MAX_NODES):
        vals = {k: 0.0 for k in NODE_FIELDS}
        if i < len(nodes):
            n = nodes[i]
            vals = {'mu': float(n['mu']), 'effective_capacity': float(n['effective_capacity']), 'transfer_time': float(n['transfer_time']),
                    'queue_capacity': float(n['capacity']), 'bandwidth_mbps': float(n.get('bandwidth_mbps', 0.0)),
                    'ram_mb': float(n.get('ram_mb', 0.0)), 'topology_comm_delay_ms': float(delays[i])}
        for k, v in vals.items(): d[f'node{i+1}_{k}'] = float(v)
    d['cluster_nodes_json'] = json.dumps(nodes, separators=(',', ':'))
    d['topology'] = topology
    return d

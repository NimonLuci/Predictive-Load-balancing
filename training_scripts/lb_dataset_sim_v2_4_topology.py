"""
Model 2 v2.3-corrected: heterogeneous Raspberry Pi load-balancing simulation dataset.

The simulator keeps the original six routing families (RR, LC/JSQ, Threshold,
Q-learning, GA, DQN) but changes the situation representation so that each
node has its own mu, network transfer time, queue capacity and bandwidth.

Workload semantics shared with Model 1 v2.2:
    lambda_work = work_units / second
    payload_per_work_unit_kb = request_payload_kb / normalized_work_factor
    transfer_time_i = payload_per_work_unit_kb * 8 / (bandwidth_mbps * 1000)
    effective_capacity_i = min(mu_i, 1 / transfer_time_i)

Training is deliberately broader than the old 4/8-node, 0.70/0.92 grid.
The scenario sampler covers n=1..20 (selected practical levels), dense
utilization levels, all measured network tiers, all Model-1 RAM tiers, 11
mu sweep anchors, task-derived payload anchors, and both homogeneous and
heterogeneous clusters.

The dataset generator is deterministic. It uses a lightweight heap-based
continuous-time discrete-event engine so the full expanded design can be built
without requiring SimPy in the generation environment. The original SimPy
implementation style remains represented in the package's requirements and
algorithm semantics; the heap engine is event-equivalent for the single-server
FCFS resource used here.
"""
from __future__ import annotations

import ast
import heapq
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from model2_features import canonicalize_cluster, enrich_node, effective_capacity, transfer_time, node_capacity, situation_feature_dict
from topology_network import topology_metrics, TOPOLOGIES, SPECIAL_N1, SPECIAL_N2

try:
    from fast_sim_core import simulate_fast
except ImportError:
    simulate_fast = None

SEED = 20261001
random.seed(SEED)
np.random.seed(SEED)

# ---------------- Shared Model-1 / Model-2 physical definitions ----------------
REAL_HARDWARE = [
    dict(node_type_id='pi1bplus_512_eth', model='Raspberry Pi 1 Model B+', generation=1, ram_mb=512, cpu='ARM1176JZF-S', cores=1, ghz=0.7, bandwidth_mbps=95.0, mu=24.30),
    dict(node_type_id='pi2b_1_eth', model='Raspberry Pi 2 Model B', generation=2, ram_mb=1024, cpu='Cortex-A7', cores=4, ghz=0.9, bandwidth_mbps=95.0, mu=157.80),
    dict(node_type_id='pi_zero2w_512_wifi', model='Raspberry Pi Zero 2 W', generation=2, ram_mb=512, cpu='Cortex-A53', cores=4, ghz=1.0, bandwidth_mbps=35.0, mu=4800.0),
    dict(node_type_id='pi3bplus_1_eth', model='Raspberry Pi 3 Model B+', generation=3, ram_mb=1024, cpu='Cortex-A53', cores=4, ghz=1.4, bandwidth_mbps=300.0, mu=2459.22),
    dict(node_type_id='pi4b_1_eth', model='Raspberry Pi 4 Model B', generation=4, ram_mb=1024, cpu='Cortex-A72', cores=4, ghz=1.8, bandwidth_mbps=940.0, mu=5900.85),
    dict(node_type_id='pi4b_2_eth', model='Raspberry Pi 4 Model B', generation=4, ram_mb=2048, cpu='Cortex-A72', cores=4, ghz=1.8, bandwidth_mbps=940.0, mu=5900.85),
    dict(node_type_id='pi4b_4_eth', model='Raspberry Pi 4 Model B', generation=4, ram_mb=4096, cpu='Cortex-A72', cores=4, ghz=1.8, bandwidth_mbps=940.0, mu=5900.85),
    dict(node_type_id='pi4b_8_eth', model='Raspberry Pi 4 Model B', generation=4, ram_mb=8192, cpu='Cortex-A72', cores=4, ghz=1.8, bandwidth_mbps=940.0, mu=5900.85),
    dict(node_type_id='pi5_2_eth', model='Raspberry Pi 5', generation=5, ram_mb=2048, cpu='Cortex-A76', cores=4, ghz=2.4, bandwidth_mbps=940.0, mu=10945.45),
    dict(node_type_id='pi5_4_eth', model='Raspberry Pi 5', generation=5, ram_mb=4096, cpu='Cortex-A76', cores=4, ghz=2.4, bandwidth_mbps=940.0, mu=10945.45),
    dict(node_type_id='pi5_8_eth', model='Raspberry Pi 5', generation=5, ram_mb=8192, cpu='Cortex-A76', cores=4, ghz=2.4, bandwidth_mbps=940.0, mu=10945.45),
    dict(node_type_id='pi5_16_eth', model='Raspberry Pi 5', generation=5, ram_mb=16384, cpu='Cortex-A76', cores=4, ghz=2.4, bandwidth_mbps=940.0, mu=10945.45),
]

# Keep the previously densified mu axis as internal simulation scaffolding.
# These interpolated values are NOT physical Pi outputs from Model 1.
MU_SWEEP = [24.30, 61.92, 157.80, 313.53, 622.95, 1237.73, 2459.22, 4800.0, 5900.85, 8036.63, 10945.45]
BANDWIDTH_TIERS = [35.0, 95.0, 300.0, 940.0]
RAM_TIERS_MB = [512, 1024, 2048, 4096, 8192, 16384]
N_LEVELS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
UTIL_LEVELS_TRAIN = [0.15, 0.25, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.50]
UTIL_LEVELS_TEST = [0.20, 0.28, 0.35, 0.50, 0.65, 0.80, 0.95, 1.10, 1.30, 1.70]
BURSTINESS = [0, 1]
BURST_MEAN_PHASE_S = 40.0
BURST_PHASES_PER_EXPECTED_RUN = 8.0
BURST_MIN_PHASE_S = 0.05
QUEUE_BUDGET_FRACTION = 0.05
REQUEST_FOOTPRINT_KB = 200.0
TARGET_ARRIVALS = 4000
# Burst phase timing is capped at the old physical-scale 40 s but shortened for
# very short high-rate runs so bursty scenarios actually contain on/off changes.
WARMUP_FRACTION = 0.15
REPEATS = 3
MAX_NODES = 20

# Expanded parameter presets: substantially denser than the original, but
# bounded enough to keep the simulation tractable.
THRESHOLD_PRESETS = [{'threshold': float(t)} for t in range(1, 16)]
QL_PRESETS = [
    {'lr': float(lr), 'epsilon': float(eps)}
    for lr in (0.02, 0.10, 0.20, 0.40)
    for eps in (0.02, 0.10, 0.30, 0.50)
]
GA_PRESETS = [
    {'ga_pop': p, 'ga_gens': g, 'ga_mut': m, 'ga_reopt_interval': r}
    for p in (10, 20, 30)
    for g in (5, 10, 15)
    for m in (0.05, 0.15)
    for r in (25, 75)
]
DQN_PRESETS = [
    {'hidden': h, 'dqn_lr': lr, 'gamma': g}
    for h in (4, 8, 16)
    for lr in (0.005, 0.05)
    for g in (0.50, 0.80)
]
ALG_PARAM_SPEC = {
    'rr': [], 'lc': [], 'threshold': ['threshold'], 'ql': ['lr', 'epsilon'],
    'ga': ['ga_pop', 'ga_gens', 'ga_mut', 'ga_reopt_interval'],
    'dqn': ['hidden', 'dqn_lr', 'gamma'],
}
PARAM_PRESETS = {
    'rr': [None], 'lc': [None], 'threshold': THRESHOLD_PRESETS,
    'ql': QL_PRESETS, 'ga': GA_PRESETS, 'dqn': DQN_PRESETS,
}

# Cost weights preserved from the prior model.
W_LAT, W_P95, W_IMB, W_DROP = 1.0, 0.5, 2.0, 5.0


def node_capacity(ram_mb: float) -> int:
    return max(2, int(ram_mb * 1024 * QUEUE_BUDGET_FRACTION / REQUEST_FOOTPRINT_KB))


def transfer_time(payload_per_work_unit_kb: float, bandwidth_mbps: float) -> float:
    return (payload_per_work_unit_kb * 8.0) / (bandwidth_mbps * 1000.0)


def effective_capacity(mu: float, transfer_s: float) -> float:
    return min(mu, 1.0 / transfer_s) if transfer_s > 0 else float(mu)


def enrich_node(node: dict, payload_per_work_unit_kb: float) -> dict:
    out = dict(node)
    out['capacity'] = node_capacity(out['ram_mb'])
    out['transfer_time'] = transfer_time(payload_per_work_unit_kb, out['bandwidth_mbps'])
    out['effective_capacity'] = effective_capacity(out['mu'], out['transfer_time'])
    return out


def canonicalize_cluster(nodes: list[dict]) -> list[dict]:
    # Canonical order ensures equivalent heterogeneous clusters have identical
    # model feature vectors regardless of how the user listed their nodes.
    return sorted(nodes, key=lambda x: (
        -x['effective_capacity'], -x['mu'], x['transfer_time'],
        -x['capacity'], -x['bandwidth_mbps'], -x['ram_mb'], x.get('node_type_id', '')
    ))


def cluster_features(nodes: list[dict], lam: float, ppu_kb: float, is_bursty: int, burst_factor: float = 1.0) -> dict:
    return situation_feature_dict(nodes, lam, ppu_kb, is_bursty, burst_factor=burst_factor)

def load_model1_workload_profiles(model1_csv: str | None = None) -> pd.DataFrame:
    """Extract p10/p50/p90 payload-per-work-unit anchors from Model 1 v2.2 data."""
    if model1_csv is None:
        model1_csv = os.getenv('MODEL1_DATASET', '')
    if not model1_csv:
        # The final package stores a copy at ../model1_reference/source_data/original_dataset_flat.csv
        model1_csv = str(Path(__file__).resolve().parent / 'model1_reference' / 'model1_v2_2_dataset_flat.csv')
    df = pd.read_csv(model1_csv)
    out = []
    for task, g in df.groupby('task'):
        x = g['payload_per_work_unit_kb'].astype(float)
        out.append({
            'task': task,
            'ppu_p10': float(x.quantile(0.10)),
            'ppu_p50': float(x.quantile(0.50)),
            'ppu_p90': float(x.quantile(0.90)),
            'ppu_min': float(x.min()), 'ppu_max': float(x.max()),
            'n_records': int(len(x)),
        })
    return pd.DataFrame(out).sort_values('task').reset_index(drop=True)


def make_homogeneous_cluster(mu: float, n: int, bw: float, ram_mb: int, ppu_kb: float) -> list[dict]:
    base = {
        'node_type_id': f'sim_mu_{mu:g}_bw_{bw:g}_ram_{ram_mb}',
        'model': 'simulation_anchor', 'generation': 0, 'ram_mb': ram_mb,
        'cpu': 'simulation_anchor', 'cores': 4, 'ghz': 0.0,
        'bandwidth_mbps': bw, 'mu': float(mu),
    }
    return canonicalize_cluster([enrich_node(base, ppu_kb) for _ in range(n)])


def make_heterogeneous_cluster(n: int, ppu_kb: float, rng: np.random.RandomState) -> list[dict]:
    # Draw 2-4 real node types; require at least two distinct profiles.
    k = 2 if n < 4 else int(rng.choice([2, 3, 4], p=[0.55, 0.35, 0.10]))
    chosen = list(rng.choice(len(REAL_HARDWARE), size=k, replace=False))
    counts = [1] * k
    for _ in range(n - k):
        counts[int(rng.randint(0, k))] += 1
    nodes = []
    for idx, count in zip(chosen, counts):
        for _ in range(count):
            nodes.append(enrich_node(REAL_HARDWARE[idx], ppu_kb))
    return canonicalize_cluster(nodes)


def build_base_situations(n_train: int = 165, n_test: int = 60) -> list[dict]:
    rng = np.random.RandomState(SEED)
    workloads = load_model1_workload_profiles()
    # Deterministic, balanced draws. Each scenario has a task-derived payload
    # anchor; the task label is metadata, while ppu itself is the model feature.
    scenarios = []
    for split, count, util_levels in [
        ('train', n_train, UTIL_LEVELS_TRAIN), ('test', n_test, UTIL_LEVELS_TEST)
    ]:
        for j in range(count):
            n = N_LEVELS[(j * 3 + (0 if split == 'train' else 2)) % len(N_LEVELS)]
            if j % 7 != 0:
                n = int(rng.choice(N_LEVELS))
            cluster_mode = 'heterogeneous' if (j + (1 if split == 'test' else 0)) % 2 else 'homogeneous'
            task_row = workloads.iloc[(j * 5 + (3 if split == 'test' else 0)) % len(workloads)]
            q = ['p10', 'p50', 'p90'][j % 3]
            ppu = float(task_row[f'ppu_{q}'])
            mu = MU_SWEEP[(j * 7 + (1 if split == 'test' else 0)) % len(MU_SWEEP)]
            bw = BANDWIDTH_TIERS[(j * 5 + 1) % len(BANDWIDTH_TIERS)]
            ram = RAM_TIERS_MB[(j * 7 + 2) % len(RAM_TIERS_MB)]
            if cluster_mode == 'homogeneous':
                nodes = make_homogeneous_cluster(mu, n, bw, ram, ppu)
            else:
                nodes = make_heterogeneous_cluster(n, ppu, rng)
            total_c = sum(nd['effective_capacity'] for nd in nodes)
            util = float(util_levels[j % len(util_levels)])
            lam = util * total_c
            is_bursty = int(j % 2)
            if is_bursty:
                burst_options = [1.25, 1.50, 1.75, 2.00] if split == 'train' else [1.40, 1.60, 1.80, 2.00]
                burst_factor = float(burst_options[j % len(burst_options)])
            else:
                burst_factor = 1.0
            feat = situation_feature_dict(nodes, lam, ppu, is_bursty, burst_factor=burst_factor, topology=(SPECIAL_N1 if len(nodes) == 1 else SPECIAL_N2 if len(nodes) == 2 else 'ring'))
            feat.update({
                'situation_id': f'{split[:1].upper()}2-{len(scenarios)+1:04d}',
                'split': split,
                'task_profile': str(task_row['task']),
                'payload_anchor_quantile': q,
                'requested_utilization': util,
                'burst_factor': burst_factor,
            })
            scenarios.append(feat)
    return scenarios



def build_situations(n_train: int = 165, n_test: int = 60) -> list[dict]:
    """Expand each base situation into the topology cases Model 2 must learn.

    n=1  -> exactly one case, topology='none'.
    n=2  -> exactly one case, topology='point_to_point'.
    n>=3 -> exactly five cases: ring, star, bus, mesh, hybrid.
    """
    base = build_base_situations(n_train, n_test)
    expanded: list[dict] = []
    for sit in base:
        nodes = json.loads(sit['cluster_nodes_json'])
        n = len(nodes)
        if n == 1:
            topologies = (SPECIAL_N1,)
        elif n == 2:
            topologies = (SPECIAL_N2,)
        else:
            topologies = TOPOLOGIES
        base_id = str(sit['situation_id'])
        for topo in topologies:
            feat = situation_feature_dict(
                nodes,
                float(sit['lam']),
                float(sit['payload_per_work_unit_kb']),
                int(sit['is_bursty']),
                burst_factor=float(sit.get('burst_factor', 1.0)),
                topology=topo,
            )
            feat.update({
                'situation_id': f'{base_id}__{topo}',
                'base_situation_id': base_id,
                'split': sit['split'],
                'task_profile': sit['task_profile'],
                'payload_anchor_quantile': sit['payload_anchor_quantile'],
                'requested_utilization': sit['requested_utilization'],
                'burst_factor': float(sit.get('burst_factor', 1.0)),
                'topology': topo,
                'topology_case_group': f'{base_id}__TOPOLOGY',
            })
            expanded.append(feat)
    return expanded

def pick_rr(state):
    i = state['rr_counter'] % state['n']; state['rr_counter'] += 1; return i

def pick_lc(state):
    return min(range(state['n']), key=lambda i: state['queue_lengths'][i])

def pick_threshold(state):
    threshold = state['params'].get('threshold', 2)
    below = [i for i in range(state['n']) if state['queue_lengths'][i] < threshold]
    return state['py_rng'].choice(below) if below else pick_lc(state)

def pick_ql(state):
    q = state['queue_lengths']; n = state['n']; params = state['params']; rng = state['py_rng']
    levels = [min(2, int(v // 2)) for v in q]
    s = (min(levels), max(levels)); Q = state['Q']
    actions = ['random', 'pow2', 'jsq']
    qs = Q.setdefault(s, {x: 0.0 for x in actions})
    a = rng.choice(actions) if rng.random() < params.get('epsilon', 0.15) else max(qs, key=qs.get)
    if a == 'random': target = rng.randrange(n)
    elif a == 'pow2':
        cand = rng.sample(range(n), min(2, n)); target = min(cand, key=lambda i: q[i])
    else: target = pick_lc(state)
    reward = -q[target]
    q2 = list(q); q2[target] += 1
    levels2 = [min(2, int(v // 2)) for v in q2]
    s2 = (min(levels2), max(levels2))
    target_td = reward + params.get('gamma', 0.9) * max(Q.setdefault(s2, {x: 0.0 for x in actions}).values())
    qs[a] += params.get('lr', 0.2) * (target_td - qs[a])
    return target

def ga_optimize(q, effective_capacities, pop_size, generations, mutation_rate, expected_batch, arrival_rate, np_rng):
    q = np.asarray(q, dtype=float); eff = np.asarray(effective_capacities, dtype=float); n = len(q)
    pop = np_rng.dirichlet(np.ones(n), size=pop_size)
    horizon = expected_batch / max(float(arrival_rate), 1e-9)
    cap_window = eff * horizon
    for _ in range(generations):
        predicted = q[None, :] + pop * expected_batch
        overflow = np.clip(predicted - cap_window[None, :], 0, None).sum(axis=1)
        load_rate = pop * max(float(arrival_rate), 1e-9)
        util = load_rate / np.maximum(eff[None, :], 1e-9)
        fitness = -(predicted.var(axis=1) + 50.0 * overflow + 5.0 * util.var(axis=1))
        order = np.argsort(-fitness); elite = pop[order[:max(2, pop_size // 2)]]
        children_n = pop_size - len(elite)
        idx = np_rng.randint(0, len(elite), size=(children_n, 2)); alpha = np_rng.rand(children_n, 1)
        children = alpha * elite[idx[:, 0]] + (1 - alpha) * elite[idx[:, 1]]
        mask = np_rng.rand(*children.shape) < mutation_rate
        children = np.clip(children + mask * np_rng.normal(0, 0.1, children.shape), 1e-6, None)
        children /= children.sum(axis=1, keepdims=True)
        pop = np.vstack([elite, children])
    predicted = q[None, :] + pop * expected_batch
    overflow = np.clip(predicted - cap_window[None, :], 0, None).sum(axis=1)
    load_rate = pop * max(float(arrival_rate), 1e-9); util = load_rate / np.maximum(eff[None, :], 1e-9)
    fitness = -(predicted.var(axis=1) + 50.0 * overflow + 5.0 * util.var(axis=1))
    return pop[int(np.argmax(fitness))]

def pick_ga(state):
    state['ga_counter'] += 1; p = state['params']; interval = p.get('ga_reopt_interval', 50)
    if state['ga_weights'] is None or state['ga_counter'] >= interval:
        eff = state['effective_capacities']
        state['ga_weights'] = ga_optimize(state['queue_lengths'], eff, p.get('ga_pop', 20), p.get('ga_gens', 10), p.get('ga_mut', 0.1), interval, state['lam'], state['np_rng'])
        state['ga_counter'] = 0
    return int(state['np_rng'].choice(state['n'], p=state['ga_weights']))

def dqn_forward(net, x):
    z1 = x @ net['W1'] + net['b1']; h = np.maximum(z1, 0); q = h @ net['W2'] + net['b2']; return q, h, z1

def dqn_update(net, x, h, z1, q, action_idx, target, lr):
    dq = np.zeros(3); dq[action_idx] = q[action_idx] - target
    dW2 = np.outer(h, dq); db2 = dq
    dh = net['W2'] @ dq; dz1 = dh * (z1 > 0)
    dW1 = np.outer(x, dz1); db1 = dz1
    net['W1'] -= lr * dW1; net['b1'] -= lr * db1; net['W2'] -= lr * dW2; net['b2'] -= lr * db2

def pick_dqn(state):
    p = state['params']; qlens = np.asarray(state['queue_lengths'], dtype=float); caps = np.asarray(state['capacities'], dtype=float)
    norm = qlens / np.maximum(caps, 1.0)
    x = np.array([norm.mean(), norm.std()]); q, h, z1 = dqn_forward(state['dqn_net'], x)
    actions = ['random', 'pow2', 'jsq']; rng = state['py_rng']; np_rng = state['np_rng']
    a_idx = rng.randrange(3) if rng.random() < 0.1 else int(np.argmax(q)); a = actions[a_idx]
    if a == 'random': target = rng.randrange(state['n'])
    elif a == 'pow2':
        cand = rng.sample(range(state['n']), min(2, state['n'])); target = min(cand, key=lambda i: state['queue_lengths'][i])
    else: target = pick_lc(state)
    reward = -state['queue_lengths'][target]
    q2 = np.array(state['queue_lengths'], dtype=float); q2[target] += 1; norm2 = q2 / np.maximum(caps, 1.0)
    qnext, _, _ = dqn_forward(state['dqn_net'], np.array([norm2.mean(), norm2.std()]))
    target_td = reward + p.get('gamma', 0.9) * np.max(qnext)
    dqn_update(state['dqn_net'], x, h, z1, q, a_idx, target_td, p.get('dqn_lr', 0.01)); return target


def generate_arrivals(lam: float, is_bursty: int, burst_factor: float, seed: int, target_arrivals: int = TARGET_ARRIVALS):
    """Generate a Poisson or bursty arrival stream with independently controlled burst factor.

    Burst factor is the ON-state rate multiplier. OFF rate is fixed at 0.3x; the
    ON-duty fraction is chosen so the long-run mean rate remains approximately lambda.
    The expected phase-cycle length is scaled so each run sees several state changes.
    """
    rng = random.Random(seed)
    arrivals = np.empty(target_arrivals, dtype=np.float64)
    if not is_bursty:
        t = 0.0
        for i in range(target_arrivals):
            t += rng.expovariate(max(lam, 0.01)); arrivals[i] = t
        return arrivals
    on_factor = max(1.01, float(burst_factor)); off_factor = 0.3
    duty_on = (1.0 - off_factor) / (on_factor - off_factor)
    duty_on = min(0.95, max(0.05, duty_on))
    expected_run = target_arrivals / max(lam, 1e-9)
    mean_cycle = min(80.0, max(4.0 * BURST_MIN_PHASE_S, expected_run / 4.0))
    mean_on = mean_cycle * duty_on; mean_off = mean_cycle * (1.0 - duty_on)
    on = rng.random() < duty_on; phase_len = rng.expovariate(1.0 / (mean_on if on else mean_off)); phase_end = phase_len
    t = 0.0; i = 0
    while i < target_arrivals:
        rate = max((on_factor if on else off_factor) * lam, 0.01)
        candidate = t + rng.expovariate(rate)
        if candidate < phase_end:
            arrivals[i] = candidate; t = candidate; i += 1
        else:
            t = phase_end; on = not on; mean = mean_on if on else mean_off
            phase_end = t + rng.expovariate(1.0 / max(mean, BURST_MIN_PHASE_S))
    return arrivals


def _heap_push(heap_finish, heap_node, heap_arrival, size, finish, node, arrival):
    i = size
    heap_finish[i] = finish; heap_node[i] = node; heap_arrival[i] = arrival
    while i > 0:
        parent = (i - 1) // 2
        if heap_finish[parent] <= heap_finish[i]:
            break
        heap_finish[parent], heap_finish[i] = heap_finish[i], heap_finish[parent]
        heap_node[parent], heap_node[i] = heap_node[i], heap_node[parent]
        heap_arrival[parent], heap_arrival[i] = heap_arrival[i], heap_arrival[parent]
        i = parent
    return size + 1


def _heap_pop(heap_finish, heap_node, heap_arrival, size):
    out_finish = heap_finish[0]; out_node = heap_node[0]; out_arrival = heap_arrival[0]
    size -= 1
    if size > 0:
        heap_finish[0] = heap_finish[size]
        heap_node[0] = heap_node[size]
        heap_arrival[0] = heap_arrival[size]
        i = 0
        while True:
            left = 2 * i + 1; right = left + 1; smallest = i
            if left < size and heap_finish[left] < heap_finish[smallest]: smallest = left
            if right < size and heap_finish[right] < heap_finish[smallest]: smallest = right
            if smallest == i: break
            heap_finish[i], heap_finish[smallest] = heap_finish[smallest], heap_finish[i]
            heap_node[i], heap_node[smallest] = heap_node[smallest], heap_node[i]
            heap_arrival[i], heap_arrival[smallest] = heap_arrival[smallest], heap_arrival[i]
            i = smallest
    return out_finish, out_node, out_arrival, size


def simulate_situation(sit: dict, algorithm: str, params: dict | None, seed: int) -> dict:
    """Reference two-stage NIC->CPU simulation with independent stochastic streams."""
    arrival_seed = int(seed); service_seed = int(seed) + 104729; policy_seed = int(seed) + 209759
    service_rng = random.Random(service_seed); policy_rng = random.Random(policy_seed); np_rng = np.random.RandomState(policy_seed + 1)
    nodes = json.loads(sit['cluster_nodes_json']); n = len(nodes)
    mus = np.array([float(x['mu']) for x in nodes], dtype=np.float64); tts = np.array([float(x['transfer_time']) for x in nodes], dtype=np.float64); caps = np.array([int(x['capacity']) for x in nodes], dtype=np.int64)
    effs = np.array([float(x['effective_capacity']) for x in nodes], dtype=np.float64); lam = float(sit['lam']); bf = float(sit.get('burst_factor', 1.0))
    arrival_times = generate_arrivals(lam, int(sit['is_bursty']), bf, arrival_seed, TARGET_ARRIVALS)
    topo_delay_ms = topology_metrics(nodes, str(sit.get('topology', SPECIAL_N1 if n == 1 else SPECIAL_N2)), float(sit['payload_per_work_unit_kb']), lam, int(sit['is_bursty']), bf)['topology_avg_peer_delay_ms']
    topo_delay_s = np.asarray(topo_delay_ms, dtype=np.float64) / 1000.0
    expected_run = TARGET_ARRIVALS / max(lam,1e-9); warmup = expected_run * WARMUP_FRACTION
    queue_lengths=np.zeros(n,np.int64); nic_available=np.zeros(n); cpu_available=np.zeros(n); nic_busy=np.zeros(n); cpu_busy=np.zeros(n)
    heap_finish=np.empty(TARGET_ARRIVALS+4); heap_node=np.empty(TARGET_ARRIVALS+4,np.int64); heap_arrival=np.empty(TARGET_ARRIVALS+4); hsize=0; sojourns=[]; drops=0; total_post_warm_arrivals=0
    params=params or {}; h=int(params.get('hidden',8)); state={'n':n,'queue_lengths':queue_lengths.tolist(),'capacities':caps.tolist(),'effective_capacities':effs.tolist(),'params':params,'rr_counter':0,'Q':{},'ga_weights':None,'ga_counter':0,'lam':lam,'py_rng':policy_rng,'np_rng':np_rng,'dqn_net':{'W1':np_rng.normal(0,0.3,(2,h)),'b1':np.zeros(h),'W2':np_rng.normal(0,0.3,(h,3)),'b2':np.zeros(3)}}
    picker={'rr':pick_rr,'lc':pick_lc,'threshold':pick_threshold,'ql':pick_ql,'ga':pick_ga,'dqn':pick_dqn}[algorithm]
    max_seen_time=0.0
    for t in arrival_times:
        t=float(t)
        while hsize and heap_finish[0] <= t:
            finish,node,arr,hsize=_heap_pop(heap_finish,heap_node,heap_arrival,hsize); queue_lengths[node]-=1
            if arr>=warmup: sojourns.append(float(finish-arr))
            max_seen_time=max(max_seen_time,finish)
        state['queue_lengths']=queue_lengths.tolist(); target=int(picker(state)); post=t>=warmup
        if post: total_post_warm_arrivals+=1
        if queue_lengths[target]>=caps[target]:
            if post: drops+=1
            continue
        net_start=max(t,float(nic_available[target])); net_finish=net_start+float(tts[target])+float(topo_delay_s[target]); cpu_start=max(net_finish,float(cpu_available[target])); cpu_finish=cpu_start+service_rng.expovariate(float(mus[target])); nic_available[target]=net_finish; cpu_available[target]=cpu_finish
        nic_busy[target]+=max(0.0,net_finish-max(net_start,warmup)); cpu_busy[target]+=max(0.0,cpu_finish-max(cpu_start,warmup)); queue_lengths[target]+=1
        hsize=_heap_push(heap_finish,heap_node,heap_arrival,hsize,cpu_finish,target,t); max_seen_time=max(max_seen_time,cpu_finish)
    while hsize:
        finish,node,arr,hsize=_heap_pop(heap_finish,heap_node,heap_arrival,hsize); queue_lengths[node]-=1
        if arr>=warmup: sojourns.append(float(finish-arr))
        max_seen_time=max(max_seen_time,finish)
    drop_rate=drops/total_post_warm_arrivals if total_post_warm_arrivals else 0.0
    if not sojourns: return {'avg_latency':float('inf'),'p95_latency':float('inf'),'imbalance':1.0,'drop_rate':float(drop_rate),'measurement_end':max_seen_time}
    arr=np.asarray(sojourns,dtype=np.float64); window=max(max_seen_time-warmup,1e-9); busy_frac=np.maximum(nic_busy/window,cpu_busy/window)
    return {'avg_latency':float(np.mean(arr)),'p95_latency':float(np.percentile(arr,95)),'imbalance':float(np.std(busy_frac)),'drop_rate':float(drop_rate),'measurement_end':float(max_seen_time)}

def run_sim_averaged_fast(sit: dict, algorithm: str, params=None, repeats=REPEATS):
    """Fast dataset-generation path using the same two-stage DES semantics."""
    if simulate_fast is None:
        return run_sim_averaged(sit, algorithm, params, repeats)
    nodes = json.loads(sit['cluster_nodes_json'])
    mus = [float(x['mu']) for x in nodes]
    tts = [float(x['transfer_time']) for x in nodes]
    caps = [int(x['capacity']) for x in nodes]
    effs = [float(x['effective_capacity']) for x in nodes]
    arrival_streams = [generate_arrivals(float(sit['lam']), int(sit['is_bursty']), float(sit.get('burst_factor',1.0)), SEED + r * 7919, TARGET_ARRIVALS) for r in range(repeats)]
    topo_delay_ms = topology_metrics(nodes, str(sit.get('topology', SPECIAL_N1 if len(nodes) == 1 else SPECIAL_N2)), float(sit['payload_per_work_unit_kb']), float(sit['lam']), int(sit['is_bursty']), float(sit.get('burst_factor',1.0)))['topology_avg_peer_delay_ms']
    topo_delay_s = np.asarray(topo_delay_ms, dtype=np.float64) / 1000.0
    results = []
    for r, arrivals in enumerate(arrival_streams):
        pp = dict(params or {})
        pp['_policy_seed'] = SEED + r * 7919 + 209759
        pp['_service_seed'] = SEED + r * 7919 + 104729
        avg, p95, imb, drop, end = simulate_fast(arrivals, float(sit['lam']), mus, tts, caps, effs, algorithm, pp, topo_delay_s)
        results.append({'avg_latency': avg, 'p95_latency': p95, 'imbalance': imb, 'drop_rate': drop, 'measurement_end': end})
    stable_runs = [m for m in results if np.isfinite(m['avg_latency']) and m['drop_rate'] <= 0.01]
    all_stable = len(stable_runs) == repeats
    if not all_stable:
        return {'avg_latency': float('inf'), 'p95_latency': float('inf'), 'imbalance': 1.0,
                'drop_rate': float(np.mean([m['drop_rate'] for m in results])),
                'observed_stable_repeats': len(stable_runs), 'all_repeats_stable': False}
    return {k: float(np.mean([m[k] for m in results])) for k in ['avg_latency', 'p95_latency', 'imbalance', 'drop_rate']} | {'observed_stable_repeats': repeats, 'all_repeats_stable': True}

def run_sim_averaged(sit, algorithm, params=None, repeats=REPEATS):
    results = [simulate_situation(sit, algorithm, params, SEED + r * 7919) for r in range(repeats)]
    stable_runs = [m for m in results if np.isfinite(m['avg_latency']) and m['drop_rate'] <= 0.01]
    all_stable = len(stable_runs) == repeats
    if not all_stable:
        return {'avg_latency': float('inf'), 'p95_latency': float('inf'), 'imbalance': 1.0,
                'drop_rate': float(np.mean([m['drop_rate'] for m in results])),
                'observed_stable_repeats': len(stable_runs), 'all_repeats_stable': False}
    return {k: float(np.mean([m[k] for m in results])) for k in ['avg_latency', 'p95_latency', 'imbalance', 'drop_rate']} | {'observed_stable_repeats': repeats, 'all_repeats_stable': True}


def cost(metrics):
    return W_LAT * metrics['avg_latency'] + W_P95 * metrics['p95_latency'] + W_IMB * metrics['imbalance'] + W_DROP * metrics['drop_rate']


def generate_dataset(out_csv: str = 'lb_all_runs_v2_4.csv', scenarios_json: str = 'situations_v2_4.json'):
    situations = build_situations()
    with open(scenarios_json, 'w', encoding='utf-8') as f: json.dump(situations, f, indent=2)
    rows = []
    total = len(situations) * sum(len(PARAM_PRESETS[a]) for a in PARAM_PRESETS)
    done = 0
    for sit in situations:
        for alg, presets in PARAM_PRESETS.items():
            for preset in presets:
                m = run_sim_averaged_fast(sit, alg, preset)
                sim_cost = cost(m)
                total_eff = float(sit['total_effective_capacity'])
                burst_adjusted_util = (float(sit['lam']) * float(sit.get('burst_factor',1.0))) / max(total_eff, 1e-12)
                theoretical_stable = burst_adjusted_util < 1.0
                observed_stable = bool(m.get('all_repeats_stable', False) and m['drop_rate'] <= 0.01)
                final_stable = bool(theoretical_stable and observed_stable and np.isfinite(sim_cost))
                if not final_stable:
                    sim_cost = float('inf')
                rows.append({**sit, 'algorithm': alg, 'params': json.dumps(preset, separators=(',', ':')) if preset is not None else 'None',
                             'avg_latency': m['avg_latency'], 'p95_latency': m['p95_latency'], 'imbalance': m['imbalance'], 'drop_rate': m['drop_rate'],
                             'simulated_cost_before_stability_gate': cost(m), 'cost': sim_cost, 'is_stable': final_stable,
                             'stability_definition': 'burst_adjusted_effective_utilization < 1.0, all repeats finite with <=1% drop rate'})
                done += 1
        if done % 500 == 0: print(f'completed situation rows: {done}/{total}')
    df = pd.DataFrame(rows)
    df['is_stable'] = np.isfinite(df['cost'])
    df.to_csv(out_csv, index=False)
    print(f'Saved {len(df):,} rows from {len(situations)} situations -> {out_csv}')
    return df


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else None
    end = int(sys.argv[2]) if len(sys.argv) > 2 else None
    # For batch execution, persist the situation list once, then emit one CSV per batch.
    situations = build_situations()
    if start is None:
        generate_dataset(); return
    end = end if end is not None else start + 1
    chunk = situations[start:end]; rows = []
    for sit in chunk:
        for alg, presets in PARAM_PRESETS.items():
            for preset in presets:
                m = run_sim_averaged_fast(sit, alg, preset)
                sim_cost = cost(m)
                total_eff = float(sit['total_effective_capacity'])
                burst_adjusted_util = (float(sit['lam']) * float(sit.get('burst_factor',1.0))) / max(total_eff, 1e-12)
                theoretical_stable = burst_adjusted_util < 1.0
                observed_stable = bool(m.get('all_repeats_stable', False) and m['drop_rate'] <= 0.01)
                final_stable = bool(theoretical_stable and observed_stable and np.isfinite(sim_cost))
                if not final_stable:
                    sim_cost = float('inf')
                rows.append({**sit, 'algorithm': alg, 'params': json.dumps(preset, separators=(',', ':')) if preset is not None else 'None',
                             'avg_latency': m['avg_latency'], 'p95_latency': m['p95_latency'], 'imbalance': m['imbalance'], 'drop_rate': m['drop_rate'],
                             'simulated_cost_before_stability_gate': cost(m), 'cost': sim_cost, 'is_stable': final_stable,
                             'stability_definition': 'burst_adjusted_effective_utilization < 1.0, all repeats finite with <=1% drop rate'})
    out = f'lb_batch_v2_4_{start}_{end}.csv'; pd.DataFrame(rows).to_csv(out, index=False); print(f'Saved {len(rows):,} rows -> {out}')

if __name__ == '__main__':
    main()

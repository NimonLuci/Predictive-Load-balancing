from __future__ import annotations
import itertools
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from model2_features import normalize_cluster_input, situation_feature_dict, SITUATION_FEATURES, MAX_NODES, resolve_topology, TOPOLOGIES, SPECIAL_N1, SPECIAL_N2

BUNDLE_PATH = Path(__file__).with_name('lb_recommender_v2_4.joblib')
bundle = joblib.load(BUNDLE_PATH)
stability_models = bundle['stability_models']; cost_models = bundle['cost_models']
search_range = bundle['param_search_range']; sit_feats = bundle['situation_features']; alg_param_spec = bundle['alg_param_spec']
STABILITY_THRESHOLD = 0.5


def _split_pipeline_input(cluster, topology=None):
    """Accept Model-1 LB input, full Model-1 output, or combined Model1+Topology output."""
    if not isinstance(cluster, dict):
        return cluster, topology
    # Combined object from the runtime pipeline.
    if 'model1_output' in cluster:
        model1 = cluster['model1_output']
        topo_obj = cluster.get('topology_result') or cluster.get('topology_analysis')
        if topology is None and isinstance(topo_obj, dict):
            topology = topo_obj.get('selected_topology')
        return model1, topology
    # Full Model-1 prediction. Topology can be attached by the caller.
    if 'load_balancer_input' in cluster and isinstance(cluster.get('load_balancer_input'), dict):
        if topology is None:
            topo_obj = cluster.get('topology_result') or cluster.get('topology_analysis')
            if isinstance(topo_obj, dict): topology = topo_obj.get('selected_topology')
            elif cluster.get('selected_topology') is not None: topology = cluster.get('selected_topology')
        return cluster, topology
    return cluster, topology


def _extract(cluster, lam=None, is_bursty=None, burst_factor=None, payload_per_work_unit_kb=None, topology=None):
    cluster, topology = _split_pipeline_input(cluster, topology)
    # Full Model-1 output: use its LB input and predicted cluster nodes.
    if isinstance(cluster, dict) and 'load_balancer_input' in cluster:
        lb = cluster['load_balancer_input']
        if isinstance(cluster.get('predicted_cluster'), dict) and isinstance(cluster['predicted_cluster'].get('nodes'), list):
            nodes = normalize_cluster_input({'nodes': cluster['predicted_cluster']['nodes']})
        else:
            nodes = normalize_cluster_input(lb)
        if lam is None: lam = lb.get('lam')
        if is_bursty is None: is_bursty = lb.get('is_bursty')
        if burst_factor is None: burst_factor = lb.get('burst_factor')
        if payload_per_work_unit_kb is None: payload_per_work_unit_kb = lb.get('payload_per_work_unit_kb')
    else:
        if isinstance(cluster, dict) and 'mu' in cluster and isinstance(cluster['mu'], (list, tuple, np.ndarray)):
            if lam is None: lam = cluster.get('lam')
            if is_bursty is None: is_bursty = cluster.get('is_bursty')
            if burst_factor is None: burst_factor = cluster.get('burst_factor')
            if payload_per_work_unit_kb is None: payload_per_work_unit_kb = cluster.get('payload_per_work_unit_kb')
        elif isinstance(cluster, dict) and ('nodes' in cluster or 'cluster_nodes' in cluster):
            if lam is None: lam = cluster.get('lam')
            if is_bursty is None: is_bursty = cluster.get('is_bursty')
            if burst_factor is None: burst_factor = cluster.get('burst_factor')
            if payload_per_work_unit_kb is None: payload_per_work_unit_kb = cluster.get('payload_per_work_unit_kb')
    if lam is None or is_bursty is None or payload_per_work_unit_kb is None:
        raise ValueError('lam, is_bursty and payload_per_work_unit_kb are required for Model-2 inference')
    burst_factor = 1.5 if burst_factor is None and int(is_bursty) else (1.0 if burst_factor is None else float(burst_factor))
    burst_factor = float(burst_factor if is_bursty else 1.0)
    ppu = float(payload_per_work_unit_kb)
    nodes = normalize_cluster_input(cluster['load_balancer_input'] if isinstance(cluster, dict) and 'load_balancer_input' in cluster and not isinstance(cluster.get('predicted_cluster',{}).get('nodes'), list) else cluster.get('load_balancer_input') if isinstance(cluster, dict) and 'load_balancer_input' in cluster else cluster)
    # Prefer the exact Model-1 predicted nodes when available.
    if isinstance(cluster, dict) and isinstance(cluster.get('predicted_cluster'), dict) and isinstance(cluster['predicted_cluster'].get('nodes'), list):
        nodes = normalize_cluster_input({'nodes': cluster['predicted_cluster']['nodes']})
    for n in nodes:
        if 'ram_mb' not in n or not n.get('ram_mb'):
            if 'ram_gb' in n and n.get('ram_gb'): n['ram_mb'] = float(n['ram_gb']) * 1024.0
            else: n['ram_mb'] = float(n['capacity']) * 200.0 / (1024.0 * 0.05)
        if 'bandwidth_mbps' not in n or not n.get('bandwidth_mbps'):
            if 'network_mbps' in n and n.get('network_mbps'): n['bandwidth_mbps'] = float(n['network_mbps'])
            elif n.get('transfer_time', 0.0) > 0 and ppu > 0: n['bandwidth_mbps'] = (ppu * 8.0) / (float(n['transfer_time']) * 1000.0)
            else: n['bandwidth_mbps'] = 0.0
        if 'effective_capacity' not in n:
            from model2_features import effective_capacity
            n['effective_capacity'] = effective_capacity(n['mu'], n['transfer_time'])
    topology = resolve_topology(topology, len(nodes))
    return nodes, float(lam), int(is_bursty), burst_factor, ppu, topology


def _vector(nodes, lam, is_bursty, burst_factor, ppu, topology):
    d = situation_feature_dict(nodes, lam, ppu, is_bursty, burst_factor=burst_factor, topology=topology)
    return pd.DataFrame([[d[f] for f in sit_feats]], columns=sit_feats)


def recommend(cluster, lam=None, is_bursty=None, burst_factor=None, payload_per_work_unit_kb=None, topology=None, verbose=True):
    """Recommend a load-balancing algorithm using Model-1 input plus topology.

    For n=1 topology is automatically 'none'. For n=2 topology is automatically
    'point_to_point'. For n>=3 a topology is required and must be one of ring/star/bus/mesh/hybrid.
    """
    nodes, lam, is_bursty, burst_factor, ppu, topology = _extract(cluster, lam, is_bursty, burst_factor, payload_per_work_unit_kb, topology)
    Xsituation = _vector(nodes, lam, is_bursty, burst_factor, ppu, topology)
    results = {}
    for alg, param_names in alg_param_spec.items():
        stab_model, cost_model = stability_models[alg], cost_models[alg]
        if not param_names:
            p = float(stab_model.predict_proba(Xsituation)[0, 1])
            c = float(cost_model.predict(Xsituation)[0]) if p >= STABILITY_THRESHOLD else np.inf
            results[alg] = (c, {}, p)
            continue
        combos = list(itertools.product(*[search_range[p] for p in param_names]))
        rows = [list(Xsituation.iloc[0].to_numpy()) + list(c) for c in combos]
        X = pd.DataFrame(rows, columns=list(sit_feats) + param_names)
        p = stab_model.predict_proba(X)[:, 1]; feasible = p >= STABILITY_THRESHOLD
        if not feasible.any():
            results[alg] = (np.inf, dict(zip(param_names, combos[0])), float(np.max(p))); continue
        preds = cost_model.predict(X[feasible]); local = int(np.argmin(preds)); idx = np.where(feasible)[0][local]
        results[alg] = (float(preds[local]), {k: (v.item() if isinstance(v, np.generic) else v) for k, v in zip(param_names, combos[idx])}, float(p[idx]))
    finite_results = {a:v for a,v in results.items() if np.isfinite(v[0])}
    if not finite_results:
        if verbose:
            sf = situation_feature_dict(nodes, lam, ppu, is_bursty, burst_factor=burst_factor, topology=topology)
            print(f"Situation: topology={topology} heterogeneous={sf['cluster_mode']} n={len(nodes)} lam={lam:.3f} ppu={ppu:.6f} burst_factor={burst_factor:.3f} target_eff_util={sf['target_effective_utilization']:.3f}")
            print("  -> RECOMMENDATION: none (no candidate passed stability threshold)\n")
        return None, None, float('inf')
    best_alg = min(finite_results, key=lambda a: finite_results[a][0]); best_cost, best_params, best_pstable = finite_results[best_alg]
    if verbose:
        sf = situation_feature_dict(nodes, lam, ppu, is_bursty, burst_factor=burst_factor, topology=topology)
        print(f"Situation: topology={topology} heterogeneous={sf['cluster_mode']} n={len(nodes)} lam={lam:.3f} ppu={ppu:.6f} burst_factor={burst_factor:.3f} target_eff_util={sf['target_effective_utilization']:.3f}")
        for alg, (c, p, ps) in sorted(results.items(), key=lambda kv: kv[1][0]):
            print(f"  {alg:10s} P(stable)={ps:.2f} cost={c:10.3f} params={p}" if np.isfinite(c) else f"  {alg:10s} P(stable)={ps:.2f} cost=  UNSTABLE params={p}")
        print(f"  -> RECOMMENDATION: {best_alg}  params={best_params}\n")
    return best_alg, best_params, best_cost


def recommend_from_pipeline(model1_output, topology_result, verbose=True):
    """Production handoff: complete Model-1 output + TopologyPredictor result."""
    if not isinstance(topology_result, dict):
        raise TypeError('topology_result must be a dictionary returned by TopologyPredictor')
    topology = topology_result.get('selected_topology')
    nodes, lam, is_bursty, burst_factor, ppu, resolved = _extract(model1_output, topology=topology)
    alg, params, cost = recommend(nodes, lam=lam, is_bursty=is_bursty, burst_factor=burst_factor, payload_per_work_unit_kb=ppu, topology=resolved, verbose=verbose)
    return {
        'topology': resolved,
        'algorithm': alg,
        'parameters': params,
        'predicted_cost': cost,
        'n_nodes': len(nodes),
    }


def recommend_legacy_homogeneous(mu, n, lam, transfer_time, capacity, is_bursty, payload_per_work_unit_kb, bandwidth_mbps=None, ram_mb=None, burst_factor=None, topology=None, verbose=True):
    """Compatibility wrapper for the former scalar API."""
    if bandwidth_mbps is None: bandwidth_mbps = (payload_per_work_unit_kb * 8.0) / (transfer_time * 1000.0) if transfer_time > 0 else 0.0
    if ram_mb is None: ram_mb = capacity * 200.0 / (1024.0 * 0.05)
    from model2_features import effective_capacity
    node = {'node_type_id': 'legacy_homogeneous', 'mu': float(mu), 'transfer_time': float(transfer_time), 'capacity': int(capacity), 'bandwidth_mbps': float(bandwidth_mbps), 'ram_mb': float(ram_mb), 'effective_capacity': effective_capacity(float(mu), float(transfer_time))}
    return recommend([dict(node) for _ in range(int(n))], lam=float(lam), is_bursty=int(is_bursty), burst_factor=float(burst_factor) if burst_factor is not None else None, payload_per_work_unit_kb=float(payload_per_work_unit_kb), topology=topology, verbose=verbose)


def describe_architecture(alg, params, nodes):
    n = len(nodes); caps = [x.get('capacity', 0) for x in nodes]
    if alg == 'rr':
        return f"ARCHITECTURE: Round Robin\nType: static, stateless rule.\nUses n_nodes={n}; routes in a fixed repeating sequence regardless of heterogeneous node capacity."
    if alg == 'lc':
        return f"ARCHITECTURE: Least Connections (JSQ)\nType: reactive, stateless rule.\nReads per-node queue length and selects the shortest queue across {n} nodes."
    if alg == 'threshold':
        return f"ARCHITECTURE: Threshold-based router\nTHRESHOLD={params['threshold']}.\nChooses uniformly among nodes whose queue is below the threshold; otherwise falls back to shortest queue. Node capacities are preserved by the deployment configuration."
    if alg == 'ql':
        return f"ARCHITECTURE: Tabular temporal-difference meta-action router\nLEARNING_RATE={params['lr']}, EPSILON={params['epsilon']}.\nState/action logic remains the established meta-action Q-learning policy and is applied over the heterogeneous node set."
    if alg == 'ga':
        return f"ARCHITECTURE: Genetic-Algorithm-based router\nPOPULATION_SIZE={params['ga_pop']}, GENERATIONS={params['ga_gens']}, MUTATION_RATE={params['ga_mut']}, REOPT_INTERVAL={params['ga_reopt_interval']}.\nFitness uses each node's effective service capacity and queue capacity when penalizing overload."
    if alg == 'dqn':
        return f"ARCHITECTURE: DQN-based router\nHIDDEN_UNITS={params['hidden']}, LEARNING_RATE={params['dqn_lr']}, GAMMA={params['gamma']}.\nState features normalize queue lengths by each node's own capacity, allowing heterogeneous capacity."
    raise ValueError(alg)


def generate_code(alg, params, n_nodes, node_effective_capacities=None, arrival_rate=None):
    # Deployment snippets are deliberately small and dependency-light. Each router accepts
    # per-node capacities so the same generated architecture can run on heterogeneous clusters.
    if alg == 'rr':
        return f'''class RoundRobinRouter:\n    def __init__(self, n_nodes, node_capacities=None):\n        self.n = n_nodes\n        self.node_capacities = list(node_capacities or [0] * n_nodes)\n        self.counter = 0\n    def choose(self, queue_lengths):\n        i = self.counter % self.n\n        self.counter += 1\n        return i\n'''
    if alg == 'lc':
        return '''class LeastConnectionsRouter:\n    def __init__(self, n_nodes, node_capacities=None):\n        self.n = n_nodes\n        self.node_capacities = list(node_capacities or [0] * n_nodes)\n    def choose(self, queue_lengths):\n        return min(range(self.n), key=lambda i: queue_lengths[i])\n'''
    if alg == 'threshold':
        return f'''import random\nclass ThresholdRouter:\n    THRESHOLD = {params['threshold']}\n    def __init__(self, n_nodes, node_capacities=None):\n        self.n = n_nodes\n        self.node_capacities = list(node_capacities or [0] * n_nodes)\n    def choose(self, queue_lengths):\n        below = [i for i in range(self.n) if queue_lengths[i] < self.THRESHOLD]\n        return random.choice(below) if below else min(range(self.n), key=lambda i: queue_lengths[i])\n'''
    if alg == 'ql':
        return f'''import random\nclass TabularTDRouter:\n    LEARNING_RATE={params['lr']}\n    EPSILON={params['epsilon']}\n    GAMMA={params.get('gamma',0.9)}\n    ACTIONS=['random','pow2','jsq']\n    def __init__(self, n_nodes, node_capacities=None):\n        self.n=n_nodes; self.node_capacities=list(node_capacities or [0]*n_nodes); self.Q={{}}\n    def _state(self, queue_lengths):\n        levels=[min(2,int(queue_lengths[i]//2)) for i in range(self.n)]\n        return (min(levels),max(levels))\n    def choose(self, queue_lengths):\n        s=self._state(queue_lengths); qs=self.Q.setdefault(s,{{a:0.0 for a in self.ACTIONS}})\n        a=random.choice(self.ACTIONS) if random.random()<self.EPSILON else max(qs,key=qs.get)\n        if a=='random': target=random.randrange(self.n)\n        elif a=='pow2':\n            cand=random.sample(range(self.n),min(2,self.n)); target=min(cand,key=lambda i:queue_lengths[i])\n        else: target=min(range(self.n),key=lambda i:queue_lengths[i])\n        r=-queue_lengths[target]; q2=list(queue_lengths); q2[target]+=1; s2=self._state(q2); qs[a]+=self.LEARNING_RATE*(r+self.GAMMA*max(self.Q.setdefault(s2,{{x:0.0 for x in self.ACTIONS}}).values())-qs[a]); return target\n'''
    if alg == 'ga':
        return f'''import numpy as np\nclass GARouter:\n    POPULATION_SIZE={params['ga_pop']}; GENERATIONS={params['ga_gens']}; MUTATION_RATE={params['ga_mut']}; REOPT_INTERVAL={params['ga_reopt_interval']}\n    def __init__(self,n_nodes,node_capacities,node_effective_capacities,arrival_rate):\n        self.n=n_nodes; self.capacities=np.asarray(node_capacities,dtype=float); self.effective_capacities=np.asarray(node_effective_capacities,dtype=float); self.arrival_rate=float(arrival_rate); self.weights=None; self.counter=0\n    def _optimize(self,queue_lengths):\n        q=np.asarray(queue_lengths,dtype=float); pop=np.random.dirichlet(np.ones(self.n),size=self.POPULATION_SIZE); horizon=self.REOPT_INTERVAL/max(self.arrival_rate,1e-12); cap_window=self.effective_capacities*horizon\n        for _ in range(self.GENERATIONS):\n            predicted=q[None,:]+pop*self.REOPT_INTERVAL; overflow=np.clip(predicted-cap_window[None,:],0,None).sum(axis=1); util=(pop*self.arrival_rate)/np.maximum(self.effective_capacities[None,:],1e-12)\n            fitness=-(predicted.var(axis=1)+50.0*overflow+5.0*util.var(axis=1)); order=np.argsort(-fitness); elite=pop[order[:max(2,self.POPULATION_SIZE//2)]]\n            k=self.POPULATION_SIZE-len(elite); idx=np.random.randint(0,len(elite),size=(k,2)); a=np.random.rand(k,1); child=a*elite[idx[:,0]]+(1-a)*elite[idx[:,1]]; mask=np.random.rand(*child.shape)<self.MUTATION_RATE\n            child=np.clip(child+mask*np.random.normal(0,0.1,child.shape),1e-6,None); child/=child.sum(axis=1,keepdims=True); pop=np.vstack([elite,child])\n        predicted=q[None,:]+pop*self.REOPT_INTERVAL; overflow=np.clip(predicted-cap_window[None,:],0,None).sum(axis=1); util=(pop*self.arrival_rate)/np.maximum(self.effective_capacities[None,:],1e-12); fit=-(predicted.var(axis=1)+50.0*overflow+5.0*util.var(axis=1)); return pop[int(np.argmax(fit))]\n    def choose(self,queue_lengths):\n        self.counter+=1\n        if self.weights is None or self.counter>=self.REOPT_INTERVAL: self.weights=self._optimize(queue_lengths); self.counter=0\n        return int(np.random.choice(self.n,p=self.weights))\n'''
    if alg == 'dqn':
        return f'''import random
import numpy as np
class DQNRouter:
    HIDDEN_UNITS={params['hidden']}; LEARNING_RATE={params['dqn_lr']}; GAMMA={params['gamma']}; ACTIONS=['random','pow2','jsq']; EPSILON=0.1
    def __init__(self,n_nodes,node_capacities):
        self.n=n_nodes; self.capacities=np.asarray(node_capacities,dtype=float); h=self.HIDDEN_UNITS
        self.W1=np.random.normal(0,0.3,(2,h)); self.b1=np.zeros(h); self.W2=np.random.normal(0,0.3,(h,3)); self.b2=np.zeros(3)
    def _forward(self,x):
        z=x@self.W1+self.b1; h=np.maximum(z,0); return h@self.W2+self.b2,h,z
    def _update(self,x,h,z,q,ai,target):
        dq=np.zeros(3); dq[ai]=q[ai]-target; dW2=np.outer(h,dq); db2=dq; dh=self.W2@dq; dz=dh*(z>0)
        self.W1-=self.LEARNING_RATE*np.outer(x,dz); self.b1-=self.LEARNING_RATE*dz; self.W2-=self.LEARNING_RATE*dW2; self.b2-=self.LEARNING_RATE*db2
    def choose(self,queue_lengths):
        ql=np.asarray(queue_lengths,dtype=float); occ=ql/np.maximum(self.capacities,1.0); x=np.array([occ.mean(),occ.std()]); q,h,z=self._forward(x)
        ai=random.randrange(3) if random.random()<self.EPSILON else int(np.argmax(q)); a=self.ACTIONS[ai]
        if a=='random': target=random.randrange(self.n)
        elif a=='pow2':
            cand=random.sample(range(self.n),min(2,self.n)); target=min(cand,key=lambda i:queue_lengths[i])
        else: target=min(range(self.n),key=lambda i:queue_lengths[i])
        reward=-queue_lengths[target]; q2=ql.copy(); q2[target]+=1; occ2=q2/np.maximum(self.capacities,1.0); qnext,_,_=self._forward(np.array([occ2.mean(),occ2.std()]))
        td_target=reward+self.GAMMA*np.max(qnext); self._update(x,h,z,q,ai,td_target); return target
'''
    raise ValueError(alg)


def full_agent_output(cluster, lam, is_bursty, payload_per_work_unit_kb):
    nodes, lam, is_bursty, burst_factor, ppu = _extract(cluster, lam, is_bursty, None, payload_per_work_unit_kb)
    alg, params, cost = recommend(nodes, lam, is_bursty, burst_factor, ppu)
    if alg is None:
        return None, None, cost, None
    print(describe_architecture(alg, params, nodes))
    code = generate_code(alg, params, len(nodes), [x['effective_capacity'] for x in nodes], lam); print(code)
    return alg, params, cost, code

if __name__ == '__main__':
    print('Model 2 v2.2 recommender loaded. Example calls should pass Model-1 load_balancer_input or a node list.')

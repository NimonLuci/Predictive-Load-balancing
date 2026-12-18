from __future__ import annotations
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import lb_dataset_sim_v2_4_topology as sim

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'lb_all_runs_v2_4.csv'
SITUATIONS=ROOT/'situations_v2_4.json'

def compute_case(args):
    sit, alg, preset = args
    m=sim.run_sim_averaged_fast(sit,alg,preset)
    total_eff=float(sit['total_effective_capacity'])
    bf=float(sit.get('burst_factor',1.0))
    burst_eff=(float(sit['lam'])*bf)/max(total_eff,1e-12)
    theoretical_stable=burst_eff < 1.0
    observed_stable=bool(m.get('all_repeats_stable',False) and m['drop_rate']<=0.01)
    final_stable=bool(theoretical_stable and observed_stable and np.isfinite(m['avg_latency']) and np.isfinite(m['p95_latency']))
    return {**sit,'algorithm':alg,'params':json.dumps(preset,separators=(',',':')) if preset is not None else 'None',
            'avg_latency':m['avg_latency'],'p95_latency':m['p95_latency'],'imbalance':m['imbalance'],'drop_rate':m['drop_rate'],
            'simulated_cost_before_stability_gate':sim.cost(m),'cost':sim.cost(m) if final_stable else float('inf'),
            'is_stable':final_stable,'observed_stable_repeats':m.get('observed_stable_repeats',0),'all_repeats_stable':m.get('all_repeats_stable',False),
            'burst_adjusted_effective_utilization':burst_eff,
            'stability_definition':'burst-adjusted effective utilization < 1.0, all repeats finite with <=1% drop rate'}

def main():
    start=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 0
    end=int(__import__('sys').argv[2]) if len(__import__('sys').argv)>2 else start+1
    workers=int(__import__('sys').argv[3]) if len(__import__('sys').argv)>3 else 8
    situations=sim.build_situations()
    if start==0:
        SITUATIONS.write_text(json.dumps(situations,indent=2),encoding='utf-8')
        if OUT.exists(): OUT.unlink()
    header=not OUT.exists()
    tasks=[(situations[idx],alg,preset) for idx in range(start,min(end,len(situations))) for alg,presets in sim.PARAM_PRESETS.items() for preset in presets]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i,row in enumerate(ex.map(compute_case,tasks),1):
            pd.DataFrame([row]).to_csv(OUT,index=False,mode='a',header=header)
            header=False
            if i%100==0 or i==len(tasks): print(f'completed task {i}/{len(tasks)}',flush=True)
    print(f'done {start}:{end} -> {OUT}')

if __name__=='__main__': main()

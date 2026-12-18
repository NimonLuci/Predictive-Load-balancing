from __future__ import annotations
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import lb_dataset_sim_v2_4_topology as sim
ROOT=Path(__file__).resolve().parent
OUTDIR=ROOT/'dataset_batches_v2_4'; OUTDIR.mkdir(exist_ok=True)

def compute_case(args):
    sit, alg, preset = args
    m=sim.run_sim_averaged_fast(sit,alg,preset)
    total_eff=float(sit['total_effective_capacity']); bf=float(sit.get('burst_factor',1.0))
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
    start=int(sys.argv[1]); end=int(sys.argv[2]); workers=int(sys.argv[3]) if len(sys.argv)>3 else 8
    sim.TARGET_ARRIVALS = int(__import__('os').environ.get('MODEL2_TOPOLOGY_TARGET_ARRIVALS', sim.TARGET_ARRIVALS))
    sim.REPEATS = int(__import__('os').environ.get('MODEL2_TOPOLOGY_REPEATS', sim.REPEATS))
    situations=sim.build_situations(); start=max(0,start); end=min(end,len(situations))
    out=OUTDIR/f'lb_batch_v2_4_{start}_{end}.csv'
    tasks=[(situations[idx],alg,preset) for idx in range(start,end) for alg,presets in sim.PARAM_PRESETS.items() for preset in presets]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i,row in enumerate(ex.map(compute_case,tasks, chunksize=16),1):
            rows.append(row)
            if i%500==0 or i==len(tasks): print(f'{start}:{end} {i}/{len(tasks)}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out,index=False); print(f'SAVED {len(df)} rows -> {out}')

if __name__=='__main__': main()

from __future__ import annotations
import json, sys, time
from pathlib import Path
M1_DIR=Path('/mnt/data/test_actual_release/Model1_v2.48_FINAL')
TP_DIR=Path('/mnt/data/TopologyPredictor_v1.1_FINAL')
sys.path.insert(0,str(M1_DIR)); sys.path.insert(0,str(TP_DIR))
from model1_hybrid import Model1Hybrid
from topology_predictor import TopologyPredictor

prompts=[
"Run a tiny OCR endpoint for occasional photographed receipts, around 8 pages a second, with 120 KB images.",
"Run a transactional database backend at approximately 250 requests per second, with 90 KB exchanged per transaction and 3 MB memory needed while one request is active.",
"Classify short environmental audio clips at 220 clips each second, about 160 KB per clip and 3 MB working memory.",
"Generate spoken answers from incoming text at 450 requests per second; each request carries roughly 90 KB and needs 6 MB while executing.",
"Analyze 720p frames to produce object bounding boxes at 700 frames per second, with 300 KB per frame and 8 MB active memory.",
"Use a mixed fleet of Raspberry Pis to transform 1200 telemetry events per second, each about 80 KB, with 4 MB in flight and bursty arrivals.",
"Archive incoming records so their stored representation takes substantially less disk space, around 350 operations per second and 500 KB before compression.",
"Run a numerical optimizer repeatedly over parameter sets at about 600 jobs per second, with 50 KB per job and 2 MB working memory.",
]
model=Model1Hybrid.load(M1_DIR/'model/model1_hybrid_v2_48.joblib')
tp=TopologyPredictor(max_workers=5,parallel=True,executor='process')
rows=[]
for i,prompt in enumerate(prompts,1):
    t=time.perf_counter(); m1=model.predict(prompt); m1s=time.perf_counter()-t
    t=time.perf_counter(); top=tp.predict(m1); tops=time.perf_counter()-t
    n=len(m1['predicted_cluster']['nodes'])
    rows.append({
      'case':i,'prompt':prompt,'m1_task':m1['predicted_workload']['task'],'n':n,
      'status':m1['predicted_cluster']['planning_status'],'selected':top['selected_topology'],
      'required':top['topology_required'],'simulations':top.get('candidate_simulation_count',0),
      'labels':top.get('candidate_label_count',0),'physical_graphs':top.get('candidate_physical_graph_count',0),
      'schema_ok':all(('simulated' in x and 'topology_cost' in x and 'feasible' in x) for x in top.get('candidate_results',[])),
      'm1_s':m1s,'topology_s':tops,
    })
Path('/mnt/data/TopologyPredictor_v1.1_FINAL/fresh_postfix_m1_topology_results_v11.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
print('\nSUMMARY')
print('all schema ok:', all(r['schema_ok'] for r in rows))
print('n=1 cases:', sum(r['n']==1 for r in rows))
print('n=2 cases:', sum(r['n']==2 for r in rows))
print('n>=3 cases:', sum(r['n']>=3 for r in rows))

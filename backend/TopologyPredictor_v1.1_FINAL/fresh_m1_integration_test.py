from __future__ import annotations
import json, sys, time
from pathlib import Path

M1_DIR = Path('/mnt/data/test_actual_release/Model1_v2.48_FINAL')
TP_DIR = Path('/mnt/data/TopologyPredictor_v1.1_FINAL')
sys.path.insert(0, str(M1_DIR))
sys.path.insert(0, str(TP_DIR))
from model1_hybrid import Model1Hybrid
from topology_predictor import TopologyPredictor

prompts = [
    ("n1", "For a small personal workload, forecast the next day's water consumption from the past 30 days of hourly readings.", "time_series_forecasting"),
    ("n2", "Serve a small transactional database at roughly 180 requests each second, with about 40 KB moving per operation and 2 MB of working memory.", "database"),
    ("n3", "Run a compact image classifier on 60 pictures a second, around 150 KB per image, with 3 MB of memory per inference.", "image_classification"),
    ("n4", "Generate natural spoken audio from incoming text for 80 requests per second, with 120 KB text payloads and 5 MB working memory per request.", "speech_synthesis"),
    ("n4b", "Separate objects at the pixel level in 40 incoming images every second, each roughly 250 KB, using 6 MB while processing one image.", "image_segmentation"),
    ("n5", "Translate short customer messages between two languages at about 120 operations a second; each job carries 80 KB and needs 4 MB in flight.", "translation"),
    ("n6", "Predict upcoming machine-temperature readings from an hourly historical series, about 200 predictions per second, using 300 KB of input per job.", "time_series_forecasting"),
    ("n7", "Use several different Raspberry Pi models together to extract text from photographed forms at 300 requests per second, with 200 KB images and 6 MB working memory per job.", "ocr"),
    ("n8", "Build an event detector that decides which short audio clips belong to each sound category, around 90 clips per second and 180 KB each.", "audio_classification"),
    ("n9", "Summarize incoming support conversations into compact action notes at 70 requests per second, about 100 KB of text per request.", "summarization"),
    ("n10", "Evaluate a scientific numerical model repeatedly to estimate outcomes across many random trials, around 50 jobs each second with 2 MB of working data.", "scientific_simulation"),
    ("n11", "Pick the most useful item for each person from their previous interactions, handling about 110 selections per second with 1 MB working memory.", "recommendation"),
]

m1 = Model1Hybrid.load(M1_DIR / 'model/model1_hybrid_v2_48.joblib')
tp = TopologyPredictor(max_workers=5, parallel=True, executor='process')
results=[]
for tag,prompt,expected in prompts:
    t0=time.perf_counter(); m1o=m1.predict(prompt); m1s=time.perf_counter()-t0
    t1=time.perf_counter(); to=tp.predict(m1o); ts=time.perf_counter()-t1
    n=len(m1o['predicted_cluster']['nodes'])
    results.append({
        'tag':tag,'expected':expected,'prompt':prompt,
        'm1_task':m1o['predicted_workload']['task'],'m1_n':n,
        'm1_status':m1o['predicted_cluster']['planning_status'],
        'm1_counts':m1o['predicted_cluster']['node_type_counts'],
        'selected_topology':to['selected_topology'],'topology_required':to['topology_required'],
        'candidate_simulation_count':to.get('candidate_simulation_count',0),
        'candidate_label_count':to.get('candidate_label_count',0),
        'candidate_schema_ok': all(isinstance(x,dict) and 'simulated' in x and 'topology_cost' in x for x in to.get('candidate_results',[])),
        'm1_s':m1s,'topology_s':ts,
    })
print(json.dumps(results,indent=2))
Path('/mnt/data/TopologyPredictor_v1.1_FINAL/fresh_m1_topology_results_v11.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

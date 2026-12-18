from pathlib import Path
import json, math
from model1_hybrid import Model1Hybrid, load_jsonl

ROOT=Path(__file__).resolve().parent

def main():
    hardware=json.loads((ROOT/'hardware_catalog.json').read_text(encoding='utf8'))
    model=Model1Hybrid()
    model.hardware={h['node_type_id']:h for h in hardware['hardware']}
    for h in model.hardware.values():
        h.setdefault('cost_proxy',1.0+0.55*h['generation']+0.40*math.log2(max(.5,h['ram_gb']))+.001*h['mu_model'])
    records=load_jsonl(ROOT/'train_v25_classifier.jsonl')
    model.fit(records)
    model.save(ROOT/'model/model1_hybrid.joblib')
    print('saved',ROOT/'model/model1_hybrid.joblib','records',len(records))
if __name__=='__main__': main()

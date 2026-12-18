from pathlib import Path
import json, collections
from sklearn.metrics import accuracy_score, f1_score
from model1_hybrid import Model1Hybrid, canonicalize
ROOT=Path(__file__).resolve().parent
NEW_TASKS=[
'image_segmentation','speech_synthesis','audio_classification','nlp_classification','translation','summarization','llm_inference','recommendation','time_series_forecasting','anomaly_detection','graph_processing','video_processing','scientific_simulation','numerical_optimization','etl_data_processing','encryption','signal_processing','scientific_engineering_workloads']

def load(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf8').splitlines() if x.strip()]
def evaluate(model,path):
    rows=load(path); y=[r['input_spec']['task'] for r in rows]; t=[r['user_request'] for r in rows]
    X=model.vectorizer.transform([canonicalize(x) for x in t]); ml=model.task_model.predict(X)
    prod=[model.predict(x)['predicted_workload']['task'] for x in t]
    return {'n':len(rows),'ml_accuracy':float(accuracy_score(y,ml)),'ml_macro_f1':float(f1_score(y,ml,average='macro')),'production_accuracy':float(accuracy_score(y,prod)),'production_macro_f1':float(f1_score(y,prod,average='macro'))}

def main():
    m=Model1Hybrid.load(ROOT/'model/model1_hybrid.joblib')
    rows=load(ROOT/'train_v25_classifier.jsonl'); classes=sorted({r['input_spec']['task'] for r in rows})
    assert len(classes)==44 and set(NEW_TASKS).issubset(classes)
    expansion=load(ROOT/'independent_task_expansion_v25.jsonl')
    # Expansion holdout must be unique and contain 60 prompts per new class.
    assert len(expansion)==1080
    assert len({r['text'] for r in expansion})==1080
    assert collections.Counter(r['task'] for r in expansion)==collections.Counter({t:60 for t in NEW_TASKS})
    # Planner smoke: one prompt per new class, real Pi nodes only.
    smoke=[]
    for r in expansion[::60]:
        out=m.predict(r['text']); assert out['predicted_workload']['task']==r['task']
        assert 1<=out['predicted_cluster']['n']<=20
        assert all(not n['node_type_id'].startswith('interp_') for n in out['predicted_cluster']['nodes'])
        smoke.append({'task':r['task'],'text':r['text'],'model1_output':out})
    (ROOT/'new_task_planning_smoke_v25.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in smoke),encoding='utf8')
    report={'release':'rpi-cluster-model1-hybrid-v2.5-expanded','task_classes':44,'new_task_classes':18,'training_records':len(rows),'validation_records':len(load(ROOT/'validation_v25_classifier.jsonl')),'test_records':len(load(ROOT/'test_v25_classifier.jsonl')),'independent_new_task_records':1080,'metrics':{'frozen_original_390':evaluate(m,ROOT/'../model1_work/independent_test.jsonl') if False else None,'new_task_independent_1080':None},'planner_smoke_new_tasks':18}
    # Evaluate independent sets without depending on external paths.
    old_path=ROOT/'independent_test.jsonl'; new_path=ROOT/'independent_task_expansion_v25.jsonl'
    old=load(old_path); new=load(new_path)
    def eval_ind(rows):
        y=[r['task'] for r in rows]; t=[r['text'] for r in rows]; X=m.vectorizer.transform([canonicalize(x) for x in t]); ml=m.task_model.predict(X); prod=[m.predict(x)['predicted_workload']['task'] for x in t]
        return {'n':len(rows),'ml_accuracy':float(accuracy_score(y,ml)),'ml_macro_f1':float(f1_score(y,ml,average='macro')),'production_accuracy':float(accuracy_score(y,prod)),'production_macro_f1':float(f1_score(y,prod,average='macro'))}
    report['metrics']={'frozen_original_390':eval_ind(old),'new_task_independent_1080':eval_ind(new)}
    (ROOT/'validation_report_v25.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()

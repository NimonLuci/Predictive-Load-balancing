from __future__ import annotations
import ast, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, f1_score, accuracy_score
from model2_features import SITUATION_FEATURES, TOPOLOGY_ONE_HOT

DATA_PATH=Path('lb_all_runs_v2_4.csv')
OUT_MODEL=Path('lb_recommender_v2_4.joblib')
OUT_REPORT=Path('model_validation_report_v2_4.csv')
ALG_PARAM_SPEC={'rr':[],'lc':[],'threshold':['threshold'],'ql':['lr','epsilon'],'ga':['ga_pop','ga_gens','ga_mut','ga_reopt_interval'],'dqn':['hidden','dqn_lr','gamma']}
PARAM_SEARCH_RANGE={
 'threshold':np.array([float(t) for t in range(1,16)]),
 'lr':np.array([0.02,0.10,0.20,0.40]),
 'epsilon':np.array([0.02,0.10,0.30,0.50]),
 'ga_pop':np.array([10,20,30]),
 'ga_gens':np.array([5,10,15]),
 'ga_mut':np.array([0.05,0.15]),
 'ga_reopt_interval':np.array([25,75]),
 'hidden':np.array([4,8,16]),
 'dqn_lr':np.array([0.005,0.05]),
 'gamma':np.array([0.50,0.80])}

def make_mono(param_names, kind):
    dirs=[]
    for f in SITUATION_FEATURES:
        if kind=='stability':
            d={'lam':-1,'burst_factor':-1,'payload_per_work_unit_kb':-1,'target_effective_utilization':-1,'total_mu':1,'total_effective_capacity':1,'total_queue_capacity':1,'topology_max_link_utilization':-1,'topology_overload_fraction':-1}.get(f,0)
        else:
            d={'lam':1,'is_bursty':1,'burst_factor':1,'payload_per_work_unit_kb':1,'target_effective_utilization':1,'total_mu':-1,'total_effective_capacity':-1,'total_queue_capacity':-1,'topology_max_link_utilization':1,'topology_overload_fraction':1}.get(f,0)
        # Topology identity and graph-shape descriptors are categorical/derived;
        # their monotonic direction is intentionally unconstrained unless above.
        dirs.append(d)
    dirs.extend([0]*len(param_names)); return dirs

def parse_params(x):
    if x is None or str(x) in ('None','nan'): return None
    return json.loads(x) if str(x).strip().startswith('{') else ast.literal_eval(x)

def main():
    df=pd.read_csv(DATA_PATH)
    df['params']=df['params'].apply(parse_params)
    df['is_stable']=df['is_stable'].astype(bool)
    reports=[]; stabs={}; costs={}
    for alg,param_names in ALG_PARAM_SPEC.items():
        sub=df[df.algorithm==alg].copy()
        for p in param_names: sub[p]=sub.params.apply(lambda d:d[p])
        feats=SITUATION_FEATURES+param_names
        train=sub[sub.split=='train'].copy(); test=sub[sub.split=='test'].copy()
        clf_kwargs=dict(n_estimators=200,random_state=42,n_jobs=-1,class_weight='balanced_subsample')
        try: clf=RandomForestClassifier(**clf_kwargs,monotonic_cst=make_mono(param_names,'stability'))
        except TypeError: clf=RandomForestClassifier(**clf_kwargs)
        clf.fit(train[feats],train.is_stable); stabs[alg]=clf
        pred=clf.predict(test[feats]); sf1=f1_score(test.is_stable,pred,zero_division=0); sacc=accuracy_score(test.is_stable,pred)
        train_stable=train[train.is_stable]; test_stable=test[test.is_stable]
        reg_kwargs=dict(n_estimators=300,random_state=42,n_jobs=-1,min_samples_leaf=2)
        try: reg=RandomForestRegressor(**reg_kwargs,monotonic_cst=make_mono(param_names,'cost'))
        except TypeError: reg=RandomForestRegressor(**reg_kwargs)
        reg.fit(train_stable[feats],train_stable.cost); costs[alg]=reg
        if len(test_stable):
            pp=reg.predict(test_stable[feats]); mae=mean_absolute_error(test_stable.cost,pp); r2=r2_score(test_stable.cost,pp)
        else: mae=r2=float('nan')
        reports.append({'algorithm':alg,'n_train':len(train),'n_test':len(test),'stability_accuracy':sacc,'stability_F1':sf1,'n_train_stable':int(train.is_stable.sum()),'n_test_stable':int(test.is_stable.sum()),'cost_held_out_MAE':mae,'cost_held_out_R2':r2})
    report_df=pd.DataFrame(reports); report_df.to_csv(OUT_REPORT,index=False); print(report_df.to_string(index=False))
    bundle={
        'stability_models':stabs,'cost_models':costs,'param_search_range':PARAM_SEARCH_RANGE,'situation_features':SITUATION_FEATURES,'alg_param_spec':ALG_PARAM_SPEC,
        'max_nodes':20,
        'payload_semantics':'payload_per_work_unit_kb = request_payload_kb / normalized_work_factor',
        'effective_capacity_semantics':'C_i = min(mu_i, 1 / transfer_time_i)',
        'cluster_representation':'canonical sorted per-node vectors, padded to 20 nodes, plus aggregate/statistical features',
        'topology_semantics': 'n=1 -> none; n=2 -> point_to_point; n>=3 -> ring/star/bus/mesh/hybrid',
        'topology_dataset_policy':'each base situation is expanded to all valid topology cases; n=1 and n=2 are single canonical cases',
        'topology_network_model':'deterministic peer-communication overhead from shortest-path latency; topology-aware simulation adds per-node topology communication delay before CPU service',
        'simulation_semantics':'separate NIC/topology communication stage and CPU service stage; true post-arrival drain; burst phase mean=min(40s, expected_run/8)',
        'simulation_target_arrivals':4000,'simulation_repeats':3,
        'burst_factor_semantics':'ON-phase multiplier; OFF phase fixed at 0.3x with duty adjusted to preserve long-run mean lambda',
        'low_utilization_training_coverage':'0.15 and 0.25 training levels; 0.20 and 0.28 held-out levels',
        'stability_definition':'burst-adjusted effective utilization < 1.0 AND all repeats finite with <=1% drop rate',
        'dataset_version':'model2-v2.4-topology-aware'}
    joblib.dump(bundle,OUT_MODEL,compress=3); print('Saved',OUT_MODEL)
if __name__=='__main__': main()

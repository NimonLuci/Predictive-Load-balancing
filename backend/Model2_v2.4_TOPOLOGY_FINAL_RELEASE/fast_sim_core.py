from __future__ import annotations
import math
import numpy as np
from numba import njit

RR, LC, THRESH, QL, GA, DQN = range(6)

@njit(cache=True)
def _heap_push(hf, hn, ha, size, finish, node, arrival):
    i=size; hf[i]=finish; hn[i]=node; ha[i]=arrival
    while i>0:
        p=(i-1)//2
        if hf[p] <= hf[i]: break
        hf[p],hf[i]=hf[i],hf[p]; hn[p],hn[i]=hn[i],hn[p]; ha[p],ha[i]=ha[i],ha[p]; i=p
    return size+1

@njit(cache=True)
def _heap_pop(hf, hn, ha, size):
    of=hf[0]; on=hn[0]; oa=ha[0]; size-=1
    if size>0:
        hf[0]=hf[size]; hn[0]=hn[size]; ha[0]=ha[size]
        i=0
        while True:
            l=2*i+1; r=l+1; m=i
            if l<size and hf[l]<hf[m]: m=l
            if r<size and hf[r]<hf[m]: m=r
            if m==i: break
            hf[i],hf[m]=hf[m],hf[i]; hn[i],hn[m]=hn[m],hn[i]; ha[i],ha[m]=ha[m],ha[i]; i=m
    return of,on,oa,size

@njit(cache=True)
def _pick_lc(q,n):
    best=0; bv=q[0]
    for i in range(1,n):
        if q[i] < bv: best=i; bv=q[i]
    return best

@njit(cache=True)
def _pick_threshold(q,n,t):
    below=np.empty(n,np.int64); k=0
    for i in range(n):
        if q[i] < t:
            below[k]=i; k+=1
    if k>0: return int(below[np.random.randint(0,k)])
    return _pick_lc(q,n)

@njit(cache=True)
def _pick_ql(q,n,lr,eps,gamma,Q):
    mn=2; mx=0
    for i in range(n):
        b=min(2,int(q[i]//2))
        if b<mn: mn=b
        if b>mx: mx=b
    sid=mn*3+mx
    a=0
    if np.random.random()<eps: a=np.random.randint(0,3)
    else: a=int(np.argmax(Q[sid]))
    if a==0: target=np.random.randint(0,n)
    elif a==1:
        a1=np.random.randint(0,n); a2=np.random.randint(0,n); target=a2 if q[a2]<q[a1] else a1
    else: target=_pick_lc(q,n)
    reward=-q[target]
    q2=q.copy(); q2[target]+=1
    mn2=2; mx2=0
    for i in range(n):
        b=min(2,int(q2[i]//2))
        if b<mn2: mn2=b
        if b>mx2: mx2=b
    sid2=mn2*3+mx2
    td=reward+gamma*np.max(Q[sid2])
    Q[sid,a] += lr*(td-Q[sid,a])
    return target

@njit(cache=True)
def _ga_optimize(q,caps,eff_caps,n,pop_size,generations,mutation_rate,expected_batch,arrival_rate):
    pop=np.random.dirichlet(np.ones(n), size=pop_size)
    horizon=expected_batch/max(arrival_rate,1e-12)
    cap_window=eff_caps*horizon
    for _ in range(generations):
        fitness=np.empty(pop_size,np.float64)
        for j in range(pop_size):
            mean=0.0; overflow=0.0; var=0.0; util_mean=0.0
            for i in range(n): mean += q[i]+pop[j,i]*expected_batch
            mean/=n
            for i in range(n):
                pred=q[i]+pop[j,i]*expected_batch; d=pred-cap_window[i]
                if d>0: overflow+=d
                var+=(pred-mean)*(pred-mean)
                util_mean += (pop[j,i]*arrival_rate)/max(eff_caps[i],1e-12)
            util_mean/=n
            util_var=0.0
            for i in range(n):
                u=(pop[j,i]*arrival_rate)/max(eff_caps[i],1e-12); util_var+=(u-util_mean)*(u-util_mean)
            fitness[j]=-(var/n+50.0*overflow+5.0*util_var/n)
        order=np.argsort(-fitness); elite_n=max(2,pop_size//2)
        newpop=np.empty_like(pop); newpop[:elite_n]=pop[order[:elite_n]]
        for c in range(elite_n,pop_size):
            aidx=np.random.randint(0,elite_n); bidx=np.random.randint(0,elite_n); alpha=np.random.random()
            for i in range(n):
                v=alpha*newpop[aidx,i]+(1-alpha)*newpop[bidx,i]
                if np.random.random()<mutation_rate: v += np.random.normal(0.0,0.1)
                newpop[c,i]=max(v,1e-6)
            sm=0.0
            for i in range(n): sm+=newpop[c,i]
            for i in range(n): newpop[c,i]/=sm
        pop=newpop
    fitness=np.empty(pop_size,np.float64)
    for j in range(pop_size):
        mean=0.0; overflow=0.0; var=0.0; util_mean=0.0
        for i in range(n): mean+=q[i]+pop[j,i]*expected_batch; util_mean+=(pop[j,i]*arrival_rate)/max(eff_caps[i],1e-12)
        mean/=n; util_mean/=n
        for i in range(n):
            pred=q[i]+pop[j,i]*expected_batch; d=pred-cap_window[i]
            if d>0: overflow+=d
            var+=(pred-mean)*(pred-mean)
        util_var=0.0
        for i in range(n):
            u=(pop[j,i]*arrival_rate)/max(eff_caps[i],1e-12); util_var+=(u-util_mean)*(u-util_mean)
        fitness[j]=-(var/n+50.0*overflow+5.0*util_var/n)
    return pop[int(np.argmax(fitness))]

@njit(cache=True)
def _dqn_forward(W1,b1,W2,b2,x):
    h=W1.shape[1]; z=np.empty(h,np.float64)
    for j in range(h): z[j]=x[0]*W1[0,j]+x[1]*W1[1,j]+b1[j]
    hh=np.maximum(z,0.0); q=np.empty(3,np.float64)
    for k in range(3):
        q[k]=b2[k]
        for j in range(h): q[k]+=hh[j]*W2[j,k]
    return q,hh,z

@njit(cache=True)
def _simulate(arrivals, service_uniforms, policy_seed, lam, mus, tts, caps, eff_caps, algorithm, threshold, ql_lr, ql_eps, ga_pop, ga_gens, ga_mut, ga_interval, dqn_hidden, dqn_lr, dqn_gamma, topology_delay_s):
    np.random.seed(policy_seed)
    n=len(mus); A=len(arrivals); expected_run=A/max(lam,1e-12); warmup=expected_run*0.15
    q=np.zeros(n,np.int64); nic=np.zeros(n); cpu=np.zeros(n); nic_busy=np.zeros(n); cpu_busy=np.zeros(n)
    hf=np.empty(A+4); hn=np.empty(A+4,np.int64); ha=np.empty(A+4); hs=0
    soj=np.empty(A); sc=0; drops=0; postarr=0; rr_counter=0; ga_counter=0
    Q=np.zeros((9,3)); h=dqn_hidden; W1=np.random.normal(0,0.3,(2,h)); b1=np.zeros(h); W2=np.random.normal(0,0.3,(h,3)); b2=np.zeros(3)
    max_finish=0.0
    for aidx in range(A):
        t=arrivals[aidx]
        while hs>0 and hf[0]<=t:
            finish,node,arr,hs=_heap_pop(hf,hn,ha,hs)
            q[node]-=1
            if arr>=warmup:
                soj[sc]=finish-arr; sc+=1
            if finish>max_finish: max_finish=finish
        if algorithm==RR:
            target=rr_counter%n; rr_counter+=1
        elif algorithm==LC:
            target=_pick_lc(q,n)
        elif algorithm==THRESH:
            target=_pick_threshold(q,n,threshold)
        elif algorithm==QL:
            target=_pick_ql(q,n,ql_lr,ql_eps,dqn_gamma,Q)
        elif algorithm==GA:
            ga_counter+=1
            if ga_counter>=ga_interval or ga_counter==1:
                weights=_ga_optimize(q,caps,eff_caps,n,ga_pop,ga_gens,ga_mut,ga_interval,lam); ga_counter=0
            r=np.random.random(); csum=0.0; target=n-1
            for j in range(n):
                csum+=weights[j]
                if r<=csum: target=j; break
        else:
            occ=np.empty(n); sm=0.0
            for i in range(n): occ[i]=q[i]/max(caps[i],1.0); sm+=occ[i]
            mean=sm/n; var=0.0
            for i in range(n): var+=(occ[i]-mean)*(occ[i]-mean)
            x=np.array([mean,math.sqrt(var/n)])
            qo,hh,z=_dqn_forward(W1,b1,W2,b2,x)
            ai=np.random.randint(0,3) if np.random.random()<0.1 else int(np.argmax(qo))
            if ai==0: target=np.random.randint(0,n)
            elif ai==1:
                a1=np.random.randint(0,n); a2=np.random.randint(0,n); target=a2 if q[a2]<q[a1] else a1
            else: target=_pick_lc(q,n)
            reward=-q[target]
            q2=q.copy(); q2[target]+=1; occ2=q2/np.maximum(caps,1); mean2=occ2.mean(); var2=0.0
            for i in range(n): var2+=(occ2[i]-mean2)*(occ2[i]-mean2)
            qnext,_,_=_dqn_forward(W1,b1,W2,b2,np.array([mean2,math.sqrt(var2/n)])); target_td=reward+dqn_gamma*np.max(qnext)
            dq=np.zeros(3); dq[ai]=qo[ai]-target_td
            for j in range(h):
                dh=0.0
                for k in range(3): dh+=W2[j,k]*dq[k]
                dz=dh if z[j]>0 else 0.0
                W1[0,j]-=dqn_lr*x[0]*dz; W1[1,j]-=dqn_lr*x[1]*dz; b1[j]-=dqn_lr*dz
            for j in range(h):
                dW2=hh[j]*dq
                for k in range(3): W2[j,k]-=dqn_lr*dW2[k]
            for k in range(3): b2[k]-=dqn_lr*dq[k]

        post=t>=warmup
        if post: postarr+=1
        if q[target]>=caps[target]:
            if post: drops+=1
            continue
        net_start=max(t,nic[target]); net_finish=net_start+tts[target]+topology_delay_s[target]
        cpu_start=max(net_finish,cpu[target]); cpu_finish=cpu_start + (-math.log(max(service_uniforms[aidx],1e-12))/max(mus[target],1e-12))
        nic[target]=net_finish; cpu[target]=cpu_finish; q[target]+=1
        nic_busy[target]+=max(0.0,net_finish-max(net_start,warmup)); cpu_busy[target]+=max(0.0,cpu_finish-max(cpu_start,warmup))
        hs=_heap_push(hf,hn,ha,hs,cpu_finish,target,t)
        if cpu_finish>max_finish: max_finish=cpu_finish
    while hs>0:
        finish,node,arr,hs=_heap_pop(hf,hn,ha,hs); q[node]-=1
        if arr>=warmup:
            soj[sc]=finish-arr; sc+=1
        if finish>max_finish: max_finish=finish
    if sc==0: return np.inf,np.inf,1.0,drops/max(postarr,1),max_finish
    s=soj[:sc]; ss=np.sort(s.copy()); idx=int(math.floor(0.95*(sc-1)))
    window=max(max_finish-warmup,1e-9); busy=np.maximum(nic_busy/window,cpu_busy/window)
    bm=np.mean(busy); imb=math.sqrt(np.mean((busy-bm)*(busy-bm)))
    return float(np.mean(s)),float(ss[idx]),float(imb),float(drops/max(postarr,1)),float(max_finish)


def simulate_fast(arrivals, lam, mus, tts, caps, eff_caps, algorithm, params, topology_delay_s=None):
    a=RR if algorithm=='rr' else LC if algorithm=='lc' else THRESH if algorithm=='threshold' else QL if algorithm=='ql' else GA if algorithm=='ga' else DQN
    if topology_delay_s is None:
        topology_delay_s=np.zeros(len(mus), dtype=np.float64)
    else:
        topology_delay_s=np.asarray(topology_delay_s, dtype=np.float64)
        if len(topology_delay_s) != len(mus):
            raise ValueError('topology_delay_s length must equal node count')
    p=params or {}
    service_seed=int(p.get('_service_seed',int(p.get('_policy_seed',0))+104729)) & 0x7fffffff
    policy_seed=int(p.get('_policy_seed',int(p.get('_seed',0)))) & 0x7fffffff
    service_rng=np.random.RandomState(service_seed)
    service_uniforms=service_rng.random_sample(len(arrivals))
    return _simulate(np.asarray(arrivals,np.float64),np.asarray(service_uniforms,np.float64),policy_seed,float(lam),np.asarray(mus,np.float64),np.asarray(tts,np.float64),np.asarray(caps,np.int64),np.asarray(eff_caps,np.float64),a,
                     float(p.get('threshold',2)),float(p.get('lr',0.2)),float(p.get('epsilon',0.15)),int(p.get('ga_pop',20)),int(p.get('ga_gens',10)),float(p.get('ga_mut',0.1)),int(p.get('ga_reopt_interval',50)),int(p.get('hidden',8)),float(p.get('dqn_lr',0.01)),float(p.get('gamma',0.9)), topology_delay_s)

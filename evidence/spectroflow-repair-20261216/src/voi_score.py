"""G5 evaluation after joint locks. Inputs are the archived priorities and counts."""
import csv
from math import comb
from pathlib import Path
import json
import time
import voi_core as v

import numpy as np

T=v.T
METRICS=('macro_f1','macro_fp','total_fp','total_tp')
DELTAS=('delta_f1','delta_macro_fp','delta_total_fp','delta_tp')
INTERVALS=(('ci_lo','ci_hi'),('fp_lo','fp_hi'),('total_fp_lo','total_fp_hi'),('tp_lo','tp_hi'))
MODELS=('old','S','Repair')
N=10000
BUDGETS=(16,40,80)
POLICIES=('none','random','distance','few_peaks','learned_risk','net','joint')
COHORTS=(('old','fixed'),('S','fixed'),('Repair','fixed'),('Repair','refit'))


def expected_by_species(groups,ranking,k):
    """Independent finite-subset expectation at the original budget by species."""
    if ranking is None:return np.stack([values[0] for ii,bits,values in groups])
    edge=np.sort(ranking)[-k]
    tie=ranking==edge
    strict=ranking>edge
    t=int(tie.sum())
    b=k-int(strict.sum())
    den=comb(t,b)
    ans=[]
    for ii,masks,values in groups:
        sel=tie[ii]
        m=int(sel.sum())
        ok=(masks[:,~sel]==strict[ii][~sel]).all(1)
        picks=masks[ok][:,sel].sum(1)
        weights=[comb(t-m,b-int(x))/den if 0<=b-x<=t-m else 0 for x in picks]
        assert abs(sum(weights)-1)<1.e-12
        ans.append(weights@values[ok])
    return np.stack(ans)


def score_component(name,rank,groups,matrix,scales):
    if name=='none':
        base=expected_by_species(groups,None,0)
        z=matrix@base
        z[:,:2]/=scales[:,None]
        return {k:(z,base) for k in BUDGETS}
    out={}
    for frac,z in v.exact(rank,groups,matrix).items():
        k=round(frac*160)
        # v.exact divides the two macro scores by the original number of
        # species. Renormalize only for deletion samples, whose size changes.
        z[:,:2]*=(len(groups)/scales)[:,None]
        bysp=expected_by_species(groups,rank,k)
        check=bysp.sum(0)
        check[:2]/=len(groups)
        assert np.allclose(check,z[0],atol=1.e-10,rtol=0),(name,k,check,z[0])
        out[k]=(z,bysp)
    return out


def comparison(x,y,names):
    z,sp=x[0]-y[0],x[1]-y[1]
    CI=np.quantile(z[1:N+1],[.025,.975],axis=0)
    positive=sp[:,0]>1.e-12
    negative=sp[:,0]<-1.e-12
    result=dict(win=int(positive.sum()),tie=int((~(positive|negative)).sum()),loss=int(negative.sum()))
    for k,key in enumerate(DELTAS):
        result[key]=z[0,k]
        result[INTERVALS[k][0]]=CI[0,k]
        result[INTERVALS[k][1]]=CI[1,k]
    top=int(sp[:,0].argmax())
    result.update(largest_species=names[top],largest_contribution=sp[top,0]/len(sp),
        delta_without_largest=z[N+1+4+top,0],paired_repeats=N)
    assert abs(sp[:,0].mean()-z[0,0])<1.e-12
    return result,z,sp


def header(model,queue,arm,condition,policy,k):
    ncond=4 if condition=='four' else 1
    actual=0 if policy=='none' else k*ncond
    return dict(predictor=model,queue=queue,arm=arm,condition=condition,policy=policy,
        k_per160=k,allocated=actual,cost_grid_points=actual*(1814 if arm=='complete' else v.WINDOW),
        views=160*ncond,species=88,requires_old_inference=int(model=='old' or (queue=='fixed' and policy=='joint')))


def write_actions(data,a,mask,policy,rank,queue,k,alloc):
    if policy=='none':
        p=np.zeros(160)
    else:
        p=v.selection(rank,k)
    if queue=='fixed' and policy=='joint':
        assert np.array_equal(p,data['old_allocation'][mask,a,BUDGETS.index(k)])
    for t,j in enumerate(np.flatnonzero(mask)):
        alloc.append(dict(queue=queue,arm=v.ARMS[a],condition=v.CONDS[data['c'][j]],policy=policy,
            k=k,specimen=data['sid'][j],species=data['species'][j],fold=int(data['fold'][j]),
            priority=float(rank[t]) if rank is not None else '',p_select=float(p[t]),
            nominal_points_if_selected=1814 if a==0 else v.WINDOW,
            valid_support_added_if_selected=int(data['support_added'][j,a]),
            window_start_index=int(round(data['X'][j,-1]*(1814-v.WINDOW))) if a else 0))
    return p


def all_rows(data):
    tic=time.perf_counter()
    names=np.array(sorted(set(data['species']),key=lambda s:(data['fold'][data['species']==s][0],s)))
    folds=np.array([np.unique(data['fold'][data['species']==s]).item() for s in names])
    idx={s:i for i,s in enumerate(names)}
    sp=np.array([idx[s] for s in data['species']])
    assert len(names)==88 and np.all(np.bincount(folds)==22)
    matrix=np.concatenate([v.bootstrap(folds,N),(folds[None,:]!=np.arange(4)[:,None]).astype(int),
                           1-np.eye(len(names),dtype=int)]).astype(np.int32)
    scales=matrix.sum(1)
    n_spec=matrix@np.bincount(sp[data['c']==1])
    assert (n_spec[N+1:N+5]==120).all()
    scores=[]
    priorities=[]
    details=[]
    paired=[]
    delete=[]
    contrib=[]
    totals={}
    scale=np.array([.25,.25,1.,1.])
    for a,arm in enumerate(v.ARMS):
        for c in range(1,5):
            mask=data['c']==c
            assert mask.sum()==160 and len(set(data['sid'][mask]))==160
            ranks=v.ranks(data['X'][mask],data['risk'][mask],data['df'][mask,a],data['dp'][mask,a])
            fixed=data['old'][mask,a]
            for model in MODELS:
                current=data[model+'_now'][mask]
                restored=data[model+'_after'][mask,a]
                assert np.array_equal(current[:,2],restored[:,2])
                groups=v.possible(sp[mask],current,restored)
                assert len(groups)==88
                for t,j in enumerate(np.flatnonzero(mask)):
                    details.append(dict(predictor=model,arm=arm,condition=v.CONDS[c],specimen=data['sid'][j],
                         species=data['species'][j],fold=int(data['fold'][j]),ref_count=current[t,2],
                         initial_tp=current[t,0],initial_fp=current[t,1],restored_tp=restored[t,0],restored_fp=restored[t,1],
                         pred_risk=float(data['risk'][j]) if model=='Repair' else '',
                         pred_df=float(data['df'][j,a]) if model=='Repair' else '',
                         pred_dp=float(data['dp'][j,a]) if model=='Repair' else ''))
                cached={}
                for queue in (('fixed','refit') if model=='Repair' else ('fixed',)):
                    policies=POLICIES if queue=='refit' else ('none','random','joint')
                    for policy in policies:
                        rank=None if policy=='none' else fixed if policy=='joint' and queue=='fixed' else ranks[policy]
                        key=queue if policy=='joint' else policy
                        if key not in cached:
                            cached[key]=score_component(policy,rank,groups,matrix,scales)
                        for k,(z,ss) in cached[key].items():
                            if model=='Repair':
                                p=write_actions(data,a,mask,policy,rank,queue,k,priorities)
                                assert np.allclose((current.sum(0)+p@(restored-current))[:2],z[0,[3,2]])
                            tkey=(model,queue,arm,policy,k)
                            if tkey not in totals:totals[tkey]=[np.zeros_like(z),np.zeros_like(ss)]
                            totals[tkey][0]+=z*scale
                            totals[tkey][1]+=ss*scale
                    for policy in policies:
                        for k in BUDGETS:
                            x=cached[queue if policy=='joint' else policy][k]
                            diff,_,_=comparison(x,cached['random'][k],names)
                            scores.append(dict(**header(model,queue,arm,v.CONDS[c],policy,k),
                                **dict(zip(METRICS,x[0][0])),**diff))
            print('G5',arm,v.CONDS[c],round(time.perf_counter()-tic,2),'s',flush=True)
    for key,x in totals.items():
        model,queue,arm,policy,k=key
        random=totals[model,queue,arm,'random',k]
        diff,_,_=comparison(x,random,names)
        scores.append(dict(**header(model,queue,arm,'four',policy,k),**dict(zip(METRICS,x[0][0])),**diff))
        if policy!='joint':continue
        controls=[('vs_random',(model,queue,arm,'random',k)),('vs_no_action',(model,queue,arm,'none',k))]
        if model=='Repair' and queue=='refit':
            controls.append(('ordering_increment',(model,'fixed',arm,'joint',k)))
            for pol in POLICIES[2:-1]:
                controls.append(('vs_'+pol,(model,queue,arm,pol,k)))
        elif queue=='fixed' and model!='old':
            controls.append(('fixed_vs_old',('old',queue,arm,'joint',k)))
            if model=='Repair':controls.append(('fixed_vs_S',('S',queue,arm,'joint',k)))
        if arm=='window':controls.append(('window_vs_complete',(model,queue,'complete','joint',k)))
        for label,ref in controls:
            d,z,ss=comparison(x,totals[ref],names)
            attrs=dict(predictor=model,queue=queue,arm=arm,k_per160=k,contrast=label,
                       other_predictor=ref[0],other_queue=ref[1],other_arm=ref[2],other_policy=ref[3])
            paired.append(dict(**attrs,**d))
            top=int(ss[:,0].argmax())
            for j in [*range(4),4+top]:
                loc=N+1+j
                n=int(n_spec[loc])
                delete.append(dict(**attrs,removed='fold' if j<4 else 'largest_species',
                    removed_id=j if j<4 else names[top],species=int(scales[loc]),n_per_condition=n,
                    reallocated_per_condition=int(n*k/160+.5),**dict(zip(DELTAS,z[loc]))))
            for j,s in enumerate(names):
                contrib.append(dict(**attrs,species=s,fold=int(folds[j]),delta_species_f1=ss[j,0],
                   contribution_f1=ss[j,0]/88,contribution_macro_fp=ss[j,1]/88,
                   contribution_total_fp=ss[j,2],contribution_total_tp=ss[j,3],
                   reranked_delta_without_species=z[N+5+j,0]))
    costs={}
    for item in priorities:
        for condition in (item['condition'],'four'):
            key=(item['queue'],item['arm'],condition,item['policy'],item['k'])
            costs[key]=costs.get(key,0.)+item['valid_support_added_if_selected']*item['p_select']
    for row in scores:
        row['expected_newly_valid_grid_points']=costs[row['queue'],row['arm'],row['condition'],row['policy'],row['k_per160']]
    return {'voi':scores,'voi_priority':priorities,'voi_outcomes':details,'voi_paired':paired,
            'voi_delete':delete,'voi_species':contrib}

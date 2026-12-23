"""Independent intervention module. The head is fitted before opening outer outcomes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from project_io import load_fields,paths,train_roles
from voi_poisson_v5 import voi_features,TrainingQueue,fit_v5
from redetect import detect,score,target
from ledger_rules import CONDITIONS,require,_peaks
def inputs(project,out,q,r,train=True):
    f=(out/'inner'/str(q)/json.loads((out/'locks'/f'fold{q}.json').read_text(encoding='utf8'))['recipe']
       if train else out/'predictions/full')
    d=load_fields(f/(r+'.npz'),'p reliability logits i c published')
    m=load_fields(paths(project,r)['shared'],'i c m')
    require(all(np.array_equal(m[k],d[k]) for k in ['i','c']),'input mask order')
    return d,voi_features(d['p'],d['reliability'],m['m'],d['logits'])
def fit_one(project,out,q,meta):
    t='0123'.replace(str(q),'')
    z=load_fields(project/f'work/spectroflow_v5/inputs/truth_t{t}.npz','i ids y ym species')
    require(np.array_equal(z['i'],np.where(meta['fold']!=q)[0]) and np.array_equal(z['ids'],meta['ids'][z['i']]) and
            np.array_equal(z['species'],meta['species'][z['i']]),'scope')
    queues=[[] for _ in range(4)]
    for role in train_roles(t):
        d,x=inputs(project,out,q,role)
        lookup={(int(i),int(c)):j for j,(i,c) in enumerate(zip(d['i'],d['c']))}
        for i in np.unique(d['i']):
            k=np.searchsorted(z['i'],i);require(z['i'][k]==i,'train ID')
            tr=target(z['y'][k],z['ym'][k].astype(bool))
            def count(c):
                r,h,f=score(d['published'][lookup[i,c]],tr)
                return [len(h),len(f),len(r)],set(h)
            after,a=count(0)
            for c in range(1,5):
                before,b=count(c)
                queues[c-1].append(({v:x[v][lookup[i,c]] for v in x},z['ids'][k],z['species'][k],
                                    before,after,len(a-b),len(b-a)))
    data=[]
    for rows in queues:
        cols=list(zip(*rows))
        data.append(TrainingQueue({k:np.array([v[k] for v in cols[0]]) for k in cols[0][0]},
                                   *[np.asarray(v) for v in cols[1:]]))
    g=dict(zip(z['species'],meta['fold'][z['i']]))
    head=fit_v5(data,inner_group=g,train_species=set(g),heldout_species=set(meta['species'][meta['fold']==q]))
    f=out/'models'/'phase_b';f.mkdir(exist_ok=True,parents=True)
    # Store all fitted tensors and feature layout, no object-pickle input necessary.
    torch.save(head.torch_module().state_dict(),f/f'fold{q}.pt')
    (f/f'fold{q}.json').write_text(json.dumps({'keys':list(head.models[0].keys),'slopes':head.slopes.tolist(),
                       'intercepts':head.intercepts.tolist()}),encoding='utf-8')
    d,x=inputs(project,out,q,f't{t}_q{q}_strict',False)
    u=head.predict(x)
    return [(str(meta['ids'][i]),CONDITIONS[c],float(u['score'][j]),len(detect(d['published'][j])))
            for j,(i,c) in enumerate(zip(d['i'],d['c'])) if c>0]
def equal_fold(v):
    from ledger_rules import _tied_queue
    rows=[]
    for (c,q),d in v.groupby(['condition','fold']):
        require(len(d)==40 and d.species.nunique()==22,'equal-fold queue')
        for k in (4,10,20):
            for method,col in [('triage','triage'),('few','few'),('risk','distance'),('random',None)]:
                x=d[col] if col else np.zeros(len(d))
                f,n=_tied_queue(x,k,d.species,d.initial_tp,d.initial_fp,d.ref_count,
                                d.restored_tp-d.initial_tp,d.restored_fp-d.initial_fp)
                rows.append(dict(condition=c,fold=q,percent=k*100//40,quota=k,policy=method,f1=f,fp=n))
    require(len(rows)==192,'incomplete fixed-budget panel')
    a=pd.DataFrame(rows)
    rand=a[a.policy=='random'].set_index(['condition','fold','percent'])[['f1','fp']].add_suffix('_random')
    a=a.join(rand,on=['condition','fold','percent'])
    return a.assign(delta_f1=a.f1-a.f1_random,delta_fp=a.fp-a.fp_random)

def run(project,out,review):
    require((out/'locks/phase_a.json').is_file(),'lock Phase A first')
    from stage_seals import seal
    seal(out,'a',create=True)
    if (out/'locks/phase_b_sha256.json').exists():
        seal(out,'b')
        return
    meta=load_fields(project/'runs/RPA-Former-Final/cache/inputs2026.npz','ids species fold')
    rows=[]
    for q in range(4):rows.extend(fit_one(project,out,q,meta))
    require(len(rows)==640 and len(set((s,c) for s,c,*_ in rows))==640,'incomplete VOI scoring')
    pd.DataFrame(rows,columns=['specimen','condition','triage','full_axis_peaks']).to_csv(out/'locks/phase_b_scores.csv',index=False)
    # Observation outcomes only below this point. Distance is the frozen input-only control.
    idx=['specimen_id','condition']
    v=pd.read_csv(out/'scores/core_views.csv',dtype={'matched_reference_cm':str}).query("method=='V5'").set_index(idx)
    dist=pd.read_csv(review/'scores/voi_views.csv',usecols=['specimen','condition','distance']).set_index(['specimen','condition'])
    res=[]
    for sid,c,sc,n in rows:
        a=v.loc[(sid,c),:];b=v.loc[(sid,'clean'),:]
        pre=_peaks(a.matched_reference_cm);post=_peaks(b.matched_reference_cm)
        res.append(dict(specimen=sid,condition=c,fold=a.fold,species=a.species,initial_tp=a.tp,initial_fp=a.fp,
            restored_tp=b.tp,restored_fp=b.fp,ref_count=a.n_ref,full_axis_peaks=n,triage=sc,few=-n,
            gained=len(post-pre),lost=len(pre-post),before_identity=a.matched_reference_cm,
            after_identity=b.matched_reference_cm,distance=dist.loc[(sid,c),'distance']))
    v=pd.DataFrame(res)
    v.to_csv(out/'scores/voi_views.csv',index=False)
    equal_fold(v).to_csv(out/'tables/voi_equal_fold.csv',index=False)
    seal(out,'a')
    seal(out,'b',create=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['project','out','review']:ap.add_argument('--'+name,required=True,type=Path)
    a=ap.parse_args();run(a.project,a.out,a.review)

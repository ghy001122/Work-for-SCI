"""Species-level results on measured spectra with exact common-peak matching."""
import numpy as np
import pandas as pd
from common import RUN,DESIGN,atomic_frame
from physpec_bridge.geometry import Truth
from specbridge_v2.scoring import summarize

def empirical(metrics):
    tp,fp,fn,rmse=np.asarray(metrics).T
    f=np.divide(2*tp,2*tp+fp+fn,out=np.ones_like(tp),where=(2*tp+fp+fn)>0)
    return f,fp,rmse

def utility(metrics,beta=1.5):
    f,fp,rmse=empirical(metrics)
    return (f-f[0])/.02-(rmse-rmse[0])/.002-beta*(fp-fp[0])

def eligible(meta,pool=5,kind='both',scope='bands'):
    donor,band,family,k=meta.T
    result=donor<pool
    if scope=='bands':result&=(band!=0)
    if scope=='whole':result&=(band==0)
    if kind!='both':result&=np.isin(family,[0,{'zero':0,'linear':1,'log':2}[kind]])
    result[0]=True
    return result

def choice(scores,valid,cut=0.):
    j=int(np.argmax(np.where(valid,scores,-np.inf)))
    return j if scores[j]>cut else 0

def collect(d,roster,records,inner=False):
    """Items are (index,published spectrum,identity spectrum,choice id)."""
    ids=np.asarray([u[0] for u in records],int)
    preds=np.stack([u[1] for u in records])
    samples=[];truth_rows=[];unmatched=[];wins=[]
    for i,p,anchor,j in records:
        truth=Truth(d.raman[i],d.mask[i])
        cnt,hits,miss=truth.evaluate(p,True)
        _,refhits,_=truth.evaluate(anchor,True)
        hz=dict(hits);ref=dict(refhits)
        true=[int(d.axis[k]) for _,_,ts in truth.sections for k in ts]
        tp=int(cnt[0]);fp=int(cnt[1]);fn=len(true)-tp
        samples.append(dict(sample_id=d.ids[i],species=d.species[i],fold=int(d.folds[i]),tp=tp,fp=fp,fn=fn,rmse=np.sqrt(cnt[2]),candidate=j))
        for t in true:
            truth_rows.append(dict(sample_id=d.ids[i],species=d.species[i],fold=int(d.folds[i]),true_cm=t,
                        pred_cm=hz.get(t,np.nan),anchor_cm=ref.get(t,np.nan),hit=t in hz,anchor_hit=t in ref))
        unmatched.extend(dict(sample_id=d.ids[i],species=d.species[i],fold=int(d.folds[i]),pred_cm=k) for k in miss)
    samples=pd.DataFrame(samples)
    species,out=summarize(samples)
    targets=pd.DataFrame(truth_rows)
    both=targets[targets.hit&targets.anchor_hit]
    out.update(tp=int(samples.tp.sum()),fp=int(samples.fp.sum()),fn=int(samples.fn.sum()),
              gained=int((targets.hit&~targets.anchor_hit).sum()),lost=int((~targets.hit&targets.anchor_hit).sum()),
              n_common=len(both),appd=float((both.true_cm-both.pred_cm).abs().mean()),anchor_common_appd=float((both.true_cm-both.anchor_cm).abs().mean()),
              n_specimens=len(ids),n_species=len(species),n_abstain=int((samples.candidate==0).sum()))
    out['net_tp']=out['gained']-out['lost']
    if isinstance(inner,dict):
        pieces=[]
        groups=np.array([inner[i] for i in ids])
        for g in np.unique(groups):
            use=groups==g
            piece,_=roster.ranks(ids[use],preds[use],inner=True)
            if len(piece):pieces.append(piece)
        ranks=pd.concat(pieces) if pieces else pd.DataFrame()
        top=float(ranks.groupby('species').top1.mean().mean()) if len(ranks) else None
    else:
        ranks,top=roster.ranks(ids,preds,inner=inner)
    out.update(top1=top,n_top1=len(ranks))
    if len(ranks):species['top1']=species.species.map(ranks.groupby('species').top1.mean())
    out['Q']=(out['macro_f1']-.18)/.02+(.122-out['rmse'])/.002
    return out,samples,species,targets,pd.DataFrame(unmatched)

def compact_summary(species,metrics):
    frame=pd.DataFrame(metrics,columns=['tp','fp','fn','rmse']);frame['species']=species;frame['fold']=0
    _,res=summarize(frame)
    res['Q']=(res['macro_f1']-.18)/.02+(.122-res['rmse'])/.002
    return res

def best_calibration(candidates,budget):
    ok=[r for r in candidates if r['actual_fp']<=budget]
    def key(r):return (-r['Q'],-np.nan_to_num(r['recall']),r['actual_fp'],-r['cut'])
    return min(ok,key=key) if ok else min(candidates,key=lambda r:(r['actual_fp'],*key(r)))

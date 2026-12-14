"""Exploratory matched-peak shape denominators using frozen scoring identities.
No peak is matched anew and no model setting is changed here.
"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from roles import R,T,K,base
from physpec_bridge.geometry import peak_records,RAMAN,spans


def morphology(y,mask):
    pp=peak_records(y,mask,.10)
    result={}
    for a in pp:
        l,r=next((l,r) for l,r in spans(mask) if l<=a.index<r)
        ok=(a.width>0 and a.index-l>a.width/4 and r-1-a.index>a.width/4
            and not any(abs(b.index-a.index)*2<(b.width+a.width)/2 for b in pp if a.index!=b.index))
        result[int(RAMAN[a.index])]=(float(y[a.index]),a.width,float(a.prominence),bool(ok))
    return result


def run():
    assert (K/'SEALS.json').exists() and (K/'verdict.json').exists()
    df=pd.read_csv(T/'samples.csv')
    d=base.corpus()
    rows=[]
    target={}
    for (pt,f),samples in df.groupby(['point','fold']):
        part=base.read(R/f'sealed/pub{f}_{int(pt=="fp100")}.npz')
        index={(sid,base.COND[c]):j for j,(sid,c) in enumerate(zip(part['ids'],part['c']))}
        new={}
        for row in samples.itertuples():
            j=index[row.sample_id,row.condition]
            i=int(part['i'][j]);mask=d['ym'][i]
            if not row.tp:continue
            if i not in target:target[i]=morphology(d['y'][i].astype(float),mask)
            y=(part['anchor'][j] if row.model=='PhysRoute' else
               part['ys'][j,['D','R1','R2'].index(row.model)] if row.model in ('D','R1','R2') else
               part[row.model+'_'+row.budget+'_y'][j])
            key=(i,y.astype(float).tobytes())
            if key not in new:new[key]=morphology(y.astype(float),mask)
            for t,p in json.loads(row.hit_map).items():
                t,p=int(t),int(p)
                truth=target[i][t];pred=new[key][p]
                rows.append(dict(point=pt,budget=row.budget,model=row.model,condition=row.condition,
                                fold=f,sample_id=row.sample_id,species=row.species,ref_cm=t,pred_cm=p,
                                abs_center_cm=abs(t-p),ref_height=truth[0],pred_height=pred[0],
                                abs_relative_height=abs(truth[0]-pred[0]) if truth[3] else np.nan,
                                ref_width=truth[1],pred_width=pred[1],ref_prom=truth[2],pred_prom=pred[2],
                                ref_reliable=truth[3],pred_reliable=pred[3],
                                abs_width_cm=abs(truth[1]-pred[1]) if truth[3] and pred[3] else np.nan))
    x=pd.DataFrame(rows)
    assert len(x)==df.tp.sum()
    keys=['point','budget','sample_id','condition','ref_cm']
    cols=['abs_center_cm','abs_relative_height','abs_width_cm']
    old=x[x.model=='PhysRoute'][keys+cols+['pred_cm']].rename(columns={k:'base_'+k for k in cols+['pred_cm']})
    x=x.merge(old,how='left',on=keys,validate='many_to_one')
    for k in cols:x['delta_'+k]=x[k]-x['base_'+k]
    x.to_csv(T/'shape_peaks.csv',index=False)
    x=pd.concat([x,x[x.condition!='clean'].assign(condition='degraded_mean')],ignore_index=True)
    out=[]
    for group,block in x.groupby(['point','budget','model','condition']):
        pt,b,model,c=group
        for k in cols:
            for which,y in [('matched',block),('common',block),('new_reference_identity',block[block.base_pred_cm.isna()])]:
                v=y.dropna(subset=['delta_'+k if which=='common' else k])
                out.append(dict(point=pt,budget=b,model=model,condition=c,metric=k,subset=which,
                                n_peaks=len(v),n_species=v.species.nunique(),n_specimens=v.sample_id.nunique(),
                                mae=v[k].mean(),base_mae=v['base_'+k].mean() if which=='common' else np.nan,
                                paired_delta=v['delta_'+k].mean() if which=='common' else np.nan))
    pd.DataFrame(out).to_csv(T/'shape_summary.csv',index=False)
    print(len(rows),'matched peak events, including baselines, both budgets and permutations')


if __name__=='__main__': run()

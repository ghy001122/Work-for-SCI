"""Read-only audit of exact maximum-score ties. Neither weights nor releases are rewritten."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tables'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/original')]
from physics import raman_ir,support_window,deformation,RAMAN

def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def allowed(meta,n,family,scope):
    slot,band,kind,_=meta.T
    ok=slot<n
    if scope=='bands':ok&=band>0
    if scope=='whole':ok&=band==0
    if family!='both':ok&=np.isin(kind,[0,{'linear':1,'log':2,'zero':0}[family]])
    ok[0]=True
    return ok

def main():
    ids=load(ROOT/'cache/replay_internal_truth.npz')['ids']
    masks={};ram_mask={}
    for f in range(4):
        a=load(ROOT/'cache'/f'stress_s2026_f{f}_library.npz')
        for s,ir,m in zip(a['ids'],a['ir_mask'],a['mask']):
            masks[s]=raman_ir(np.zeros_like(ir,dtype=float),ir)[1];ram_mask[s]=m
    choices=[];cal=pd.read_csv(T/'calibration_s2026.csv').set_index(['fold','point','score_half','method'])
    for f in range(4):
        gpu=load(ROOT/'cache'/f'predict_s2026_f{f}_output.npz')
        branch=json.loads((ROOT/'configs'/f'branch_s2026_f{f}.json').read_text())
        for n,text in enumerate(gpu['names']):
            name=text.split('/')[-1];pt,hh,_=name.split('_'); h=int(hh[1:])
            a=load(ROOT/'cache/seed2026'/f'fold{f}/outer/source'/name)
            if int(a['half'])!=h:continue
            i=int(a['index']);sid=ids[i];meta=a['meta'];det=a['features'][:,0,:2].mean(1);donors=ids[a['donors']]
            configs={'multi_zero':(5,'zero','bands'),'multi_linear':(5,'linear','bands'),'multi_log':(5,'log','bands'),
                     'single_linear':(1,'linear','bands'),'single_log':(1,'log','bands'),'samepool_det':(branch['pool'],branch['kind'],'all')}
            chall=branch['challenger']
            if chall['kind']!='historical27':configs['challenger']=(chall['pool'],chall['kind'],chall['scope'])
            options={m:(det,allowed(meta,*v),m) for m,v in configs.items()}
            for m in ['MLP','Transformer']:
                for p in range(4):options[m if p==0 else m+'_perm'+str(p)]=(gpu[m][n,:len(meta),p],options['samepool_det'][1],m)
            for m,(sc,mask,controller) in options.items():
                cap=cal.loc[f,pt,h,controller].cut;high=sc[mask].max()
                ties=np.flatnonzero(mask&(sc==high)) if high>cap else np.array([0])
                first=int(ties[0]);new=first
                if len(ties)>1:
                    def key(j):
                        slot,b,k,step=meta[j];d=donors[slot]
                        if k:
                            ok=(RAMAN>374)&(RAMAN<1428)&ram_mask[d]&ram_mask[donors[0]]&masks[d]&masks[donors[0]]&masks[sid]
                            window=support_window(ok,b)
                            delta=deformation(window,step,k);rms=float(np.sqrt(np.mean(delta[window>0]**2)))
                        else:rms=0.
                        return (j!=0,rms,int(slot),int(b),int(j))
                    new=int(min(ties,key=key))
                choices.append((f,pt,sid,m,len(ties),first,new))
    allrows=pd.DataFrame(choices,columns=['fold','point','id','method','tied_maxima','published_tie_order','rms_tie_order'])
    grouped=[]
    for (pt,m),g in allrows.groupby(['point','method']):
        grouped.append(dict(point=pt,method=m,queries=len(g),above_cut_ties=(g.tied_maxima>1).sum(),
                       changed_rms_choice=(g.published_tie_order!=g.rms_tie_order).sum()))
    table=pd.DataFrame(grouped)
    print(table[table.above_cut_ties>0].to_string(index=False));print('formal choices checked',len(allrows),'different',sum(allrows.published_tie_order!=allrows.rms_tie_order))
    table.to_csv(T/'tie_order_audit.csv',index=False)
    allrows[allrows.tied_maxima>1].to_csv(T/'tie_order_cases.csv',index=False)
if __name__=='__main__':main()

"""Six training-only cells, permutation controls, fixed 27-map reference and registered branch selection."""
import argparse, time, json
import numpy as np
import pandas as pd
from common import RUN,DESIGN,ROOT,cohort,load_npz,save_json,atomic_frame
from prepare import cpath
from analysis_tools import collect,eligible,choice,utility
from physics import raman_ir
from diagnostic_metadata import budgets

def history(d,i,ds,source):
    import sys
    sys.path.insert(0,str(ROOT/'work/s0-v32-20261202/SpectroGen_S0'))
    from historical_27 import build_warps,peak_component
    j=int(ds['donors'][0]);m=d.mask[j];y=d.raman[j].astype(float)
    amp=np.dot(ds['anchor_donor'][m],y[m])/max(y[m]@y[m],1e-12)
    p,mq=raman_ir(d.ir[i],d.ir_mask[i]);dp,md=raman_ir(d.ir[j],d.ir_mask[j])
    peak=peak_component(y,m)*amp*ds['gain']
    choices,scores,_,_=build_warps(d.axis,m&mq&md,p,dp,peak,source,source)
    k=int(np.argmax(scores))
    return choices[k],k

def run_fold(d,roster,seed,f):
    blocks={};truth_groups={};prints=[];species_rows=[];samples=[];peaks=[];fps=[];historyrows=[]
    diag=(f==0 and seed==2026)
    for group in range(3):
        base=cpath(seed,f,f'inner{group}')
        if not (base/'complete.json').is_file(): raise FileNotFoundError(base/'complete.json')
        for file in sorted((base/'source').glob('*.npz')):
            a=load_npz(file);i=int(a['index']);truth_groups[i]=group
            spectra=load_npz(base/'spectra'/file.name)['pred']; labs=load_npz(base/'labels'/file.name)['metrics']
            feat=a['features'];meta=a['meta'];scores=feat[:,:,:2].mean(2)
            h,idx=history(d,i,a,spectra[0])
            historyrows.append((i,h,spectra[0],idx))
            for pool,kind,scope in [(p,k,'bands') for p in (1,5) for k in ('zero','linear','log')]+[(1,k,'whole') for k in ('linear','log')]:
                valid=eligible(meta,pool,kind,scope)
                for policy,vals in [('identity',None),('real',scores[:,0]),('perm1',scores[:,1]),('perm2',scores[:,2]),('perm3',scores[:,3]),('oracle',utility(labs))]:
                    j=0 if vals is None else choice(vals,valid)
                    blocks.setdefault((pool,kind,scope,policy),[]).append((i,spectra[j],spectra[0],j))
    blocks[1,'historical27','whole','real']=historyrows
    for (p,k,s,policy),records in blocks.items():
        m,sm,sp,t,u=collect(d,roster,records,inner=truth_groups)
        tags=dict(seed=seed,fold=f,pool=p,shape=k,scope=s,policy=policy,point='fp130',background='LP10')
        if k=='zero' and p==1 and policy=='identity': ref=sp.set_index('species').macro_f1
        diff=sp.set_index('species').macro_f1-ref
        m.update(species_win=int((diff>0).sum()),species_tie=int((diff==0).sum()),species_loss=int((diff<0).sum()))
        prints.append(dict(**tags,**m))
        if diag:
            for frame,bag in [(sm,samples),(sp,species_rows),(t,peaks),(u,fps)]:
                if len(frame):bag.append(frame.assign(**tags))
    frame=pd.DataFrame(prints); tdir=RUN/'tables'
    ref=frame.query("pool==1 and shape=='zero' and policy=='identity'").iloc[0]
    def record(pool,kind,method):
        x=frame[(frame.pool==pool)&(frame['shape']==kind)&(frame.scope=='bands')]
        return x[x.policy.str.startswith(method)][['macro_f1','rmse','Q','appd']].mean()
    multi=any((record(5,k,'oracle').Q>record(1,k,'oracle').Q or record(5,k,'oracle').macro_f1-record(1,k,'oracle').macro_f1>=.010)
          and (record(5,k,'real').macro_f1>record(5,k,'perm').macro_f1 or record(5,k,'real').Q>record(5,k,'perm').Q) for k in ('linear','log'))
    pool=5 if multi else 1
    lin,log=record(pool,'linear','real'),record(pool,'log','real')
    lp=blocks[pool,'linear','bands','real'];kp=blocks[pool,'log','bands','real']
    assert [x[0] for x in lp]==[x[0] for x in kp]
    common_log=collect(d,roster,[(x[0],x[1],y[1],x[3]) for x,y in zip(kp,lp)],inner=truth_groups)[0]
    shape='both' if log.macro_f1-lin.macro_f1>=-.010 or log.rmse<lin.rmse or common_log['appd']<common_log['anchor_common_appd'] else 'linear'
    choices=frame[frame.policy=='real'].copy()
    feas=choices[choices.actual_fp<=1.3]
    best=(feas.sort_values(['Q','recall','actual_fp'],ascending=[False,False,True]) if len(feas) else choices.sort_values(['actual_fp','Q'],ascending=[True,False])).iloc[0]
    lock=dict(seed=seed,fold=f,pool=pool,kind=shape,scope='all',challenger=dict(pool=int(best.pool),kind=str(best['shape']),scope=str(best.scope),policy='real'),
         train_species=sorted(set(truth_groups and d.species[list(truth_groups)])),selection='training-only held species across three groups')
    save_json(RUN/'configs'/f'branch_s{seed}_f{f}.json',lock)
    frame=budgets(frame)
    atomic_frame(tdir/f'diagnostic_seed{seed}_fold{f}.csv',frame)
    if diag:
        atomic_frame(tdir/'step1_diagnostic.csv',frame)
        for name,arr in [('specimens',samples),('species',species_rows),('peaks',peaks),('unmatched',fps)]:
            if arr:atomic_frame(tdir/f'step1_{name}.csv',pd.concat(arr,ignore_index=True))
        picked=frame[(frame.scope=='bands') & frame.policy.isin(['real','oracle'])]
        lines=['# 训练侧候选诊断','','Seed 2026，Fold-0 的 66 个训练种分三组留出，使用折内 LP10 背景。真实 IR、三组固定异种置换与事后最优共用候选谱。','',
          '|供体数|频移|选择|物种宏 F1|RMSE|实际 FP/谱|找回／丢失真峰|','|---:|---|---|---:|---:|---:|---:|']
        lines.extend(f'|{r.pool}|{r["shape"]}|{r.policy}|{r.macro_f1:.5f}|{r.rmse:.5f}|{r.actual_fp:.4f}|{r.gained}／{r.lost}|' for _,r in picked.iterrows())
        lines.extend(['',f'本折网络使用 {pool} 个供体位置，频移分支为 {shape}。事后最优使用训练侧真值。正式测试的模型选择复用本折判据。','',
         '[完整源表](../tables/step1_diagnostic.csv) · [逐真峰](../tables/step1_peaks.csv) · [逐标本](../tables/step1_specimens.csv)'])
        (RUN/'reports/STEP1_DIAGNOSTIC.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('branch',seed,f,lock['pool'],shape,lock['challenger'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2026);p.add_argument('--fold',nargs='+',type=int,default=[0,1,2,3]);a=p.parse_args()
    d,r=cohort(a.seed)
    for f in a.fold:run_fold(d,r,a.seed,f)

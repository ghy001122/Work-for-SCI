"""Reconstruct the G3 fixed-arm decision and Brier scores from tabular records.
Only NumPy and pandas are required. No model inference or weights are loaded.
"""
from pathlib import Path
import numpy as np
import pandas as pd
T=Path(__file__).resolve().parents[1]/'tables'
def ids(x):
    return set(str(x).split()) if pd.notna(x) else set()
def b_contrasts():
    v=pd.read_csv(T/'g3_b_views.csv')
    y=pd.read_csv(T/'g3_b_release.csv',dtype={'fold':str})
    out=[]
    for label,g in [('clean',v[v.c==0]),('degraded',v[v.c!=0])]:
        s=g.groupby(['panel','fold','species','c']).agg(tp=('tp','sum'),fp=('fp','sum'),nt=('truth','sum'),
            n=('i','size'),zero=('zero','sum')).reset_index()
        den=s.tp+s.fp+s.nt
        s['F1']=np.where(den>0,2*s.tp/den.clip(lower=1),1.)
        s['macro_fp']=s.fp/s.n;s['macro_zero']=s.zero/s.n
        m=s.groupby(['fold','species','panel'])[['F1','macro_fp','macro_zero']].mean().unstack('panel').sort_index()
        assert len(m)==88 and (m.groupby(level=0).size()==22).all()
        for role,sub in g.groupby('panel'):
            rec=y[(y.scope==label)&(y.fold=='all')&(y.panel==role)].iloc[0]
            assert abs(sub.rmse.mean()-rec.view_mean_rmse)<1e-12
            assert abs(sub.groupby(['species','c']).rmse.mean().mean()-rec.macro_rmse)<1e-12
        rng=np.random.default_rng(2026)
        idx=np.hstack([rng.integers(i*22,(i+1)*22,(10000,22)) for i in range(4)])
        for key in ('F1','macro_fp','macro_zero'):
            for role in ['original','revised']:
                e=y[(y.scope==label)&(y.fold=='all')&(y.panel==role)][key].item()
                assert abs(m[key][role].mean()-e)<1.e-12
            d=(m[key]['revised']-m[key]['original']).to_numpy()
            lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
            rec=dict(scope=label,metric=key,n=88,delta=d.mean(),lower=lo,upper=hi,
                     higher=(d>1.e-12).sum(),equal=(abs(d)<=1.e-12).sum(),lower_count=(d< -1.e-12).sum(),
                     omit_max_abs=np.delete(d,np.argmax(abs(d))).mean())
            for f in range(4):rec['omit_fold'+str(f)]=d[m.index.get_level_values(0)!=f].mean()
            out.append(rec)
    pd.DataFrame(out).to_csv(T/'g3_b_paired.csv',index=False)
def run():
    v=pd.read_csv(T/'g3_universe.csv',dtype={'hits':str})
    x=pd.read_csv(T/'g3_fixed_summary.csv').set_index('arm')
    assert not v.duplicated(['arm','i','c']).any()
    tpl=v[v.arm=='template'].set_index(['i','c']).sort_index()
    assert len(tpl)==640 and tpl.fixed.sum()==208
    for k,g in v.groupby('arm'):
        a=g.set_index(['i','c']).sort_index()
        assert a.index.equals(tpl.index) and (a.fixed==tpl.fixed).all()
        idx=tpl.fixed==1
        assert np.array_equal(a[~idx][['tp','fp']],tpl[~idx][['tp','fp']])
        new=[ids(j)-ids(t) for j,t in zip(a[idx].hits,tpl[idx].hits)]
        lost=[ids(t)-ids(j) for j,t in zip(a[idx].hits,tpl[idx].hits)]
        nadd=sum(map(len,new));ndrop=sum(map(len,lost))
        grouped=g.groupby(['species','c'])[['tp','fp','nref']].sum().to_numpy()
        den=grouped.sum(axis=1)
        f1=np.divide(2*grouped[:,0],den,out=np.ones(len(den)),where=den!=0).mean()
        fp=g.groupby(['species','c']).fp.mean().mean()
        for field,value in [('TP',a.tp.sum()),('FP',a.fp.sum()),('F1',f1),('macro_fp',fp),
                            ('view_mean_rmse',a.rmse.mean()),('macro_rmse',g.groupby(['species','c']).rmse.mean().mean()),
                            ('gained',nadd),('lost',ndrop),('net',nadd-ndrop)]:
            assert abs(x.loc[k,field]-value)<1e-12,(k,field,value)
        if k in ['ot','cfm','template']:
            print(k,nadd,ndrop,nadd-ndrop,round(f1,8),a.fp.sum(),flush=True)
    p=pd.read_csv(T/'g3_candidates.csv.gz')
    r=pd.read_csv(T/'g3_calibration.csv')
    for panel,g in p[(p.c>0)&p.supported].groupby('panel'):
        for pred,y in [('raw_direct','direct'),('post_direct','direct'),('post_repair','repairable'),
                       ('ot_p','ot_success'),('cfm_p','cfm_success')]:
            ref=r[(r.panel==panel)&(r.scope=='degraded')&(r.subset=='candidates')&(r.estimator==pred)].iloc[0]
            assert int(ref.n)==len(g)
            assert abs(((g[pred]-g[y])**2).mean()-ref.brier)<1e-7
            assert abs(g[y].var(ddof=0)-ref.constant)<1e-12
    b_contrasts()
    print('G3_REPLAY_OK',len(x),'arms',len(v),'view records',len(p),'candidate records')
if __name__=='__main__':run()

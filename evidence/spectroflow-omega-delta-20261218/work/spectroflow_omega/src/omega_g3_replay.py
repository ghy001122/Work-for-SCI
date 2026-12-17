"""Numerical reconstruction from the compact incident, candidate and peak ledgers."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'scores';T=ROOT/'tables';L=ROOT/'locks/g3_uq'
def run():
    views=pd.read_csv(A/'g3_views.csv')
    v=views[views.c>0].copy()
    a=pd.read_csv(A/'g3_reference_peaks.csv.gz')
    x=pd.read_csv(A/'g3_shift_views.csv.gz')
    m=pd.read_csv(T/'g3_endpoints.csv').set_index('metric').value
    assert len(v)==640 and len(x)==4*640 and len(a)==4*794
    keys=['i','nu']
    assert (a.groupby(keys).c.nunique()==4).all()
    h=a.groupby(keys)[['omega','historical','reg_only','S']].max()
    assert h.historical.sum()==537
    z=a.assign(gained=(a.omega>0)&(a.S==0),lost=(a.S>0)&(a.omega==0)).groupby(['i','c'])[['gained','lost']].sum()
    assert np.array_equal(z.reindex(v.set_index(['i','c']).index,fill_value=0),v[['gained','lost']])
    assert v.tp.sum()-v.tp_S.sum()==v.gained.sum()-v.lost.sum()==m['net_tp']
    assert int(((h.omega>0)&h.historical).sum())==m['hard537']
    assert int(h.reg_only.sum())==m['shift_release_unique']
    reg=x[x.arm=='reg'].set_index(['i','c']).sort_index()
    tpl=x[x.arm=='template'].set_index(['i','c']).sort_index()
    assert reg.index.equals(tpl.index) and reg.category.equals(tpl.category)
    assert reg.tp.sum()-tpl.tp.sum()==m['shift_net_tp']
    same=reg.changed_graph==0
    assert (reg.loc[same,'tp']==tpl.loc[same,'tp']).all()
    summary=pd.read_csv(T/'shift.csv',dtype={'fold':str})
    sr=summary[(summary.arm=='reg')&(summary.fold=='all')].iloc[0]
    for k in [q for q in reg if q.startswith('changed_')]:
        assert int(sr[k])==int(reg[k].sum())
    candidates=pd.read_csv(A/'g3_add_menu.csv.gz')
    good=candidates[(candidates.valid==1)&(candidates.supported==1)&
                    candidates.gained.notna()&candidates.lost.isna()&(candidates.delta_fp<=0)]
    assert np.array_equal(good.index,candidates[candidates.success==1].index)
    def num(t):return len(t[['i','c']].drop_duplicates())
    issued=v[v.slot>=2][['i','c','family','kind']].rename(columns={'family':'k','kind':'arm'})
    selected=good.merge(issued,on=['i','c','k','arm'],validate='one_to_one')
    steps=[num(good),num(good[good.top==1]),num(good[(good.top==1)&(good.arm=='reg')]),num(selected)]
    assert np.array_equal(steps,pd.read_csv(ROOT/'figures/g3_funnel.csv').n)
    mu=reg.mu.where(reg.published.astype(bool),tpl.mu)
    delta=(abs(mu-reg.local_target)-abs(tpl.mu-tpl.local_target)).mean()
    assert abs(delta-m['shift_mae_diff'])<1e-10
    # Recompute species maxima and order statistics without the kit or the
    # calibration locks as numerical inputs, directly from both peak ledgers.
    side=pd.read_csv(A/'g3_split.csv.gz')
    main=pd.read_csv(A/'g3_empirical.csv.gz')
    uq=pd.read_csv(T/'uq.csv',dtype={'fold':str})
    for f in range(4):
        cal=pd.read_csv(L/f'f{f}_split_cal.csv.gz')
        inner=pd.read_csv(L/f'f{f}_inner_position.csv.gz')
        test=side[side.fold==f]
        assert set(cal.species).isdisjoint(test.species)
        for level in [.8,.9]:
            for role,strict in [('matched',False),('joint',True)]:
                train=cal if strict else cal[np.isfinite(cal.error)]
                held=test if strict else test[np.isfinite(test.error)]
                scores=np.sort(train.groupby('species').error.max().to_numpy())
                rank=math.ceil(level*(len(scores)+1))
                radius=np.r_[scores,np.inf][rank-1]
                err=held.groupby('species').error.max()
                row=uq[(uq.fold==str(f))&(uq.level==level)&(uq.track=='split_'+role)].iloc[0]
                assert row['rank']==rank and row.radius==radius
                assert abs(row.coverage-(err<=radius).mean())<1e-10
                assert abs(row.detected_coverage-((err<=radius)&np.isfinite(err)).mean())<1e-10
            v=main[(main.fold==f)&(main.level==level)]
            scores=np.sort(inner.error[np.isfinite(inner.error)].to_numpy())
            radius=np.r_[scores,np.inf][math.ceil(level*(len(scores)+1))-1]
            assert np.all(v.radius==radius)
            e=abs(v.nu-v.associated)
            assert np.array_equal(e<=radius,v.covered)
    p=pd.read_csv(A/'g3_presence.csv.gz')
    c=pd.read_csv(T/'g3_calibration.csv',dtype={'bin':str})
    for scope,a in [('degraded',p[p.c>0]),('clean',p[p.c==0]),('all',p)]:
        r=c[(c.scope==scope)&(c.bin=='all')].iloc[0]
        assert abs(((a.probability-a.matched)**2).mean()-r.brier)<1e-10
    print('G3_REPLAY_OK',m.to_dict(),flush=True)
if __name__=='__main__':run()

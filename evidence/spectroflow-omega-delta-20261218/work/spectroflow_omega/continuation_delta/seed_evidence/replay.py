"""Retrospective seed diagnostics on internal candidate scores. No new actions or spectra."""
from pathlib import Path
import os, json, sys
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[env]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
D=R.parents[2]/'spectroflow_delta'
sys.path.insert(0,str(D/'src'))
from peaknet import forward,SEEDS
from scipy.special import expit
import numpy as np
import pandas as pd

def forward_scores():
    lock=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))
    assert lock['seeds']==SEEDS==[2026,2027,2028]
    assert (D/'locks/SEALED.json').exists()
    frames=[]
    for f in range(4):
        group='0123'.replace(str(f),'')
        recipe=lock['choices'][f]['Delta']['recipe']
        with np.load(D/'cache/obs'/f't{group}_q{f}_strict.npz',allow_pickle=False) as z:
            obs={k:z[k] for k in ('features','local','edge','valid','keep','simple','i','c')}
        use=obs['valid']&(obs['c'][:,None]>0)
        row,k=np.nonzero(use)
        assert len(np.unique(row))==160
        ix=(row,k)
        o=expit(forward(group,obs,recipe)[...,:2])
        prior=obs['simple'][ix]
        beta=[0,.75,.55,.85][recipe]
        data=dict(fold=f,row=row,k=k,i=obs['i'][row],c=obs['c'][row],keep=obs['keep'][ix],prior=prior)
        for key,prob in zip([str(s) for s in SEEDS]+['ensemble'],[*o,o.mean(0)]):
            p,q=prob[ix].T
            score=np.where(data['keep'],p,.88*p+.12*q)
            data['raw_'+key]=score
            data['blend_'+key]=(beta*score+(1-beta)*prior).clip(.001,.999)
        frames.append(pd.DataFrame(data))
    return pd.concat(frames,ignore_index=True)

def attach(scores,anchors):
    keys=['fold','row','i','c','k']
    cols=['assigned','removed'] if anchors else ['safe','chosen_first','rerender']
    name='candidate_anchors' if anchors else 'candidate_templates'
    z=pd.read_csv(D/'scores'/(name+'.csv'),usecols=keys+cols+['score','simple_score','species','supported'],
                  float_precision='round_trip').query('c>0')
    a=scores[scores.keep==anchors].merge(z,how='outer',on=keys,validate='one_to_one',indicator=True)
    assert a._merge.eq('both').all()
    np.testing.assert_allclose(a.blend_ensemble,a.score,atol=1e-7,rtol=0)
    np.testing.assert_allclose(a.prior,a.simple_score,atol=1e-7,rtol=0)
    return a.sort_values(keys)

def rank(t,methods):
    assert t.rerender.all() and len(t)==19914
    rows=[]
    for (f,r),a in t.groupby(['fold','row']):
        y=a.safe.to_numpy(bool)
        neg=(~y)&a.supported.to_numpy(bool)
        x=a[methods].to_numpy().T
        # Columns follow the candidate index. argmax picks the first index on a tie.
        winner=x.argmax(1)
        assert (a.chosen_first==1).sum()==1 and a.chosen_first.iloc[winner[methods.index('blend_ensemble')]]==1
        if not (y.any() and neg.any()):continue
        assert a.supported.to_numpy(bool)[y].all()
        pos=x[:,y,None];bad=x[:,None,neg]
        auc=((pos>bad)+.5*(pos==bad)).mean((1,2))
        item=dict(fold=f,species=a.species.iloc[0],c=int(a.c.iloc[0]))
        which=dict(zip(methods,winner))
        for j,col in enumerate(methods):
            item[col+'_auc']=auc[j];item[col+'_first']=int(y[winner[j]])
        for mode in ('raw','blend'):
            top=[which[mode+'_'+str(s)] for s in SEEDS]
            item[mode+'_distinct']=len(set(top))
            item[mode+'_all_safe']=int(y[top].all())
            item[mode+'_any_safe']=int(y[top].any())
            item[mode+'_out_of_votes']=int(which[mode+'_ensemble'] not in top)
        rows.append(item)
    z=pd.DataFrame(rows)
    assert len(z)==536 and z.species.nunique()==88
    # Fixed complete-cohort weights for every subpopulation.
    z['weight']=1/(88*z.groupby(['fold','species']).c.transform('nunique')*z.groupby(['fold','species','c']).c.transform('size'))
    assert abs(z.weight.sum()-1)<1e-12
    return z

def summarize(z,methods):
    groups=['fold','species']
    metrics=[a+'_'+k for a in methods for k in ('first','auc')]
    sp=z.groupby(groups+['c'])[metrics].mean().groupby(level=groups).mean().reset_index()
    assert sp.groupby('fold').size().tolist()==[22]*4
    sp.to_csv(R/'species.csv',index=False)
    rng=np.random.default_rng(2026)
    draws=np.hstack([rng.integers(22*j,22*(j+1),size=(10000,22)) for j in range(4)])
    rows=[]
    for a in methods:
        row=dict(method=a,views=len(z),species=len(sp),raw_safe_count=int(z[a+'_first'].sum()))
        for suffix in ['first','auc']:
            key=a+'_'+suffix
            d=(sp[key]-sp['prior_'+suffix]).to_numpy()
            lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
            row[suffix]=sp[key].mean()
            assert abs(row[suffix]-z.weight@z[key])<1e-13
            row.update({suffix+'_minus_prior':d.mean(),suffix+'_lo':lo,suffix+'_hi':hi})
        rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv(R/'scores.csv',index=False)
    print(out.round(6).to_string(index=False))
    def interval(x):
        means=z.assign(effect=x).groupby(groups+['c']).effect.mean().groupby(level=groups).mean()
        assert means.index.equals(sp.set_index(groups).index)
        np.testing.assert_allclose(means.mean(),x@z.weight,atol=1e-14,rtol=0)
        return np.quantile(means.to_numpy()[draws].mean(1),[.025,.975])
    rows=[]
    for mode in ('raw','blend'):
        col=mode+'_distinct'
        for label,mask in [('unanimous',z[col]==1),('disagree',z[col]>1),('two_to_one',z[col]==2),
                           ('all_different',z[col]==3),('all',z[col]>0)]:
            a=z.loc[mask]
            if not len(a):continue
            w=a.weight
            hit=a.blend_ensemble_first
            physical=a.prior_first
            lo,hi=interval(mask*(z.blend_ensemble_first-z.prior_first))
            rows.append(dict(agreement_basis=mode,group=label,n=len(a),raw_rate=len(a)/len(z),species=a.species.nunique(),
                macro_share=w.sum(),ensemble_fused_hit_count=hit.sum(),prior_hit_count=physical.sum(),
                fused_only=((hit==1)&(physical==0)).sum(),prior_only=((physical==1)&(hit==0)).sum(),
                macro_fused_first=(hit@w)/w.sum(),macro_prior_first=(physical@w)/w.sum(),
                contribution_to_fused_gap=(hit-physical)@w,contribution_to_raw_gap=(a.raw_ensemble_first-physical)@w,
                fused_gap_contribution_lo=lo,fused_gap_contribution_hi=hi,
                contribution_to_fused_auc=(a.blend_ensemble_auc-a.prior_auc)@w,
                ensemble_not_voted=a[mode+'_out_of_votes'].sum(),
                every_seed_safe=a[mode+'_all_safe'].sum(),at_least_one_seed_safe=a[mode+'_any_safe'].sum()))
    agg=pd.DataFrame(rows)
    for group,v in agg.groupby('agreement_basis'):
        for metric in ('macro_share','contribution_to_fused_gap','contribution_to_raw_gap','contribution_to_fused_auc'):
            q=v.set_index('group')[metric]
            np.testing.assert_allclose([q.unanimous+q.disagree,q.two_to_one+q.all_different],[q['all'],q.disagree],atol=1e-13,rtol=0)
    agg.to_csv(R/'agreement.csv',index=False)
    print(agg[['agreement_basis','group','n','macro_share','prior_only','fused_only','contribution_to_fused_gap',
               'contribution_to_raw_gap','contribution_to_fused_auc']].round(6).to_string(index=False))
    return out,agg

def write_summary(out,agg,retention):
    scores=out.set_index('method')
    group=agg.set_index(['agreement_basis','group'])
    first=group.loc[('raw','unanimous')]
    full=group.loc[('blend','all')]
    same=group.loc[('blend','unanimous')]
    split=group.loc[('blend','disagree')]
    other=group.loc[('blend','all_different')]
    eff=scores.loc['blend_ensemble']
    def estimate(r):return f"{r.contribution_to_fused_gap:+.6f} [{r.fused_gap_contribution_lo:+.6f}, {r.fused_gap_contribution_hi:+.6f}]"
    rows=[]
    for s in [*SEEDS,'ensemble']:
        a,b=(scores.loc[f'{name}_{s}'] for name in ('raw','blend'))
        rows.append(f'| {s} | {a.auc:.6f} | {a["first"]:.6f} | {b.auc:.6f} | {b["first"]:.6f} |')
    r=retention[retention.removed==1].set_index('method')
    d=r.loc['blend_ensemble']
    text=f"""# Does seed disagreement explain the first-choice deficit?

All three neural scores selected a safe first line less often than the fixed physical rule. Explicit blending with that rule raised first-choice safety for each seed. Every blended score still had lower first-choice safety and higher pairwise discrimination than the physical rule. The rule reached an AUC of {scores.loc['prior','auc']:.6f} and a safe first-choice rate of {scores.loc['prior','first']:.6f}.

| Seed | Neural AUC | Neural safe first | Blended AUC | Blended safe first |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The three first choices agreed on {first.n:.0f} of {full.n:.0f} views ({first.raw_rate:.2%}) before explicit blending and {same.n:.0f} ({same.raw_rate:.2%}) afterward. We grouped views by agreement **after** blending. The contribution to the ensemble minus rule difference in first-choice safety was {estimate(same)} for the unanimous group and {estimate(split)} for the {split.n:.0f} views with disagreement. The unrounded contributions sum to {eff.first_minus_prior:+.6f}. The latter group carried {split.macro_share:.2%} of the analysis weight. In the {other.n:.0f} views with three different first choices, only the rule succeeded on {other.prior_only:.0f} views and only the ensemble succeeded on {other.fused_only:.0f}. These groups share species. Their differences describe association with disagreement and cannot establish that changing agreement would improve accuracy.

The original editor removed {d.peaks:.0f} parent detections across all degraded views, of which {d.matched:.0f} had a reference match. Mean retention scores on this fixed set were {r.loc['raw_ensemble','mean_score']:.6f} before explicit blending and {d.mean_score:.6f} afterward. These are scores on selected cases. They do not estimate calibration across the parent population.

## Methods

We replayed the locked fold-specific weights for the three seeds on internal strict inputs. Neural scores combined occupancy and reach with weights 0.88 and 0.12 for additions and used occupancy alone for parent detections. Blending used the original fold-specific coefficient. The ensemble averaged the three sigmoid outputs before blending. We reproduced every recorded candidate and retention score to absolute tolerance 1e-7 and reproduced the ensemble's first candidate in every degraded view. We performed no fit, new action selection or spectrum generation.

Analysis used the {eff.views:.0f} degraded views with both positive and negative supported additions across {eff.species:.0f} species. A safe unshifted addition gained a match, preserved all existing matches and did not increase false positives. The first candidate was ranked without the target support mask, with ties resolved by original candidate order. Within-view AUC used supported candidates and half credit for ties. We averaged within species and condition, then across available conditions within each species, then over species. Each contribution retains these exact weights and assigns zero to views outside its group. Brackets give descriptive 95% paired percentile intervals from 10,000 species bootstrap draws stratified by fold, conditional on the trained models and without multiplicity adjustment. The same species and candidates were shared across seeds. The original ensemble remains fixed throughout.

## Reproduction

Run from the project root with the original frozen weights and local caches.

~~~powershell
python -B -X utf8 work/spectroflow_omega/continuation_delta/seed_evidence/replay.py
~~~

[Seed estimates](scores.csv) · [Species-level scores](species.csv) · [Agreement and contributions](agreement.csv) · [Parent detections](retention.csv)
"""
    (R/'README.md').write_text(text,encoding='utf8')

def main():
    scores=forward_scores()
    methods=['prior']+[mode+'_'+str(seed) for mode in ['raw','blend'] for seed in SEEDS+['ensemble']]
    t=attach(scores,False)
    z=rank(t,methods)
    out,agg=summarize(z,methods)
    a=attach(scores,True)
    assert len(a)==866 and a.removed.sum()==204
    # Original removed set fixed across all methods. No new removal decisions.
    ans=[]
    for removed,b in a.groupby('removed'):
        for k in methods:
            ans.append(dict(removed=int(removed),method=k,peaks=len(b),supported=b.supported.sum(),
                matched=b.assigned.sum(),observed=b.assigned.mean(),mean_score=b[k].to_numpy(float).mean()))
    retention=pd.DataFrame(ans)
    retention.to_csv(R/'retention.csv',index=False)
    write_summary(out,agg,retention)
    print('Agreement check complete. All candidate and anchor scores reproduced.')

if __name__=='__main__':main()

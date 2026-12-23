"""Post-lock diagnostics only: cluster-paired contrasts, external wavelength pairs, UQ."""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from ledger_rules import _cells,require
def contrasts(out,external=True):
    d=out/'scores';o=out/'tables';o.mkdir(parents=True,exist_ok=True)
    rows=[]
    def report(track,s,folds=None):
        z=s.unstack(0).sort_index()
        require(z.notna().all().all() and 'V5' in z,'unaligned pairing')
        rng=np.random.default_rng(20261222)
        groups=folds.reindex(z.index).to_numpy() if folds is not None else np.zeros(len(z),int)
        draws=np.concatenate([rng.choice(np.flatnonzero(groups==k),(10000,(groups==k).sum()),replace=True)
                              for k in np.unique(groups)],1)
        for arm in z:
            if arm=='V5':continue
            v=(z.V5-z[arm]).to_numpy()
            lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
            rows.append(dict(track=track,control=arm,n=len(z),V5=z.V5.mean(),baseline=z[arm].mean(),
                             delta=v.mean(),lo=lo,hi=hi,positive_species=int((v>0).sum()),
                             fold_means='|'.join(str(v[groups==k].mean()) for k in sorted(set(groups)))))
    c=pd.read_csv(d/'core_views.csv')
    folds=c.groupby('species').fold.first()
    for name,a in [('clean',c.condition=='clean'),('degraded',c.condition!='clean'),
                   ('without_snr10',~c.condition.isin(['clean','snr10'])),('mask25',c.condition=='mask25'),
                   ('snr10',c.condition=='snr10')]:
        z=_cells(c[a],['method','species','condition'])
        report(name,z.f1.groupby(level=[0,1]).mean(),folds)
    s=pd.read_csv(d/'stress_views.csv')
    z=_cells(s[s.category!='diagnostic'],['model','species','category','unit','repeat'])
    report('stress',z.f1.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean(),folds)
    if external:
        e=pd.read_csv(d/'external_observations.csv',dtype={'observation_id':str})
        for n,a in [(305,e),(303,e[~e.repaired])]:
            report(f'ext{n}',_cells(a,['model','species','wave']).f1.groupby(level=[0,1]).mean())
        a=e[~e.repaired].copy()
        a['f1']=2*a.tp/(a.tp+a.fp+a.n_ref).replace(0,np.nan);a['f1']=a.f1.fillna(1.)
        t=a.pivot(index=['species','specimen_id'],columns=['model','wave'],values='f1')
        pairs=[]
        for w,expected in [(780,238),(785,104)]:
            x=t[[('V5',w),('S',w),('V5',532),('S',532)]].dropna()
            require(len(x)==expected,'wavelength scope')
            v=x['V5',w]-x['S',w];b=x['V5',532]-x['S',532]
            pairs.append(pd.DataFrame(dict(wave=w,effect_wave=v,effect_532=b,difference=v-b)).reset_index())
        pd.concat(pairs,ignore_index=True).to_csv(o/'paired_wavelength.csv',index=False)
    pd.DataFrame(rows).to_csv(o/'contrast.csv',index=False)

def uncertainty(project,out,device):
    from start import Fit,read
    from project_io import load_role,train_roles
    from uq import split_conformal,empirical,spectrum_scores
    with np.load(out/'scoring/frozen_core.npz') as v:
        data={k:v[k] for k in ['i','c','ids','y','ym','V5']}
    with np.load(project/'runs/RPA-Former-Final/cache/inputs2026.npz') as z:
        require(np.array_equal(z['ids'],data['ids']),'ID mismatch')
        sp,fold=z['species'],z['fold']
    def scores(i,c,x):
        a=c!=0;k=i[a]
        return spectrum_scores(x[a],data['y'][k],data['ym'][k],sp[k])
    rows=[]
    for q in range(4):
        t='0123'.replace(str(q),'');cal=(q+1)%4;sub=t.replace(str(cal),'')
        pick=read(out/'locks'/f'fold{q}.json')['recipe']
        train={}
        for r in train_roles(t):
            with np.load(out/'inner'/str(q)/pick/(r+'.npz')) as f:
                train.update(scores(f['i'],f['c'],f['published']))
        test=fold[data['i']]==q
        a=scores(data['i'][test],data['c'][test],data['V5'][test])
        empirical_results=empirical(train,a)
        # Strict recipe A and split fixed independently of selected deployment model.
        # Same sub-scope checkpoint for calibration and test.
        role=f't{sub}_q{q}_strict';job=Fit(project,out,device,'A','full',True)
        d=load_role(project,role,allowed=sub,locked=True,k=job.cfg['k'])
        pred=job.predict(sub,d)
        with np.load(out/'inner'/str(q)/'A'/f't{sub}_q{cal}.npz') as f:
            u=scores(f['i'],f['c'],f['published'])
        strict=split_conformal(u,scores(d['i'],d['c'],pred['published']),fit_species=set(sp[np.isin(fold,list(map(int,sub)))]),
                           cal_model='fixed_A_'+sub,test_model='fixed_A_'+sub)
        for row in empirical_results+strict:rows.append(dict(outer=q,**row))
    pd.DataFrame(rows).to_csv(out/'tables/uq.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--project',type=Path);p.add_argument('--device',default='cuda')
    p.add_argument('--internal',action='store_true');a=p.parse_args()
    contrasts(a.out,not a.internal)
    if a.project:uncertainty(a.project,a.out,a.device)

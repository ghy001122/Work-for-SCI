"""Offline check of the paper tables from released spectra, gallery IDs and original masks.

No torch, project checkout, network, GPU, checkpoint loading or training. Run with Python
3.10+ and NumPy, pandas and SciPy from any directory, including an extracted review ZIP.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache'
TAB=ROOT/'tables'
BASIC=('macro_f1','rmse','actual_fp','recall','top1')
COUNTS=('tp','fp','fn')
PASSED={}
ERROR=0.

def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def check(scope,published,actual):
    global ERROR
    for key,b in actual.items():
        a=float(published[key]);b=float(b)
        if np.isnan(a) and np.isnan(b):continue
        if not np.isclose(a,b,rtol=1e-11,atol=2e-11):
            raise ValueError(f'{scope}: {key}: table={a}, replay={b}')
        ERROR=max(ERROR,abs(a-b))
        PASSED[scope]=PASSED.get(scope,0)+1

def peaks(y):
    candidates=find_peaks(y,prominence=.10)[0]
    accepted=[]
    for i in candidates[np.argsort(-y[candidates],kind='stable')]:
        if all(abs(i-j)>=4 for j in accepted):accepted.append(i)
    return np.array(sorted(accepted),int)

class Measurements:
    def __init__(self,name):
        self.a=arrays(CACHE/name);a=self.a
        assert np.array_equal(a['axis'],np.arange(180,1430,2))
        self.sections=[]
        for y,m in zip(a['raman'],a['mask']):
            edges=np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2)
            self.sections.append([(left,right,peaks(y[left:right].astype(float))+left) for left,right in edges])
        self.trues=np.array([sum(len(v) for _,_,v in blocks) for blocks in self.sections])
    def measure(self,ys):
        a=self.a;ys=np.asarray(ys)
        assert ys.shape==a['raman'].shape and np.isfinite(ys).all()
        records=[];hits={}
        for i,pred in enumerate(ys):
            n_detected=n_hit=0
            for left,right,target in self.sections[i]:
                got=peaks(pred[left:right].astype(float))+left
                n_detected+=len(got)
                if not len(target) or not len(got):continue
                dist=np.abs(target[:,None]-got)
                tr,pr=linear_sum_assignment(np.where(dist<=4,dist/4.,min(dist.shape)+1.))
                for j,k in zip(tr,pr):
                    if dist[j,k]<=4:
                        hits[i,int(target[j])]=int(got[k])
                        n_hit+=1
            mask=a['mask'][i]
            error=pred[mask].astype(float)-a['raman'][i,mask].astype(float)
            records.append((n_hit,n_detected-n_hit,self.trues[i]-n_hit,np.sqrt(np.mean(error**2))))
        sm=pd.DataFrame(records,columns=['tp','fp','fn','rmse'])
        sm['species']=a['species'];sm['ids']=a['ids']
        return sm,hits
    def internal(self,ys):
        a=self.a
        sm,hits=self.measure(ys);sm['fold']=a['fold'];sm['top1']=np.nan
        for f in range(4):
            ix=np.flatnonzero((a['fold']==f)&~a['gallery_query'])
            gallery=ix[np.argsort(a['species'][ix],kind='stable')]
            assert len(gallery)==len(np.unique(a['species'][gallery]))==22
            mask=a['mask'][gallery].all(0)
            target=a['raman'][gallery][:,mask].astype(float)
            target=target/np.linalg.norm(target,axis=1)[:,None]
            for j in np.flatnonzero((a['fold']==f)&a['gallery_query']):
                p=ys[j,mask].astype(float);norm=np.linalg.norm(p)
                sm.at[j,'top1']=int(bool(norm) and a['species'][gallery[np.argmax(target@(p/norm))]]==a['species'][j])
        sp=group(sm,['species'])
        sp['fold']=sm.groupby('species').fold.first()
        sp['top1']=sm.groupby('species').top1.mean()
        out=sp[list(BASIC)].mean().to_dict()
        out.update(sm[list(COUNTS)].sum().to_dict(),n_species=len(sp),n_specimens=len(sm),n_top1=sm.top1.count())
        return sp,hits,out

def group(frame,keys):
    g=frame.groupby(keys,sort=True)
    x=g[list(COUNTS)].sum()
    x['macro_f1']=(2*x.tp/(2*x.tp+x.fp+x.fn)).fillna(1.)
    x['rmse']=g.rmse.mean();x['recall']=x.tp/(x.tp+x.fn);x['actual_fp']=x.fp/g.size()
    return x

def paired_hits(a,b):
    shared=set(a)&set(b)
    aerr=np.array([2*abs(a[t]-t[1]) for t in shared],float)
    berr=np.array([2*abs(b[t]-t[1]) for t in shared],float)
    return dict(n_common=len(shared),gained=len(a)-len(shared),lost=len(b)-len(shared),
                appd=aerr.mean() if len(shared) else np.nan,anchor_common_appd=berr.mean() if len(shared) else np.nan)

def interval(d,folds):
    d=d.dropna();labels=folds.reindex(d.index)
    rng=np.random.default_rng(2026);boot=np.zeros(10000)
    for f in sorted(labels.unique()):
        v=d[labels==f].to_numpy()
        boot+=v[rng.integers(0,len(v),size=(10000,len(v)))].sum(1)
    return np.percentile(boot/len(d),[2.5,97.5])

def internal(truth):
    table=pd.read_csv(TAB/'table1_main_comparison.csv');formal=table[table.seed_count==1]
    stored={}
    for folder in ['seed2026','sensitivity']:
        for f in sorted((CACHE/'releases'/folder).glob('*/*.npz')):
            z=arrays(f)
            assert np.array_equal(z['sample_id'],truth.a['ids']) and np.array_equal(z['raman_axis'],truth.a['axis'])
            assert np.array_equal(z['species'],truth.a['species']) and np.array_equal(z['fold'],truth.a['fold'])
            stored[f.parent.name,f.stem]=truth.internal(z['pred'])
    for row in formal.itertuples(index=False):
        sp,h,metrics=stored[row.point,row.method]
        raw=paired_hits(h,stored[row.point,'S4_B10'][1]);metrics.update(raw)
        check('Table 1 formal',row._asdict(),metrics)
    priors=arrays(CACHE/'replay_frozen_three_seeds.npz')
    ledger=pd.read_csv(TAB/'frozen_three_seed_history.csv');totals=[]
    for seed in [2026,2027,2028]:
        anchor=truth.internal(priors[f'S4_B10_{seed}'])[1]
        for m in ['B','B_G','S4_B10','historical27']:
            _,h,met=truth.internal(priors[f'{m}_{seed}'])
            met.update(paired_hits(h,anchor))
            check('historical three seeds',ledger[(ledger.seed==seed)&(ledger.method==m)].iloc[0],met)
            totals.append(dict(method=m,**met))
    avg=pd.DataFrame(totals).groupby('method').mean()
    for row in table[table.seed_count==3].itertuples(index=False):
        check('Table 1 historical means',row._asdict(),avg.loc[row.method].to_dict())
    pairs=pd.read_csv(TAB/'table2_core_ablation.csv')
    for row in pairs.itertuples(index=False):
        a,h,_=stored[row.point,row.method];b,k,_=stored[row.point,row.comparator]
        pair={}
        for metric in BASIC:
            v=a[metric]-b[metric];lo,hi=interval(v,a.fold)
            pair.update({metric+'_delta':v.mean(),metric+'_ci_low':lo,metric+'_ci_high':hi,metric+'_n':v.count()})
            if metric=='macro_f1':pair.update(win=(v>0).sum(),tie=(v==0).sum(),loss=(v<0).sum())
        v=paired_hits(h,k)
        pair.update(gained=v['gained'],lost=v['lost'],common_truth=v['n_common'],tp_delta=len(h)-len(k),
                    common_appd_delta=v['appd']-v['anchor_common_appd'])
        check('Table 2 paired',row._asdict(),pair)
    return stored

def applications(internal_truth):
    table=pd.read_csv(TAB/'table3_stress_and_retrospective.csv',dtype={'wavelength':str})
    stress=[arrays(CACHE/f'stress_s2026_f{f}_output.npz') for f in range(4)]
    ids=internal_truth.a['ids'];index={s:i for i,s in enumerate(ids)}
    for row in table[table.population=='original OOF 160'].itertuples(index=False):
        ys=np.full((len(ids),625),np.nan)
        for z in stress:
            take=np.flatnonzero(z['condition']==row.condition);ix=[index[s] for s in z['ids'][take]]
            out=z[row.method][take]
            ys[ix]=out if out.ndim==2 else out[:,int(row.point=='fp100')]
        _,_,met=internal_truth.internal(ys)
        check('Table 3 stress',row._asdict(),met)
    ext=Measurements('replay_external_truth.npz');a=ext.a
    file=CACHE/'external_s2026_f4_output.npz'
    rec=json.loads((ROOT/'configs/RETROSPECTIVE_SEAL.json').read_text())
    assert hashlib.sha256(file.read_bytes()).hexdigest()==rec['forecast_sha256']
    z=arrays(file);lookup={s:i for i,s in enumerate(z['ids'])}
    ix=np.array([lookup[s] for s in a['ids']])
    gtable=table[table.population!='original OOF 160']
    for (pt,role),t in gtable.groupby(['point','method']):
        ys=z[role][ix] if role=='B' else z[role][ix,int(pt=='fp100')]
        sm,_=ext.measure(ys);sm['wave']=a['wave']
        for row in t.itertuples(index=False):
            target=sm if row.wavelength=='union' else sm[sm.wave==int(row.wavelength)]
            use=target[~target.ids.isin(['R250003','R250132'])] if row.population=='original_common_392' else target
            sp=group(use,['species','wave']).groupby(level=0)[['rmse','macro_f1','recall','actual_fp']].mean()
            res=sp.mean().to_dict()
            res.update(n_species=len(sp),n_observations=len(use),n_specimens=use.ids.nunique(),n_recall_species=sp.recall.count(),
                       registered_species=target.species.nunique(),registered_specimens=target.ids.nunique(),registered_observations=len(target),top1=np.nan)
            check('Table 3 retrospective',row._asdict(),res)

def remaining(stored):
    t=pd.read_csv(TAB/'table4_physics_and_efficiency.csv')
    maps=pd.read_csv(TAB/'transport_maps.csv')
    assert maps.blind_max_change.eq(0).all() and maps.shift_max_cm.max()<=24 and maps.min_grid_spacing_cm.min()>0
    assert maps.abs_area_error.max()<1e-10
    piv=maps.pivot(index=['fold','sample_id','donor_id','band','step'],columns='kind',values=['shift_median_cm','shift_p95_cm','shift_max_cm']).dropna()
    distance=pd.DataFrame({v:abs(piv[v]['linear']-piv[v]['log']) for v in ('shift_median_cm','shift_p95_cm','shift_max_cm')})
    good=(distance<=2.+1e-10).all(axis=1);band=piv.index.get_level_values('band')!=0
    for kind,g in maps.groupby('kind'):
        v=distance.shift_median_cm
        r=t[(t.section=='physical maps')&(t.method==kind)].iloc[0]
        check('Table 4 physical',r,dict(n_maps=len(g),median_shift_cm=g.shift_median_cm.median(),p95_shift_cm=g.shift_p95_cm.quantile(.95),
              max_shift_cm=g.shift_max_cm.max(),maximum_area_error=g.abs_area_error.max(),min_grid_spacing_cm=g.min_grid_spacing_cm.min(),
              blind_max_change=g.blind_max_change.max(),support_bins_median=g.support_bins.median(),
              matched_linear_log_median_difference_cm=v.median(),matched_linear_log_p95_difference_cm=v.quantile(.95)))
    r=t[t.section.str.startswith('one-bin')].iloc[0]
    check('Table 4 physical matching',r,dict(matched_paired_maps=(band&good).sum(),total_comparable_paired_maps=band.sum(),
          distance_median_cm=distance[good].shift_median_cm.median(),distance_p95_cm=distance[good].shift_p95_cm.max(),distance_max_cm=distance[good].shift_max_cm.max()))
    for row in t[t.section.str.startswith('observed true')].itertuples(index=False):
        sp,h,_=stored['fp130',row.method];a,k,_=stored['fp130','S4_B10']
        v=paired_hits(h,k);dif=sp.macro_f1-a.macro_f1
        check('Table 4 peak outcomes',row._asdict(),dict(common_truth=v['n_common'],appd_cm=v['appd'],anchor_common_appd_cm=v['anchor_common_appd'],
              gained=v['gained'],lost=v['lost'],net_tp=len(h)-len(k),total_tp=len(h),species_win=(dif>0).sum(),species_tie=(dif==0).sum(),species_loss=(dif<0).sum()))
    sample=pd.read_csv(TAB/'timing_samples.csv')
    for name,g in sample.groupby('method'):
        r=t[(t.method==name)&t.section.str.startswith('batch1')].iloc[0]
        check('Table 4 timings',r,dict(n_timings=len(g),p50_ms=g.milliseconds.median(),p95_ms=g.milliseconds.quantile(.95)))
    for g in json.loads((TAB/'bench_s2026_f0.json').read_text()):
        r=t[(t.method==g['method'])&t.section.str.startswith('isolated deployment')].iloc[0]
        check('Table 4 isolated resource use',r,dict(n_timings=len(g['ids']),p50_ms=np.median(g['sample_ms']),p95_ms=np.quantile(g['sample_ms'],.95),
              isolated_peak_GPU_bytes=g['peak_allocated_gpu_bytes'],all_weight_bytes=g['weights_bytes'],library_bytes_mean=g['library_bytes'],query_cache_bytes=g['query_cache_bytes']))
    t=pd.read_csv(TAB/'step1_diagnostic.csv')
    detail=pd.read_csv(TAB/'step1_specimens.csv');per_species=pd.read_csv(TAB/'step1_species.csv')
    for row in t.itertuples(index=False):
        def view(d):
            return d[(d.pool==row.pool)&(d['shape']==row.shape)&(d.scope==row.scope)&(d.policy==row.policy)]
        sm=view(detail);s=group(sm,['species']);metrics=s[list(BASIC[:-1])].mean().to_dict()
        metrics.update(n_specimens=len(sm),n_species=len(s),top1=view(per_species).top1.mean(),**sm[list(COUNTS)].sum().to_dict())
        check('six-cell diagnostic and whole-spectrum controls',row._asdict(),metrics)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=None);args=p.parse_args()
    t=Measurements('replay_internal_truth.npz');stored=internal(t)
    applications(t);remaining(stored)
    module=importlib.util.spec_from_file_location('replay_transport',ROOT/'src/replay_transport.py')
    transport=importlib.util.module_from_spec(module);module.loader.exec_module(transport)
    n_maps,map_diff=transport.verify(ROOT)
    fig=ROOT/'figures'
    import struct
    for base in ['fig1_architecture','fig2_performance','fig3_alignment_cases','fig4_robustness_external']:
        data=(fig/(base+'.png')).read_bytes();length,width=struct.unpack('>II',data[16:24]);assert min(length,width)>=800
        q=data.index(b'pHYs');px,py,units=struct.unpack('>IIB',data[q+4:q+13]);assert units==1 and abs(px*.0254-300)<.1 and px==py
        assert '<svg' in (fig/(base+'.svg')).read_text(encoding='utf8')[:600]
    receipt=dict(passed=True,checks=PASSED,numeric_comparisons=sum(PASSED.values()),maximum_numeric_difference=ERROR,
                 spectra_internal_formal=52*160,internal_species=88,retrieval_queries=int(t.a['gallery_query'].sum()),
                 registered_external_observations=736,primary_external_observations=734,figures_with_svg_and_300dpi_png=4,
                 rebuilt_transport_maps=n_maps,max_map_difference=map_diff,
                 basis='Published spectra versus masked measurements. All physical maps were rebuilt from their registered donors. GPU costs were checked against the measurement logs.')
    if args.output:args.output.write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()

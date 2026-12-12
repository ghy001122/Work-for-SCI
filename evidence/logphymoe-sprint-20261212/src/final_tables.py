"""Assemble the prespecified paper tables and reproducible paired/source statistics."""
import io,json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from common import RUN,OLD,ROOT,load_npz,cohort,save_json,atomic_frame
from analysis_tools import collect
from physics import RAMAN,raman_ir,support_window,deformation,push
TABLE=RUN/'tables'
def bootstrap(values,folds):
    valid=np.isfinite(values)
    y=np.asarray(values)[valid];g=np.asarray(folds)[valid]
    if len(y)<2:return [np.nan,np.nan]
    rng=np.random.default_rng(2026);total=np.zeros(10000)
    for f in sorted(set(g)):
        x=y[g==f];total+=x[rng.integers(len(x),size=(10000,len(x)))].sum(1)
    return np.quantile(total/len(y),[.025,.975]).tolist()
def history_baselines():
    with ZipFile(ROOT/'review of GPT/NN_for_Opt_Internal_Pilots.zip') as archive:
        with np.load(io.BytesIO(archive.read('warp_diag/s4_all/predictions.npz')),allow_pickle=False) as a: index={(int(s),sid):y for s,sid,y in zip(a['seed'],a['sample_id'],a['warp'])}
    out=[]
    for seed in (2026,2027,2028):
        d,r=cohort(seed);bg=load_npz(json.loads((OLD/'baseline_paths.json').read_text())[str(seed)]['bg']); bgmap=dict(zip(bg['sample_id'],bg['pred']))
        s4={}
        for f in range(4):
            a=load_npz(OLD/'releases'/f'seed-{seed}/S4_B10'/f'fold{f}/fp130.npz');s4.update(zip(a['sample_id'],a['pred']))
        for method,pp in [('B',d.b),('B_G',[bgmap[s] for s in d.ids]),('S4_B10',[s4[s] for s in d.ids]),('historical27',[index[seed,s] for s in d.ids])]:
            metrics=collect(d,r,[(i,p,s4[d.ids[i]],-1) for i,p in enumerate(pp)])[0]
            out.append(dict(method=method,seed=seed,**metrics))
    hist=pd.DataFrame(out);atomic_frame(TABLE/'frozen_three_seed_history.csv',hist)
    return hist
def materials():
    main=pd.read_csv(TABLE/'main_s2026.csv');species=pd.read_csv(TABLE/'species_s2026.csv');events=pd.read_csv(TABLE/'peaks_s2026.csv')
    hist=history_baselines()
    main['evidence']='formal four-fold, seed 2026'; main['seed_count']=1
    three=hist.groupby('method').mean(numeric_only=True).reset_index();three['seed']='mean of 2026/2027/2028';three['point']='fp130';three['seed_count']=3;three['evidence']='frozen prior three seeds, same 88 species'
    table1=pd.concat([main,three],ignore_index=True);atomic_frame(TABLE/'table1_main_comparison.csv',table1)
    pairs=[('Transformer',k) for k in ['S4_B10','B','B_G','historical27','challenger','samepool_det','MLP','PLS2','1D-CNN-Bridge','1D-VAE','1D-ResUNet']]+[
        ('MLP','samepool_det'),('multi_log','multi_linear'),('single_log','single_linear'),('multi_zero','S4_B10'),('multi_linear','single_linear'),('multi_log','single_log'),
        ('S4-Lite10','S4_B10'),('S4_B10','S4_LP10'),('historical27','S4_B10')]+[(m,m+'_perm'+str(k)) for m in ['Transformer','MLP'] for k in (1,2,3)]
    rows=[];all_species=[]
    for pt in ('fp130','fp100'):
        s=species[species.point==pt];h=events[events.point==pt];lookup=main[main.point==pt].set_index('method')
        for arm,ref in pairs:
            a=s[s.method==arm].set_index('species').sort_index();b=s[s.method==ref].set_index('species').sort_index()
            assert a.index.equals(b.index)
            rec={'method':arm,'comparator':ref,'point':pt,'seed':2026,'n_species':len(a)}
            ss=a[['fold']].copy()
            for metric in ['macro_f1','rmse','actual_fp','recall','top1']:
                diff=a[metric]-b[metric];lo,hi=bootstrap(diff.values,a.fold.values);ss[metric+'_delta']=diff
                rec.update({metric+'_delta':diff.mean(),metric+'_ci_low':lo,metric+'_ci_high':hi,metric+'_n':diff.count()})
                if metric=='macro_f1':rec.update(win=int((diff>0).sum()),tie=int((diff==0).sum()),loss=int((diff<0).sum()))
            aa=h[h.method==arm].set_index(['sample_id','true_cm']);bb=h[h.method==ref].set_index(['sample_id','true_cm'])
            shared=aa[['hit','pred_cm']].join(bb[['hit','pred_cm']],lsuffix='_a',rsuffix='_b');both=shared[shared.hit_a&shared.hit_b]; nu=both.index.get_level_values('true_cm')
            rec.update(common_truth=len(both),gained=int((shared.hit_a&~shared.hit_b).sum()),lost=int((~shared.hit_a&shared.hit_b).sum()),
                   common_appd_delta=float(((both.pred_cm_a-nu).abs()-(both.pred_cm_b-nu).abs()).mean()),tp_delta=lookup.loc[arm,'tp']-lookup.loc[ref,'tp'])
            rows.append(rec);all_species.append(ss.reset_index().assign(point=pt,method=arm,comparator=ref))
    atomic_frame(TABLE/'table2_core_ablation.csv',pd.DataFrame(rows));atomic_frame(TABLE/'paired_species_s2026.csv',pd.concat(all_species))
def physics_audit():
    d,_=cohort(2026);cache=RUN/'cache'; src=[];seen=set()
    for f in range(4):
        inputs=cache/'seed2026'/f'fold{f}'/'outer'/'source'
        for path in sorted(inputs.glob('fp130*.npz')):
            a=load_npz(path);i=int(a['index'])
            if int(path.name.split('_')[1][1:])!=a['half']:continue
            _,qm=raman_ir(d.ir[i],d.ir_mask[i]); first=a['donors'][0];_,fm=raman_ir(d.ir[first],d.ir_mask[first])
            for n,(slot,band,kind,k) in enumerate(a['meta']):
                if not kind:continue
                j=a['donors'][slot];_,dm=raman_ir(d.ir[j],d.ir_mask[j])
                valid=(RAMAN>374)&(RAMAN<1428)&d.mask[j]&dm&fm&d.mask[first]&qm
                win=support_window(valid,band);shift=deformation(win,k,kind);real=np.where(d.mask[j],d.raman[j],0.).astype(float)
                transported=push(real,d.mask[j],shift)
                key=tuple([f,i,j,band,kind,k]);assert key not in seen;seen.add(key)
                src.append(dict(fold=f,sample_id=d.ids[i],donor_id=d.ids[j],band=int(band),kind=['zero','linear','log'][kind],step=int(k),
                    support_bins=int((win>0).sum()),shift_median_cm=np.median(abs(shift[win>0])),shift_p95_cm=np.percentile(abs(shift[win>0]),95),
                    shift_max_cm=abs(shift).max(),min_grid_spacing_cm=np.diff(RAMAN+shift).min(),abs_area_error=abs(2*(transported-real).sum()),
                    blind_max_change=abs((transported-real)[RAMAN<=374]).max()))
    frame=pd.DataFrame(src);atomic_frame(TABLE/'transport_maps.csv',frame)
    pivot=frame.pivot(index=['fold','sample_id','donor_id','band','step'],columns='kind',values='shift_median_cm').dropna()
    diff=(pivot.log-pivot.linear).abs()
    return [dict(section='physical maps',method=k,n_maps=len(x),median_shift_cm=x.shift_median_cm.median(),p95_shift_cm=x.shift_p95_cm.quantile(.95),
            max_shift_cm=x.shift_max_cm.max(),maximum_area_error=x.abs_area_error.max(),min_grid_spacing_cm=x.min_grid_spacing_cm.min(),blind_max_change=x.blind_max_change.max(),
            support_bins_median=x.support_bins.median(),matched_linear_log_median_difference_cm=diff.median(),matched_linear_log_p95_difference_cm=diff.quantile(.95)) for k,x in frame.groupby('kind')]
def applications():
    stress=pd.read_csv(TABLE/'stress.csv');ext=pd.read_csv(TABLE/'retrospective.csv')
    stress['population']='original OOF 160';stress['wavelength']='514';stress['n_observations']=stress.n_specimens
    ext['condition']='clean'
    atomic_frame(TABLE/'table3_stress_and_retrospective.csv',pd.concat([stress,ext],ignore_index=True))
    rec=physics_audit();timing=pd.read_csv(TABLE/'timing_samples.csv')
    gpu=[json.loads((TABLE/f'stress_s2026_f{i}.json').read_text()) for i in range(4)]
    for arm,g in timing.groupby('method'):
        fitted=json.loads((TABLE/'fit_s2026_f0.json').read_text())
        n=fitted['Transformer']['parameters'] if arm=='Transformer' else (fitted['Lite']['parameters'] if arm=='S4-Lite10' else 0)
        has_b=arm!='S4-Lite10'
        rec.append(dict(section='batch1 latency on Tesla V100 from native IR',method=arm,n_timings=len(g),p50_ms=g.milliseconds.quantile(.5),p95_ms=g.milliseconds.quantile(.95),
              new_trainable_parameters=n,loaded_neural_parameters=(gpu[0]['B_parameters'] if has_b else 0)+n,
              B_checkpoint_bytes=gpu[0]['weight_bytes_B'] if has_b else 0,library_bytes_mean=np.mean([v['library_bytes'] for v in gpu]) if arm!='B' else 0,
              shared_process_peak_GPU_bytes=max(i['peak_allocated_GPU_bytes'] for i in gpu),ranker_checkpoint_bytes=gpu[0]['weight_bytes_ranker_checkpt'] if arm=='Transformer' else 0))
    for m in ['Transformer','MLP','S4_B10','historical27','challenger','S4-Lite10']:
        v=pd.read_csv(TABLE/'main_s2026.csv').query("point=='fp130' and method==@m").iloc[0]
        rec.append(dict(section='observed true peak recovery relative to S4_B10',method=m,common_truth=v.n_common,appd_cm=v.appd,anchor_common_appd_cm=v.anchor_common_appd,
            gained=v.gained,lost=v.lost,net_tp=v.net_tp,total_tp=v.tp))
    atomic_frame(TABLE/'table4_physics_and_efficiency.csv',pd.DataFrame(rec))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['core','applications']);a=p.parse_args()
    (materials if a.stage=='core' else applications)()

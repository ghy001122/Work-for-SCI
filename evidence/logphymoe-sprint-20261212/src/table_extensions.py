"""Displacement-matched sensitivity and independent per-arm deployment benchmarks."""
import json
import numpy as np
import pandas as pd
from common import RUN,cohort,load_npz,save_npz,atomic_frame
from analysis_tools import collect,choice
from final_tables import bootstrap

T=RUN/'tables'
MATCH_LOG='multi_log_displacement_matched'
MATCH_LINEAR='multi_linear_displacement_matched'

def matched():
    d,r=cohort(2026)
    maps=pd.read_csv(T/'transport_maps.csv')
    indices=['fold','sample_id','donor_id','band','step']
    stats=['shift_median_cm','shift_p95_cm','shift_max_cm']
    w=maps.pivot(index=indices,columns='kind',values=stats).dropna()
    distance=np.column_stack([abs(w[k]['log']-w[k]['linear']) for k in stats])
    # The one-grid-bin physical resolution is fixed. No target information is involved.
    ok=(distance<=2.+1e-10).all(1)
    good=set(w.index[ok].tolist())
    cal=pd.read_csv(T/'calibration_s2026.csv').query("method=='multi_linear'").set_index(['fold','point','score_half'])
    out=[];src=[];specimens=[];peak_events=[];tables={};samples={};events={}
    for pt in ('fp130','fp100'):
        for method,family in [(MATCH_LINEAR,1),(MATCH_LOG,2)]:
            records=[]
            for f in range(4):
                root=RUN/'cache/seed2026'/f'fold{f}/outer'
                for p in sorted((root/'source').glob(pt+'*.npz')):
                    a=load_npz(p);i=int(a['index']);h=int(a['half'])
                    if not p.name.startswith(f'{pt}_h{h}_'):continue
                    meta=a['meta']
                    permitted=np.zeros(len(meta),bool);permitted[0]=True
                    for n,(slot,band,kind,k) in enumerate(meta[1:],1):
                        if band==0:continue
                        key=(f,d.ids[i],d.ids[a['donors'][slot]],int(band),int(k))
                        permitted[n]=kind==0 or (kind==family and key in good)
                    score=a['features'][:,0,:2].mean(1)
                    cut=float(cal.loc[(f,pt,h),'cut']);j=choice(score,permitted,cut)
                    v=load_npz(root/'spectra'/p.name)['pred']
                    records.append((i,v[j],v[0],j))
                    src.append(dict(point=pt,method=method,sample_id=d.ids[i],fold=f,cut=cut,candidate=j,n_available=int(permitted.sum())))
            records.sort(key=lambda x:x[0])
            m,sm,sp,pk,_=collect(d,r,records)
            assert len(sm)==160
            out.append(dict(point=pt,method=method,**m));tables[pt,method]=sp.set_index('species').sort_index()
            samples[pt,method]=m;events[pt,method]=pk.set_index(['sample_id','true_cm'])
            specimens.append(sp.assign(point=pt,method=method));peak_events.append(pk.assign(point=pt,method=method))
            save_npz(RUN/'cache/releases/sensitivity'/pt/(method+'.npz'),sample_id=d.ids,species=d.species,fold=d.folds,
                     raman_axis=d.axis,pred=[a[1] for a in records],candidate=[a[3] for a in records])
    pairs=[]
    for pt in ('fp130','fp100'):
        a,b=tables[pt,MATCH_LOG],tables[pt,MATCH_LINEAR]
        rec=dict(method=MATCH_LOG,comparator=MATCH_LINEAR,point=pt,seed=2026,n_species=len(a),kind='post-lock physical-budget sensitivity')
        for metric in ['macro_f1','rmse','actual_fp','recall','top1']:
            diff=a[metric]-b[metric];lo,hi=bootstrap(diff.values,a.fold.values)
            rec.update({metric+'_delta':diff.mean(),metric+'_ci_low':lo,metric+'_ci_high':hi,metric+'_n':diff.count()})
            if metric=='macro_f1':rec.update(win=int((diff>0).sum()),tie=int((diff==0).sum()),loss=int((diff<0).sum()))
        c,e=events[pt,MATCH_LOG],events[pt,MATCH_LINEAR]
        common=c.hit&e.hit;nu=c.index.get_level_values('true_cm')
        rec.update(common_truth=int(common.sum()),gained=int((c.hit&~e.hit).sum()),lost=int((e.hit&~c.hit).sum()),
                   common_appd_delta=(abs(c.pred_cm-nu)-abs(e.pred_cm-nu))[common].mean(),tp_delta=samples[pt,MATCH_LOG]['tp']-samples[pt,MATCH_LINEAR]['tp'])
        pairs.append(rec)
    old=pd.read_csv(T/'table2_core_ablation.csv')
    atomic_frame(T/'table2_core_ablation.csv',pd.concat([old[old.method!=MATCH_LOG],pd.DataFrame(pairs)],ignore_index=True))
    for fn,x in [('matched_budget_summary',pd.DataFrame(out)),('matched_budget_choices',pd.DataFrame(src)),
                 ('matched_budget_species',pd.concat(specimens)),('matched_budget_peaks',pd.concat(peak_events))]:atomic_frame(T/(fn+'.csv'),x)
    return dict(section='one-bin displacement-matched sensitivity',method='existing linear and log candidates',
            matched_paired_maps=sum(ix[3]!=0 for ix in good),total_comparable_paired_maps=int((w.index.get_level_values('band')!=0).sum()),
            tolerance_cm=2.,distance_median_cm=np.median(distance[ok,0]),distance_p95_cm=np.max(distance[ok,1]),distance_max_cm=np.max(distance[ok,2]))

def main():
    extra=matched()
    c=pd.read_csv(T/'table4_physics_and_efficiency.csv')
    c=c[~c.section.isin(['isolated deployment on Tesla V100, batch 1','one-bin displacement-matched sensitivity'])].copy()
    species=pd.read_csv(T/'species_s2026.csv').query("point=='fp130'")
    baseline=species[species.method=='S4_B10'].set_index('species').macro_f1
    for i,row in c[c.section.str.startswith('observed true')].iterrows():
        diff=species[species.method==row.method].set_index('species').macro_f1-baseline
        c.loc[i,['species_win','species_tie','species_loss']]=[(diff>0).sum(),(diff==0).sum(),(diff<0).sum()]
    per=json.loads((T/'bench_s2026_f0.json').read_text())
    costs=[]
    for x in per:
        old=c[(c.method==x['method'])&c.section.str.startswith('batch1')].iloc[0]
        costs.append(dict(section='isolated deployment on Tesla V100, batch 1',method=x['method'],n_timings=len(x['sample_ms']),
              p50_ms=np.median(x['sample_ms']),p95_ms=np.percentile(x['sample_ms'],95),new_trainable_parameters=old.new_trainable_parameters,
              loaded_neural_parameters=old.loaded_neural_parameters,all_weight_bytes=x['weights_bytes'],library_bytes_mean=x['library_bytes'],
              isolated_peak_GPU_bytes=x['peak_allocated_gpu_bytes'],query_cache_bytes=x['query_cache_bytes'],fold=0))
    atomic_frame(T/'table4_physics_and_efficiency.csv',pd.concat([c,pd.DataFrame([extra]+costs)],ignore_index=True))
    print('Matched physical budget and four isolated deployment processes recorded.')
if __name__=='__main__':main()

"""Pool side experiments from the original specimen identities and frozen spectra."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .scoring import Roster, summarize


def cinterval(x,seed=2026):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed)
    res=x[rng.integers(0,len(x),(5000,len(x)))].mean(1)
    return float(np.mean(x)),float(np.quantile(res,.025)),float(np.quantile(res,.975))


def surgery_points(a):
    from .aux_surgery import kit_root
    from specbridgex.surgery import baseline_files
    roster=Roster(a.bundle)
    report=[];ranks=[];events=[]
    base=a.out/'aux'/f'seed-{a.seed}'/'surgery'
    paths={arm:[base/arm/f'fold{f}/predictions.npz' for f in range(4)] for arm in ['Pure-1D-Phys','B-PhysEvo-V2']}
    if a.seed==2026:
        audit,_=kit_root(a.bundle)
        paths.update({key:[p] for key,p in baseline_files(audit).items()})
    for arm,sources in paths.items():
        ids=[];pred=[]
        for p in sources:
            with np.load(p,allow_pickle=False) as z:
                ids.extend(z['sample_id']);pred.extend(z['pred'])
        ix=roster.indices(np.asarray(ids));pred=np.asarray(pred)
        scores,e,_=roster.measure(ix,pred,ledger=True)
        species,stats=summarize(scores)
        ranking,top1=roster.ranks(ix,pred)
        report.append(dict(arm=arm,point_kind='original',**stats,hard341=int(e[e.hard341].hit.sum()),
                           top1=top1,hard_reference=int(e.hard341.sum()),retrieval_queries=len(ranking),retrieval_species=ranking.species.nunique(),
                           over_fp100=stats['actual_fp']>1,over_fp130=stats['actual_fp']>1.3))
        ranks.append(ranking.assign(arm=arm));events.append(e[e.hard341].assign(arm=arm))
    pd.DataFrame(report).to_csv(a.dest/'surgery_endpoint_table.csv',index=False)
    pd.concat(ranks).to_csv(a.dest/'surgery_retrieval_ranks.csv',index=False)
    pd.concat(events).to_csv(a.dest/'surgery_hard_events.csv',index=False)
    return dict(readout='original spectrum, fixed detector',arms=list(paths),reference_hard_peaks=341)


def summary(a):
    base=a.out/'aux'/f'seed-{a.seed}'
    roster=Roster(a.bundle)
    paths={}
    for file in [a.out/'baseline_paths.json',Path(os.environ.get('SPB_V2_BASELINES','__absent__'))]:
        if file.is_file():
            record=json.loads(file.read_text(encoding='utf-8-sig'))
            paths.update(record.get('seeds',record).get(str(a.seed),{}))
    if a.seed==2026:
        legacy=a.bundle/'dec07audit/runs/autodl'
        for key,rel in [('b','s0-v32-seed2026-20261202-oof/b_oof.npz'),('bg','s0-v32-seed2026-20261202-oof/bg_oof.npz'),
                        ('b200plus50','s0-b200plus50-20261207/stripe/seed-2026/B200plus50/b200plus50_oof.npz')]:
            if not paths.get(key) or not Path(paths[key]['path'] if isinstance(paths[key],dict) else paths[key]).is_file():
                paths[key]=str(legacy/rel)
    baseline={}
    for key in ('b','bg','b200plus50'):
        source=paths.get(key)
        if isinstance(source,dict):source=source['path']
        if source and Path(source).is_file():
            with np.load(source,allow_pickle=False) as z:
                idx=roster.indices(z['sample_id'])
                scores,_,_=roster.measure(idx,z['pred'],ledger=False)
                baseline[key]=summarize(scores)[0].set_index('species')
    surgery_rows=[]; profiles=[]; resources=[];missing=[]
    for arm in (name for name in ('Pure-1D-Phys','B-PhysEvo-V2') if not a.arm or a.arm==name):
        table=[];d=base/'surgery'/arm
        for f in range(4):
            fold=d/f'fold{f}'
            if not (fold/'DONE.json').is_file():
                missing.append(str(fold));continue
            table.append(pd.read_csv(fold/'sample.csv'))
            profiles.append(pd.read_csv(fold/'surgery_gradients.csv').assign(arm=arm,fold=f))
            resources.append(pd.read_csv(fold/'surgery_resources.csv'))
        if len(table)!=4:continue
        sp,met=summarize(pd.concat(table));sp=sp.set_index('species')
        for key,b in baseline.items():
            for metric in ['rmse','macro_f1','actual_fp','recall']:
                delta,lo,hi=cinterval(sp[metric]-b[metric])
                surgery_rows.append(dict(arm=arm,baseline=key,metric=metric,arm_macro=met[metric],baseline_macro=b[metric].mean(),
                                         delta=delta,lo=lo,hi=hi,seed=a.seed,n_species=len(sp)))
    if surgery_rows:pd.DataFrame(surgery_rows).to_csv(a.dest/'surgery_paired.csv',index=False)
    if profiles:pd.concat(profiles).to_csv(a.dest/'surgery_gradients.csv',index=False)
    if resources:pd.concat(resources).to_csv(a.dest/'surgery_resources.csv',index=False)
    teacher_rows=[];line_rows=[];t_summary=[];cell={};applications=[];training_checks=[]
    labels=['none','raw','schur']+[f'{m}-pseudo{k}' for m in ('raw','schur') for k in (1,2,3)]
    for label in (name for name in labels if not a.arm or a.arm==name):
        root=base/'teachers'/label
        fs=[root/f'fold{f}' for f in range(4)]
        if not all((fold/'DONE.json').is_file() for fold in fs):
            missing.extend(str(fold) for fold in fs if not (fold/'DONE.json').is_file())
            continue
        for f,fold in enumerate(fs):
            run=json.loads((fold/'DONE.json').read_text(encoding='utf-8'))['result']
            trace=pd.read_csv(fold/'training.csv')
            target=pd.read_csv(fold/'teacher_targets.csv')
            if '-pseudo' in label:
                kind=label.split('-')[0]
                linked=pd.read_csv(base/'teachers'/kind/f'fold{f}'/'teacher_targets.csv')
                rank=target.set_index('material')['rank'].sort_index()
                if not rank.equals(linked.set_index('material')['rank'].sort_index()) or not (target.parent==kind).all():
                    raise ValueError(f'Pseudo teacher projection ranks do not match {kind} for fold {f}')
            expected=np.arange(1,401)
            measured=trace.step.to_numpy()
            guided=measured[trace.theory_loss.notna()]
            expected_guided=expected[expected%4==0] if label!='none' else expected[:0]
            if not (np.array_equal(measured,expected) and np.array_equal(guided,expected_guided)):
                raise ValueError(f'Unexpected measured or theoretical update sequence in {fold}')
            training_checks.append(dict(arm=label,fold=f,parent=run['parent'],optimizer=run['initial_optimizer'],
                                        measured_updates=len(trace),guided_updates=len(guided),
                                        first_measured_loss=trace.iloc[0].measured_loss,
                                        strict_centroid_max=run['strict_kernel_delta'],
                                        kernel_recomposition_error=run['original_kernel_recomposition_max_difference'],
                                        maximum_direction_norm_error=target.direction_norm_error.max(),
                                        projected_count=int((trace.projection!=0).sum())))
        for point in ('fp130','fp100','raw050'):
            for path in ('full','kernel_only'):
                specs={k:[] for k in ('none',path)};ids=[]
                for f in fs:
                    with np.load(f/(point+'.npz'),allow_pickle=False) as z:
                        ids.extend(z['sample_id']);specs['none'].extend(z['none']);specs[path].extend(z[path])
                ids=np.asarray(ids);idx=roster.indices(ids);results=[]
                for key in ('none',path):
                    spectra=np.asarray(specs[key]);s,e,u=roster.measure(idx,spectra,ledger=True)
                    sp,macro=summarize(s)
                    results.append((sp.set_index('species'),macro,e))
                left,right=results
                ranking,top1=roster.ranks(idx,np.asarray(specs[path]))
                applications.append(dict(arm=label,point=point,readout=path,**right[1],
                                         hard341=int(right[2].loc[right[2].hard341,'hit'].sum()),
                                         top1=top1,retrieval_queries=len(ranking),retrieval_species=ranking.species.nunique()))
                cell[label,point,path]=(right[0],right[2].set_index(['species','sample_id','fold','true_cm']))
                j=left[2].merge(right[2],on=['species','sample_id','fold','true_cm','hard341'],suffixes=('_none','_arm'),validate='one_to_one')
                common=j.hit_none&j.hit_arm
                for metric in ('rmse','macro_f1','actual_fp','recall'):
                    d,lo,hi=cinterval(right[0][metric]-left[0][metric])
                    teacher_rows.append(dict(arm=label,point=point,readout=path,metric=metric,value=right[1][metric],
                                             none=left[1][metric],delta=d,lo=lo,hi=hi))
                j['abs_none']=(j.pred_cm_none-j.true_cm).abs()
                j['abs_arm']=(j.pred_cm_arm-j.true_cm).abs()
                capped=(j.abs_arm.fillna(8)-j.abs_none.fillna(8)).groupby(j.species).mean()
                paired=(j[common].abs_arm-j[common].abs_none).groupby(j[common].species).mean()
                by_sample={sid:i for i,sid in enumerate(ids)}
                cosine=[]
                for hit in j[common].itertuples():
                    i=by_sample[hit.sample_id]; orig=idx[i]
                    support=(abs(roster.table['raman_axis']-hit.true_cm)<=8)&roster.table['raman_mask'][orig]
                    y=roster.table['raman'][orig,support]
                    cs={}
                    for role,key in [('none','none'),('arm',path)]:
                        v=np.asarray(specs[key][i])[support]; den=np.linalg.norm(y)*np.linalg.norm(v)
                        cs[role]=float(v@y/den) if den else np.nan
                    cosine.append(dict(species=hit.species,**cs))
                cos=pd.DataFrame(cosine,columns=['species','none','arm']).groupby('species').mean().mean()
                c,cl,ch=cinterval(capped);p,pl,ph=cinterval(paired)
                line_rows.append(dict(arm=label,point=point,readout=path,common=int(common.sum()),ref_support=len(j),common_species=len(paired),
                                      gained=int((j.hit_arm&~j.hit_none).sum()),lost=int((~j.hit_arm&j.hit_none).sum()),
                                      missing=int((~j.hit_arm).sum()),coverage_common=float(common.mean()),
                                      common_mae_none=j[common].groupby('species').abs_none.mean().mean(),
                                      common_mae_arm=j[common].groupby('species').abs_arm.mean().mean(),
                                      capped_distance_none=j.abs_none.fillna(8).groupby(j.species).mean().mean(),
                                      capped_distance_arm=j.abs_arm.fillna(8).groupby(j.species).mean().mean(),
                                      common_cosine_none=cos['none'],common_cosine_arm=cos['arm'],
                                      common_delta_macro=p,common_lo=pl,common_hi=ph,capped_delta_macro=c,capped_lo=cl,capped_hi=ch))
        theory=pd.concat([pd.read_csv(f/'teacher_theory.csv') for f in fs])
        for (g,stress),tab in theory.groupby(['group','stress']):
            t_summary.append(dict(arm=label,group=g,stress=stress,cases=tab.material.nunique(),
                                  mode_shift_mae=tab.groupby('material').mode_shift_mae.mean().mean()))
    if teacher_rows:pd.DataFrame(teacher_rows).to_csv(a.dest/'teacher_measured.csv',index=False)
    if training_checks:
        checks=pd.DataFrame(training_checks)
        if (checks.groupby('fold').parent.nunique()!=1).any() or checks.optimizer.nunique()!=1:
            raise ValueError('M2 checkpoint or initial optimizer differs between teacher arms of one fold')
        checks.to_csv(a.dest/'teacher_training_audit.csv',index=False)
    if applications:pd.DataFrame(applications).to_csv(a.dest/'teacher_endpoints.csv',index=False)
    if line_rows:pd.DataFrame(line_rows).to_csv(a.dest/'teacher_peak_paired.csv',index=False)
    comparisons=[]
    for method in ('raw','schur'):
        controls=[f'{method}-pseudo{i}' for i in (1,2,3)]
        for point in ('fp130','fp100','raw050'):
            for path in ('full','kernel_only'):
                if any((key,point,path) not in cell for key in [method,*controls]):continue
                score,event=cell[method,point,path]
                references=[[c] for c in controls]+[controls]
                if method=='schur' and ('raw',point,path) in cell:
                    references.append(['raw'])
                for ref_names in references:
                    reference=ref_names[0] if len(ref_names)==1 else 'matched_pseudo_mean'
                    others=[cell[key,point,path] for key in ref_names]
                    for metric in ('rmse','macro_f1','actual_fp','recall'):
                        null=pd.concat([sp[metric] for sp,_ in others],axis=1).mean(1)
                        d,lo,hi=cinterval(score[metric]-null)
                        comparisons.append(dict(arm=method,reference=reference,point=point,readout=path,metric=metric,
                                                units='species',support=len(null),delta=d,lo=lo,hi=hi))
                    truth=event.index.get_level_values('true_cm').to_numpy()
                    matched=event.hit.copy()
                    abs_errors=[]
                    for _,other in others:
                        other=other.reindex(event.index)
                        if other.hit.isna().any():raise ValueError('Mismatched true peak IDs across pseudo teachers')
                        matched &= other.hit
                        abs_errors.append((other.pred_cm-truth).abs())
                    true_error=(event.pred_cm-truth).abs()
                    deviations={'common_center_mae':(true_error-pd.concat(abs_errors,axis=1).mean(1))[matched],
                                'fixed_capped_distance':true_error.fillna(8)-pd.concat([e.fillna(8) for e in abs_errors],axis=1).mean(1)}
                    for metric,error in deviations.items():
                        d,lo,hi=cinterval(error.groupby(level='species').mean())
                        comparisons.append(dict(arm=method,reference=reference,point=point,readout=path,metric=metric,
                                                units='peaks; bootstrap species',support=len(error),delta=d,lo=lo,hi=hi))
    if comparisons:pd.DataFrame(comparisons).to_csv(a.dest/'teacher_measured_vs_matched_pseudo.csv',index=False)
    if t_summary:
        theory=pd.DataFrame(t_summary);theory.to_csv(a.dest/'teacher_theory.csv',index=False)
        diffs=[]
        for m in ('raw','schur'):
            for stress,tab in theory.groupby('stress'):
                pivot=tab.pivot(index='group',columns='arm',values='mode_shift_mae')
                surrogates=[f'{m}-pseudo{k}' for k in (1,2,3)]
                if not all(k in pivot for k in (m,'none',*surrogates)):continue
                pivot['matched_pseudo_mean']=pivot[surrogates].mean(1)
                refs=['none',*surrogates,'matched_pseudo_mean']
                if m=='schur' and 'raw' in pivot:
                    refs.append('raw')
                for key in refs:
                    d,lo,hi=cinterval(pivot[m]-pivot[key])
                    diffs.append(dict(arm=m,reference=key,stress=stress,held_groups=len(pivot),delta=d,lo=lo,hi=hi))
        pd.DataFrame(diffs).to_csv(a.dest/'teacher_theory_paired.csv',index=False)
    return dict(seed=a.seed,registered_missing=missing,surgery_baselines=sorted(baseline),target_access=False,
                surgery_comparisons=len(surgery_rows),teacher_peak_comparisons=len(line_rows))

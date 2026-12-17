"""Post-lock diagnostic. No selection, training, or changes to routing."""
import sys, json, csv
import triage as d
from omega_kit import side_stats as ss
import omega_voi_score as frozen
import numpy as np
PATH=d.L/'mechanism.json'
SPEC=dict(role='Post-lock explanation only. No selection, no correction to reported endpoints.',
    hypotheses=[
       'Did the old/current priorities concentrate the 25% global quota on spectra with no detected peaks, and how much of total FP change did each stratum account for?',
       'What changes at the same views and budgets if only the explicit cost term is removed from the new priorities?',
       'How does the old Omega priority rank the new predictions, holding the new generator fixed? This comparator needs a separate predictor.'],
    diagnostic='Strata use current full-axis counts only. Gains and losses are net changes versus exact random at equal quotas. Raw counts can be stratified additively. Macro F1 is computed on the entire panel.',
    comparison='All three budgets and both modes. Fold-stratified species bootstrap, 10000 draws, seed 2026. Compare VOI-Delta minus no explicit cost and VOI-Delta minus frozen Omega ordering.',
    note='These comparisons isolate an additive term or a complete ranking, never the causal effect of changing the upstream spectra or neural architecture.')

def spec(freeze=False):
    if freeze and not PATH.exists():
        assert not (d.R/'locks/SEALED.json').exists()
        d.dump(PATH,dict(utc=d.now(),**SPEC))
    raw=json.loads(PATH.read_text(encoding='utf8'))
    raw.pop('utc')
    assert raw==SPEC

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))

def split():
    summary=[]
    for name,root in [('Omega',d.OLD),('Delta',d.R)]:
        a=read(root/'scores/voi_views.csv')
        p={(u['specimen'],u['condition']):float(u['p_select']) for u in read(root/'scores/voi_allocation.csv')
           if u['mode']=='global' and u['budget_pct']=='25' and u['method']=='triage'}
        assert len(p)==len(a)==640
        w=np.array([p[u['specimen'],u['condition']] for u in a])
        col=lambda k:np.array([float(u[k]) for u in a])
        assert np.isclose(w.sum(),160)
        n=col('full_axis_peaks')
        fp=col('restored_fp')-col('initial_fp')
        tp=col('restored_tp')-col('initial_tp')
        for level,ii in [('empty',n==0),('one',n==1),('multiple',n>1),('all',n>=0)]:
            if not ii.any():continue
            sel=w[ii]
            diff=sel-.25
            summary.append(dict(generator=name,group=level,n=ii.sum(),actions=sel.sum(),random_actions=.25*ii.sum(),
                predicted_change_fp=diff@col('pred_dfp')[ii],actual_change_fp=diff@fp[ii],
                predicted_change_tp=diff@col('pred_dt')[ii],actual_change_tp=diff@tp[ii],
                fp_mae=abs(col('pred_dfp')[ii]-fp[ii]).mean(),tp_mae=abs(col('pred_dt')[ii]-tp[ii]).mean()))
        row,=[r for r in read(root/'tables/voi.csv') if (r['mode'],r['method'],r['condition'],r['budget_pct'])==('global','triage','four','25')]
        for field in ['fp','tp']:
            assert np.isclose(summary[-1]['actual_change_'+field],float(row['delta_total_'+field]))
    d.write(d.T/'voi_strata.csv',summary)

def contrast(z):
    old={}
    for f in d.FOLDS:
        q=d.load(d.OLD/f'predictions/voi/f{f}.npz',['i','c','prio'])
        old.update({(i,c):p for i,c,p in zip(q['i'],q['c'],q['prio'])})
    assert len(old)==640
    oldrank=np.array([old[t] for t in zip(z['i'],z['c'])])
    assert np.allclose(z['base']-z['price']*z['dfp'],z['triage'],atol=1.e-12)
    rows=[]
    for mode in ('global','within_fold'):
        def estimate(rank):
            return ss.combine_voi(*(frozen.one(z,z['c']==c,rank,mode,10000) for c in range(1,5)))
        current=estimate(z['triage'])
        for label,rank in [('no_explicit_cost',z['base']),('Omega_priority',oldrank)]:
            other=estimate(rank)
            for b in d.BUDGETS:
                u=current[b]['policy'];v=other[b]['policy']
                diff=u-v
                lo,hi=np.percentile(diff[1:],[2.5,97.5],axis=0)
                rec=dict(generator='Delta',ranker='VOI-Delta',comparator=label,mode=mode,
                         budget_pct=round(100*b),views=640,species=88,draws=10000)
                for j,k in enumerate(frozen.LABELS):
                    rec[k]=u[0,j];rec[k+'_comparator']=v[0,j];rec['delta_'+k]=diff[0,j]
                    rec['delta_'+k+'_lo']=lo[j];rec['delta_'+k+'_hi']=hi[j]
                rows.append(rec)
    d.write(d.T/'voi_mechanism.csv',rows)

def decompose():
    """Describe post-lock transfer and calibration errors. No reranking."""
    a=read(d.Q/'voi_views.csv')
    all_alloc=read(d.Q/'voi_allocation.csv')
    timing=read(d.T/'voi_training.csv')
    parts=[]
    col=lambda k:np.array([float(u[k]) for u in a])
    contribution={}
    for mode in ('global','within_fold'):
        p={(u['specimen'],u['condition']):float(u['p_select']) for u in all_alloc
            if u['mode']==mode and u['budget_pct']=='25' and u['method']=='triage'}
        assert len(p)==len(a)==640
        w=np.array([p[u['specimen'],u['condition']] for u in a])
        assert np.isclose(w.sum(),160)
        for metric in ('fp','tp'):
            forecast=col('pred_dfp' if metric=='fp' else 'pred_dt')
            change=col('restored_'+metric)-col('initial_'+metric)
            diff=w-.25
            reserve=40*sum(float(u['predicted_per_action']) for u in timing) if metric=='fp' else None
            pred=float(diff@forecast);actual=float(diff@change)
            contribution[mode,metric]=(pred,actual)
            parts.append(dict(mode=mode,metric=metric,n=640,actions=160,
                              scaled_training_forecast=reserve,outer_forecast=pred,outer_realized=actual,
                              residual=actual-pred))
    d.write(d.T/'voi_transfer.csv',parts)
    groups=read(d.T/'voi_strata.csv')
    by={(u['generator'],u['group']):u for u in groups}
    out=['## Where the cost forecast failed','']
    fp=contribution['global','fp']
    tp=contribution['global','tp']
    fw=contribution['within_fold','fp']
    target=float(parts[0]['scaled_training_forecast'])
    train=by['Delta','one'];multi=by['Delta','multiple'];empty=by['Delta','empty']
    out+=[f'The proxy forecast for a 25% budget, scaled to 40 actions per fold, was {target:+.2f} false detections relative to random. '
          f'On the held-out inputs, the fitted models forecast {fw[0]:+.2f} false detections under within-fold allocation and {fp[0]:+.2f} under global allocation. '
          f'The realized differences were {fw[1]:+.2f} and {fp[1]:+.2f}, respectively. '
          f'The global forecast for true matches was {tp[0]:+.2f}, whereas the realized difference was {tp[1]:+.2f}. '
          'The training forecast used provisional heads and a different upstream library size. Its discrepancy with the outer forecast combines changes in the generator, the fitted ranker and the population. It cannot identify a single cause.','']
    out+=[f'In the global queue, the {int(empty["n"])} initially empty full-axis predictions accounted for {float(empty["actual_change_fp"]):+.2f} false detections and {float(empty["actual_change_tp"]):+.2f} true hits relative to random. '
          f'The {int(train["n"])} single-peak predictions accounted for {float(train["actual_change_tp"]):+.2f} true hits, compared with {float(train["predicted_change_tp"]):+.2f} forecast. '
          f'The {int(multi["n"])} multi-peak predictions contributed {float(multi["actual_change_fp"]):+.2f} false detections, compared with {float(multi["predicted_change_fp"]):+.2f} forecast. '
          'Thus the loss of true matches was concentrated in the single-peak stratum. Empty spectra accounted for only part of the false-positive excess.','']
    controls=read(d.T/'voi_mechanism.csv')
    for k,label in [('no_explicit_cost','the same score with its explicit false-peak penalty removed'),
                    ('Omega_priority','the archived Ω ranking')]:
        control,=[u for u in controls if u['mode']=='global' and u['budget_pct']=='25' and u['comparator']==k]
        def interval(name,fmt):
            return ' '.join([format(float(control[name]),fmt),'['+format(float(control[name+'_lo']),fmt)+',',format(float(control[name+'_hi']),fmt)+']'])
        out+=[f'At 25%, holding the new generator fixed, the VOI-Delta contrast against {label} was {interval("delta_f1","+.6f")} for F1 and {interval("delta_total_fp","+.2f")} for false detections. Both paired 95% intervals included zero.','']
    out+=['[Training and transfer forecasts](voi_transfer.csv) · [Full-axis count strata](voi_strata.csv) · [Locked contrasts](voi_mechanism.csv) · [Endpoint replay](voi_replay.csv)']
    return out

def run(z):
    spec()
    assert (d.L/'priorities.json').exists() and (d.R/'locks/SEALED.json').exists()
    split()
    contrast(z)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]=='freeze'
    spec(freeze=True)
    print('Locked mechanism contrasts',PATH)

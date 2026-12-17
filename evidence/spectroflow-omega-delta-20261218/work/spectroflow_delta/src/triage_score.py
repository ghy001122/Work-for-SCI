"""Post-lock VOI-Delta metrics. All writes go to the new experiment.

The legacy score functions are the frozen exact-queue evaluator. The only
adaptations are routing new predictions and recording the new cost terms.
"""
import sys,csv,json,time
from pathlib import Path
import triage as d
import numpy as np
import omega_voi as v
import omega_voi_score as scoring
import omega_voi_interval as intervals
import omega_voi_plot as plot
import triage_check as verify
import triage_mechanism as mechanism

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def bind():
    d.check_protocol()
    assert (d.R/'locks/SEALED.json').is_file() and (d.L/'priorities.json').is_file()
    assert (d.R/'locks/GENERATOR.json').is_file()
    assert d.T.parent==d.R==d.Q.parent==d.V.parents[1]
    for k in 'V L Q T VERSION'.split():
        setattr(v,k,getattr(d,k))
    def outcomes(mode,f,q,i,c):
        assert mode=='core' and f==q
        return d.labels(mode,f,i,c)
    v.outcomes=outcomes
    # The frozen checker reads the original G5 criteria. No methods that
    # target the old run's root, training directory or scores are invoked.
    assert v.R==d.OLD and v.Q==d.Q and v.T==d.T
    intervals.Q=d.Q
    intervals.T=d.T
    plot.T=d.T
    plot.F=d.R/'figures'
    plot.SERIES=[(key,('VOI-Delta' if key=='triage' else label),*tail)
                 for key,label,*tail in plot.SERIES]

def evidence(z):
    rows=[]
    for j in range(len(z['i'])):
        row=dict(specimen=z['sid'][j],species=z['sp'][j],fold=z['fold'][j],condition=d.CONDS[z['c'][j]],
             initial_tp=z['now'][j,0],initial_fp=z['now'][j,1],ref_count=z['now'][j,2],restored_tp=z['after'][j,0],
             restored_fp=z['after'][j,1],gained=z['gained'][j],lost=z['lost'][j],
             before_identity=z['ids'][j,0],after_identity=z['ids'][j,1],new_identity=z['ids'][j,2],
             lost_identity=z['ids'][j,3],before_state=d.STATES[z['before_state'][j]],
             after_state=d.STATES[z['after_state'][j]],event=d.EVENTS[z['event'][j]],
             full_axis_peaks=int(-z['few'][j]),price=z['price'][j])
        for k in scoring.POL:row[k]=float(z[k][j])
        for k in ('df1','gain','loss','dt','dfp','restored_n','axis_excess'):row['pred_'+k]=z[k][j]
        for k,name in enumerate(d.STATES):row['p_'+name]=z['states'][j,k]
        for k,name in enumerate(d.EVENTS):row['p_'+name]=z['events'][j,k]
        for k,seed in enumerate(d.SEEDS):row['priority_'+str(seed)]=float(z['seed_priority'][j,k])
        rows.append(row)
    d.write(d.Q/'voi_views.csv',rows)
    errors=[]
    for tag,names,observed,predicted in [('risk',d.STATES,z['before_state'],z['states']),
                                         ('transition',d.EVENTS,z['event'],z['events'])]:
        for c in range(5):
            ii=(z['c']==c) if c else np.ones(640,bool)
            for j,name in enumerate(names):
                y=(observed[ii]==j).astype(float)
                prob=predicted[ii,j]
                errors.append(dict(target=tag,condition=d.CONDS[c] if c else 'four',category=name,
                              n=int(ii.sum()),observed=y.sum(),probability_mean=prob.mean(),brier=np.mean((y-prob)**2)))
    d.write(d.T/'voi_directional.csv',errors)
    burden=[]
    for label,ii in [('empty',z['few']==0),('one',z['few']==-1),('multiple',z['few']<-1),('all',z['few']<=0)]:
        if not ii.any():continue
        delta_fp=z['after'][ii,1]-z['now'][ii,1]
        delta_tp=z['after'][ii,0]-z['now'][ii,0]
        burden.append(dict(full_axis_group=label,views=ii.sum(),initial_tp=z['now'][ii,0].sum(),
            initial_fp=z['now'][ii,1].sum(),predicted_fp=z['dfp'][ii].sum(),actual_fp_delta=delta_fp.sum(),
            predicted_tp=z['dt'][ii].sum(),actual_tp_delta=delta_tp.sum(),fp_mae=np.mean(abs(z['dfp'][ii]-delta_fp)),
            tp_mae=np.mean(abs(z['dt'][ii]-delta_tp)),gain=np.sum(z['event'][ii]==0),lost=np.sum(z['event'][ii]==2)))
    d.write(d.T/'voi_cost_errors.csv',burden)

def profile():
    times=json.loads((d.L/'priorities.json').read_text(encoding='utf8'))['timings']
    history=read(d.OLD/'tables/voi_timing.csv')
    timer=[dict(method='triage',**t,extra_predictor='none',additional_release_ms='NA',additional_release_views=0,
           timing_source='New CPU timings, cached inputs and current spectra') for t in times]
    timer.extend(dict(**r,timing_source='Historical comparator CPU timings, prior run') for r in history if r['method']=='fixed')
    assert len(timer)==8
    d.write(d.T/'voi_timing.csv',timer)
    info=[json.loads((d.L/f'f{f}.json').read_text(encoding='utf8')) for f in d.FOLDS]
    d.write(d.T/'voi_training.csv',[dict(fold=a['fold'],models_proxy=a['n_provisional'],models_final=a['n_final'],
            pairs=a['pairs'],species=a['species'],features=len(a['features']),price=a['selected']['price'],
            predicted_per_action=a['selected']['predicted_delta_per_action'],seconds_including_preparation=a['seconds'],
            prep_seconds=a['prep_seconds']) for a in info])
    return info

def report(rows,pairs,info):
    out=['# VOI-Delta and simulated complete IR restoration','',
        'For each training panel the selected generator provided paired degraded and clean predictions. '
        'Three multi-output extra-trees regressors used observed degradation, donor disagreement, peak presence and local IR evidence. '
        'The fit weighted each species equally within a condition. The outcome classes included first hits, persistent zero hits, losses of all hits and three net count directions among persistent hits. '
        'The predicted marginal effect combined a direct within-species F1 change with the directional event expectation. '
        'The cost model predicted the restored detection count and corrected for the expected difference between full-axis and supported counts. '
        'It subtracted the current full-axis detection count and predicted net true hits to estimate the change in false detections. '
        'A constant cost term for the expected restored burden can otherwise give zero-peak predictions too high a priority.','',
        'The 11-species proxy regressors used only opposite training halves within a held-out inner group. '
        'The provisional prices were calibrated using predicted costs and then frozen. '
        'The paired upstream trajectories could influence generator selection, so these predictions do not constitute independent validation. '
        'Each final set of trees used 480 paired observations from 66 training species. '
        'No target, species ID, intervention outcome, condition or target mask was available to the priority model at inference. '
        'Computational costs exclude physical measurements and use cached input spectra. The archived ranking also requires its own generator.','',
        'The fold-specific costs per predicted additional false peak were '+', '.join(f"{r['selected']['price']:.3f}" for r in info)+'. '
        'The predeclared calibration target of 0.30 fewer predicted false detections per action concerned each training panel. '
        'It did not guarantee a realized reduction after transfer.','',
        '| Queue | Budget | F1 | Difference from random [95%] | FP difference [95%] | TP difference | F1 difference from distance | F1 difference from few peaks |',
        '|---|---|---|---|---|---|---|---|']
    for mode in scoring.MODES:
        for b in (10,25,50):
            r,=[z for z in rows if z['mode']==mode and z['method']=='triage' and z['budget_pct']==b and z['condition']=='four']
            comp={a['comparator']:a for a in pairs if a['mode']==mode and a['budget_pct']==b}
            def ci(k,fmt):
                return f"{r[k]:{fmt}} [{r[k+'_lo']:{fmt}}, {r[k+'_hi']:{fmt}}]"
            out.append(f"| {mode} | {b}% | {r['f1']:.6f} | {ci('delta_f1','+.6f')} | {ci('delta_total_fp','+.2f')} | {r['delta_total_tp']:+.2f} | {comp['distance']['delta_f1']:+.6f} | {comp['few']['delta_f1']:+.6f} |")
    out+=['','The primary queue contains 160 specimens per degradation. The secondary queues contain 40 within each fold. '
        'At 25% the four conditions collectively require 160 full simulated restorations of 1,814 nominal points. '
        'All unselected predictions remain in the score. Random and tied allocations use exact finite-population expectations. '
        'Each of 10,000 resamples repeats ranking and allocation within a fold-stratified species bootstrap. '
        'The comparison describes simulated restoration of historical measurements. It gives no prospective evidence of laboratory efficiency.','',
        '[Allocation results](voi.csv) · [Pairwise differences](voi_paired.csv) · [Observed transitions](events.csv) · '
        '[Cost calibration](voi_selection.csv) · [Cost errors](voi_cost_errors.csv) · [Priority inference](voi_timing.csv) · '
        '[Per-species records](../scores/voi_species.csv) · [Point reconstruction](../scores/voi_check.json) · '
        '[Independent FP intervals](../scores/voi_interval_check.json) · [Frozen protocol](../locks/voi/protocol.json)']
    out+=['',*mechanism.decompose()]
    (d.T/'voi_note.md').write_text('\n'.join(out)+'\n',encoding='utf8')

def main():
    bind()
    t=time.perf_counter()
    d.infer(replay=True)
    z=scoring.fetch()
    evidence(z)
    info=profile()
    rows,mat,allocation,pairs,detail=[[] for _ in range(5)]
    for mode in scoring.MODES:
        for target,block in zip([rows,mat,allocation,pairs,detail],scoring.by_mode(z,mode)):
            target.extend(block)
    endpoints=scoring.endpoints(rows,pairs)
    assert len(endpoints)==12
    for path,data in [(d.T/'voi.csv',rows),(d.T/'events.csv',mat),(d.Q/'voi_allocation.csv',allocation),
                      (d.T/'voi_paired.csv',pairs),(d.T/'voi_folds.csv',detail),(d.T/'voi_endpoints.csv',endpoints)]:
        d.write(path,data)
    independent=verify.run()
    intervals.interval()
    verify.endpoints(independent)
    mechanism.run(z)
    plot.plot()
    cap=plot.F/'Fig5_voi.md'
    cap.write_text(cap.read_text(encoding='utf8').replace('VOI-Triage','VOI-Delta'),encoding='utf8')
    report(rows,pairs,info)
    print('G5 endpoints',json.dumps({r['metric']:r['value'] for r in endpoints}),flush=True)
    print('G5 seconds',time.perf_counter()-t,flush=True)

if __name__=='__main__':main()

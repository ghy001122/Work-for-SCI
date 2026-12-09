"""Aggregate four frozen prediction folds and their same-spectrum paired controls."""
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from scipy.optimize import linear_sum_assignment

from specbridge_v2.scoring import Roster, paired, summarize, write_table, write_json
from .report import BUDGETS, load_registered, save_ledgers, score
from .audit_shapes import shape_audit


REFS = {'no_action_same_cg': 'action_net', 'no_action_c1_same_g': 'total_gain'}
METRICS = ['rmse', 'macro_f1', 'actual_fp', 'recall', 'top1']
FROC_OFFSETS = np.array([-23, -8, -4, -2, -1, 0, 1, 2, 4, 8, 23])


def read_folds(run, seed, arm, point, roster):
    directory = Path(run) / 'releases' / f'seed-{seed}' / arm
    blocks = [load_registered(directory / f'fold{f}' / f'{point}.npz', roster, f) for f in range(4)]
    order = np.argsort(np.concatenate([idx for idx, _ in blocks]))
    names = set(blocks[0][1]) - {'raman_axis', 'event_froc_offsets'}
    if any(set(block) - {'raman_axis', 'event_froc_offsets'} != names for _, block in blocks):
        raise ValueError(f'Inconsistent release schema across folds for {arm}/{point}')
    if any('event_froc_offsets' in block and not np.array_equal(block['event_froc_offsets'], FROC_OFFSETS) for _,block in blocks):
        raise ValueError('Event FROC differs from preregistered path')
    data = {}
    for key in names:
        vecs = []
        for idx, block in blocks:
            field = block[key]
            if field.ndim == 0 or field.shape == (1,): field = np.full(len(idx), field.item())
            if len(field) != len(idx):
                raise ValueError(f'Incorrect number of specimen rows in {key}')
            vecs.append(field)
        data[key] = np.concatenate(vecs)[order]
    if not np.array_equal(data['sample_id'], roster.ids):
        raise ValueError('Release order/identity mismatch')
    return data


def paired_false_centres(roster, reference, released):
    ref={k:g.pred_cm.to_numpy() for k,g in reference.groupby('sample_id')}
    cand={k:g.pred_cm.to_numpy() for k,g in released.groupby('sample_id')}
    records=[]
    for sid in sorted(ref.keys() | cand.keys()):
        i=roster.lookup[sid]; tag=dict(sample_id=sid,species=roster.species[i],fold=roster.folds[i]); a=ref.get(sid,np.empty(0));b=cand.get(sid,np.empty(0))
        for lo,hi,_ in roster.segments[i]:
            p=a[(a>=180+2*lo)&(a<180+2*hi)];q=b[(b>=180+2*lo)&(b<180+2*hi)]
            pairs={}
            if len(p) and len(q):
                gap=np.abs(p[:,None]-q[None,:]);row,col=linear_sum_assignment(np.where(gap<=8,gap/8,min(gap.shape)+1.))
                pairs={x:y for x,y in zip(row,col) if gap[x,y]<=8}
            for j,cm in enumerate(p):
                records.append(dict(**tag,ref_fp_cm=cm,candidate_fp_cm=q[pairs[j]] if j in pairs else np.nan,
                                    state='common_fp' if j in pairs else 'removed_fp'))
            for j,cm in enumerate(q):
                if j not in pairs.values():records.append(dict(**tag,ref_fp_cm=np.nan,candidate_fp_cm=cm,state='added_fp'))
    changes=pd.DataFrame(records,columns=['sample_id','species','fold','ref_fp_cm','candidate_fp_cm','state'])
    if changes.ref_fp_cm.notna().sum()!=len(reference) or changes.candidate_fp_cm.notna().sum()!=len(released):raise ValueError('Unbalanced false-positive ledger')
    return changes


def comparisons(reference, released, output, status,roster):
    summary, event = paired(reference['truth'], released['truth'], reference['samples'], released['samples'],
                            reference['unmatched'], released['unmatched'])
    event['state'] = np.select([event.hit_ref & event.hit_cand, event.hit_ref, event.hit_cand],
                               ['common', 'lost', 'gained'], default='unmatched_truth')
    write_table(output / 'truth_peak_changes.csv', event)
    false = pd.concat([reference['unmatched'].assign(spectrum='reference'),
                       released['unmatched'].assign(spectrum='candidate')], ignore_index=True)
    write_table(output / 'unmatched_predictions.csv', false)
    false_changes=paired_false_centres(roster,reference['unmatched'],released['unmatched'])
    write_table(output / 'false_peak_changes.csv',false_changes)
    rank = reference['ranks'].merge(released['ranks'], on=['sample_id','species','fold'],
                                    suffixes=('_ref','_candidate'), validate='one_to_one')
    rank['top1_entered'] = (rank.top1_ref == 0) & (rank.top1_candidate == 1)
    rank['top1_left'] = (rank.top1_ref == 1) & (rank.top1_candidate == 0)
    write_table(output / 'retrieval_changes.csv', rank)
    summary['top1_entered'] = int(rank.top1_entered.sum())
    summary['top1_left'] = int(rank.top1_left.sum())
    for idx,row in summary.iterrows():
        region={'all':lambda x:x.notna(),'800-1200':lambda x:(x>=800)&(x<1200),'1200-exact':lambda x:x==1200,
                '180-374':lambda x:(x>=180)&(x<374)}[row.band]
        before=region(false_changes.ref_fp_cm);after=region(false_changes.candidate_fp_cm)
        summary.loc[idx,'fp_entered_band_or_added']=int((after&~before).sum())
        summary.loc[idx,'fp_left_band_or_removed']=int((before&~after).sum())
        summary.loc[idx,'fp_common_in_band']=int((before&after).sum())
    return summary.assign(comparison=status)


def regional_status(value, budget):
    return 'compliant' if value <= budget else 'over_budget'


def paired_columns(released, references, budget):
    macro = dict(released['macro'], scope='macro', species='', score_budget_status=regional_status(released['macro']['actual_fp'], budget))
    spec = released['species'].set_index('species').copy()
    spec['scope'] = 'species'
    for field, value in references.items():
        tag = REFS[field]
        aligned = value['species'].set_index('species').loc[spec.index]
        for k in METRICS:
            spec[f'{tag}_delta_{k}'] = spec[k] - aligned[k]
            macro[f'{tag}_delta_{k}'] = macro[k] - value['macro'][k]
        for k in ['hard341_hits']:
            spec[f'{tag}_delta_{k}'] = spec[k] - aligned[k]
            macro[f'{tag}_delta_{k}'] = macro['hard341'] - value['macro']['hard341']
        spec[f'{tag}_ref_actual_fp'] = aligned.actual_fp
        spec[f'{tag}_ref_macro_budget_status'] = regional_status(value['macro']['actual_fp'], budget)
        macro[f'{tag}_ref_actual_fp'] = value['macro']['actual_fp']
        macro[f'{tag}_ref_macro_budget_status'] = regional_status(value['macro']['actual_fp'], budget)
    return macro, spec.reset_index()


def froc(roster, indices, data):
    rows = []
    for k in range(2, 31):
        samples, _, _ = roster.measure(indices, data['pred'], ledger=False, prominence=k / 100)
        _, metrics = summarize(samples)
        rows.append(dict(path='fixed_spectrum', prominence=k/100, threshold_slot_offset=np.nan, frozen=k==10, **metrics))
    if 'event_froc_preds' in data:
        values = data['event_froc_preds']
        if values.shape != (len(indices), len(FROC_OFFSETS), 625):
            raise ValueError('Unexpected event FROC shape')
        if not np.array_equal(values[:, np.flatnonzero(FROC_OFFSETS == 0).item(), :], data['pred']):
            raise ValueError('Frozen event FROC spectrum differs from actual release')
        for j, offset in enumerate(FROC_OFFSETS):
            samples, _, _ = roster.measure(indices, values[:, j, :], ledger=False, prominence=.10)
            _, metrics = summarize(samples)
            rows.append(dict(path='event_rerender', prominence=.10, threshold_slot_offset=offset, frozen=offset==0, **metrics))
    return pd.DataFrame(rows)


def update_global(run, filenames):
    # Independent CPU workers may finish at the same time. Build only from complete, immutable arm tables.
    with FileLock(str(run / '.publish_reports.lock'), timeout=180):
        for name in filenames:
            files = sorted(f for f in (run/'scores').glob(f'seed-*/*/{name}') if (f.parent/'SCORED.json').is_file())
            if files:
                write_table(run / name, pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True, sort=False))


def report_arm(bundle, run, arm, seed):
    run = Path(run)
    roster = Roster(bundle)
    dest = run / 'scores' / f'seed-{seed}' / arm
    indices = np.arange(len(roster.ids))
    output = {}
    def add(file, frame, tag):
        output.setdefault(file, []).append(frame.assign(**tag))
    points=dict(BUDGETS)
    release_root=run/'releases'/f'seed-{seed}'/arm
    if all((release_root/f'fold{f}'/'original.npz').is_file() for f in range(4)):
        points['original']=np.nan
    for point, budget in points.items():
        data = read_folds(run, seed, arm, point, roster)
        if 'half' in data and not np.array_equal(data['half'],roster.halves):raise ValueError('Incorrect scoring half')
        if 'slot' in data:data['tau_slot']=data['slot']
        if 'infeasible' in data:data['adaptation_feasible']=~data['infeasible'].astype(bool)
        if 'adaptation_fp' not in data and 'infeasible' in data:
            adaptation=np.full(len(indices),np.nan)
            for f in range(4):
                table=pd.read_csv(release_root/f'fold{f}'/'thresholds.csv')
                for h in (0,1):
                    val=table[(table.point==point)&(table.score_half==h)]
                    if len(val)!=1:raise ValueError('Missing calibration direction')
                    adaptation[(roster.folds==f)&(roster.halves==h)]=val.adapt_fp.item()
            data['adaptation_fp']=adaptation
        if arm.startswith(('PhyPeak-Net', 'PeakAct-Attn')):
            mandatory = {'swap', *REFS, 'c_base', 'g', 'w_mse', 'tau','k1','k2','gaussian','action_count',
                         'event_froc_preds', 'event_froc_tau'}
            missing = mandatory - set(data)
            if missing: raise ValueError(f'Incomplete registered intervention release: {sorted(missing)}')
        main = score(roster, indices, data['pred'])
        store = dest / point
        save_ledgers(store/'correct', main)
        tag = dict(arm=arm, seed=seed, point=point, budget=budget)
        refs = {}
        if 'swap' in data:
            swap = score(roster, indices, data['swap'])
            save_ledgers(store/'swap', swap)
            main['macro']['query_swap_delta_f1'] = main['macro']['macro_f1'] - swap['macro']['macro_f1']
            main['species']['query_swap_delta_f1'] = (main['species'].macro_f1 - swap['species'].macro_f1)
            add('action_paired.csv', comparisons(swap, main, store/'swap_to_correct','correct_minus_swap',roster), tag)
        else:
            main['macro']['query_swap_delta_f1'] = np.nan
            main['species']['query_swap_delta_f1'] = np.nan
        for field in REFS:
            if field not in data: continue
            refs[field] = score(roster, indices, data[field])
            save_ledgers(store / field, refs[field])
            add('action_paired.csv', comparisons(refs[field], main, store / field, field,roster), tag)
        macro, per_species = paired_columns(main, refs, budget)
        uses_action_head='k1' in data
        macro.update(raw050='NA', k_max=3 if uses_action_head else 0 if refs else np.nan, mean_actions=np.mean(data['action_count']) if 'action_count' in data else np.nan)
        if point=='original':macro['score_budget_status']='original'
        macro['swap_kind']=('fixed_foundation_query_ir' if uses_action_head else 'static_fixed_foundation' if refs else 'whole_ir_input_swap') if 'swap' in data else 'NA'
        metadata = [key for key in ['sample_id','c_base','g','w_mse','tau','action_count','adaptation_fp','adaptation_feasible','tau_slot'] if key in data]
        params = pd.DataFrame({k:data[k] for k in metadata}).assign(fold=roster.folds, score_half=roster.halves)
        write_table(store / 'release_parameters.csv', params)
        add('race_live.csv', pd.concat([pd.DataFrame([macro]), per_species], ignore_index=True), tag)
        if refs:
            for (fold, half), sub in params.groupby(['fold','score_half']):
                vals={k:sub[k].iloc[0] for k in ['c_base','g','w_mse','tau','adaptation_fp','adaptation_feasible','tau_slot'] if k in sub}
                if any(sub[k].nunique(dropna=False)!=1 for k in vals): raise ValueError('Nonconstant frozen direction parameter')
                half_metrics = summarize(main['samples'].loc[np.flatnonzero((roster.folds==fold)&(roster.halves==half))])[1]
                add('race_live.csv', pd.DataFrame([dict(scope='direction', fold=fold, score_half=half, **vals, **half_metrics,
                    score_budget_status=regional_status(half_metrics['actual_fp'],budget))]), tag)
        shape, detail = shape_audit(roster, indices, data['pred'], main['truth'])
        add('baseline_physics.csv', shape[[c for c in shape if not c.startswith('si_')]], tag)
        add('baseline_physics_si.csv', shape[['fold','n_specimens','n_species'] + [c for c in shape if c.startswith('si_')]], tag)
        write_table(store/'baseline_physics_specimens.csv', detail)
        if point in BUDGETS:add('froc.csv', froc(roster, indices, data), tag)
        for field, label in [('pred','K3'), ('k1','K1'), ('k2','K2'), ('gaussian','same_actions_gaussian'),
                             ('no_action_same_cg','all_off'),('rawU0','rawU0')]:
            if field not in data or not uses_action_head: continue
            stats = main if field=='pred' else refs.get(field) or score(roster,indices,data[field])
            add('k_line_shape_replay.csv', pd.DataFrame([dict(replay=label, **stats['macro'])]), tag)
    for name, frames in output.items():
        write_table(dest / name, pd.concat(frames, ignore_index=True, sort=False))
    output.update({name:[] for name in training_tables(run,arm,seed)})
    write_json(dest / 'SCORED.json', dict(arm=arm, seed=seed, points=list(points), source='four_frozen_625_bin_releases'))
    update_global(run, output.keys())
    from .report_figures import arm_conclusion
    arm_conclusion(run,arm,seed)
    return dest


def training_tables(run,arm,seed):
    release_root=run/'releases'/f'seed-{seed}'/arm
    dest=run/'scores'/f'seed-{seed}'/arm
    names=[]
    calibration=[];curves=[];interactions=[]
    for f in range(4):
        rd=release_root/f'fold{f}'
        for filename in sorted(rd.glob('*_interaction.csv')):
            interactions.append(pd.read_csv(filename).assign(arm=arm,seed=seed,fold=f,point=filename.name.split('_')[0]))
        for filename,kind in [('calibration_grid.csv','action'),('static_grid.csv','static')]:
            if (rd/filename).is_file():
                t=pd.read_csv(rd/filename);calibration.append(t.assign(arm=arm,seed=seed,fold=f,calibration_kind=kind))
        troot=run/'training'/f'seed-{seed}'/arm/f'fold{f}'
        for filename in sorted(troot.glob('*/training.csv')):
            try:trace=pd.read_csv(filename)
            except pd.errors.EmptyDataError:
                if not arm.startswith('prior_'):raise ValueError(f'Missing optimizer trace for trained method {filename}')
                trace=pd.DataFrame([dict(step=0,fit_kind='analytic_training_species_prior',optimizer_updates=0)])
            curves.append(trace.assign(arm=arm,seed=seed,fold=f,phase=filename.parent.name,source='training'))
        for filename in sorted(troot.glob('*/checkpoints.csv')):
            table=pd.read_csv(filename)
            if 'step' not in table:continue
            numeric=[k for k in ('rmse','macro_f1','actual_fp','recall','top1') if k in table]
            if numeric:curves.append(table.groupby('step',as_index=False)[numeric].mean().assign(arm=arm,seed=seed,fold=f,phase=filename.parent.name,source='validation_species_macro'))
        classical=run/'classic'/f'seed-{seed}'/arm/f'fold{f}/curve.csv'
        if classical.is_file():curves.append(pd.read_csv(classical).assign(arm=arm,seed=seed,fold=f,source='classic_curves'))
    if calibration:
        write_table(dest/'calibration_grid.csv',pd.concat(calibration,ignore_index=True,sort=False));names.append('calibration_grid.csv')
    if curves:
        write_table(dest/'convergence.csv',pd.concat(curves,ignore_index=True,sort=False));names.append('convergence.csv')
    if interactions:
        write_table(dest/'action_interactions.csv',pd.concat(interactions,ignore_index=True,sort=False));names.append('action_interactions.csv')
    return names

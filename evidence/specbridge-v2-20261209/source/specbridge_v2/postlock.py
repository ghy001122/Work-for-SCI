"""Summarize the actually trained subtractions and nested sample sizes after lock."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .scoring import AXIS, Roster, summarize, write_table


def read_scores(roster, path):
    with np.load(path, allow_pickle=False) as data:
        idx = roster.indices(data['sample_id'])
        if len(idx) != len(roster.ids) or not np.array_equal(data['raman_axis'], AXIS):
            raise ValueError(f'Incomplete sample roster or invalid coordinates in {path}')
        signal = data['pred']
        specimens, truth, _ = roster.measure(idx, signal)
        ranks, top = roster.ranks(idx, signal)
    species, results = summarize(specimens)
    results.update(hard341=int((truth.hard341 & truth.hit).sum()), top1=top)
    return results, species, ranks


def summarize_lock(run, bundle):
    lock = json.loads((run / 'lock.json').read_text(encoding='utf8'))
    arm, variant, simple = lock['neural_arm'], lock['neural_variant'], lock['simple_arm']
    roster = Roster(bundle)
    seed_root = run / 'reports/seed-2026'
    root = seed_root if variant == 'registered' else seed_root / variant
    simple_root = run / 'matched_anchors/seed-2026'
    cuts = ['remove_shift', 'remove_gain']
    if arm in ('S2', 'S3a', 'S3b', 'birth-off', 'S4'):
        cuts.append('remove_B')
    if arm in ('S3a', 'S3b'):
        cuts.append('remove_birth')
    if arm == 'S4':
        cuts.append('remove_rerank')
    trials, curves = [], []
    for point, cap in (('fp130', 1.30), ('fp100', 1.00)):
        suffix = Path(point) / 'correct/published.npz'
        baseline_path = root / arm / suffix
        baseline, before, rank_before = read_scores(roster, baseline_path)
        for cut in cuts:
            path = seed_root / cut / arm / suffix
            result, after, rank_after = read_scores(roster, path)
            paired = after.merge(before, on=['species', 'fold'], suffixes=('_minus', '_full'), validate='one_to_one')
            if len(paired) != 88:
                raise ValueError('Subtraction did not preserve the 88 paired species')
            ranks = rank_after.merge(rank_before, on=['sample_id', 'species', 'fold'], suffixes=('_minus','_full'), validate='one_to_one')
            row = dict(arm=arm, variant=variant, point=point, removed=cut, species=len(paired), **result,
                       over_budget=result['actual_fp'] > cap + 1e-12, source=str(path.relative_to(run)))
            row.update({f'delta_{key}': result[key] - baseline[key] for key in result})
            row['entered_top1'] = int(((ranks.top1_minus==1) & (ranks.top1_full==0)).sum())
            row['lost_top1'] = int(((ranks.top1_minus==0) & (ranks.top1_full==1)).sum())
            trials.append(row)
        for limit in (14, 40, 80, 120):
            neural = baseline_path if limit == 120 else root / f'pairs-{limit}' / arm / suffix
            donor = (run / 'anchors_2026' / simple / f'amplitude_{point}.npz' if limit == 120
                     else simple_root / f'pairs-{limit}' / simple / 'calibrated' / point / 'published.npz')
            comparator, _, _ = read_scores(roster, donor)
            for name, path in ((simple, donor), (arm, neural)):
                row = dict(pairs_per_training_fold=limit, point=point, arm=name, seed=2026)
                if path.is_file():
                    result = comparator if name == simple else (baseline if limit == 120 else read_scores(roster,path)[0])
                    row.update(status='measured', **result, over_budget=result['actual_fp'] > cap + 1e-12,
                               source=str(path.relative_to(run)))
                    row.update({f'delta_vs_simple_{key}': value - comparator[key] for key, value in result.items()})
                else:
                    fits = Path('seed-2026') if variant in ('registered','swap_repair') else Path('seed-2026') / variant
                    receipts = [p for parent in (run/'provenance/fits',run/'main')
                                for p in (parent/fits/f'pairs-{limit}').glob('*/fold*/NOT_ESTIMABLE.json')
                                if not (p.parent/'TRAIN_OK').is_file()]
                    if not receipts: raise FileNotFoundError(path)
                    row.update(status='not_estimable', reason=json.loads(receipts[0].read_text(encoding='utf8')).get('reason'),
                               source=' | '.join(str(p.relative_to(run)) for p in receipts))
                curves.append(row)
    write_table(run / 'reports/ablation_paired.csv', pd.DataFrame(trials))
    write_table(run / 'reports/paired_data_curve.csv', pd.DataFrame(curves))
    scores=pd.read_csv(run / 'reports/confirmation_scores.csv')
    comparisons=[]
    for (seed,point), group in scores.groupby(['seed','point']):
        methods=group.set_index('method',verify_integrity=True)
        for instance,reference in (('neural','B'),('neural','B_G'),('neural','B200+50'),('neural','simple'),
                                   ('simple','B'),('simple','B_G'),('simple','B200+50')):
            candidate,opponent=methods.loc[instance],methods.loc[reference]
            row=dict(seed=seed,point=point,method=arm if instance=='neural' else simple,
                     comparator=simple if reference=='simple' else reference,status=opponent.status)
            if opponent.status=='measured':
                row.update({f'delta_{key}':candidate[key]-opponent[key] for key in
                            ('rmse','macro_f1','actual_fp','recall','hard341','top1')})
                row.update(candidate_fp=candidate.actual_fp,opponent_fp=opponent.actual_fp,
                           extra_fp=candidate.actual_fp>opponent.actual_fp+1e-12)
            comparisons.append(row)
    write_table(run / 'reports/confirmation_descriptive_pairs.csv',pd.DataFrame(comparisons))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    summarize_lock(args.run, args.bundle)

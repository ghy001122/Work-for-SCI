"""Recompute PhySpec-Bridge scores from immutable 625-bin releases."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from specbridge_v2.scoring import AXIS, Roster, paired, summarize, write_json, write_table


BUDGETS = {'fp130': 1.30, 'fp100': 1.00}


def baseline_path(archive, seed, key):
    portable=Path(archive)/f'provenance/frozen_baselines/seed-{seed}'/(key+'.npz')
    manifest=os.environ.get('SPB_V2_BASELINES')
    if manifest and Path(manifest).is_file():
        mapping=json.loads(Path(manifest).read_text(encoding='utf-8-sig'))
        value=mapping.get('seeds',mapping).get(str(seed),{}).get(key)
        if isinstance(value,dict):value=value.get('path')
        if value and Path(value).is_file():return Path(value)
    return portable


def load_registered(path, roster, fold=None):
    with np.load(path, allow_pickle=False) as z:
        p = {key: z[key] for key in z.files}
    if not np.array_equal(AXIS, p['raman_axis']):
        raise ValueError(f'Unexpected Raman axis in {path}')
    indices = roster.indices(p['sample_id'])
    required = np.flatnonzero(roster.folds == fold) if fold is not None else np.arange(len(roster.ids))
    if set(indices) != set(required) or p['pred'].shape != (len(indices), 625):
        raise ValueError(f'Incomplete roster or spectrum in {path}')
    for key, original in [('species', roster.species), ('fold', roster.folds), ('score_half', roster.halves)]:
        if key in p and not np.array_equal(np.broadcast_to(p[key], (len(indices),)), original[indices]):
            raise ValueError(f'{key} mismatch in {path}')
    return indices, p


def score(roster, indices, pred):
    samples, truth, false = roster.measure(indices, pred)
    species, macro = summarize(samples)
    ranks, top1 = roster.ranks(indices, pred)
    hard = truth[truth.hard341].groupby('species').hit.sum()
    species['hard341_hits'] = species.species.map(hard).fillna(0).astype(int)
    species['top1'] = species.species.map(ranks.groupby('species').top1.mean())
    macro.update(hard341=int(hard.sum()), top1=top1, n_specimens=len(samples), n_species=len(species),
                 n_queries=len(ranks), n_query_species=ranks.species.nunique())
    return dict(samples=samples, truth=truth, unmatched=false, species=species, ranks=ranks, macro=macro)


def save_ledgers(path, output):
    for key in ['species', 'samples', 'truth', 'unmatched', 'ranks']:
        write_table(path / f'{key}.csv', output[key])


def replay_anchors(bundle, archive, out):
    roster = Roster(bundle)
    out = Path(out)
    root = Path(archive) / 'reports/seed-2026/controls'
    checks = []
    for method in ['S0p', 'S4']:
        parent = root / method
        historical = pd.read_csv(parent / 'summary.csv')
        for point, budget in BUDGETS.items():
            source = parent / 'B10' / point
            indices, released = load_registered(source / 'published.npz', roster)
            output = score(roster, indices, released['pred'])
            archive_row = historical[(historical.arm == 'B10') & (historical.point == point)].squeeze()
            macro = output['macro']
            for key in ('rmse', 'macro_f1', 'actual_fp', 'recall', 'top1', 'hard341'):
                np.testing.assert_allclose(macro[key], float(archive_row[key]), atol=1e-12, rtol=0, err_msg=f'{method}/{point}/{key}')
            snapshots = {'ranks': ['sample_id', 'species', 'fold', 'rank', 'top1'],
                         'species': ['species', 'fold', 'n', 'tp', 'fp', 'fn']}
            for key, fields in snapshots.items():
                current = output[key][fields].sort_values(fields[0]).reset_index(drop=True)
                expected = pd.read_csv(source / f'{key}.csv')[fields].sort_values(fields[0]).reset_index(drop=True)
                pd.testing.assert_frame_equal(current, expected, check_dtype=False, check_exact=True)
            if not (macro['n_queries'] == 72 and macro['n_query_species'] == 38 and output['truth'].hard341.sum() == 341):
                raise ValueError('Unregistered retrieval or hard-peak denominator')
            save_ledgers(out / method / point, output)
            checks.append(dict(foundation=method+'_B10', c_base=1, seed=2026, point=point, budget=budget,
                               **macro, fp_minus_budget=macro['actual_fp'] - budget,
                               score_budget_status='compliant' if macro['actual_fp'] <= budget else 'over_budget',
                               source=str(source / 'published.npz'), status='replayed'))
    write_table(out / 'anchor_replay.csv', checks)
    write_json(out / 'ANCHORS_PASS.json', dict(passed=True, numeric_tolerance=1e-12, n_points=4,
                                               exact_checks=['sample_id', 'species', 'fold', 'rank', 'top1', 'n', 'tp', 'fp', 'fn']))
    return pd.DataFrame(checks)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['anchors', 'arm'])
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--arm')
    parser.add_argument('--seed', type=int, default=2026)
    a = parser.parse_args()
    if a.action == 'anchors':
        if not a.archive: parser.error('anchors requires --archive')
        print(replay_anchors(a.bundle, a.archive, a.run / 'anchors').to_string(index=False))
    else:
        if not a.arm: parser.error('arm requires --arm')
        from .report_arm import report_arm
        report_arm(a.bundle, a.run, a.arm, a.seed)


if __name__ == '__main__':
    main()

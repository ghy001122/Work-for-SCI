"""Rebuild inner selection from the cached out-of-fit H inputs and saved weights.

Run from the experiment directory with python -B -X utf8 src/replay_selection.py.
No training, formal predictions, formal scores or external observations are used.
The model forward pass comes from decision.logits. Hard release, pooling, budget
checks and ordering below are independent of the calibration and DP evaluators.
"""
from functools import lru_cache
from pathlib import Path
import csv
import json
import os

for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'

import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision import logits, SEEDS

ROOT = Path(__file__).resolve().parents[1]
LIMITS = np.array([1.171, .960, 550 / 640])
OFFSETS = {
    'direct': (0., 0., 0.),
    'guard': (-.20, -.15, -.20),
    'precision': (-.10, -.10, -.45),
    'gain': (0., 0., .20),
    'exchange': (.10, .10, -.10),
    'caution': (.0, -.30, .0),
}
GROUPS = ('1', '2', '3', '0', 'q')
TOL = 1e-12


def load_json(path):
    return (ROOT / path).read_text(encoding='utf-8')


@lru_cache(None)
def block(name, group):
    fields = ('i', 'c', 'sp', 'nref', 'tp', 'fp', 'is_t1', 'valid',
              'alt', 'context', 'add')
    with np.load(ROOT / 'cache' / 'H' / (name + '.npz'), allow_pickle=False) as ar:
        data = {k: ar[group + '_' + k] for k in fields}
    assert np.unique(data['sp']).size == 22
    assert np.unique(data['i']).size == 40 and len(data['i']) == 200
    assert data['valid'][:, 0].all() and not (data['is_t1'] & ~data['valid'][:, 1]).any()
    return data


@lru_cache(None)
def forward(name, group, arch):
    fit = name.split('_')[0][1:]
    query = name.split('_')[1][1:]
    assert query not in fit and query in ('0', '1', '2', '3')
    expected_names = ['t' + fit.replace(q, '') + '_q' + q for q in fit]
    for seed in SEEDS:
        log = json.loads(load_json(f'fits/H{fit}/{arch}{group}_{seed}.json'))
        assert (log['arch'], log['group'], log['seed']) == (arch, group, seed)
        assert log['names'] == expected_names
        assert len(log['trace']) == 64 and np.isfinite(log['trace']).all()
        assert sum(log['updates'].values()) > 0
    data = block(name, group)
    raw = logits(fit, group, data, arch)
    assert raw.shape == (3, len(data['i']), 5) and (raw[:, :, 0] == 0).all()
    assert np.isfinite(raw[:, data['valid']]).all()
    return raw.astype(np.float64)


def release(raw, panel, bias):
    scores = raw.copy()
    t, extra, add = OFFSETS[bias]
    scores[:, :, 1] += t + extra * panel['is_t1']
    scores[:, :, 2:] += add
    scores = np.where(panel['valid'], scores.mean(0), -np.inf)
    picks = scores.argmax(1)
    picks[(scores == scores.max(1, keepdims=True)).sum(1) > 1] = 0
    return picks


def measure(panel, picks):
    index = np.arange(len(picks))
    assert panel['valid'][index, picks].all()
    tp = panel['tp'][index, picks]
    fp = panel['fp'][index, picks]
    species, k = np.unique(panel['sp'], return_inverse=True)
    size = len(species)
    cond = panel['c']

    def cells(w):
        return np.bincount(k + cond * size, weights=w,
                           minlength=5 * size).reshape(5, size)

    den = cells(tp + fp + panel['nref'])
    f1 = np.divide(2 * cells(tp), den, out=np.ones_like(den), where=den != 0).mean(1)
    fp_macro = (cells(fp) / cells(np.ones_like(fp))).mean(1)
    rates = np.array([fp_macro[0], fp_macro[1:].mean(), fp[cond > 0].mean()])
    score = .3 * f1[0] + .5 * f1[1:].mean() + .1 * (f1[2] + f1[4])
    return dict(conditions=f1.tolist(), deg=float(f1[1:].mean()),
                rates=rates.tolist(), violation=float(np.maximum(0, rates / LIMITS - 1).sum()),
                score=float(score), tp=int(tp[cond > 0].sum()), fp=int(fp[cond > 0].sum()),
                counts=np.bincount(picks, minlength=5).tolist())


def compare(actual, locked):
    for key in ('tp', 'fp', 'counts'):
        assert actual[key] == locked[key], (key, actual[key], locked[key])
    diff = max(float(np.max(np.abs(np.asarray(actual[k]) - locked[k])))
               for k in ('rates', 'deg', 'conditions', 'violation', 'score'))
    assert diff < TOL, diff
    return diff


def order(item):
    return item['violation'] > 0, item['violation'], -item['score'], -item['tp']


def wins_both(item, ref):
    return (item['conditions'][0] > ref['conditions'][0] + TOL
            and item['deg'] > ref['deg'] + TOL)


def replay(f):
    lock = json.loads(load_json(f'locks/f{f}.json'))
    scope = '0123'.replace(str(f), '')
    names = [f't{scope.replace(q, "")}_q{q}' + ('_oof' if f == 4 else '') for q in scope]
    assert lock['scope'] == scope and lock['names'] == names
    grid = lock['grid']
    expected = [(g, arch, b) for g in GROUPS
                for arch in (['H', 'Simple'] if g in '123' else ['H']) for b in OFFSETS]
    assert [(a['group'], a['arch'], a['bias']) for a in grid] == expected
    s, w = lock['controls']['S'], lock['controls']['W']
    assert s['counts'] == [200 * len(scope), 0, 0, 0, 0]
    assert w['counts'] == [0, 200 * len(scope), 0, 0, 0]
    baseline = None
    rebuilt = []
    difference = 0.
    for group in GROUPS:
        blocks = [block(n, group) for n in names]
        panel = {k: np.concatenate([bl[k] for bl in blocks])
                 for k in ('i', 'sp', 'c', 'nref', 'tp', 'fp', 'is_t1', 'valid')}
        assert np.unique(panel['sp']).size == 22 * len(scope)
        assert np.unique(panel['i']).size == 40 * len(scope)
        assert set(panel['c']) == set(range(5))
        assert len(set(zip(panel['i'], panel['c']))) == 200 * len(scope)
        roster = np.stack([panel[k] for k in ('i', 'sp', 'c', 'nref')])
        if baseline is None:
            baseline = roster
        np.testing.assert_array_equal(roster, baseline)
        difference = max(difference, compare(measure(panel, np.zeros(len(panel['i']), int)), s))
        for arch in (['H', 'Simple'] if group in '123' else ['H']):
            raw = np.concatenate([forward(n, group, arch) for n in names], 1)
            for bias in OFFSETS:
                stats = measure(panel, release(raw, panel, bias))
                difference = max(difference, compare(stats, grid[len(rebuilt)]))
                rebuilt.append(dict(group=group, arch=arch, bias=bias, **stats))

    for key in ('main', 'Simple', 'SimpleOwn', '0', 'q'):
        groups = (lock['main']['group'] if key == 'Simple'
                  else key if key in ('0', 'q') else '123')
        architecture = 'Simple' if key.startswith('Simple') else 'H'
        options = [x for x in rebuilt if x['group'] in groups and x['arch'] == architecture]
        choice = min(options, key=order)
        assert all(choice[k] == lock[key][k] for k in ('group', 'arch', 'bias'))
        difference = max(difference, compare(choice, lock[key]))

    rows = []
    for group in '123':
        options = [x for x in rebuilt if x['group'] == group and x['arch'] == 'H']
        simple = min([x for x in rebuilt if x['group'] == group and x['arch'] == 'Simple'],
                     key=order)
        compliant = [x for x in options if x['violation'] == 0]
        refs = {'S': s, 'W': w, 'Simple': simple}
        jointly = sum(all(wins_both(x, ref) for ref in refs.values()) for x in compliant)
        entry = dict(panel=f, role='deployment_inner' if f == 4 else 'outer_training_inner',
                     fit_groups=scope, round=int(group), species=22 * len(scope),
                     specimens=40 * len(scope), degraded_views=160 * len(scope),
                     clean_macro_fp_cap=LIMITS[0], degraded_macro_fp_cap=LIMITS[1],
                     degraded_raw_per_view_cap=LIMITS[2], degraded_raw_cap=LIMITS[2]*160*len(scope),
                     n_H=len(options), n_H_compliant=len(compliant),
                     n_H_compliant_beats_all_both=jointly,
                     simple_bias=simple['bias'], locked_main_round=int(lock['main']['group']),
                     locked_main_bias=lock['main']['bias'], source=f'locks/f{f}.json')
        for key, ref in refs.items():
            entry[key + '_clean_f1'] = ref['conditions'][0]
            entry[key + '_degraded_f1'] = ref['deg']
            entry[key + '_compliant'] = int(ref['violation'] == 0)
            entry['n_H_compliant_beats_' + key + '_both'] = sum(wins_both(x, ref) for x in compliant)
        rows.append(entry)
    return rows, difference, len(rebuilt)


def main():
    assert SEEDS == (2026, 2027, 2028)
    results = [replay(f) for f in range(5)]
    rows = [row for r, _, _ in results for row in r]
    summary = dict(
        passed=True, scope='OOF selection only. No formal evaluations or external cases.',
        panels='Panels 0 to 3 compare H, S, W and Simple on the same 66 training species per panel. Panel 4 covers 88 internal species for deployment. Overlapping panels must not be pooled as independent samples.',
        method='The decision.logits forward pass reads three seed checkpoints on cached H features. Independent NumPy code applies all offsets, pools counts and checks lock ordering and all decisions. S is recomputed from slot K. W is the paired training-only control from each lock.',
        budget='Same three caps for all methods. The raw degraded cap scales as 550/640 per view. This is 412.5 over 480 views, so 412 integer false peaks are permitted, and 550 over 640 views.',
        dominance='Each counted H policy meets all caps and exceeds S, W and the same-round training-selected Simple on both clean and degraded F1. Control budget status is shown separately. Differences within 1e-12 are ties. These are descriptive comparisons, not significance tests.',
        seeds=list(SEEDS), offsets=list(OFFSETS), checked_combinations=sum(k for _, _, k in results),
        max_abs_error=max(d for _, d, _ in results), selection_and_counts_exact=True,
        by_panel=[dict(panel=f, n_H=sum(x['n_H'] for x in panel),
                       n_H_compliant=sum(x['n_H_compliant'] for x in panel),
                       n_H_compliant_beats_all_both=sum(x['n_H_compliant_beats_all_both'] for x in panel))
                  for f, (panel, _, _) in enumerate(results)],
        details='tables/selection_feasibility.csv')
    with (ROOT / 'tables/selection_feasibility.csv').open(encoding='utf-8-sig',newline='') as stream:
        archived = list(csv.DictReader(stream))
    assert len(rows)==len(archived)
    for old,new in zip(archived,rows):
        assert old.keys()==new.keys()
        for k,v in new.items():
            if str(v)!=old[k]:assert abs(float(v)-float(old[k]))<1.e-10, (k,v,old[k])
    print('Omega inner selection',summary['checked_combinations'],'combinations. Max error',summary['max_abs_error'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    main()

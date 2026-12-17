"""Portable G5 replay. Only the frozen scores/voi_views.csv ledger is required.

F1 is averaged over all tied choices after pooling the counts in each species.
For the FP interval, species are resampled within folds before fixing the quota.
All four conditions share the same species multiplicities in each draw.
"""
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

CONDITIONS = ('mask10', 'mask25', 'snr20', 'snr10')
COMPARATORS = {'risk': 'distance', 'random': 'random', 'few': 'few'}


def _ledger(run):
    queues = {c: [] for c in CONDITIONS}
    with (Path(run) / 'scores' / 'voi_views.csv').open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            for key in ('initial_tp', 'initial_fp', 'restored_tp', 'restored_fp',
                        'ref_count', 'full_axis_peaks', 'gained', 'lost', 'fold'):
                r[key] = int(r[key])
                assert r[key] >= 0
            for key in ('triage', 'distance', 'few'):
                r[key] = float(r[key])
                assert math.isfinite(r[key])
            r['random'] = 0.
            assert r['few'] == -r['full_axis_peaks']
            assert r['initial_tp'] + r['gained'] - r['lost'] == r['restored_tp']
            assert max(r['initial_tp'], r['restored_tp']) <= r['ref_count']
            score = math.fsum(float(r['priority_' + str(seed)]) for seed in (2026, 2027, 2028)) / 3
            assert abs(score - r['triage']) < 1e-10
            queues[r['condition']].append(r)
    ids = None
    for rows in queues.values():
        panel = {r['specimen']: (r['fold'], r['species'], r['ref_count'],
                                 r['restored_tp'], r['restored_fp']) for r in rows}
        assert len(panel) == len(rows) == 160
        if ids is None:
            ids = panel
        assert panel == ids
    return list(queues.values())


def _point(rows, arm, pct):
    # A tie spanning the cutoff is sampled uniformly without replacement.
    quota = max(1, (len(rows)*pct+50)//100)
    cut = sorted((r[arm] for r in rows), reverse=True)[quota-1]
    tied = sum(r[arm] == cut for r in rows)
    fill = quota - sum(r[arm] > cut for r in rows)
    assert 1 <= fill <= tied
    norm = math.comb(tied, fill)
    groups = defaultdict(list)
    for r in rows:
        groups[r['species']].append(r)
    assert len(groups) == 88
    f1s, fps = [], []
    for group in groups.values():
        options = [(0,1) if r[arm] == cut else (int(r[arm] > cut),) for r in group]
        outside = tied - sum(len(s) == 2 for s in options)
        truth = sum(r['ref_count'] for r in group)
        ways = 0
        for bits in product(*options):
            remain = fill - sum(b for b,r in zip(bits,group) if r[arm] == cut)
            if not 0 <= remain <= outside:
                continue
            weight = math.comb(outside, remain)
            ways += weight
            tp = sum(r['restored_tp' if b else 'initial_tp'] for r,b in zip(group,bits))
            fp = sum(r['restored_fp' if b else 'initial_fp'] for r,b in zip(group,bits))
            den = truth + tp + fp
            f1s.append((weight / norm) * (2*tp/den if den else 1.))
            fps.append((weight / norm) * fp)
        assert ways == norm
    return math.fsum(f1s)/len(groups), math.fsum(fps)


def _fp_draws(queues):
    # No data from a precomputed CI are used. Ranking all copies of a species
    # yields tied priorities. For linear total FP, inclusion probabilities suffice.
    groups = sorted({(r['fold'], r['species']) for r in queues[0]})
    assert len(groups) == len({sp for f,sp in groups}) == 88
    lookup = {g:i for i,g in enumerate(groups)}
    rng = np.random.default_rng(2026)
    multiplicity = np.ones((10001, 88), dtype=np.int32)
    for f in range(4):
        cols = [j for j,(fold,_) in enumerate(groups) if fold == f]
        assert len(cols) == 22
        multiplicity[1:,cols] = rng.multinomial(22, np.full(22,1./22), size=10000)
    contrast = np.zeros(len(multiplicity))
    for records in queues:
        rows = sorted(records, key=lambda r:-r['triage'])
        index = [lookup[r['fold'],r['species']] for r in rows]
        costs = np.asarray([r['restored_fp']-r['initial_fp'] for r in rows], dtype=np.int32)
        starts = [i for i,r in enumerate(rows) if i == 0 or rows[i-1]['triage'] != r['triage']]
        for start in range(0, len(multiplicity), 512):
            block = slice(start, start+512)
            copies = multiplicity[block][:,index]
            n = np.add.reduceat(copies, starts, axis=1)
            delta = np.add.reduceat(copies*costs, starts, axis=1)
            totals = n.sum(1)
            k = np.maximum(1, (totals*25+50)//100)
            prior = n.cumsum(axis=1) - n
            slots = np.minimum(n, np.maximum(0, k[:,None]-prior))
            assert np.array_equal(slots.sum(axis=1), k)
            inclusion = np.divide(slots,n,out=np.zeros(n.shape),where=n>0)
            contrast[block] += (inclusion*delta).sum(axis=1) - delta.sum(axis=1)*k/totals
    return contrast


def evaluate(run: Path) -> dict[str, float]:
    """Rebuild the twelve global G5 endpoints for either locked experiment."""
    queues = _ledger(run)
    result = {}
    for pct in (10,25,50):
        values = {}
        for arm in ('triage', *COMPARATORS.values()):
            f1, fp = zip(*(_point(rows, arm, pct) for rows in queues))
            values[arm] = math.fsum(f1)/4, math.fsum(fp)
        if pct == 25:
            draws = _fp_draws(queues)
            result['voi25'] = values['triage'][0]
            result['voi25_fp_delta'] = values['triage'][1] - values['random'][1]
            assert abs(result['voi25_fp_delta'] - draws[0]) < 1e-10
            result['voi25_fp_upper95'] = float(np.quantile(draws[1:], .975))
        for name, ref in COMPARATORS.items():
            result[f'voi{pct}_vs_{name}'] = values['triage'][0] - values[ref][0]
    assert len(result) == 12 and all(map(math.isfinite, result.values()))
    return result


if __name__ == '__main__':
    import json
    import sys
    for run in sys.argv[1:]:
        print(json.dumps(evaluate(Path(run)), indent=2))

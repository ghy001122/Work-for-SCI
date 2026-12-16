"""Check primary G5 point estimates using three exported CSVs and Python stdlib."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, isclose
from pathlib import Path
import csv
import json

T = Path(__file__).resolve().parents[1] / 'tables'
COND = ('mask10', 'mask25', 'snr20', 'snr10')
N, K, NS = 160, 40, 88
POLICIES = ('joint', 'random')
METRICS = ('macro_f1', 'macro_fp', 'total_fp', 'total_tp')
DELTAS = ('delta_f1', 'delta_macro_fp', 'delta_total_fp', 'delta_tp')


def read(name, keys):
    rows = {}
    with (T / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['arm'] != 'complete' or row.get('policy', 'joint') not in POLICIES:
                continue
            if int(row.get('k', row.get('k_per160', K))) != K:
                continue
            key = tuple(row[k] for k in keys)
            assert key not in rows, key
            rows[key] = row
    return rows


def score(group, selected):
    # For m species members and a particular replacement pattern of size j,
    # C(160-m,40-j) full queues realize exactly that pattern within this species.
    answer = dict.fromkeys(METRICS, F(0))
    m = len(group)
    ref = sum(int(r['ref_count']) for r in group)
    mass = F(0)
    for bits in product((0, 1), repeat=m):
        if selected is None:
            w = F(comb(N - m, K - sum(bits)), comb(N, K))
        else:
            if any(bool(b) != (r['specimen'] in selected) for r, b in zip(group, bits)):
                continue
            w = F(1)
        mass += w
        def count(key):
            return sum(int(r[('restored_' if b else 'initial_') + key]) for r, b in zip(group, bits))
        tp, fp = count('tp'), count('fp')
        assert 0 <= tp <= ref and fp >= 0 and ref > 0
        values = (F(2 * tp, tp + fp + ref), F(fp, m), fp, tp)
        for k, v in zip(METRICS, values):
            answer[k] += w * v
    assert mass == 1
    return answer


def main():
    priorities = read('voi_priority', ('condition', 'policy', 'specimen'))
    outcomes = read('voi_outcomes', ('condition', 'specimen'))
    reported = read('voi', ('condition', 'policy'))
    assert (len(priorities), len(outcomes), len(reported)) == (2 * 4 * N, 4 * N, 10)
    point, gaps = {}, {}
    identity = None
    for cond in COND:
        rows = [r for (c, _), r in outcomes.items() if c == cond]
        assert len(rows) == N
        ids = {(r['specimen'], r['species']) for r in rows}
        if identity is None:
            identity = ids
        assert ids == identity
        rank, groups = {}, defaultdict(list)
        for r in rows:
            sid = r['specimen']
            groups[r['species']].append(r)
            rank[sid] = float(r['pred_df']) - .01 * float(r['pred_dp']) + .02 * (float(r['pred_risk']) - .5)
            for p in POLICIES:
                src = priorities[cond, p, sid]
                assert src['species'] == r['species']
                if p == 'joint':
                    assert abs(rank[sid] - float(src['priority'])) < 1.e-7
        assert len(groups) == NS
        order = sorted(rank, key=rank.get, reverse=True)
        gaps[cond] = rank[order[K - 1]] - rank[order[K]]
        assert gaps[cond] > 2.e-7  # no cutoff tie even at exported precision
        top = set(order[:K])
        for policy in POLICIES:
            for sid in order:
                expect = int(sid in top) if policy == 'joint' else K / N
                assert float(priorities[cond, policy, sid]['p_select']) == expect
            values = [score(g, top if policy == 'joint' else None) for g in groups.values()]
            point[cond, policy] = {k: sum(v[k] for v in values) / (NS if k.startswith('macro') else 1)
                                   for k in METRICS}
    for policy in POLICIES:
        point['four', policy] = {k: sum(point[c, policy][k] for c in COND) / (4 if k.startswith('macro') else 1)
                                 for k in METRICS}
    errors, checks = [], {}
    for (cond, policy), values in point.items():
        queues = 4 if cond == 'four' else 1
        row = reported[cond, policy]
        for k, n in dict(allocated=K * queues, views=N * queues, species=NS, cost_grid_points=1814 * K * queues).items():
            assert int(row[k]) == n
        delta = {d: values[k] - point[cond, 'random'][k] for d, k in zip(DELTAS, METRICS)}
        results = {k: float(v) for k, v in {**values, **delta}.items()}
        checks.setdefault(cond, {})[policy] = results
        for k, value in results.items():
            errors.append(abs(value - float(row[k])))
            assert isclose(value, float(row[k]), abs_tol=1.e-11, rel_tol=0), (cond, policy, k)
    print('passed', len(errors), 'max_abs_error', max(errors), checks['four'])


if __name__ == '__main__':
    main()

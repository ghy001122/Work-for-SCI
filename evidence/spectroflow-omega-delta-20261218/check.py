"""Verify the publication inventory and original lock records without loading models."""
import csv
import hashlib
import json
from operator import ge, gt, le, lt
from pathlib import Path

E = Path(__file__).resolve().parent
O = E / 'work/spectroflow_omega'
D = E / 'work/spectroflow_delta'
R = O / 'continuation_delta'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def table(p):
    with p.open(newline='', encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def verify_species():
    """Check every main row, including the controls, independently of table formatting."""
    from collections import defaultdict
    from math import isclose
    from statistics import mean
    data = table(D/'tables/core_species.csv')
    core = table(D/'tables/core.csv')
    assert len(data) == 7920 and len(core) == 90
    grouped = defaultdict(dict)
    for row in data:
        species = row['species']
        panel = grouped[row['method'], row['condition']]
        assert species not in panel
        panel[species] = row
    assert len(grouped) == len(core)
    conditions = ('mask10', 'mask25', 'snr20', 'snr10')
    def same(x, y):
        assert isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0), (x, y)
    for result in core:
        method, cond = result['method'], result['condition']
        group = grouped[method, cond]
        assert len(group) == 88
        for species, row in group.items():
            if cond != 'degraded':
                tp, fp, n = (int(row[k]) for k in ('tp', 'fp', 'n_ref'))
                same(2*tp/(tp+fp+n) if tp+fp+n else 1., row['f1'])
            else:
                parts = [grouped[method, c][species] for c in conditions]
                same(mean(float(x['f1']) for x in parts), row['f1'])
        for k in ('tp', 'fp', 'gain', 'loss', 'retained', 'views', 'n_ref'):
            assert sum(int(r[k]) for r in group.values()) == int(result[k]), (k, method, cond)
        for k in ('f1', 'macro_fp', 'rmse'):
            same(mean(float(r[k]) for r in group.values()), result[k])
        if cond == 'clean':
            top1 = [float(r['top1']) for r in group.values() if r['top1'] != 'NA']
            assert len(top1) == 38
            same(mean(top1), result['top1'])
        if cond == 'degraded':
            clean = next(r for r in core if r['condition'] == 'clean' and r['method'] == method)
            passed = (float(clean['macro_fp']) <= 1.171 and
                      float(result['macro_fp']) <= .960 and int(result['fp']) <= 550)
            assert int(passed) == int(result['all_three_budgets'])
    print('PASS | 7,920 species rows, 90 core rows, 15 methods with three budget checks each')


def main():
    if not __debug__:
        raise RuntimeError('Please enable assertions')
    inventory = table(E/'manifest.csv')
    assert len(inventory) == len({r['path'] for r in inventory})
    for r in inventory:
        f = (E / r['path']).resolve()
        assert f.is_relative_to(E) and f.is_file(), r['path']
        assert f.stat().st_size == int(r['bytes']) and digest(f) == r['sha256'], r['path']
    print(f'PASS | {len(inventory)} distributed files by size and SHA-256', flush=True)
    scope = load(O/'locks/SEALED.json')['scope']
    assert len(scope) == len(set(x['name'] for x in scope)) == 21
    for x in scope:
        assert (O / 'predictions' / (x['name']+'.npz')).is_file()
    ind = D/'independent'
    binding = load(ind/'SEAL.json')['binding']
    event = load(ind/'UNBLIND_EVENT.json')
    result = load(ind/'RESULT.json')
    assert event['binding'] == dict(binding, seal_sha256=digest(ind/'SEAL.json'))
    assert result['n_events'] == event['sequence'] == 1 and result['event_id'] == event['event_id']
    for hashes, n in ((load(D/'locks/SEALED.json')['sha256'], 47), (binding['source_hashes'], 10)):
        assert len(hashes) == n
        for rel, sha in hashes.items():
            assert (D/rel).resolve().is_relative_to(D) and digest(D/rel) == sha, rel
    print('PASS | Omega scope, 47 Delta entries, 10 event sources, one recorded event')
    verify_species()
    cmp = table(R/'comparison.csv')
    assert len({x['metric'] for x in cmp}) == len(cmp) == 46
    ops = {'>': gt, '<': lt, '>=': ge, '<=': le}
    for folder, arm, count in ((O, 'Omega', 7), (D, 'Delta', 12)):
        report = table(folder/'scores/goal_report.csv')
        assert len(report) == len(cmp)
        by_name = {x['metric']: x for x in report}
        main = stretch = opportunities = 0
        for item in cmp:
            row = by_name[item['metric']]
            for k in ['group', 'op', 'target', 'stretch']:
                assert item[k] == row[k], (arm, item['metric'], k)
            value = float(row['value'])
            assert value == float(item[arm+'_value'])
            for threshold, status in (('target', 'main_status'), ('stretch', 'stretch_status')):
                expected = ''
                if item[threshold]:
                    ok = ops[item['op']](value, float(item[threshold]))
                    expected = 'MET' if ok else 'MISS'
                    if threshold == 'target':
                        main += ok
                    else:
                        stretch += ok
                        opportunities += 1
                assert row[status] == item[arm+'_'+status] == expected, (arm, row['metric'], status)
        assert (main, stretch, opportunities) == (count, 0, 8)
        print(f'{arm} | {main}/46 main, {stretch}/{opportunities} stretch')


if __name__ == '__main__':
    main()

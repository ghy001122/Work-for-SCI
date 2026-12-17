"""Read-only four-fold CPU replay from frozen candidate inputs to scored spectra."""
import os
from pathlib import Path
import csv
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent / 'work'
DELTA = ROOT / 'spectroflow_delta'
SUPP = ROOT / 'spectroflow_omega/continuation_delta'
sys.path[:0] = [str(DELTA/'src'), str(SUPP/'review_tools')]
from release_delta import settings
from delta_menu import publish, read, menu, hard
from spectra import Ref


def main():
    if not __debug__:
        raise RuntimeError('Please run without -O')
    with (DELTA/'scores/exchange_views.csv').open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
    lookup = {(int(r['fold']), int(r['row']), r['arm']): r for r in rows}
    assert len(lookup) == len(rows) == 3200
    dev = read(SUPP/'score_inputs/development.npz')
    refs = [Ref(y, m) for y, m in zip(dev['y'], dev['ym'])]
    for f in range(4):
        name = 't' + '0123'.replace(str(f), '') + '_q' + str(f) + '_strict'
        opts = settings(f)
        output = publish(name, *opts)
        saved = read(DELTA/'predictions/core'/f'f{f}.npz')
        assert output.keys() == saved.keys() - {'seconds'}
        assert output['y'].shape == (200, 625)
        for key in output:
            np.testing.assert_array_equal(output[key], saved[key], err_msg=f'{name} {key}')
        # Change only which frozen price vector is applied to each generated menu.
        obs = read(DELTA/'cache/obs'/(name+'.npz'))
        base = [set(refs[i].score(y)[0]) for i, y in zip(obs['i'], obs['S'])]
        for bank, recipe in [('D', opts[0]), ('R', 0)]:
            items = menu(name, recipe, obs)
            for cost, price in [('D', opts[1]), ('R', opts[2])]:
                arm = bank + cost
                actions, _ = hard(items, price)
                for j, (i, a) in enumerate(zip(obs['i'], actions)):
                    row = lookup.pop((f, j, arm))
                    ref = refs[i]
                    x = items['specs'][j, a]
                    match, fp = ref.score(x)
                    hits = set(match)
                    assert row['specimen_id'] == str(dev['ids'][i])
                    assert row['species'] == str(dev['species'][i])
                    assert int(row['c']) == obs['c'][j]
                    checks = dict(action=a, tp=len(hits), fp=fp, n_ref=ref.n,
                                  gain=len(hits-base[j]), loss=len(base[j]-hits))
                    for field, value in checks.items():
                        assert int(row[field]) == value, (name, j, arm, field, value, row[field])
                    diff = x[ref.m].astype(float) - ref.y[ref.m].astype(float)
                    np.testing.assert_allclose(float(row['rmse']), np.sqrt(np.mean(diff**2)),
                                               rtol=0, atol=1e-7)
        print(f'{name} | 200 spectra per arm and 800 crossed rows verified', flush=True)
    assert not lookup
    print('PASS | Delta, NoShift, Rule, Simple and all 3,200 proposal x price records')


if __name__ == '__main__':
    main()

"""Only for legal supervision and post-seal scoring. No query features enter here.

The gate reads the val role only. It never pools folds, changes budgets, or
passes its oracle decisions to a deployed router. See PROTOCOL.md and configs/feature_contract.md.
"""
import csv
import json
import os
from pathlib import Path
import sys
from functools import lru_cache
from itertools import product
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MENUS = ('A3', 'G7', 'H7')
ZERO = np.array([0, 1, 1, 1, 4, 4, 4])
ORIGINAL = ZERO == np.arange(7)
COND = ('clean', 'mask10', 'mask25', 'snr20', 'snr10')
TABLES = ('inner_candidate_stats', 'inner_species', 'inner_view', 'inner_peak_identity',
          'inner_expressivity', 'inner_menu_gate')


@lru_cache(None)
def _old():
    # The count-only replay is portable and deliberately does not call here.
    sys.path.append(str(ROOT.parent / 'physroute-former-20261213' / 'src'))
    import experts
    return experts


def _bank(menu):
    if menu not in MENUS:
        raise ValueError(menu)
    return 'H' if menu == 'H7' else 'G'


def score(z, a):
    """TP/FP/FN/RMSE, identity of matched truth peaks, and R1-priority ref slot.

    Truth.evaluate(details=True) is the exact call in measure plus match IDs.
    Invalid entries stay NaN. Each distinct prediction is evaluated once/view.
    """
    old = _old()
    n = len(z['i'])
    m = {}
    for bank in 'GH':
        m[bank + '_met'] = np.full((n, 7, 4), np.nan)
        m[bank + '_hits'] = np.zeros((n, 7, 625), bool)
    ref_order = np.array([1, 4, 0])
    ok = a['G_legal'][:, ref_order]
    assert ok.any(1).all() and np.array_equal(ok, a['H_legal'][:, ref_order])
    m['u_ref'] = ref_order[ok.argmax(1)]
    for row, i in enumerate(z['i']):
        tr = old.truth(int(i))
        n_true = sum(len(q) for l, r, q in tr.sections)
        measured = {}
        for bank in 'GH':
            for j in np.flatnonzero(a[bank + '_legal'][row]):
                y = a[bank + '_y'][row, j]
                key = y.tobytes()
                if key not in measured:
                    count, hits, _ = tr.evaluate(y, details=True)
                    tp, fp, mse = count
                    indices = [(t-180)//2 for t, _ in hits]
                    assert len(set(indices)) == tp and np.isfinite(mse)
                    measured[key] = (tp, fp, n_true-tp, np.sqrt(mse)), indices
                met, indices = measured[key]
                m[bank + '_met'][row, j] = met
                m[bank + '_hits'][row, j, indices] = True
    for bank in 'GH':
        met = m[bank + '_met']
        m[bank + '_silent'] = (met[:, :, 0]+met[:, :, 1]) == 0
        assert np.array_equal(np.isfinite(met).all(-1), a[bank + '_legal'])
    if 'met' in z:
        # Cache validation only. The new utility never uses prior 'comp'.
        legal = z['legal']
        np.testing.assert_allclose(m['G_met'][:, [0, 1, 4]][legal], z['met'][legal],
                                   atol=1e-7, rtol=0)
    return m


def _groups(z, species):
    for s in np.unique(species):
        for c in range(5):
            rows = np.flatnonzero((species == s) & (z['c'] == c))
            if len(rows):
                yield s, c, rows[np.argsort(z['i'][rows])]


def _f1(tp, fp, y):
    den = tp + fp + y
    return np.divide(2*tp, den, out=np.ones_like(den, dtype=float), where=den != 0)


def _utility(met, ref):
    """Single-group local counterfactual, holding all other specimens fixed."""
    n = len(ref)
    b = met[np.arange(n), ref]
    tt, ff, fn, _ = b.sum(axis=0)
    y = tt + fn
    delta = met - b[:, None]
    dt, df = delta[..., 0], delta[..., 1]
    dz = (met[..., :2].sum(-1) == 0).astype(float) - (b[:, None, :2].sum(-1) == 0)
    u = ((_f1(tt+dt, ff+df, y) - _f1(tt, ff, y))/.02
         + .25*dt/max(y, 1.)/.02 - delta[..., 3]/(.002*n) - 1.5*df/n - .5*dz/n)
    assert (u[np.arange(n), ref] == 0).all()
    return u


def utility(z, m, menu='H7'):
    met = m[_bank(menu) + '_met']
    u = np.full(met.shape[:2], np.nan)
    for _, _, ix in _groups(z, _old().corpus()['species'][z['i']]):
        u[ix] = _utility(met[ix], m['u_ref'][ix])
    if menu == 'A3':
        u[:, ~ORIGINAL] = np.nan
    return u


def _solve(met, legal, ref):
    """Vectorised exact enumeration; native slot lexicographic order is final tie."""
    n = len(ref)
    assert 0 < n <= 5 and met.shape == (n, 7, 4) and legal.shape == (n, 7)
    assert np.isfinite(met[legal]).all() and legal[np.arange(n), ref].all()
    options = [np.flatnonzero(q) for q in legal]
    slots = np.asarray(list(product(*options)), dtype=np.int16)
    values = met[np.arange(n)[None, :], slots]
    t, f, fn, e = values.sum(1).T
    assert np.all(t + fn == t[0] + fn[0])
    z = (values[:, :, :2].sum(2) == 0).sum(1)
    e = e/n
    anchor = np.flatnonzero((slots == ref).all(1)).item()
    ok = (f <= f[anchor]) & (z <= z[anchor]) & (e <= e[anchor]+.001)
    assert ok[anchor]
    choice = np.flatnonzero(ok)
    F = _f1(t, f, t+fn)
    # F1 high, TP high, FP low, RMSE low, fewer modulated spectra, lexicographic.
    changed = (~ORIGINAL[slots]).sum(1)
    order = np.lexsort((choice, changed[choice], e[choice], f[choice], -t[choice], -F[choice]))
    k = choice[order[0]]
    return slots[k], dict(combinations=len(slots), feasible=len(choice),
                          ref_fp=int(f[anchor]), ref_zero=int(z[anchor]),
                          ref_rmse=float(e[anchor]))


def _selections(z, a, m, groups, published):
    """Return (menu, slot indices) for each method. Oracle and actual are disjoint."""
    n = len(z['i'])
    ix = np.arange(n)
    refs = m['u_ref']
    sels = {'R1_ref': ('A3', refs)}
    budgets = {}
    # Historical utility used D/R1/R2 first-legal priority, not the new U anchor.
    old_ref = np.array([0, 1, 4])[a['G_legal'][:, [0, 1, 4]].argmax(1)]
    for menu in MENUS:
        bank = _bank(menu)
        legal = a[bank+'_legal'].copy()
        if menu == 'A3':
            legal[:, ~ORIGINAL] = False
        met = m[bank+'_met']
        chosen = np.empty(n, int)
        legacy = np.empty(n, int)
        current = np.empty(n, int)
        for s, c, rows in groups:
            mm, ll = met[rows], legal[rows]
            chosen[rows], budgets[menu, s, c] = _solve(mm, ll, refs[rows])
            legacy[rows] = np.where(ll, _utility(mm, old_ref[rows]), -np.inf).argmax(1)
            current[rows] = np.where(ll, _utility(mm, refs[rows]), -np.inf).argmax(1)
        sels[menu] = (menu, chosen)
        sels[menu+'_legacyU'] = (menu, legacy)
        sels[menu+'_U'] = (menu, current)
        sels[menu+'_maxTP'] = (menu, np.where(legal, met[..., 0], -1).argmax(1))
    h = sels['H7'][1]
    relative = a['H_type'][ix, h] == 2
    sels['H7_restore_relative'] = ('H7', np.where(relative, ZERO[h], h))
    for name, (menu, slot) in (published or {}).items():
        assert name not in sels
        sels[name] = (menu, np.asarray(slot, int))
    for menu, slots in sels.values():
        assert slots.shape == (n,) and np.all((slots >= 0) & (slots < 7))
        assert a[_bank(menu)+'_legal'][ix, slots].all()
        if menu == 'A3':
            assert ORIGINAL[slots].all()
    return sels, budgets


def _view_key(f, role, z, d, row):
    i = int(z['i'][row])
    return dict(point='fp130', role=role, fold=int(f), i=i, sample_id=str(d['ids'][i]),
                species=str(d['species'][i]), condition=COND[z['c'][row]])


def _report(f, role, z, a, m, d, groups, sels, budgets, published):
    n = len(z['i'])
    keys = [_view_key(f, role, z, d, ix) for ix in range(n)]
    rows, species, stats = [], [], []
    for name, (menu, slots) in sels.items():
        kind = ('constrained' if name in MENUS else 'published' if name in (published or {})
                else 'reference' if name == 'R1_ref' else 'diagnostic')
        base = dict(method=name, menu=menu, kind=kind)
        bank = _bank(menu)
        met = m[bank+'_met'][np.arange(n), slots]
        typ = a[bank+'_type'][np.arange(n), slots]
        silent = met[:, :2].sum(1) == 0
        for i, (t, p, fn, e) in enumerate(met):
            rows.append(dict(**keys[i], **base, slot=int(slots[i]), type=int(typ[i]),
                             background=bool(a['background'][i]), tp=int(t), fp=int(p),
                             fn=int(fn), rmse=e, silent=int(silent[i])))
        by_c = [[] for _ in range(5)]
        for s, c, ids in groups:
            t, p, fn, e = met[ids].sum(0)
            b = budgets[name, s, c] if name in MENUS else {}
            count = len(ids)
            zero = int(silent[ids].sum())
            if b:
                assert p <= b['ref_fp'] and zero <= b['ref_zero'] and e/count <= b['ref_rmse'] + .001
            rec = dict(point='fp130', role=role, fold=int(f), **base,
                       species=str(s), condition=COND[c], specimens=count,
                       tp=int(t), fp=int(p), fn=int(fn), zero=zero, f1=float(_f1(t, p, t+fn)),
                       rmse=e/count, actual_fp=p/count, zero_rate=zero/count,
                       recall=t/(t+fn) if t+fn else '', relative=int((typ[ids] == 2).sum()),
                       scalar=int((typ[ids] == 1).sum()), **b)
            by_c[c].append(rec)
            species.append(rec)
        for c, g in enumerate(by_c):
            r = dict(point='fp130', role=role, fold=int(f), **base,
                     condition=COND[c], species=len(g))
            for k in ('tp', 'fp', 'fn', 'zero', 'specimens', 'relative', 'scalar'):
                r[k] = sum(b[k] for b in g)
            for k in ('f1', 'rmse', 'actual_fp', 'zero_rate', 'recall'):
                v = [b[k] for b in g if b[k] != '']
                r[k] = float(np.mean(v)) if v else ''
            r['coverage'] = 1-r['zero_rate']
            r['non_silent_views'] = r['specimens']-r['zero']
            if name in MENUS:
                r.update(combinations=sum(b['combinations'] for b in g),
                         feasible=sum(b['feasible'] for b in g))
            stats.append(r)
    return rows, species, stats, keys


def _cause(y, l, r, p):
    """Nearest original same-expert local maximum in the reference segment."""
    from scipy.signal import find_peaks
    peaks, props = find_peaks(np.asarray(y[l:r], float), prominence=0.)
    near = abs(peaks + l - p) <= 4
    if not near.any():
        return 'no_nearby_local_max'
    if props['prominences'][near].max() < .10:
        return 'below_prominence'
    return 'separation_or_assignment'


def _identities(z, a, m, keys, sels, stats):
    """One row per reference peak, not one row per matching action."""
    n = len(keys)
    unions = {'A3': m['G_hits'][:, ORIGINAL].any(1),
              'G7': m['G_hits'].any(1), 'H7': m['H_hits'].any(1)}
    rel = (a['H_type'] == 2) & a['H_legal']
    rh = (rel[:, :, None] & m['H_hits']).any(1)
    assert not (unions['A3'] & ~(unions['G7'] & unions['H7'])).any()
    selected = {name: m[_bank(menu)+'_hits'][np.arange(n), slots]
                for name, (menu, slots) in sels.items()}
    for rec in stats:
        c = COND.index(rec['condition'])
        ii = z['c'] == c
        name = rec['method']
        assert rec['tp'] == selected[name][ii].sum()
        if name not in MENUS:
            continue
        union = unions[name][ii]
        other = 'G7' if name == 'H7' else 'H7'
        rec['peak_union'] = int(union.sum())
        rec['union_gain_vs_A3'] = int((union & ~unions['A3'][ii]).sum())
        rec['union_unique_of_GH'] = int((union & ~unions[other][ii]).sum())
        rec['relative_reachable'] = int(rh[ii].sum()) if name == 'H7' else 0
        rec['relative_new_vs_A3'] = int((rh[ii] & ~unions['A3'][ii]).sum()) if name == 'H7' else 0
    result = []
    for i, key in enumerate(keys):
        tr = _old().truth(key['i'])
        for seg, (l, r, positions) in enumerate(tr.sections):
            for pos, p in enumerate(positions):
                rec = dict(**key, segment=seg, position=pos, grid=int(p), wavenumber=180+2*int(p))
                for menu, union in unions.items():
                    rec['union_'+menu] = int(union[i, p])
                rec['relative_reachable'] = int(rh[i, p])
                for bank in 'GH':
                    ids = np.flatnonzero(m[bank+'_hits'][i, :, p])
                    rec[bank+'_slots'] = '|'.join(map(str, ids))
                    rec[bank+'_new_causes'] = '|'.join(
                        str(j)+':'+_cause(a[bank+'_y'][i, ZERO[j]], l, r, p)
                        for j in ids if not m[bank+'_hits'][i, ZERO[j], p])
                for name, selected_hits in selected.items():
                    rec['hit_'+name] = int(selected_hits[i, p])
                for lhs, rhs in [('H7', 'A3'), ('G7', 'A3'), ('H7', 'G7'), ('H7', 'H7_restore_relative')]:
                    rec[lhs+'_minus_'+rhs] = rec['hit_'+lhs]-rec['hit_'+rhs]
                result.append(rec)
    return result


def _expressivity(z, a, f, role):
    out = []
    for c in range(7):
        ii = z['c'] == c if c < 5 else z['c'] != 0 if c == 5 else np.ones(len(z['i']), bool)
        ids = z['i'][ii]
        for bank, typ in [('G', 1), ('H', 1), ('H', 2)]:
            ok = a[bank+'_legal'][ii] & (a[bank+'_type'][ii] == typ)
            r = dict(fold=int(f), role=role, point='fp130', menu=bank+'7',
                     branch='relative' if typ == 2 else 'scalar',
                     condition=(*COND, 'degraded', 'all')[c], views=len(ids),
                     specimens=len(np.unique(ids)), eligible_experts=int(z['legal'][ii, 1:].sum()),
                     relative_pre_experts=int(a['relative'][ii, 1:].sum()) if bank == 'H' else 0)
            for key, flag in [('available', ok), ('changed', a[bank+'_changed'][ii]),
                              ('beyond_own', ~a[bank+'_own'][ii]), ('beyond_any', ~a[bank+'_any'][ii])]:
                actions = flag & ok
                views = actions.any(1)
                r[key+'_actions'] = int(actions.sum())
                r[key+'_views'] = int(views.sum())
                r[key+'_specimens'] = int(len(np.unique(ids[views])))
                r[key+'_view_rate'] = float(views.mean())
                r[key+'_action_rate'] = float(actions.sum()/ok.sum()) if ok.any() else ''
            out.append(r)
    return out


def _decision(f, species, peaks):
    """§7.2. Recompute directly from per-species counts and truth hit indicators."""
    vals = {}
    result = dict(fold=int(f), role='val', point='fp130')
    for row in species:
        if row['method'] not in (*MENUS, 'H7_restore_relative'):
            continue
        key = (row['species'], row['condition'])
        t, p, fn = (int(row[k]) for k in ('tp', 'fp', 'fn'))
        value = (2*t/(2*t+p+fn) if 2*t+p+fn else 1., t)
        if row['method'] in MENUS:
            assert p <= int(row['ref_fp']) and int(row['zero']) <= int(row['ref_zero'])
            assert float(row['rmse']) <= float(row['ref_rmse'])+.001
        x = vals.setdefault(row['method'], {})
        assert key not in x
        x[key] = value
    names = sorted({s for s, c in vals['A3']})
    result['species'] = len(names)
    assert len(names) == 22
    comparisons = [('H7', 'A3', 'HA'), ('H7', 'G7', 'HG'), ('G7', 'A3', 'GA'),
                   ('H7', 'H7_restore_relative', 'relative')]
    for lhs, rhs, name in comparisons:
        a, b = vals[lhs], vals[rhs]
        assert set(a) == set(b) == set(product(names, COND))
        pairs = [(s, c) for s in names for c in COND[1:]]
        diffs = np.array([a[k][0]-b[k][0] for k in pairs]).reshape(len(names), 4)
        net = np.array([a[k][1]-b[k][1] for k in pairs]).reshape(len(names), 4)
        events = [int(r['hit_'+lhs])-int(r['hit_'+rhs]) for r in peaks if r['condition'] != 'clean']
        result[name+'_delta_f1'] = float(diffs.mean(1).mean())
        result[name+'_net_tp'] = int(net.sum())
        result[name+'_positive_species'] = int((net.sum(1) > 0).sum())
        result[name+'_gained'] = events.count(1)
        result[name+'_lost'] = events.count(-1)
        assert sum(events) == net.sum()
        result[name+'_clean_delta_f1'] = float(np.mean([a[s,'clean'][0]-b[s,'clean'][0] for s in names]))
        result[name+'_clean_net_tp'] = sum(a[s,'clean'][1]-b[s,'clean'][1] for s in names)
    result['budget_violations'] = 0
    h = {'HA_delta_f1': .010, 'HA_net_tp': 1, 'HG_delta_f1': .003, 'HG_net_tp': 1,
         'HG_positive_species': 2, 'relative_net_tp': 1}
    g = {'GA_delta_f1': .010, 'GA_net_tp': 1, 'GA_positive_species': 2}
    for menu, thresholds in [('H7', h), ('G7', g)]:
        failures = [k+'<'+str(v) for k, v in thresholds.items() if result[k] < v]
        result[menu+'_failed'] = ';'.join(failures)
        result[menu+'_pass'] = not failures
    result['menu_gate'] = 'H7' if result['H7_pass'] else 'G7' if result['G7_pass'] else 'A3'
    return result


def _write(path, records):
    if not records:
        raise ValueError('Empty evidence: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'+str(os.getpid()))
    columns = dict.fromkeys(k for row in records for k in row)
    with tmp.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def _read(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def detectability(root=ROOT):
    """Count same-expert newly matched truth identities, separately by cause.

    Each (peak, action) counts once. Cross-action union denominators are
    separately reported in inner_candidate_stats; a peak can occur in two slots.
    """
    from collections import defaultdict
    tables = Path(root)/'tables'
    records = _read(tables/'inner_peak_identity.csv')
    counts = defaultdict(int)
    causes = ('no_nearby_local_max', 'below_prominence', 'separation_or_assignment')
    for r in records:
        for b in 'GH':
            source = r[b+'_new_causes']
            if not source:
                continue
            for item in source.split('|'):
                slot, cause = item.split(':')
                assert cause in causes
                counts[r['role'], r['fold'], r['condition'], b+'7', int(slot), cause] += 1
    rows = []
    for role, fold, condition in sorted({(r['role'], r['fold'], r['condition']) for r in records}):
        for menu in ('G7', 'H7'):
            for slot in (2, 3, 5, 6):
                summary = {c: counts[role, fold, condition, menu, slot, c] for c in causes}
                rows.append(dict(point='fp130', role=role, fold=fold, condition=condition,
                                 menu=menu, slot=slot, zero_slot=ZERO[slot],
                                 same_expert_gained=sum(summary.values()), **summary))
    _write(tables/'inner_detectability.csv', rows)


def merge(root=ROOT):
    """Collect saved per-role shards. Invoke once after concurrent folds as well."""
    root = Path(root)
    for name in TABLES:
        parts = sorted((root/'cache/oracle').glob('*_'+name+'.csv'))
        if parts:
            _write(root/'tables'/(name+'.csv'), [r for p in parts for r in _read(p)])
    if (root/'tables/inner_peak_identity.csv').exists():
        detectability(root)


def gate(f, z, a, m, published=None, role='val', root=ROOT, collect=True):
    """One legal fold. Only role=val may decide; train reports are descriptive."""
    root = Path(root)
    assert role in ('val', 'train')
    d = _old().corpus()
    species = d['species'][z['i']]
    assert len(np.unique(species)) == (22 if role == 'val' else 44)
    assert len(z['i']) == 5*len(np.unique(z['i'])) == len(set(zip(z['i'], z['c'])))
    assert set(z['c']) == set(range(5))
    assert not (d['fold'][z['i']] == f).any(), 'outer roles must never affect S1'
    groups = list(_groups(z, species))
    selections, budgets = _selections(z, a, m, groups, published)
    views, sp, stats, keys = _report(f, role, z, a, m, d, groups, selections, budgets, published)
    peaks = _identities(z, a, m, keys, selections, stats)
    exp = _expressivity(z, a, f, role)
    sources = dict(zip(TABLES, (stats, sp, views, peaks, exp)))
    if role == 'val':
        result = _decision(f, sp, peaks)
        sources['inner_menu_gate'] = [result]
    else:
        result = dict(fold=int(f), role=role, decision=False)
    for name, rows in sources.items():
        _write(root/'cache/oracle'/('%s%d_%s.csv' % (role, f, name)), rows)
    if collect:
        merge(root)
    if role == 'val':
        lock = root/'configs'/('menu_lock%d.json' % f)
        lock.parent.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            assert json.loads(lock.read_text(encoding='utf-8')) == result, 'do not overwrite a menu lock'
        else:
            tmp = lock.with_suffix('.tmp'+str(os.getpid()))
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
            os.replace(tmp, lock)
    return result


def replay(root=ROOT):
    """Portable gate replay from selected-view counts, budgets and truth identities."""
    root = Path(root)
    tables = root/'tables'
    gate_rows = _read(tables/'inner_menu_gate.csv')
    sp = _read(tables/'inner_species.csv')
    peaks = _read(tables/'inner_peak_identity.csv')
    views = _read(tables/'inner_view.csv')
    result = {}
    for gate_row in gate_rows:
        f = int(gate_row['fold'])
        assert f not in result
        def val(rows):
            return [r for r in rows if r['role'] == 'val' and int(r['fold']) == f]
        def key(r):
            return r['method'], r['species'], r['condition']
        by = {}
        for view in val(views):
            by.setdefault(key(view), []).append(view)
        groups = val(sp)
        for row in groups:
            g = by[key(row)]
            assert len(g) == int(row['specimens'])
            for col in ('tp', 'fp', 'fn', 'zero'):
                assert int(row[col]) == sum(int(v['silent' if col == 'zero' else col]) for v in g)
            assert abs(float(row['rmse'])-np.mean([float(v['rmse']) for v in g])) < 1e-12
        run = _decision(f, groups, val(peaks))
        lock = json.loads((root/'configs'/('menu_lock%d.json'%f)).read_text(encoding='utf-8'))
        assert run == lock
        assert all(str(v) == gate_row[k] for k, v in run.items())
        result[f] = run['menu_gate']
    assert len(result) == 4
    return result


def _synthetic():
    """No corpus access. Exercise all three decisions and the exact budgets."""
    import tempfile
    import types
    global _old
    sys.path.append(str(ROOT.parent/'rpa-former-20261212/src/vendor'))
    from physpec_bridge.geometry import Truth
    # Neither independent per-specimen selection nor substitution of a target
    # mask into action generation is used. The budget can transfer within a group.
    legal = np.zeros((2, 7), bool)
    legal[:, [1, 2, 3]] = True
    met = np.full((2, 7, 4), np.nan)
    met[:, 1] = [[0, 2, 2, .1], [0, 1, 2, .1]]
    met[:, 2] = [[1, 0, 1, .09], [2, 3, 0, .11]]
    met[:, 3] = [[2, 1, 0, .2], [2, 2, 0, .113]]
    idx, budget = _solve(met, legal, np.ones(2, int))
    assert tuple(idx) == (2, 2) and budget['combinations'] == 9
    d = dict(ids=np.arange(22).astype(str), species=np.arange(22).astype(str),
             fold=np.full(22, 4))
    y = np.zeros(625)
    y[[100, 200, 300]] = 1.
    tr = Truth(y, np.ones(625, bool))
    fake = types.SimpleNamespace(corpus=lambda:d, truth=lambda i:tr)
    original = _old
    _old = lambda:fake
    n = 110
    try:
        with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
            for f, expected in enumerate(('A3', 'G7', 'H7', 'A3')):
                z = dict(i=np.tile(np.arange(22), 5), c=np.repeat(np.arange(5), 22),
                         legal=np.ones((n, 3), bool))
                a = dict(background=np.zeros(n, bool), relative=np.zeros((n, 3), bool))
                for k in 'GH':
                    pred = np.zeros((n, 7, 625), np.float32)
                    pred[:, :, 100] = 1
                    if f in (1, 2):
                        pred[:, 2, 200] = 1
                    if f == 2 and k == 'H':
                        pred[:, 2, 300] = 1
                    a[k+'_y'] = pred
                    a[k+'_legal'] = np.ones((n, 7), bool)
                    nonzero = np.tile(~ORIGINAL, (n, 1))
                    for key in ('own', 'any', 'changed'):
                        a[k+'_'+key] = nonzero
                    a[k+'_type'] = nonzero.astype(int)*(2 if k == 'H' and f == 2 else 1)
                m = score(z, a)
                res = gate(f, z, a, m, {'Rule*': ('A3', m['u_ref'])}, root=Path(tmp), collect=False)
                assert res['menu_gate'] == expected
            merge(tmp)
            print('Synthetic gates and count replay:', replay(tmp))
    finally:
        _old = original


if __name__ == '__main__':
    _synthetic()

"""Standalone CPU replay for the public SpectroFlow-V5 scoring archive.

Uses a temporary directory. Reads no training inputs, model weights or adjacent
studies. Verification concerns record consistency. Scientific outcomes are
printed separately. The --hash-only path uses just the Python standard library.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / 'tables'
sys.path.insert(0, str(ROOT / 'src'))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read(path):
    return (ROOT / path).read_text(encoding='utf-8-sig')


def obj(path):
    return json.loads(read(path))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def member(rel):
    path = (ROOT / rel).resolve()
    check(path.is_relative_to(ROOT) and path.is_file(), rel)
    return path


def integrity():
    items = rows(ROOT / 'manifest.csv')
    paths = {r['path'] for r in items}
    check(len(items) == len(paths) and 'verify.py' in paths, 'manifest entries')
    for r in items:
        data = member(r['path']).read_bytes()
        check(len(data) == int(r['bytes']) and digest(data) == r['sha256'], r['path'])
    for r in rows(TABLE / 'inventory.csv'):
        check(digest(member('tables/' + r['file']).read_bytes()) == r['sha256'], r['file'])
    print('Manifest OK:', len(items), 'files')


def unpack(out):
    dest = out / 'scores'
    dest.mkdir()
    ledger = rows(ROOT / 'ledger_sources.csv')
    check(len(ledger) == 8, 'expected six scoring and two candidate files')
    for r in ledger:
        path = member(r['file'])
        data = gzip.decompress(path.read_bytes())
        check(digest(data) == r['sha256'] and len(data) == int(r['bytes']), path.name)
        file = dest / path.stem
        with file.open('xb') as stream:
            stream.write(data)
        check(len(rows(file)) == int(r['rows']), 'CSV rows ' + file.name)
    return dest


def compare(a, b, label):
    if isinstance(b, dict):
        check(set(a) == set(b), label + ' keys')
        for k in b:
            compare(a[k], b[k], label + '/' + k)
    elif isinstance(b, list):
        check(len(a) == len(b), label + ' length')
        for i, (u, v) in enumerate(zip(a, b)):
            compare(u, v, label + '/' + str(i))
    elif isinstance(b, float):
        check(math.isclose(a, b, rel_tol=0, abs_tol=1e-12), label)
    else:
        check(a == b, label)


def selection():
    import study_v5 as study
    locks = [obj('locks/fold%d.json' % q) for q in range(4)]
    screen = rows(TABLE / 'inner_screen.csv')
    for q, lock in enumerate(locks):
        trial = [r for r in screen if int(r['outer']) == q]
        check(len(trial) == 11 and len({r['model'] for r in trial}) == 11, 'inner records')
        for r in trial:
            name = r['model']
            expected = (lock['inner'] if int(r['round']) else lock['controls'])[name]
            for key, value in expected.items():
                compare(float(r[key]), value, f'fold {q} {name} {key}')
            check((r['selected'] == 'True') == (name == lock['recipe']), 'inner selection')
        compare(study.lock(q, lock['inner'], lock['controls']), lock, 'selection')
    deployment = study.deployment(locks)
    check(deployment == obj('locks/deployment.json')['recipe'], 'deployment')
    print('Selection OK:', [r['recipe'] for r in locks], 'deployment', deployment)


def scoring(dest):
    from reproduce import recompute
    from check_goal import evaluate, objective
    estimates = recompute(dest, 'B')
    saved = obj('replay/independent.json')
    compare(estimates, saved, 'estimates')
    gates, verdict = evaluate(estimates)
    verdict.update(objective(estimates, gates))
    compare(verdict, obj('replay/tiers.json'), 'verdict')
    records = rows(ROOT / 'replay/all_gates.csv')
    check(len(gates) == len(records) == 70 and len(estimates) == 95, 'report dimensions')
    for row, ref in zip(gates, records):
        for field in ('family', 'group', 'metric', 'op', 'status'):
            check(row[field] == ref[field], f"{row['metric']} {field}")
        for field in ('value', 'target'):
            compare(row[field], float(ref[field]), row['metric'])
    counts = Counter(r['family'] for r in gates if r['status'] == 'MET')
    for r in rows(TABLE / 'gate_counts.csv'):
        family = r['family']
        sub = (verdict['supplementary_targets'] if family == 'further' else
               gates if family == 'all' else
               [x for x in gates if x['family'] in ('primary', 'extra', 'v5')] if family == 'required'
               else [x for x in gates if x['family'] == family])
        n = sum(x['status'] == 'MET' for x in sub)
        check([n, len(sub)-n, len(sub)] == [int(r[k]) for k in ('met','miss','n')], family)
    print('Metrics OK:', len(saved), 'maximum absolute difference', max(abs(estimates[k]-v) for k,v in saved.items()))
    print('Decision rows OK:', len(gates), 'plus', len(verdict['supplementary_targets']), 'further targets')
    print('Met:', {k: counts[k] for k in ('primary','extra','v5','stretch','challenge')})
    return verdict


def paired(out):
    import pandas as pd
    from diagnostics import contrasts
    contrasts(out)
    for key in ('contrast', 'paired_wavelength'):
        a = pd.read_csv(out / 'tables' / (key+'.csv'), float_precision='round_trip')
        b = pd.read_csv(TABLE / (key+'.csv'), float_precision='round_trip')
        if 'fold_means' in a:
            for u,v in zip(a.pop('fold_means'), b.pop('fold_means')):
                compare(list(map(float,u.split('|'))), list(map(float,v.split('|'))), 'fold differences')
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-12, rtol=0)
        print(key, 'OK:', len(a), 'rows')


def identity(r):
    return r['specimen_id'], r['condition']


def peaks(row, field):
    return {int(x) for x in row[field].split('|') if x}


def audit(dest):
    """Rebuild the proposal and selection comparison from per-candidate hit sets."""
    from reproduce import history
    core = defaultdict(dict)
    for r in rows(dest / 'core_views.csv'):
        if r['condition'] != 'clean':
            k = identity(r)
            check(k not in core[r['method']], 'duplicate method view')
            core[r['method']][k] = r
    parent = core['S']
    check(len(parent) == 640, 'parent panel')
    hits = {name: {(s, c, nu) for (s,c), r in data.items()
                   for nu in peaks(r, 'matched_reference_cm')} for name,data in core.items()}
    union = {name: {(s,nu) for s,c,nu in ids} for name,ids in hits.items()}
    hard = history()
    for r in rows(TABLE/'T3.csv'):
        name = r['method']
        t, u = hits[name], union[name]
        counts = [len(t),len(u),len(t)-len(u),len(u & hard),sum(int(x['fp']) for x in core[name].values()),
                  len(t-hits['S']),len(hits['S']-t),len(u-union['S']),len(union['S']-u)]
        fields = 'TP U repeat_R hard537 total gain_TP loss_TP new_U lost_U'.split()
        check(counts == [int(r[k]) for k in fields], 'identity counts '+name)
    bounds = {r['menu']: r for r in rows(TABLE/'oracle_summary.csv') if r['track']=='degraded'}
    for label, filename, valid, release in [('eligible6','old_menu','eligible','IDPlus'),('field5','path_views','valid','V5')]:
        views = defaultdict(list)
        for r in rows(dest / (filename+'.csv')):
            if r['condition'] != 'clean' and r[valid]=='True':
                views[identity(r)].append(r)
        check(views.keys()==parent.keys(), label+' view set')
        offered, safe, selected_safe = set(), set(), set()
        n_safe = n_used = above = 0
        cells = defaultdict(list)
        for key, candidates in views.items():
            p = parent[key]
            s = peaks(p,'matched_reference_cm')
            full = peaks(p,'reference_cm')
            selected = [x for x in candidates if x['chosen']=='True']
            check(len(selected)==1, label+' selected count')
            chosen = selected[0]
            out = core[release][key]
            check(peaks(chosen,'refs')==peaks(out,'matched_reference_cm') and chosen['fp']==out['fp'], label+' release')
            if label=='field5':
                base = next(x for x in candidates if x['path']=='0')
                check(peaks(base,'refs')==s and base['fp']==p['fp'], 'parent alignment')
                check(float(chosen['logit'])==max(float(x['logit']) for x in candidates), 'arbiter scores')
            good, more = set(), []
            for c in candidates:
                ids = peaks(c,'refs')
                check(ids<=full and len(ids)==int(c['tp']), label+' matched lines')
                lines = {(key[0],x) for x in ids}
                offered.update(lines)
                ok = s<=ids and int(c['fp'])<=int(p['fp'])
                if label=='field5':
                    check(ok==(c['safe']=='True'), 'candidate preservation')
                if ok:
                    good.add((len(ids),int(c['fp'])))
                    safe.update(lines)
                    if c is chosen:
                        selected_safe.update(lines)
                    if ids>s:
                        more.append(c)
            check(good, 'no preserving option')
            cells[(p['species'],p['condition'])].append((len(full),good))
            n_safe += bool(more)
            n_used += chosen in more
            if label=='field5':
                above += any(float(x['logit'])>float(base['logit']) for x in more)
        # Per-view preservation constraints with exact count combinations in each species and condition.
        optima=[]
        for records in cells.values():
            n = sum(k for k,_ in records)
            states={(0,0)}
            for _, choices in records:
                states={(a+t,b+p) for a,b in states for t,p in choices}
            optima.append(max(2*t/(t+p+n) if t+p+n else 1.0 for t,p in states))
        b = bounds[label]
        check(len(optima)==352, 'species-condition count')
        compare(sum(optima)/len(optima),float(b['oracle_f1']),label+' retrospective upper bound')
        check([n_safe,n_used]==[int(float(b[k])) for k in ('safe_views','actual_views')], 'opportunity counts')
        if label=='eligible6':
            old = offered
        else:
            check(above==int(float(b['outrank_S'])), 'scores above S')
            for r in rows(TABLE/'beyond_menu.csv'):
                allowed = hard if r['scope']=='hard' else {(k[0],nu) for k,p in parent.items() for nu in peaks(p,'reference_cm')}
                allowed = allowed - {'S':union['S'],'L':union['L'],'old':old,'both':old|union['L']}[r['outside']]
                check([len(allowed & lines) for lines in (allowed,offered,safe,union['V5'],selected_safe)]==
                      [int(r[k]) for k in ('denominator','offered','safe','released','released_safe')], 'beyond menu')
            print('Outside the old menu:',len(offered-old),'proposed,',len(union['V5']-old),'released')
            print('Views with a preserving addition above S:',above)
        print(label,'identities',len(offered),'preserving opportunities',n_safe,'selected',n_used,
              'reference-assisted ceiling',format(sum(optima)/len(optima),'.6f'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hash-only',action='store_true')
    args=ap.parse_args()
    integrity()
    if args.hash_only:
        return
    check(__debug__,'Run without -O so all archived assertions remain enabled')
    selection()
    with tempfile.TemporaryDirectory(prefix='spectroflow-v5-') as tmp:
        out=Path(tmp)
        dest=unpack(out)
        verdict=scoring(dest)
        paired(out)
        audit(dest)
    print('REPLAY PASSED. Scientific results:', {k:verdict[k] for k in
          ('tier1','tier2','required_58','all_70','ceiling_including_supplementary')})


if __name__=='__main__':
    main()

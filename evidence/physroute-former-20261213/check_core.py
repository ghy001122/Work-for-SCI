"""Independent ledger aggregation. Python 3.10+ stdlib. No model/scorer imports."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

TABLES = Path(__file__).resolve().parent / 'tables'
VIEWS = ('mask10', 'mask25', 'snr20', 'snr10')
ROLES = ('PhysRoute', 'D', 'old_F', 'Rule', 'Fixed', 'MatchedMLP', 'R1', 'R2')
POINT = 'fp130'


def read(name, **filters):
    with (TABLES / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['point'] == POINT and all(row[k] == str(v) for k, v in filters.items()):
                yield row


def require(flag, context):
    if not flag:
        raise ValueError(context)


def scores(rows):
    """Pool counts in species × condition/wavelength, then equally weight available views."""
    counts, specimens, seen = defaultdict(Counter), set(), set()
    for r in rows:
        view = r.get('wave', r.get('condition'))
        key = r['sample_id'], view
        require(key not in seen, ('duplicate specimen and view', key))
        seen.add(key)
        specimens.add(key[0])
        c = counts[r['species'], view]
        for field in ('tp', 'fp', 'fn', 'rmse'):
            c[field] += float(r[field])
        c['n'] += 1
    by_species = defaultdict(list)
    for (species, view), c in counts.items():
        den = 2*c['tp'] + c['fp'] + c['fn']
        by_species[species].append((2*c['tp']/den if den else 1.,
                                    c['rmse']/c['n'], c['fp']/c['n']))
    avg = {sp: tuple(map(fmean, zip(*v))) for sp, v in by_species.items()}
    means = dict(zip(('macro_f1','rmse','actual_fp'),map(fmean, zip(*avg.values()))))
    return means, {sp: a[0] for sp, a in avg.items()}, (len(avg), len(specimens), len(seen))


def compare(actual, reference):
    for field, value in actual.items():
        require(math.isclose(value, float(reference[field]), abs_tol=1e-8, rel_tol=1e-7),
                (field, value, reference[field]))


def main():
    internal = defaultdict(list)
    external = defaultdict(list)
    for row in read('internal_samples'):
        if row['model'] in ROLES:
            internal[row['model']].append(row)
    for row in read('external_observations'):
        if row['model'] in ROLES:
            external[row['model']].append(row)
    results, species = {}, {}
    for role in ROLES:
        panels = {
            'clean': ([r for r in internal[role] if r['condition']=='clean'], (88,160,160)),
            'degraded_mean': ([r for r in internal[role] if r['condition'] in VIEWS], (88,160,640)),
            'common': ([r for r in external[role] if r['repaired']=='False'], (303,392,734)),
            'repair': (external[role], (305,394,736)),
        }
        results[role] = {}
        for key, (rows, expected) in panels.items():
            values, species[role,key], n = scores(rows)
            require(n == expected, (key, role, n))
            if key in ('common','repair'):
                name='Table4_transfer' if key=='common' else 'SI_transfer305'
                refs=list(read(name, model=role, panel='performance', wavelength='0.0'))
                if not refs:
                    refs=list(read(name, model=role, panel='performance', wavelength='0'))
            else:
                name='Table1_clean' if key=='clean' else 'Table2_robustness'
                refs=list(read(name, model=role, condition=key))
            require(len(refs)==1,(name,role,key,len(refs)))
            compare(values,refs[0])
            results[role][key]=values

    deltas = {}
    for role in ROLES[1:]:
        a, b = species['PhysRoute','degraded_mean'], species[role,'degraded_mean']
        require(a.keys()==b.keys(),role)
        diffs=[a[s]-b[s] for s in a]
        delta=dict(delta=fmean(diffs), positive=sum(v>0 for v in diffs),
                   tie=sum(v==0 for v in diffs), negative=sum(v<0 for v in diffs))
        ref, = read('paired',population='internal',condition='degraded_mean',
                    reference=role,metric='macro_f1')
        compare(delta,ref)
        deltas[role]=delta
    require(species['PhysRoute','common']==species['Rule','common'],'external rule parity')
    cross={}
    for arm in ('X00','X01','X10','X11'):
        group=list(read('mechanism_cross_replay',model=arm,condition='mask25',common='True'))
        metrics, _, n=scores(group)
        require(n==(88,160,160), (arm,n))
        metrics['tp']=sum(int(float(r['tp'])) for r in group)
        ref, = read('Table3_mechanisms',panel='cross',condition='mask25',subset='common',model=arm)
        compare(metrics,ref)
        cross[arm]=metrics
    changes=list(r for r in read('route_decisions',reference='Rule',bank='new3')
                 if r['condition'] in VIEWS)
    require(len(changes)==640,'incomplete decisions')
    net=dict(changed=sum(r['changed']=='True' for r in changes),
             net_tp=sum(int(float(r['net_tp'])) for r in changes),
             net_fp=sum(int(float(r['net_fp'])) for r in changes))
    keep={r['sample_id'] for r in read('risk_inputs',population='external')
          if float(r['distance'])<=float(r['distance_cut'])}
    retained=[r for r in external['PhysRoute'] if r['repaired']=='False' and r['sample_id'] in keep]
    risk, _, den=scores(retained)
    ref, = read('Table4_transfer',panel='risk',ranking='distance',section='threshold')
    compare(risk,ref)
    require(den==tuple(int(float(ref[k])) for k in ('n_species','n_specimens','n_obs')),den)
    print(json.dumps(dict(point=POINT, scores=results, delta_degraded_f1=deltas,
                          degraded_vs_rule=net, mask25_cross=cross,
                          retained=dict(denominators=den,**risk),
                          external_rule_ties=len(species['PhysRoute','common']),
                          checks='passed'), indent=2))


if __name__ == '__main__':
    main()

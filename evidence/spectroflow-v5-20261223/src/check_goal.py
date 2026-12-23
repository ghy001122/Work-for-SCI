"""Unrounded tier decision from independently replayed metrics. No training imports."""
import argparse,csv,json,math,operator
from pathlib import Path
from collections import Counter
OPS={'>':operator.gt,'>=':operator.ge,'<':operator.lt,'<=':operator.le}
def load(path=Path(__file__).with_name('criteria.json')):
    cfg=json.loads(Path(path).read_text(encoding='utf-8'))
    gates=cfg['gates']
    assert Counter(r['family'] for r in gates)=={'primary':46,'extra':7,'stretch':8,'challenge':4,'v5':5}
    assert Counter(r['group'] for r in gates if r['family']=='primary')==cfg['groups']
    assert len(set((r['metric'],r['family'],r['target']) for r in gates))==len(gates)
    return gates
def evaluate(metrics,gates=None):
    rows=[]
    for r in gates or load():
        v=metrics.get(r['metric'])
        if v is None: status='MISSING'
        elif type(v) not in (int,float) or not math.isfinite(v):raise ValueError(r['metric'])
        else:status='MET' if OPS[r['op']](v,r['target']) else 'MISS'
        rows.append({**r,'value':v,'status':status})
    def verdict(groups):
        req=[r['status'] for r in rows if r['family'] in ('primary','extra','v5') and r['group'] in groups]
        if not req or 'MISSING' in req:return 'INCOMPLETE'
        return 'PASS' if all(x=='MET' for x in req) else 'NOT_MET'
    return rows, {'tier1':verdict(['G1','G2','G3']),'tier2':verdict(['G1','G2','G3','G4','G5']),
                  'counts':{h:dict(Counter(r['status'] for r in rows if r['family']==h))
                            for h in sorted({r['family'] for r in rows})}}
def objective(metrics, rows, rules=None):
    if rules is None:
        rules=json.loads(Path(__file__).with_name('criteria.json').read_text(encoding='utf8'))['supplementary_targets']
    extra=[]
    for rule in rules:
        v=metrics.get(rule['metric'])
        if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):
            raise ValueError('invalid supplementary metric')
        extra.append({**rule,'value':v,'status':'MISSING' if v is None else
                      'MET' if OPS[rule['op']](v,rule['target']) else 'MISS'})
    core=[r for r in rows if r['family'] in ('primary','extra','v5')]
    def state(rs):
        if any(r['status']=='MISSING' for r in rs):return 'INCOMPLETE'
        return 'PASS' if all(r['status']=='MET' for r in rs) else 'NOT_MET'
    cost=[metrics.get(k) for k in ('clean_mfp_diff_L','deg_mfp_diff_L','deg_fp_diff_L')]
    return dict(required_58=state(core),all_70=state(rows),supplementary_targets=extra,
                ceiling_including_supplementary=state(rows+extra),
                costs_no_higher_than_L=(None if None in cost else all(i<=0 for i in cost)),
                manuscript_required=True,delivery='see replay/delivery.json after finish',
                misses=[r['family']+'/'+r['metric'] for r in rows if r['status']=='MISS'],
                missing=[r['metric'] for r in rows if r['status']=='MISSING'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();base=a.out/'replay'
    data=json.loads((base/'independent.json').read_text(encoding='utf-8'))
    rows,verdict=evaluate(data)
    verdict.update(objective(data,rows))
    with (base/'all_gates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (base/'tiers.json').write_text(json.dumps(verdict,indent=2)+'\n',encoding='utf-8')
    print(verdict)

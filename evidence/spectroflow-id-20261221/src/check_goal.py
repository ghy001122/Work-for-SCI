"""Evaluate numerical gates; approve a claim only after independent replay and evidence review."""
from pathlib import Path
import json,math,csv,operator,argparse,sys
HOME=Path(__file__).resolve().parent
OPS={'>':operator.gt,'>=':operator.ge,'<':operator.lt,'<=':operator.le}
# Pin the original numeric specification independently of the editable JSON.
FROZEN_GATES = {
    'clean_f1': ('G1', '>=', 0.232, 0.236),
    'top1': ('G1', '>=', 0.515, None),
    'clean_mfp': ('G1', '<=', 1.171, None),
    'deg_f1': ('G1', '>=', 0.176, 0.18),
    'deg_mfp': ('G1', '<=', 0.96, None),
    'deg_fp': ('G1', '<=', 550.0, None),
    'mask25': ('G1', '>=', 0.15, None),
    'snr10': ('G1', '>=', 0.136, None),
    'clean_vs_S': ('G1', '>', 0.0, None),
    'clean_vs_W': ('G1', '>', 0.0, None),
    'clean_vs_Simple': ('G1', '>', 0.0, None),
    'deg_vs_S': ('G1', '>', 0.0, None),
    'deg_vs_W': ('G1', '>', 0.0, None),
    'deg_vs_Simple': ('G1', '>', 0.0, None),
    'stress_f1': ('G2', '>=', 0.183, 0.186),
    'stress_fp': ('G2', '<', 1764.0, None),
    'stress_empty': ('G2', '<=', 0.108728, None),
    'stress_mislead_vs_R2': ('G2', '<', 0.0, None),
    'stress_vs_S': ('G2', '>', 0.0, None),
    'stress_vs_W': ('G2', '>', 0.0, None),
    'stress_vs_R2': ('G2', '>', 0.0, None),
    'net_tp': ('G3', '>=', 20.0, 28.0),
    'hard537': ('G3', '>=', 15.0, 22.0),
    'shift_mae_diff': ('G3', '<', 0.0, None),
    'shift_net_tp': ('G3', '>', 0.0, None),
    'shift_release_unique': ('G3', '>=', 1.0, None),
    'ext303_f1': ('G4', '>=', 0.12, 0.123),
    'ext303_vs_S': ('G4', '>', 0.0, None),
    'ext303_net_tp': ('G4', '>', 0.0, None),
    'ext303_edits': ('G4', '>=', 1.0, None),
    'ext305_f1': ('G4', '>=', 0.122, 0.125),
    'ext305_vs_S': ('G4', '>', 0.0, None),
    'ext305_net_tp': ('G4', '>', 0.0, None),
    'ext305_edits': ('G4', '>=', 1.0, None),
    'voi25': ('G5', '>=', 0.198, 0.203),
    'voi25_vs_random': ('G5', '>=', 0.016, None),
    'voi25_fp_delta': ('G5', '<', 0.0, None),
    'voi25_fp_upper95': ('G5', '<', 0.0, None),
    'voi10_vs_random': ('G5', '>', 0.0, None),
    'voi10_vs_risk': ('G5', '>', 0.0, None),
    'voi10_vs_few': ('G5', '>', 0.0, None),
    'voi25_vs_risk': ('G5', '>', 0.0, None),
    'voi25_vs_few': ('G5', '>', 0.0, None),
    'voi50_vs_random': ('G5', '>', 0.0, None),
    'voi50_vs_risk': ('G5', '>', 0.0, None),
    'voi50_vs_few': ('G5', '>', 0.0, None),
}
FROZEN_META = {'seeds': [2026, 2027, 2028], 'max_inner_rounds': 5, 'mandatory_inner_rounds': 3, 'added_challenges': {'top1_53': ['top1', 0.53], 'top1_55': ['top1', 0.55], 'mask25_155': ['mask25', 0.155], 'snr10_140': ['snr10', 0.14]}, 'tier1_groups': ['G1', 'G2', 'G3'], 'tier2_groups': ['G4', 'G5'], 'groups': {'G1': 14, 'G2': 7, 'G3': 5, 'G4': 8, 'G5': 12}, 'tier1_extra_strict_positive': ['clean_vs_R2', 'deg_vs_R2', 'stress_vs_Simple', 'clean_vs_B', 'deg_vs_B', 'clean_vs_B_G', 'deg_vs_B_G'], 'archive_context_only': ['clean_vs_W_archive', 'deg_vs_W_archive']}

def contract():
    c=json.loads((HOME/'criteria.json').read_text(encoding='utf8'))
    r=c['metrics']
    if len(r)!=46 or len({t['metric'] for t in r})!=46 or sum(t['stretch'] is not None for t in r)!=8:
        raise ValueError('46 primary metrics and 8 stretch goals required')
    if ({t['metric']:(t['group'],t['op'],t['target'],t['stretch']) for t in r}!=FROZEN_GATES
        or any(c.get(k)!=v for k,v in FROZEN_META.items())):
        raise ValueError('changed endpoint, threshold, stretch, direction, tier or experiment budget')
    if any(sum(t['group']==g for t in r)!=n for g,n in c['groups'].items()):
        raise ValueError('group count')
    if any(t['op'] not in OPS or t['tier']!=(1 if t['group'] in c['tier1_groups'] else 2) for t in r):
        raise ValueError('operator or tier')
    return c

def finite(v):
    return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
def evaluate(values):
    c=contract();rows=[]
    for t in c['metrics']:
        name=t['metric'];value=values.get(name);op=OPS[t['op']]
        def mark(goal):
            if goal is None:return ''
            if not finite(value):return 'MISSING'
            return 'MET' if op(value,goal) else 'MISS'
        rows.append(dict(**t,value=value if finite(value) else None,main_status=mark(t['target']),
                         stretch_status=mark(t['stretch'])))
    def count(rows,key='main_status'):return sum(t[key]=='MET' for t in rows)
    extra={k:('MISSING' if not finite(values.get(k)) else ('MET' if values[k]>0 else 'MISS'))
           for k in c['tier1_extra_strict_positive']}
    t1=count([r for r in rows if r['tier']==1])==26
    res=dict(primary_met=count(rows),primary_total=46,all46=count(rows)==46,
             stretch_met=count(rows,'stretch_status'),stretch_total=8,
             group_met={k:count([r for r in rows if r['group']==k]) for k in c['groups']},
             tier1_original_26=t1,tier1_extra=extra,
             tier1_numeric=t1 and all(z=='MET' for z in extra.values()),
             tier2_numeric=count([r for r in rows if r['tier']==2])==20,
             lower_progress_only={k:finite(values.get(k)) and values[k]>=v for k,v in c['progress_only'].items()},
             missing=[r['metric'] for r in rows if r['main_status']=='MISSING'])
    res['added_challenges']={k:'MISSING' if not finite(values.get(key)) else
                             ('MET' if values[key]>=v else 'MISS')
                             for k,(key,v) in c['added_challenges'].items()}
    res['added_met']=sum(t=='MET' for t in res['added_challenges'].values())
    res['numeric_main_and_extras']=res['all46'] and res['tier1_numeric']
    res['all_numerical_challenges']=res['numeric_main_and_extras'] and res['stretch_met']==8 and res['added_met']==4
    return rows,res

def read_values(path):
    path=Path(path)
    def uniq(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate key '+k)
            d[k]=v
        return d
    if path.suffix=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as f:
            return uniq((r['metric'],float(r['value'])) for r in csv.DictReader(f))
    a=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=uniq)
    if not isinstance(a,dict):raise ValueError('expected flat metric dictionary')
    return a

def check_values(primary,replay):
    c=contract()
    keys=[r['metric'] for r in c['metrics']]+c['tier1_extra_strict_positive']+c['archive_context_only']
    # No display rounding before gates. Never let tiny numerical drift invert a decision.
    bad=[k for k in keys if not (finite(primary.get(k)) and finite(replay.get(k))
                            and math.isclose(primary[k],replay[k],rel_tol=0.,abs_tol=1e-10))]
    if bad:raise ValueError('missing or disagreement with independent counts: '+', '.join(bad))
    for k in ('deg_fp','stress_fp','hard537','net_tp','shift_net_tp','shift_release_unique',
              'ext303_net_tp','ext305_net_tp','ext303_edits','ext305_edits'):
        if primary[k]!=replay[k]:
            raise ValueError('discrete count changed: '+k)
    statuses=lambda data:[(r['main_status'],r['stretch_status']) for r in evaluate(data)[0]]
    if statuses(primary)!=statuses(replay) or evaluate(primary)[1]!=evaluate(replay)[1]:
        raise ValueError('replay changes a gate or its direction')

def main(argv=None):
    a=argparse.ArgumentParser()
    a.add_argument('metrics',type=Path,help='Flat values.json or metric,value CSV (primary scorer)')
    a.add_argument('--scores',type=Path,help='IDPlus raw ledger folder for independent confirmation')
    a.add_argument('--baseline',type=Path,help='abdaf14 spectroflow_delta/scores for frozen comparator check')
    a.add_argument('--out',type=Path,required=True)
    o=a.parse_args(argv)
    if o.baseline is not None and o.scores is None:a.error('--baseline requires --scores')
    v=read_values(o.metrics);rows,r=evaluate(v)
    if o.scores:
        from reproduce import recompute
        check_values(v,recompute(o.scores,model='IDPlus',baseline=o.baseline))
    r['baseline_checked']=o.baseline is not None
    r['independent_counts_checked']=bool(o.scores)
    r['use']='numerical-replay' if o.scores else 'diagnostic-only'
    r['requires_separate_evidence_review']=True
    o.out.mkdir(parents=True,exist_ok=True)
    with (o.out/'goal_report.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (o.out/'challenge_report.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['challenge','metric','op','target','value','status'])
        for name,(k,t) in contract()['added_challenges'].items():w.writerow([name,k,'>=',t,v.get(k),r['added_challenges'][name]])
    msg=json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)
    (o.out/'tier_report.json').write_text(msg+'\n',encoding='utf8')
    print(msg)
    if not o.scores or not o.baseline or r['missing']:return 2
    if not r['all46']:return 1
    return 0 if o.scores else 2
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:print('NOT VERIFIED:',exc,file=sys.stderr);sys.exit(2)

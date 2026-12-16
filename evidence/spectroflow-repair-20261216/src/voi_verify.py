"""Independent G5 verifier using only the three published CSVs and Python stdlib."""
import csv
from collections import defaultdict
from itertools import product
import json
from math import comb, fsum, isclose
from pathlib import Path

T=Path(__file__).resolve().parents[1]/'tables'
CONDITIONS=('mask10','mask25','snr20','snr10')
METRICS=('macro_f1','macro_fp','total_fp','total_tp')
DELTAS=('delta_f1','delta_macro_fp','delta_total_fp','delta_tp')


def load(name):
    with (T/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def rebuild(rows,priority,policy,k):
    assert len(priority)==160 and len(rows)==160 and set(priority)==set(rows)
    values={s:float(p['priority'] or 0) for s,p in priority.items()}
    edge=sorted(values.values(),reverse=True)[k-1] if policy!='none' else float('inf')
    b=k-sum(x>edge for x in values.values()) if policy!='none' else 0
    tied=sum(x==edge for x in values.values())
    bysp=defaultdict(list)
    for specimen,row in rows.items():
        x=values[specimen]
        proposal=priority[specimen]
        assert proposal['species']==row['species'] and proposal['fold']==row['fold']
        expect=b/tied if x==edge else int(x>edge)
        assert isclose(expect,float(proposal['p_select']),abs_tol=1e-13)
        bysp[row['species']].append((row,x))
    assert len(bysp)==88
    den=comb(tied,b)
    out=[]
    for entries in bysp.values():
        m=sum(x==edge for _,x in entries)
        ref=sum(int(r['ref_count']) for r,_ in entries)
        options=[(0,1) if x==edge else (int(x>edge),) for _,x in entries]
        mass=0
        for bits in product(*options):
            z=b-sum(bit for bit,(_,x) in zip(bits,entries) if x==edge)
            if not 0<=z<=tied-m:continue
            ways=comb(tied-m,z)
            mass+=ways
            def count(metric):
                return sum(int(row[('restored_' if bit else 'initial_')+metric])
                           for bit,(row,_) in zip(bits,entries))
            tp,fp=count('tp'),count('fp')
            f1=(2*tp/(tp+fp+ref)) if tp+fp+ref else 1.
            out.append([ways/den*x for x in (f1/88,fp/(88*len(entries)),fp,tp)])
        assert mass==den
    return [fsum(a) for a in zip(*out)]


def verify():
    priorities=defaultdict(dict)
    for p in load('voi_priority'):
        k=(p['queue'],p['arm'],p['condition'],p['policy'],int(p['k']))
        assert p['specimen'] not in priorities[k]
        priorities[k][p['specimen']]=p
    outcomes=defaultdict(dict)
    for row in load('voi_outcomes'):
        k=(row['predictor'],row['arm'],row['condition'])
        assert row['specimen'] not in outcomes[k]
        outcomes[k][row['specimen']]=row
    assert len(outcomes)==24 and len(priorities)==240
    final=list(load('voi'))
    assert len(final)==480
    point={}
    def key(row):
        return row['predictor'],row['queue'],row['arm'],row['condition'],row['policy'],int(row['k_per160'])
    for row in final:
        model,queue,arm,condition,policy,k=key(row)
        if condition=='four':continue
        p=priorities[queue,arm,condition,policy,k]
        data=outcomes[model,arm,condition]
        if queue=='refit' and policy in ('joint','net'):
            for specimen,out in data.items():
                net=float(out['pred_df'])-.01*float(out['pred_dp'])
                expected=net+.02*(float(out['pred_risk'])-.5) if policy=='joint' else net
                assert abs(expected-float(p[specimen]['priority']))<1.e-7
        point[key(row)]=rebuild(data,p,policy,k)
    for row in final:
        m,q,a,c,p,k=key(row)
        if c=='four':
            vals=[point[m,q,a,cond,p,k] for cond in CONDITIONS]
            point[key(row)]=[fsum(col)/(4 if j<2 else 1) for j,col in enumerate(zip(*vals))]
    assert len(point)==480
    errors=[]
    for row in final:
        m,q,a,c,p,k=key(row)
        n=4 if c=='four' else 1
        actions=0 if p=='none' else n*k
        assert int(row['allocated'])==actions and int(row['cost_grid_points'])==actions*(1814 if a=='complete' else 182)
        obs=point[key(row)]
        baseline=point[m,q,a,c,'random',k]
        for v,w,col,d in zip(obs,baseline,METRICS,DELTAS):
            errors.extend((abs(v-float(row[col])),abs(v-w-float(row[d]))))
    assert max(errors)<1.e-10
    report=dict(passed=True,rows=len(final),numeric_comparisons=len(errors),max_abs_error=max(errors),
                inputs=['voi_priority.csv','voi_outcomes.csv','voi.csv'],
                replay='python -B evidence/spectroflow-repair-20261216/src/voi_repair.py replay',
                scope='Independent point estimates for both restoration modes and all budgets, including exact uniform and boundary-tied draws. No interval recomputation or peak rescoring.',
                joint=point['Repair','refit','complete','four','joint',40],
                random=point['Repair','refit','complete','four','random',40],metrics=METRICS)
    print('G5 verified',len(final),'rows, maximum absolute error',max(errors),flush=True)
    return report


if __name__=='__main__':verify()

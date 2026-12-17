"""Independent CPU replay from inner DP sufficient statistics only. Run with python -B."""
from pathlib import Path
from itertools import product
import csv
import json
import numpy as np

D = Path(__file__).resolve().parents[1]
GRID = list(product([.20,.26,.32,.38,.46,.56,.70], [.08,.14,.20,.26,.32,.40], [.01,.08,.17]))
BIAS = [(0.,0.,0.)] + list(product([-.75,-.4,-.2,0.,.2,.4], [-.6,-.3,-.15,0.,.15,.3,.6], [-.2,0.,.2]))
CAP = np.array([1.171, .960, 550/640])
SEEDS = [2026,2027,2028]

def load(path):
    return json.loads((D/path).read_text(encoding='utf-8-sig'))

def affine(v, arms):
    p,q,r,k = v.T
    z = np.zeros_like(p)
    o = np.ones_like(p)
    ctx = [p,q,r,k/3]
    inputs = [[r,o],[p,z,o,z],[p,r,o,o],[p+q,z,2*o,z]]
    sums = np.zeros((len(p),5))
    for arm in arms:
        w = {k:np.array(x,dtype='f') for k,x in arm['state'].items()}
        for j,t in enumerate(inputs,1):
            key = 't' if j == 1 else 'a'
            x = np.column_stack(ctx+t)
            sums[:,j] += (x @ w[key+'.weight'].T + w[key+'.bias']).ravel()
    return sums/len(arms)

def replay(d, panel, recipe, simple=False):
    fit = load(f'calibration/f{panel}r{recipe}.json')
    assert (fit['f'],fit['r']) == (panel,recipe)
    assert len(fit['trace']) == 75 and np.isfinite(fit['trace']).all()
    assert fit['param'] == fit['trace'][-1][2:5]
    assert [x['seed'] for x in fit['arms']] == (SEEDS if recipe else [])
    assert all(len(a['trace']) == 75 and np.isfinite(a['trace']).all() for a in fit['arms'])
    tp,fp,valid,v = [d[f'{recipe}_{key}'] for key in ['tp','fp','valid','value']]
    assert valid[:,0].all() and np.isfinite(v).all()
    assert np.all((tp >= 0) & (tp <= d['nref'][:,None]) & (fp >= 0))
    assert np.array_equal(d['0_tp'][:,0],tp[:,0]) and np.array_equal(d['0_fp'][:,0],fp[:,0])
    c = d['c']
    dep = c > 0
    cell = np.unique(d['sp'], return_inverse=True)[1]*5 + c
    def pool(vals):
        return np.bincount(cell,weights=vals).reshape(-1,5)
    nr = pool(d['nref'])
    n = pool(np.ones(len(c)))
    ix = np.arange(len(c))
    if simple:
        logits = affine(v,fit['arms'])
        params = [(a,b,s) for b,a,s in BIAS]
    else:
        p,q,r,k = v.T
        params = GRID + [fit['param']]
    for idx,(a,b,s) in enumerate(params):
        if simple:
            score = logits + [0,b,a,a+s,2*a]
            mode = 'SimpleArbiter'
        else:
            cost = a+.045*(k>=2)+.025*(k>=3)-.026*(k==0)
            score = np.column_stack([np.zeros(len(c)),b-r,p-cost,p-r-s,p+q-2*cost-.04])
            mode = 'DP' if idx == len(GRID) else 'grid'
        pick = np.where(valid,score,-np.inf).argmax(axis=1)
        assert valid[ix,pick].all()
        u,w = tp[ix,pick],fp[ix,pick]
        hits,false = pool(u),pool(w)
        den = hits+false+nr
        f = np.divide(2*hits,den,out=np.ones_like(den),where=den>0).mean(axis=0)
        cost = (false/n).mean(axis=0)
        rates = np.array([cost[0],cost[1:].mean(),w[dep].mean()])
        violation = float(np.maximum(rates/CAP-1,0).sum())
        util = .3*f[0]+.5*f[1:].mean()+.1*(f[2]+f[4])
        yield dict(panel=panel,recipe=recipe,ordinal=idx,mode=mode,add=a,drop=b,swap=s,
                   clean=float(f[0]),degraded=float(f[1:].mean()),mask25=float(f[2]),snr10=float(f[4]),
                   clean_fp=float(rates[0]),degraded_fp=float(rates[1]),fp=int(w[dep].sum()),
                   tp=int(u[dep].sum()),violation=violation,utility=float(util),
                   **{f'slot{i}':int(v) for i,v in enumerate(np.bincount(pick,minlength=5))})

def rank(x):
    return (x['violation']>0,x['violation'],-x['utility'],-x['tp'],x['recipe'],x['ordinal'])

def key(x):
    return (x['panel'],x['recipe'],x['ordinal'],x['mode'])

def compare(a,b):
    assert a.keys()==b.keys() and key(a)==key(b)
    error = 0.
    for k,v in a.items():
        if isinstance(v,float):
            assert abs(v-b[k])<=1e-12, (key(a),k,v,b[k])
            error = max(error,abs(v-b[k]))
        else:
            assert v==b[k],(key(a),k,v,b[k])
    return error

def feasibility(rows,ndegraded):
    flags = np.array([[u['clean_fp']<=CAP[0],u['degraded_fp']<=CAP[1],u['fp']<=CAP[2]*ndegraded] for u in rows])
    good = flags.all(axis=1)
    assert np.array_equal(good,[u['violation']==0 for u in rows])
    result = dict(policies=len(rows))
    for name,values in zip(('clean','degraded','raw','joint'),[*flags.T,good]):
        result[name+'_pass'] = int(values.sum())
        result[name+'_rate'] = float(values.mean())
    return result

def main():
    lock = load('locks/GENERATOR.json')
    assert lock['seeds']==SEEDS and len(lock['choices'])==5
    with (D/'tables/inner_search.csv').open(encoding='utf-8-sig',newline='') as h:
        recorded = [{k:v if k=='mode' else float(v) for k,v in r.items()} for r in csv.DictReader(h)]
    assert len(recorded)==len({key(x) for x in recorded})==3175
    results,summary,panels,seen = [],[],[],[]
    err = 0.
    for j in range(5):
        with np.load(D/f'cache/dp/f{j}.npz',allow_pickle=False) as z:
            d = dict(z)
        nsp,ns = (88,160) if j==4 else (66,120)
        assert len(set(d['sp']))==nsp and len(set(d['i']))==ns
        assert len(d['i'])==ns*5 and set(zip(d['i'],d['c']))==set(product(set(d['i']),range(5)))
        roster = {(int(i),int(s),int(n)) for i,s,n in zip(d['i'],d['sp'],d['nref'])}
        assert len(roster)==ns
        panels.append(roster)
        by_recipe = [list(replay(d,j,r)) for r in range(4)]
        neural = sum(by_recipe[1:],[])
        best = min(neural,key=rank)['recipe']
        controls = list(replay(d,j,best,simple=True))
        groups = dict(Rule=by_recipe[0],Delta=neural,Simple=controls)
        breakdown = {}
        for name,rows in groups.items():
            subset = recorded[len(seen):len(seen)+len(rows)]
            err = max(err,*(compare(a,b) for a,b in zip(rows,subset,strict=True)))
            order = sorted(rows,key=rank)
            assert list(map(key,order))==list(map(key,sorted(subset,key=rank)))
            winner = order[0]
            err = max(err,compare(winner,lock['choices'][j][name]))
            seen.extend(rows)
            f = feasibility(rows,ns*4)
            assert len(rows)==(381 if name=='Delta' else 127)
            summary.append(dict(arm=name,species=nsp,specimens=ns,clean_views=ns,degraded_views=4*ns,
                                clean_cap=CAP[0],degraded_cap=CAP[1],raw_fp_cap=int(CAP[2]*4*ns),**f,
                                **winner,pass_clean=winner['clean_fp']<=float(CAP[0]),
                                pass_degraded=winner['degraded_fp']<=float(CAP[1]),
                                pass_raw=winner['fp']<=int(CAP[2]*4*ns)))
            breakdown[name]=dict(feasibility=f,selected=winner,rank_all_match=True,lock_matches=True,
                                 per_recipe={str(r):feasibility([x for x in rows if x['recipe']==r],ns*4)
                                             for r in sorted({x['recipe'] for x in rows})})
        results.append(dict(panel=j,species=nsp,specimens=ns,degraded_views=4*ns,arms=breakdown))
    omitted = []
    full = panels[4]
    for p in panels[:4]:
        assert p<full
        missing = {s for _,s,_ in full-p}
        assert not missing & {s for _,s,_ in p} and len(missing)==22
        omitted.append(missing)
    assert len(set.union(*omitted))==88 and len(seen)==3175
    totals = {k:sum(x[k] for x in summary) for k in ['policies','clean_pass','degraded_pass','raw_pass','joint_pass']}
    totals.update({k+'_rate':totals[k+'_pass']/len(seen) for k in ['clean','degraded','raw','joint']})
    report = dict(scope='Reconstructed from inner DP TP/FP, reference counts, candidate values, validity, saved prices and affine parameters. No outer scoring or fitting.',
                  inputs=['cache/dp/f{0..4}.npz','calibration/f{0..4}r{0..3}.json','tables/inner_search.csv','locks/GENERATOR.json'],
                  caps=dict(clean_mean_fp=1.171,degraded_mean_fp=.960,degraded_pooled_fp_per_view=550/640),
                  objective='0.3 clean + 0.5 degraded + 0.1 (mask25 + snr10), species-macro peak F1',
                  rank='infeasible, summed positive relative excess, -objective, -degraded TP, recipe, ordinal (zero-based)',
                  simple='Only panel-selected Delta recipe. 127 evaluated offsets including duplicate null offset at ordinals 0 and '+str(BIAS[1:].index((0.,0.,0.))+1)+'. 126 distinct offsets. Rates count rows.',
                  disjoint_heldout_species_sizes=list(map(len,omitted)),full_panel_species=88,
                  matched_rows=len(seen),matched_rank_positions=len(seen),matched_locks=len(summary),max_abs_error=err,
                  winners_all_caps=sum(x['violation']==0 for x in summary),totals=totals,panels=results)
    with (D/'tables/selection_feasibility.csv').open(encoding='utf-8-sig',newline='') as stream:
        archived = list(csv.DictReader(stream))
    assert len(summary)==len(archived)
    for old,new in zip(archived,summary):
        assert old.keys()==new.keys()
        for k,v in new.items():
            if str(v)!=old[k]:assert abs(float(v)-float(old[k]))<1.e-10, (k,v,old[k])
    print('Delta inner selection',len(seen),'rows. Max error',err,'winners feasible',report['winners_all_caps'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    main()

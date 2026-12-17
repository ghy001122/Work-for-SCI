"""Anonymous, hindsight-only upper bounds on the two existing G4 spectra.
Use only the released paired count ledger. No spectra, training, policies or argmax paths.
"""
from pathlib import Path
import csv
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
import math
P=Path(__file__).resolve().parent
D=P.parents[2]/'spectroflow_delta'
def load():
    paired=defaultdict(dict);seen={};names={};active={}
    with (D/'scores/external_observations.csv').open(encoding='utf-8-sig',newline='') as h:
        for r in csv.DictReader(h):
            model=r['model']
            if model not in ('S','Delta'):continue
            sid=r['specimen_id'];w=int(r['wave']);sp=r['species'];obs=r['observation_id']
            assert seen.setdefault(obs,(sp,sid,w,r['repaired']))==(sp,sid,w,r['repaired'])
            assert names.setdefault(sid,sp)==sp
            assert w in (532,780,785) and r['repaired'] in ('True','False')
            if model=='Delta':assert active.setdefault(sid,int(r['changed']))==int(r['changed'])
            assert model not in paired[obs]
            paired[obs][model]=tuple(int(r[k]) for k in ('tp','fp','n_ref'))
            t,p,n=paired[obs][model];assert min(t,p,n)>=0 and t<=n
    assert len(seen)==736 and len({(s,w) for _,s,w,_ in seen.values()})==736
    assert len(names)==len(active)==394
    groups=defaultdict(list);fixed=defaultdict(list)
    for key,(sp,sid,w,rep) in seen.items():
        a,b=paired[key]['S'],paired[key]['Delta']
        assert a[2]==b[2]
        if not active[sid]:assert a==b
        if rep=='True':assert a==b and active[sid]==0
        (fixed if rep=='True' else groups)[sp].append((sid,w,a,b,active[sid]))
    assert len(groups)==303 and len(fixed)==2 and not set(groups)&set(fixed)
    assert sum(map(len,groups.values()))==734 and sum(map(len,fixed.values()))==2
    return groups,fixed
def rates(rows,indices,allow_wave):
    counts=defaultdict(lambda:[0,0,0])
    for s,w,a,b,act in rows:
        z=b if (s,w if allow_wave else 0) in indices else a
        q=counts[w]
        for j in range(3):q[j]+=z[j]
    score=sum((F(2*t,t+p+n) if t+p+n else F(1)) for t,p,n in counts.values())/len(counts)
    return score,sum(t for t,p,n in counts.values()),sum(p for t,p,n in counts.values())
def enum(rows,allow_wave=False):
    keys=list({(s,w if allow_wave else 0) for s,w,a,b,act in rows if act})
    base,b_tp,_=rates(rows,set(),allow_wave)
    best={}
    for mask in product((0,1),repeat=len(keys)):
        ids={k for k,v in zip(keys,mask) if v}
        f,t,p=rates(rows,ids,allow_wave)
        key=(sum(mask),t-b_tp)
        best[key]=max(f-base,best.get(key,-2))
    return best
def optimal_tp_range(values):
    peak=max(values.values());nt=[t for (k,t),v in values.items() if v==peak]
    return min(nt),max(nt)
def emit(name,rows):
    with (P/(name+'.csv')).open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    groups,fixed=load()
    shifted=sum(rates(g,set(),False)[0] for g in fixed.values())
    common=sum(rates(g,set(),False)[0] for g in groups.values())
    controls={}
    for n in (303,305):
        fields=list(groups.values())+([] if n==303 else list(fixed.values()))
        for arm in ('S','Delta'):
            z=[rates(rows,set() if arm=='S' else {(s,0) for s,_,_,_,act in rows if act},False) for rows in fields]
            controls[n,arm]=(sum(x[0] for x in z)/n,sum(x[1] for x in z),sum(x[2] for x in z))
    nact=sum(len({s for s,w,a,b,c in rows if c}) for rows in groups.values())
    menu=[];relaxed=[];dt=Counter();spflag=Counter()
    for g in groups.values():
        a=enum(g);b=enum(g,True)
        assert max(b.values())>=max(a.values())
        spflag['strict_wave_relaxation']+=int(max(b.values())>max(a.values()))
        spflag['room_over_S']+=int(max(a.values())>0)
        d=next(v for (k,t),v in a.items() if k==max(key[0] for key in a))
        spflag['room_over_Delta']+=int(max(a.values())>d)
        if len(a)>1:menu.append(a)
        relaxed.append(b)
        per=defaultdict(int)
        for s,w,y,z,c in g:
            if c:per[s]+=z[0]-y[0]
        dt.update(int(t>0)-int(t<0) for t in per.values())
    ceiling=sum(max(q.values()) for q in menu)
    wave_peak=sum(max(q.values()) for q in relaxed)
    maxnet=sum(max(t for k,t in q) for q in menu)
    ideal_tp=[sum(ends) for ends in zip(*(optimal_tp_range(q) for q in menu))]
    ideal_tp_wave=[sum(ends) for ends in zip(*(optimal_tp_range(q) for q in relaxed))]
    # All F1 terms are rational. A single denominator gives exact integer dynamic programming.
    L=math.lcm(*(g.denominator for q in menu for g in q.values()))
    dp={(0,0):0}
    for choices in menu:
        new={}
        for (dk,dtp),gain in choices.items():
            u=gain.numerator*(L//gain.denominator)
            for (k,t),z in dp.items():
                key=(k+dk,t+dtp);value=z+u
                if key not in new or new[key]<value:new[key]=value
        dp=new
    assert max(dp.values())==L*ceiling and max(t for k,t in dp)==maxnet
    assert dp[0,0]==0 and nact==sum(dt.values())==max(k for k,t in dp)
    gain_D=(controls[303,'Delta'][0]-controls[303,'S'][0])*303
    net_D=controls[303,'Delta'][1]-controls[303,'S'][1]
    assert dp[nact,net_D]==gain_D*L
    with (D/'tables/external.csv').open(encoding='utf-8-sig',newline='') as h:
        rows=[r for r in csv.DictReader(h) if r['model'] in ('S','Delta') and r['wave']=='0']
    assert len(rows)==4
    error=0
    for r in rows:
        f,t,p=controls[int(r['cohort']),r['model']]
        assert (t,p)==(int(r['tp']),int(r['fp']))
        error=max(error,abs(float(f)-float(r['f1'])))
    assert error<1e-12
    out=[];conditions=[]
    for n,threshold,high in [(303,120,123),(305,122,125)]:
        s,tp,fp=controls[n,'S'];d,tp_d,fp_d=controls[n,'Delta']
        assert s*n==common+(shifted if n==305 else 0)
        assert tp_d-tp==net_D and n*(d-s)==gain_D
        bestplus=max(y for (k,t),y in dp.items() if t>0)
        out.append(dict(n_species=n,n_specimens=n+89,n_observations=n+431,changed_specimens=nact,
            S_f1=float(s),Delta_f1=float(d),S_tp=tp,Delta_tp=tp_d,S_fp=fp,Delta_fp=fp_d,
            target=threshold/1000,stretch=high/1000,f1_bound=float(s+ceiling/n),
            f1_bound_with_positive_net_tp=float(s+F(bestplus,n*L)),
            net_tp_min_at_f1_bound=ideal_tp[0],net_tp_max_at_f1_bound=ideal_tp[1],max_net_tp=maxnet,
            wave_relaxed_f1_bound=float(s+wave_peak/n),wave_relaxed_minus_specimen=float((wave_peak-ceiling)/n),
            wave_relaxed_net_tp_min_at_bound=ideal_tp_wave[0],wave_relaxed_net_tp_max_at_bound=ideal_tp_wave[1],
            species_where_wave_relaxation_helps=spflag['strict_wave_relaxation'],
            species_with_f1_room_from_S=spflag['room_over_S'],species_with_f1_room_from_Delta=spflag['room_over_Delta'],
            changed_specimens_net_tp_positive=dt[1],changed_specimens_net_tp_zero=dt[0],changed_specimens_net_tp_negative=dt[-1],
            f1_accounting_max_error=error))
        for name,target in [('main',threshold),('stretch',high)]:
            required=n*(F(target,1000)-s)
            assert required>0
            conditions.append((str(n),name,required))
    for key in ('main','stretch'):
        conditions.append(('both',key,max(q[2] for q in conditions if q[1]==key)))
    frontier=[]
    for group,name,g in conditions+[('both','positive_net_only',None),('both','reach_joint_F1_bound',ceiling)]:
        # Positive net TP ensures a nonidentity edit. Every absolute target exceeds the S value.
        limit=math.ceil(g*L) if g is not None else min(dp.values())
        valid=[(k,t,y) for (k,t),y in dp.items() if t>0 and y>=limit]
        for arm in ('Delta','S'):
            entry=dict(cohort=group,goal=name,comparing_to=arm,feasible=int(bool(valid)))
            if valid:
                cost=lambda u:nact-u[0] if arm=='Delta' else u[0]
                m=min(cost(q) for q in valid)
                arg=[q for q in valid if cost(q)==m]
                best=max(y for k,t,y in arg)
                entry.update(minimum_specimen_decision_changes=m,
                    fraction_of_nonidentical_spectra=m/nact,net_tp_min_at_minimal_count=min(t for k,t,y in arg),
                    net_tp_max_at_minimal_count=max(t for k,t,y in arg),
                    f1_303_max_at_minimal_count=float((common+F(best,L))/303),
                    f1_305_max_at_minimal_count=float((common+shifted+F(best,L))/305))
            else:entry.update({k:'NA' for k in ('minimum_specimen_decision_changes','fraction_of_nonidentical_spectra','net_tp_min_at_minimal_count','net_tp_max_at_minimal_count','f1_303_max_at_minimal_count','f1_305_max_at_minimal_count')})
            frontier.append(entry)
    emit('bounds',out);emit('difficulty',frontier)
    print('Exact integer DP states',len(dp),'maximum stored-score error',error)
    for r in out:print(r)
    for q in frontier:print(q['cohort'],q['goal'],q['comparing_to'],q['minimum_specimen_decision_changes'])
if __name__=='__main__':main()

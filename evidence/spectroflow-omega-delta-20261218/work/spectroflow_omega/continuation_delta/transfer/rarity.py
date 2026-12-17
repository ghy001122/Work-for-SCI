"""Check the main-count lower bound by direct exhaustive enumeration pruned only on TP.
All identifiers stay in memory. Never export decisions or their identities.
"""
from collections import defaultdict
import csv
from fractions import Fraction
import math
from pathlib import Path
from itertools import product
P=Path(__file__).resolve().parent
D=P.parents[2]/'spectroflow_delta'
def read():
    groups=defaultdict(lambda:defaultdict(dict))
    with (D/'scores/external_observations.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['model'] not in ('S','Delta'):continue
            groups[r['species']][r['model']][(r['specimen_id'],r['wave'])]=tuple(int(r[k]) for k in ('tp','fp','n_ref','changed'))
    return groups
def main():
    parts=read();total=Fraction(0);fixed=Fraction(0)
    gains=[];species=[];maps=[];net=0
    for group in parts.values():
        d,s=group['Delta'],group['S'];assert d.keys()==s.keys()
        keys=sorted({i for (i,w),row in d.items() if row[-1]})
        def score(picks):
            waves=defaultdict(lambda:[0,0])
            for iw in d:
                i,w=iw
                tp,fp,n,_=s[iw] if i in picks else d[iw]
                waves[w][0]+=2*tp;waves[w][1]+=tp+fp+n
            return sum(Fraction(a,b) if b else Fraction(1) for a,b in waves.values())/len(waves)
        baseline=score(set());total+=baseline
        if not keys:continue
        local=[]
        for mask in range(1<<len(keys)):
            local.append(score({v for j,v in enumerate(keys) if mask&(1<<j)})-baseline)
        for j,id_ in enumerate(keys):
            g=sum(s[iw][0]-d[iw][0] for iw in d if iw[0]==id_)
            gains.append((g,len(maps),1<<j));net-=g
        maps.append(local)
    # The two added species have one fixed spectrum apiece. They change only the absolute F1 intercept.
    with (D/'scores/external_observations.csv').open(encoding='utf-8-sig',newline='') as f:
        repair=[r for r in csv.DictReader(f) if r['repaired']=='True' and r['model']=='Delta']
    assert len(repair)==2 and len(set(r['species'] for r in repair))==2
    for r in repair:
        assert r['changed']=='0'
        a,b,c=map(int,[r['tp'],r['fp'],r['n_ref']])
        fixed+=Fraction(2*a,a+b+c) if a+b+c else Fraction(1)
    assert net==-19 and len(gains)==113
    goals=[Fraction(303*120,1000)-total+fixed,Fraction(305*122,1000)-total]
    scale=math.lcm(*(x.denominator for row in maps for x in row),*(x.denominator for x in goals))
    values=[[int(x*scale) for x in row] for row in maps]
    need=[int(x*scale) for x in goals]
    gains.sort(reverse=True)
    prefix=[0]
    for x,g,k in gains:prefix.append(prefix[-1]+x)
    output=[]
    for target in (10,11):
        positive=main303=main305=both=0
        largest=None
        states=[0]*len(maps)
        def visit(start,left,tp,gain):
            nonlocal positive,main303,main305,both,largest
            if not left:
                assert tp>=1
                positive+=1
                main303+=gain>=need[0]
                main305+=gain>=need[1]
                both+=gain>=max(need)
                largest=gain if largest is None else max(largest,gain)
                return
            for u in range(start,len(gains)-left+1):
                if tp+prefix[u+left]-prefix[u]<=0:break
                dt,g,bit=gains[u]
                old=states[g]
                states[g]=old|bit
                visit(u+1,left-1,tp+dt,gain+values[g][old|bit]-values[g][old])
                states[g]=old
        visit(0,target,net,0)
        # A second derivation of the positive-gain count uses TP values alone.
        c={(0,net):1}
        for dt,_,_ in gains:
            b=dict(c)
            for (n,t),v in c.items():
                if n<target:b[n+1,t+dt]=b.get((n+1,t+dt),0)+v
            c=b
        assert positive==sum(v for (n,t),v in c.items() if n==target and t>0)
        assert all(t<=0 for n,t in c if n<10)
        assert bool(both)==(target==11)
        denominator=math.comb(len(gains),target)
        output.append(dict(starting_arm='Delta',changed_decisions=target,distinct_subsets=denominator,positive_net=positive,
            positive_and_main_303=main303,positive_and_main_305=main305,positive_and_both=both,
            fraction_all=both/denominator,fraction_given_positive=both/positive,
            best_303_given_positive=float((total-fixed+Fraction(largest,scale))/303),
            best_305_given_positive=float((total+Fraction(largest,scale))/305)))
    with (P/'difficulty.csv').open(encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['comparing_to']=='Delta' and r['cohort']=='both' and r['goal'] in ('positive_net_only','main')]
    assert len(rows)==2
    for r in rows:
        u=output[int(r['minimum_specimen_decision_changes'])-10]
        for n in (303,305):assert float(r[f'f1_{n}_max_at_minimal_count'])==u[f'best_{n}_given_positive']
    with (P/'rarity.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    print(output)
if __name__=='__main__':main()

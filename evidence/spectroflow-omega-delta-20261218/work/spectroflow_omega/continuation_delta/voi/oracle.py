"""Exact outcome-aware bounds on allocations for a fixed generator.

This script is intentionally unable to emit assignments or rank individual
specimens. It uses no model files, raw spectra, external data or training.
All optimisation states contain integer objective values, never backpointers.
Run with python -B -X utf8 oracle.py from any working directory.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from math import comb,lcm,ceil
import time,json,csv

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parents[2]/'spectroflow_delta'
CONDS=['mask10','mask25','snr20','snr10']
QUOTAS=[16,40,80]
M=88
N=160
GROUPS=4*M

def read(path):
    with (SRC/path).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))

def write(name,rows):
    with (ROOT/name).open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def data():
    assert (SRC/'locks/SEALED.json').is_file()
    r=read('scores/voi_views.csv')
    assert len(r)==640 and {x['condition'] for x in r}==set(CONDS)
    all_groups=[]
    for c in CONDS:
        group=defaultdict(list)
        for row in r:
            if row['condition']==c:
                assert int(row['initial_tp'])+int(row['gained'])-int(row['lost'])==int(row['restored_tp'])
                group[row['species']].append(row)
        assert len(group)==M and sum(map(len,group.values()))==N
        assert max(map(len,group.values()))==5
        keys=sorted((row['species'],row['specimen'],row['fold'],row['ref_count'])
                    for items in group.values() for row in items)
        assert len(set(x[1] for x in keys))==N
        if all_groups:assert keys==reference
        else:reference=keys
        all_groups.append([group[g] for g in sorted(group)])
    return all_groups

def event(group,mask):
    tp=fp=nr=0
    for row,b in zip(group,mask):
        tag='restored_' if b else 'initial_'
        tp+=int(row[tag+'tp']);fp+=int(row[tag+'fp']);nr+=int(row['ref_count'])
    return (F(2*tp,tp+fp+nr) if tp+fp+nr else F(1)),fp,tp

def evaluate(groups,quota,method):
    # Integrate full nonlinear species scores over all tied assignments.
    scores=[[float(row[method]) if method!='random' else 0. for row in g] for g in groups]
    edge=sorted([x for g in scores for x in g],reverse=True)[quota-1]
    vacancies=quota-sum(x>edge for g in scores for x in g)
    ties=sum(x==edge for g in scores for x in g)
    assert 0<vacancies<=ties
    if method=='triage':assert vacancies==ties
    den=comb(ties,vacancies)
    total=[F(0)]*3
    for group,ranks in zip(groups,scores):
        local=sum(x==edge for x in ranks)
        options=[(0,1) if x==edge else (int(x>edge),) for x in ranks]
        mass=0
        for mask in product(*options):
            r=sum(b for b,x in zip(mask,ranks) if x==edge)
            if not 0<=vacancies-r<=ties-local:continue
            ways=comb(ties-local,vacancies-r)
            mass+=ways
            total=[u+F(ways,den)*y for u,y in zip(total,event(group,mask))]
        assert mass==den
    total[0]/=len(groups)
    return total

def menus(groups):
    # The 25% factual set is needed only to count changes, never released here.
    ordered=sorted((float(row['triage']) for g in groups for row in g),reverse=True)
    assert ordered[39]>ordered[40]
    opts=[]
    for g in groups:
        chosen=[float(row['triage'])>=ordered[39] for row in g]
        choices=[]
        for mask in product((0,1),repeat=len(g)):
            score,fp,tp=event(g,mask)
            edits=sum(b and not old for b,old in zip(mask,chosen))
            choices.append((sum(mask),fp,edits,score))
        opts.append(choices)
    return opts

def integerize(raw,scale):
    out=[]
    for choices in raw:
        group=[]
        for k,fp,e,score in choices:
            assert scale%score.denominator==0
            group.append((k,fp,e,score.numerator*(scale//score.denominator)))
        out.append(group)
    return out

def update(out,key,lo,hi):
    pair=out.get(key)
    if pair is None:out[key]=(lo,hi)
    elif lo<pair[0] or hi>pair[1]:
        out[key]=(min(pair[0],lo),max(pair[1],hi))

def envelope(groups,quotas):
    # d[k][f] = extrema of summed species F1 at exactly k interventions and f FP.
    mx=max(quotas)
    d=[{} for _ in range(mx+1)]
    d[0][0]=(0,0)
    for group in groups:
        reduced={}
        for k,f,_,v in group:update(reduced,(k,f),v,v)
        nxt=[{} for _ in range(mx+1)]
        for n,cells in enumerate(d):
            if not cells:continue
            for (k,f),(lo,hi) in reduced.items():
                if n+k>mx:continue
                dest=nxt[n+k]
                for prev,(a,b) in cells.items():
                    update(dest,prev+f,a+lo,b+hi)
        d=nxt
    return {k:d[k] for k in quotas}

def combine(envelopes):
    d={0:(0,0)}
    for env in envelopes:
        nxt={}
        for p,(a,b) in d.items():
            for f,(l,h) in env.items():
                update(nxt,p+f,a+l,b+h)
        d=nxt
    return d

def bare_bounds(groups,quota):
    # Independent action-count DP, deliberately ignoring FP. Reverse order.
    bounds={0:(0,0)}
    for group in reversed(groups):
        nxt={}
        for k,_,_,v in reversed(group):
            for n,(a,b) in bounds.items():
                if n+k>quota:continue
                l,h=nxt.get(n+k,(a+v,b+v))
                nxt[n+k]=(min(l,a+v),max(h,b+v))
        bounds=nxt
    return bounds[quota]

def prune(front):
    # Exact dominance. For fixed count and edit distance a state with more FP
    # and no larger F1 cannot improve any maximum subject to an upper FP cap.
    kept={}
    best=-1
    for f in sorted(front):
        if front[f]>best:
            kept[f]=best=front[f]
    return kept

def edit_front(groups,quota,maxedit):
    d={(0,0):{0:0}}
    remaining=quota
    for choices in groups:
        # A future true positive count is irrelevant here. Future scores are
        # additive across species because each group's F1 was already pooled.
        available=max(k-e for k,_,e,_ in choices)
        remaining-=available
        nxt=defaultdict(dict)
        for (n,j),cells in d.items():
            for k,f,e,v in choices:
                n2=n+k;j2=j+e
                if n2>quota or j2>maxedit or quota-n2>remaining+maxedit-j2:continue
                dest=nxt[n2,j2]
                for fp,prev in cells.items():
                    ix=fp+f;value=prev+v
                    if value>dest.get(ix,-1):dest[ix]=value
        d={key:prune(v) for key,v in nxt.items()}
    assert remaining==0
    return {j:v for (n,j),v in d.items() if n==quota}

def merge_edits(fronts,mx):
    d={0:{0:0}}
    for bank in fronts:
        nxt=defaultdict(dict)
        for n,cells in d.items():
            for k,extra in bank.items():
                if n+k>mx:continue
                dest=nxt[n+k]
                for a,v in cells.items():
                    for b,w in extra.items():
                        if v+w>dest.get(a+b,-1):dest[a+b]=v+w
        d={key:prune(v) for key,v in nxt.items()}
    return d

def check_small():
    # Exhaustive brute-force comparison including a species with empty reference.
    tiny=[[dict(initial_tp=0,initial_fp=0,restored_tp=0,restored_fp=1,ref_count=0)],
          [dict(initial_tp=0,initial_fp=1,restored_tp=1,restored_fp=0,ref_count=2),
           dict(initial_tp=1,initial_fp=3,restored_tp=0,restored_fp=2,ref_count=1)],
          [dict(initial_tp=1,initial_fp=1,restored_tp=0,restored_fp=0,ref_count=1),
           dict(initial_tp=0,initial_fp=2,restored_tp=1,restored_fp=0,ref_count=1)]]
    start=[(1,),(1,0),(0,0)]
    for row,priority in zip((item for g in tiny for item in g),[2,1,1,1,0]):
        row['fixed']=priority
    for method in ['fixed','random']:
        exhaustive=[]
        for mask in product((0,1),repeat=5):
            if sum(mask)!=2 or (method=='fixed' and (not mask[0] or mask[-1])):continue
            outcomes=[event(g,bits) for g,bits in zip(tiny,[mask[:1],mask[1:3],mask[3:]])]
            totals=[sum(x) for x in zip(*outcomes)]
            totals[0]/=3
            exhaustive.append(totals)
        assert evaluate(tiny,2,method)==[F(sum(x),len(x)) for x in zip(*exhaustive)]
    choices=[]
    for g,before in zip(tiny,start):
        one=[]
        for bits in product((0,1),repeat=len(g)):
            f1,fp,_=event(g,bits)
            one.append((sum(bits),fp,sum(b and not cur for b,cur in zip(bits,before)),f1))
        choices.append(one)
    scale=lcm(*(t[3].denominator for u in choices for t in u))
    a=integerize(choices,scale)
    exact=defaultdict(list)
    for row in product(*a):
        k,f,e,s=map(sum,zip(*row))
        if k==2:exact[e,f].append(s)
    env=envelope(a,[2])[2]
    assert set(env)=={f for e,f in exact}
    for f,(l,h) in env.items():
        all_values=[z for (e,j),x in exact.items() if j==f for z in x]
        assert (l,h)==(min(all_values),max(all_values))
    for limit in [0,1,2,3]:
        fronts=merge_edits([edit_front(a,2,limit)]*2,limit)
        joint=defaultdict(list)
        for (e,f),vs in exact.items():
            for (q,j),ws in exact.items():
                if e+q<=limit:joint[e+q,f+j].extend(v+w for v in vs for w in ws)
        for e,cells in fronts.items():
            for cap in range(21):
                assert max((v for f,v in cells.items() if f<=cap),default=-1)==max(
                    (max(x) for (a0,f),x in joint.items() if a0==e and f<=cap),default=-1)

def solve():
    start=time.perf_counter()
    check_small()
    panel=data()
    raw=[menus(groups) for groups in panel]
    scale=lcm(*(t[3].denominator for menu in raw for g in menu for t in g))
    den=scale*GROUPS
    sets=[integerize(menu,scale) for menu in raw]
    report=read('tables/voi.csv')
    archived={(int(row['budget_pct']),row['method']):row for row in report
              if row['mode']=='global' and row['condition']=='four'}
    comparisons=[];detail=[];endpoints=[];max_error=0.
    bounds=[envelope(a,QUOTAS) for a in sets]
    print('Per-condition frontiers ready',round(time.perf_counter()-start,3),flush=True)
    for k in QUOTAS:
        pct=k*100//N
        est={}
        for method in ['random','triage','distance','few']:
            per=[evaluate(groups,k,method) for groups in panel]
            u,f,t=map(sum,zip(*per))
            u/=4
            est[method]=u,f,t
            old=archived[pct,method]
            errors=[abs(float(z)-float(old[key])) for z,key in zip(est[method],['f1','total_fp','total_tp'])]
            max_error=max(max_error,*errors);assert max(errors)<1e-9
            comparisons.append(dict(budget=pct,method=method,whole_panel_f1=float(u),total_fp=float(f),total_tp=float(t),
                                    exact_f1=str(u),exact_fp=str(f),exact_tp=str(t)))
        env=combine([part[k] for part in bounds])
        lower,upper=min(a for a,b in env.values()),max(b for a,b in env.values())
        assert (lower,upper)==tuple(map(sum,zip(*(bare_bounds(a,k) for a in sets))))
        costs=[]
        baseline=0
        for group in panel:
            rows=[q for g in group for q in g]
            diffs=sorted(int(row['restored_fp'])-int(row['initial_fp']) for row in rows)
            baseline+=sum(int(row['initial_fp']) for row in rows)
            costs.append((sum(diffs[:k]),sum(diffs[-k:])))
        assert (min(env),max(env))==tuple(baseline+x for x in map(sum,zip(*costs)))
        ru,rf,_=est['random']
        au,af,_=est['triage']
        cap=ceil(rf)-1
        assert af in env and env[af][0]<=au*den<=env[af][1]
        valid={f:p for f,p in env.items() if f<=cap}
        low=min(a for a,b in valid.values());high=max(b for a,b in valid.values())
        lo_fp=min(f for f,(a,b) in valid.items() if a==low)
        hi_fp=min(f for f,(a,b) in valid.items() if b==high)
        p0=F(upper,den);pc=F(high,den)
        main=max(F('0.198'),ru+F('.016'))
        stretch=max(F('0.203'),ru+F('.016'))
        if k==40:assert main>max(est['distance'][0],est['few'][0])
        for f,(a,b) in sorted(env.items()):
            detail.append(dict(budget=pct,quota_each=k,total_fp=f,strictly_below_random=int(f<=cap),
                               macro_f1_min=float(F(a,den)),macro_f1_max=float(F(b,den)),
                               min_numerator=a,max_numerator=b,common_denominator=den))
        endpoints.append(dict(budget=pct,quota_each=k,total_actions=k*4,actual_f1=float(au),random_f1=float(ru),
                actual_fp=int(af),random_fp=float(rf),strict_fp_cap=cap,min_possible_fp=min(env),max_possible_fp=max(env),
                unconstrained_min_f1=float(F(lower,den)),unconstrained_max_f1=float(p0),
                min_fp_at_unconstrained_max=min(f for f,(a,b) in env.items() if b==upper),
                constrained_min_f1=float(F(low,den)),constrained_max_f1=float(pc),
                min_fp_at_constrained_min=lo_fp,min_fp_at_constrained_max=hi_fp,
                delta_vs_random_at_constrained_max=float(pc-ru),delta_vs_actual_at_constrained_max=float(pc-au),
                exact_constrained_max=str(pc),exact_constrained_min=str(F(low,den)),
                required_f1=float(main) if k==40 else '',stretch_f1=float(stretch) if k==40 else '',
                min_fp_passing_points=min((f for f,(a,b) in valid.items() if b>=main*den),default='') if k==40 else ''))
        if k==40:primary=(cap,main,stretch,au,af,ru,rf,high)
    write('frontier.csv',detail);write('summary.csv',endpoints);write('controls.csv',comparisons)
    print('Exact quota frontiers',endpoints,flush=True)
    cap,main,stretch,au,af,ru,rf,high=primary
    for limit in [12,24,48,80,160]:
        frontier=merge_edits([edit_front(menu,40,limit) for menu in sets],limit)
        assert frontier[0]=={int(af):int(au*den)}
        assert max(b for g in frontier.values() for b in g.values())<=max(x['max_numerator'] for x in detail if x['budget']==25)
        values=[]
        for e,cells in sorted(frontier.items()):
            eligible=[s for f,s in cells.items() if f<=cap]
            best=max(eligible,default=None)
            row=dict(replaced_slots=e,changed_binary_decisions=2*e,minimum_fp=min(cells),
                     maximum_f1=float(F(max(cells.values()),den)),
                     constrained_maximum_f1=float(F(best,den)) if eligible else '',
                     smallest_fp_at_constrained_max=min((f for f,s in cells.items() if s==best and f<=cap),default=''),
                     smallest_fp_passing_main_f1=min((f for f,s in cells.items() if s>=main*den),default=''),
                     smallest_fp_passing_stretch_f1=min((f for f,s in cells.items() if s>=stretch*den),default=''),
                     constrained_max_numerator=best if eligible else '',common_denominator=den,
                     net_fp_pass=int(bool(eligible)),f1_pass=int(max(cells.values())>=main*den),
                     both_pass=int(bool(eligible) and best>=main*den),stretch_both_pass=int(bool(eligible) and best>=stretch*den))
            values.append(row)
        if any(z['stretch_both_pass'] for z in values) or limit==160:break
    assert len(values)==limit+1
    counts={k:min((r['replaced_slots'] for r in values if r[k]),default=None)
            for k in ('net_fp_pass','f1_pass','both_pass','stretch_both_pass')}
    if high>=main*den:assert counts['both_pass'] is not None
    write('edits.csv',values)
    cert=dict(scope='Outcome-informed finite-panel bounds only. No actionable ranks, assignments or species decisions.',
        exact='Python arbitrary-precision integer extrema. Denominator is 4 * 88 * lcm of reduced local denominators.',
        common_denominator=den,species_per_condition=M,specimens_per_condition=N,conditions=CONDS,
        random_fp_exact=str(rf),main_threshold_exact=str(main),strict_fp_cap=cap,
        minimum_replacements=counts,edit_search_complete_through=limit,
        checks=['Exhaustive synthetic grouped comparison with two queues, ties and an empty reference',
                'Independent reverse-order quota DP gives identical unrestricted F1 extrema',
                'Sorting individual cost changes gives identical integer FP extrema',
                'Actual 25% priority matching and F1 are exactly the zero-replacement state',
                'Random and three frozen controls match all twelve published budget rows for F1, TP and FP'],
        maximum_archive_error=max_error,seconds=time.perf_counter()-start)
    (ROOT/'verify.json').write_text(json.dumps(cert,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('Certificate',counts,cert['seconds'],flush=True)

if __name__=='__main__':solve()

"""§15 one-pass validation-only finite search. No supervised action enters inference."""
import os
for _k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_k]='1'
import sys, csv, json, time, itertools
import numpy as np
from collections import defaultdict
from roles import R,T,C,K,base,load
from render import AX, check, kernels, peaks, score, protected
from physpec_bridge.geometry import segment_indices

SHIFTS=(0,-4,4,-8,8,-12,12)
HEIGHTS=(.12,.18,.26)
COEFF=(1.,.80,1.25)
STEPS=('C0','C1','C2g','C2','C3','C4strict','C4near')
def write(path, records):
    with path.open('w',encoding='utf8',newline='') as fd:
        w=csv.DictWriter(fd, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def grid(m,n,g,old):
    pre='g_' if g else ''
    ids=np.flatnonzero(m[pre+'valid'][n])
    shifts=(0,) if g else SHIFTS
    j=np.repeat(ids,len(shifts))
    d=np.tile(shifts,len(ids))
    c=m[pre+'mu'][n,j].astype(float)+d
    w=m[pre+'w'][n,j].astype(float)
    v=kernels(c,w)
    good=(v.max(axis=1)>0)&(abs(c[:,None]-old[None,:])>1).all(1)
    h=np.unique(np.minimum(HEIGHTS,float(m['hmax'][n])*.995))
    valid=np.flatnonzero(good)
    u=np.repeat(valid,len(h))
    ht=np.tile(h,len(valid))
    area=ht/v[u].max(axis=1)
    lines=v[u]*area[:,None]
    param=list(zip(map(int,j[u]),map(int,d[u]),c[u],w[u],ht,area))
    return lines,param

class State:
    __slots__=('y','tp','fp','keep','hits','actions','rmse')
    def __init__(self,tr,y,ref=None,actions=()):
        self.y=y; self.actions=actions
        met,h,_=tr.evaluate(y,details=True)
        self.hits=dict(h);self.tp=len(h); self.fp=int(met[1]);self.rmse=met[2]**.5
        self.keep=self.tp if ref is None else len(self.hits.keys()&ref.hits.keys())
    def rank(self):
        return (-self.tp,self.fp,-self.keep,len(self.actions),self.rmse)

def select_beam(states,zero):
    keep=[zero];seen={(tuple(zero.hits),zero.fp)}
    for s in sorted(states,key=State.rank):
        key=(tuple(s.hits),s.fp)
        if key in seen:continue
        keep.append(s);seen.add(key)
        if len(keep)==4:break
    return keep

def solve(z,m,n):
    i=int(z['i'][n]);k=int(z['idx'][n]);y=z['anchor'][n].astype(float)
    old=peaks(y)
    g=grid(m,n,True,AX[old]);e=grid(m,n,False,AX[old])
    real=np.where(z['support'][n,k],np.maximum(z['sig'][n,k]-z['fill'][n,k],0.),0.)
    trials=[y+(a-1.)*real for a in COEFF]
    tr=base.truth(i)
    targets={int(AX[p]):(j,int(p)) for j,(_,_,arr) in enumerate(tr.sections) for p in arr}
    original=[State(tr,t) for t in z['ys'][n]]
    zero=original[k]
    assert np.array_equal(zero.y,y)
    U=set().union(*(x.hits for x in original))
    weak=set()
    for l,r,_ in tr.sections:
        inds,props=segment_indices(y[l:r],1e-9)
        local=AX[l+inds[props['prominences']<.10]]
        weak.update(t for t in targets if (abs(t-local)<=8).any() and l<=targets[t][1]<r)
    reach={s:set(zero.hits) for s in STEPS}
    choices={'C0':zero}
    counts=defaultdict(int)
    c1=[zero]
    for j,a in enumerate(COEFF[1:],1):
        s=State(tr,trials[j],zero,(a,));c1.append(s);reach['C1'].update(s.hits)
    choices['C1']=min(c1,key=State.rank)
    beam=[]
    for group,(lines,par) in [('C2g',g),('C2',e)]:
        best={group:zero,'C3':zero}
        for q,line in enumerate(lines):
            stage=group if par[q][1]==0 else 'C3'
            counts[stage+'_tried']+=1
            trial=y+line
            if not protected(old,trial):
                counts[stage+'_veto']+=1
                continue
            s=State(tr,trial,zero,(q,))
            reach[stage].update(s.hits)
            if s.rank()<best[stage].rank():best[stage]=s
            if group=='C2':
                reach['C3'].update(s.hits)
                if s.rank()<best['C3'].rank():best['C3']=s
                if s.tp>zero.tp or s.fp<zero.fp:beam.append(s)
        choices[group]=best[group]
        if group=='C2':choices['C3']=best['C3']
    lines,par=e
    beam=select_beam(beam,zero)
    # Only shrink combination enumeration, never the underlying candidate library.
    centers=np.array([x[2] for x in par])
    for depth in (2,3):
        batch=[]
        for cur in beam:
            missing=list(targets.keys()-cur.hits.keys())
            if not missing or len(cur.actions)!=depth-1:continue
            used={par[q][0] for q in cur.actions}
            near=(abs(centers[:,None]-missing)<=12).any(1)
            for q in np.flatnonzero(near):
                if par[q][0] in used:continue
                # Strict decreasing existential scores can realize this order.
                counts['C4_tried']+=1
                trial=cur.y+lines[q]
                if not protected(old,trial):
                    counts['C4_veto']+=1
                    continue
                s=State(tr,trial,zero,cur.actions+(int(q),))
                if s.tp>cur.tp or s.fp<cur.fp:batch.append(s)
        beam=select_beam(beam+batch,zero)
    return dict(beam=beam,choices=choices,reach=reach,weak=weak,U=U,original=original,
                targets=targets,counts=counts,g=g[1],e=e[1],old=len(old))

def group_choices(indices,views):
    """Pareto over integer TP/FP/retention for specimens of one species/view."""
    states={(0,0,0):()}
    denom=sum(len(views[j]['targets']) for j in indices)
    for j in indices:
        nex={}
        for (tp,fp,kp),seq in states.items():
            for h,s in enumerate(views[j]['beam']):
                nex.setdefault((tp+s.tp,fp+s.fp,kp+s.keep),seq+(h,))
        states=nex
    out=[]
    for (tp,fp,kp),seq in states.items():
        f1=2*tp/(tp+fp+denom) if tp+fp+denom else 1.
        out.append((f1,tp,kp,fp,seq))
    return out

def allocate(z,views,slack):
    """Multiple-choice budget DP; integer FP ticks preserve exact species weights."""
    import math
    groups=defaultdict(list)
    for n,(a,b) in enumerate(zip(z['species'],z['c'])):
        if b:groups[(a,int(b))].append(n)
    assert len(groups)==88
    scale=math.lcm(*map(len,groups.values()))
    fp0=sum(sum(views[n]['choices']['C0'].fp for n in ids)*(scale//len(ids)) for ids in groups.values())
    cap=fp0+int(slack*len(groups)*scale+1e-9)
    states={0:(0.,0,0,())}
    for ids in groups.values():
        options=group_choices(ids,views)
        nex={}
        for cost,prev in states.items():
            for f1,tp,keep,fp,seq in options:
                val=cost+fp*(scale//len(ids))
                if val>cap:continue
                new=(prev[0]+f1,prev[1]+tp,prev[2]+keep,prev[3]+(seq,))
                if val not in nex or new[:3]>nex[val][:3]:nex[val]=new
        states=nex
    winner=max(states,key=lambda v:(*states[v][:3],-v))
    selected=np.zeros(len(views),int)
    for ids,seq in zip(groups.values(),states[winner][3]):selected[ids]=seq
    # Clean is reported separately, outside the four-condition decision.
    for n in np.flatnonzero(z['c']==0):
        selected[n]=min(range(len(views[n]['beam'])),key=lambda v:views[n]['beam'][v].rank())
    return selected
def summary(z,views,step):
    rows=[v['choices'][step] for v in views]
    spe=z['species'];i=np.flatnonzero(z['c']!=0)
    groups=defaultdict(list)
    for j in i:groups[(spe[j],z['c'][j])].append(j)
    by=defaultdict(list);fps=[];rms=[]
    for (sp,c),ids in groups.items():
        tp=sum(rows[j].tp for j in ids);fp=sum(rows[j].fp for j in ids)
        nt=sum(len(views[j]['targets']) for j in ids)
        by[sp].append(2*tp/(tp+fp+nt) if tp+fp+nt else 1.)
        fps.append(fp/len(ids));rms.append(np.mean([rows[j].rmse for j in ids]))
    means={k:np.mean(v) for k,v in by.items()}
    keep=sum(rows[j].keep for j in i);tp=sum(rows[j].tp for j in i);fp=sum(rows[j].fp for j in i)
    return dict(macro_f1=np.mean(list(means.values())),macro_fp=np.mean(fps),rmse=np.mean(rms),
                tp=tp,fp=fp,keep=keep,gained=tp-keep,
                outside3=sum(len(rows[j].hits.keys()-views[j]['U']) for j in i),
                n_truth=sum(len(views[j]['targets']) for j in i),
                union_reached=sum(len(views[j]['reach'][step]) for j in i),
                n_views=len(i),species=len(by)),means

def run(f):
    if (K/f'gate{f}.json').exists():
        return json.loads((K/f'gate{f}.json').read_text())['rows']
    t=time.perf_counter()
    key=f'val{f}';z=load(key)
    with np.load(C/f'{key}_m1.npz',allow_pickle=False) as a:
        for name in ('i','c','scope','stream'):assert np.array_equal(a['_'+name],z[name])
        m={k:a[k] for k in 'valid mu w g_valid g_mu g_w hmax'.split()}
    checks=check();views=[]
    for n in range(len(z['i'])):
        views.append(solve(z,m,n))
        if (n+1)%40==0:print(f,n+1,round(time.perf_counter()-t,2),flush=True)
    strict=allocate(z,views,0.);near=allocate(z,views,.05)
    for n,v in enumerate(views):
        for step,idx in [('C4strict',strict),('C4near',near)]:
            v['choices'][step]=v['beam'][idx[n]]
            v['reach'][step]=v['choices'][step].hits
    rows=[];verdict={}
    for s in STEPS:
        rec,by=summary(z,views,s)
        if s=='C0':a,zero=rec,by
        rec.update(delta_f1=rec['macro_f1']-a['macro_f1'],net_tp=rec['tp']-a['tp'],
            net_fp=rec['fp']-a['fp'],delta_fp=rec['macro_fp']-a['macro_fp'],
            lost=a['tp']-rec['keep'],retention=rec['keep']/a['tp'] if a['tp'] else None,
            benefit_species=sum(int(by[k]>zero[k]+1e-12) for k in by))
        budget=0 if s=='C4strict' else .05
        passed=bool(rec['delta_f1']>=.015 and rec['net_tp']>=10 and rec['benefit_species']>=5
                    and (rec['retention']>=.95 if a['tp'] else not rec['lost']) and rec['delta_fp']<=budget+1e-12)
        rows.append(dict(fold=f,point='fp130',role='val',step=s,passed=passed if s.startswith('C4') else None,**rec))
        if s.startswith('C4'):
            verdict[s[2:]]=dict(passed=passed,**rec)
    terms=[];acts=[];identity=[]
    for n,v in enumerate(views):
        meta=dict(fold=f,point='fp130',row=n,i=z['i'][n],sample_id=z['ids'][n],species=z['species'][n],
                  c=z['c'][n],condition=base.COND[z['c'][n]],idx=z['idx'][n])
        a=v['choices']['C0'];ni=v['choices']['C4near']
        for step,s in v['choices'].items():
            terms.append(dict(**meta,step=step,tp=s.tp,fp=s.fp,fn=len(v['targets'])-s.tp,rmse=s.rmse,
                keep=s.keep,gained=s.tp-s.keep,lost=a.tp-s.keep,net_fp=s.fp-a.fp,
                outside3=len(s.hits.keys()-v['U']),n_actions=len(s.actions),n_old=v['old'],
                n_query=m['valid'][n].sum(),n_global=m['g_valid'][n].sum(),
                **{k+'_'+d:v['counts'][k+'_'+d] for k in ('C2g','C2','C3','C4') for d in ('tried','veto')}))
            for pos,q in enumerate(s.actions):
                if step=='C1':params=[None]*6
                else:params=v['g' if step=='C2g' else 'e'][q]
                acts.append(dict(**meta,step=step,position=pos,coef=q if step=='C1' else None,
                    **dict(zip(('family','shift','mu','width','height','area'),params))))
        for t,(seg,p) in v['targets'].items():
            hit=t in ni.hits;old=t in a.hits
            identity.append(dict(**meta,segment=seg,index=p,nu=t,
                **{k:o.hits.get(t) for k,o in zip(('D','R1','R2'),v['original'])},
                **{k:o.hits.get(t) for k,o in v['choices'].items()},
                **{'reachable_'+k:int(t in o) for k,o in v['reach'].items()},
                old_weak=int(not old and t in v['weak'] and t in v['reach']['C1']),
                extra_donor=int(t in v['reach']['C2'] and t not in v['reach']['C2g']),
                shift_needed=int(t in v['reach']['C3'] and t not in v['reach']['C2']),
                rendered_hit=int(hit),lost_anchor=int(old and not hit),gained=int(hit and not old),
                new_support=int(hit and t not in v['U']),fp_cost=ni.fp-a.fp,
                unrecovered=int(not hit and t not in v['reach']['C3'])))
    write(T/f'precheck_views{f}.csv',terms);write(T/f'precheck_peaks{f}.csv',identity)
    if acts:write(T/f'precheck_actions{f}.csv',acts)
    write(T/f'precheck_steps{f}.csv',rows)
    base.write(C/f'precheck{f}.npz',i=z['i'],c=z['c'],strict_index=strict,near_index=near,
               **{s:np.stack([v['choices'][s].y for v in views]) for s in STEPS})
    verdict.update(fold=f,passed=verdict['near']['passed'],rows=rows,elapsed_s=time.perf_counter()-t,check=checks)
    base.js(K/f'gate{f}.json',verdict)
    print(f,verdict['near'],flush=True)
    return rows

def source_table():
    out=[]
    for f in range(4):
        with (T/f'precheck_peaks{f}.csv').open(encoding='utf8') as fd:
            p=[a for a in csv.DictReader(fd) if int(a['c'])]
        with (T/f'precheck_views{f}.csv').open(encoding='utf8') as fd:
            v=[a for a in csv.DictReader(fd) if int(a['c']) and a['step']=='C4near']
        out.append(dict(fold=f,reference_peak_views=len(p),
            **{k:sum(int(a[k]) for a in p) for k in ('old_weak','extra_donor','shift_needed','new_support','unrecovered')},
            displaced_by_local=sum(int(a['reachable_C2g']) and not int(a['reachable_C2']) for a in p),
            **{k+'_'+s:sum(int(a[k+'_'+s]) for a in v) for k in ('C2g','C2','C3','C4') for s in ('tried','veto')}))
    write(T/'precheck_sources.csv',out)

if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=2) as pool:
            records=list(itertools.chain.from_iterable(pool.map(run,range(4))))
        write(T/'precheck.csv',records)
        source_table()

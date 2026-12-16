"""Stage B. Fit gates and refiners, honest inner success calibration and selection.
No current query references in shortlist, render, apply or predict. Holdout
scoring only in audit(). No external references or external scoring here.
"""
from pathlib import Path
import sys, itertools, csv, time, json, math
S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/'src/frozen'))
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
import driver,flow,decide
from frozen_geometry import RAMAN as AX,segment_indices,Truth
import render
BANK=S/'models/bshared'
RESULT=S/'results/g3'
ARMS=['template','half','full','reg','cfm','ot']
NET=['cfm','ot']
POLICIES=['utility','balanced']
CUTS=[.1,.15,.2,.25,.3,.4,.5,.6,.8]
def _read(p,keys=None):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in keys or z.files}
def _save(p,**d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**d);tmp.replace(p)
def _json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(x,indent=2,default=lambda v:v.item()),encoding='utf-8');tmp.replace(p)
def _csv(p,d,keys=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,keys or list(d[0]))
        w.writeheader();w.writerows(d)
def _load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def _cat(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
def _readref(ids):
    # Only called by train-side calibration/selection or explicit audit.
    from supervise import reference
    return reference(ids)
def _refit(groups,move,device):
    groups=sorted(groups)
    d=BANK/('t'+''.join(map(str,groups))+f'_m{move}')
    path=d.with_suffix('.pt'); meta=d.with_suffix('.json')
    if path.exists() and meta.exists():return path
    if len(groups)==1:
        names=[f't{groups[0]}_half{q}' for q in range(2)]
    else:
        names=[driver.scope(set(groups)-{q},q)+('_oof' if len(groups)==4 else '') for q in groups]
    tr=driver.data(names,move,True,True)
    assert len(np.unique(tr['species']))==22*len(groups)
    summary=flow.fit(tr,2026,path,device)
    _json(meta,dict(groups=groups,move=move,train=names,**summary))
    print('B_TRAIN',d.name,summary,flush=True)
    return path

def _peaks(y):
    return set(segment_indices(y,.10)[0])
def _line(b,mu,h,w):
    k=render.kernels(mu,w)
    return (b+np.asarray(h)[...,None]*k/k.max(-1,keepdims=True).clip(1.e-16)).astype('f')
def _original(d,act):
    y=[]
    for j,a in enumerate(act):
        h,l=divmod(int(a),25)
        b=d['bases'][j,h]
        y.append(_line(b,d['nu'][j,h,l-1],d['height'][j,h,l-1],d['width'][j,l-1]) if l else b)
    return np.stack(y)
def _weak(d,j,det):
    vals=[];wt=[]
    for k in (6,7,4):
        peaks,a=find_peaks(d['bases'][j,k],prominence=0)
        ds=AX[peaks]-det
        p=a['prominences']
        eligible=np.where((abs(ds)<=8)&(p>0)&(p<.1))[0]
        if len(eligible):
            l=eligible[p[eligible].argmax()];vals.append(ds[l]);wt.append(p[l])
    return np.average(vals,weights=wt) if wt else 0.
def _render(d,jhl,arm,raw,old):
    j,h,l=jhl.T
    m=d['nu'][j,h,l]
    accepted=np.zeros(raw.shape[:2],bool)
    center=np.zeros(raw.shape[:2],'f')
    chosen=np.full(len(j),-1,'i2')
    # Batched float64 rendering, float32 final spectra. All legality checks
    # are on the full resulting spectrum, not on the residual component.
    values=np.zeros((len(j),625),'f')
    for start in range(0,len(j),48):
        t=slice(start,start+48)
        b=d['bases'][j[t],h[t]]
        mu=m[t,None]+raw[t,:,0]
        a=_line(b[:,None,:],mu,raw[t,:,1],raw[t,:,2])
        for row,x in enumerate(a):
            r=start+row
            before=old[(j[r],h[r])]
            values[r]=b[row]
            for k,y in enumerate(x):
                if not 180<=mu[row,k]<=1428:continue
                after=_peaks(y)
                if len(after)!=len(before)+1 or not before<after:continue
                nu=AX[next(iter(after-before))]
                if abs(nu-mu[row,k])>8:continue
                accepted[r,k]=True;center[r,k]=nu
            choices=np.flatnonzero(accepted[r])
            if not len(choices):continue
            if len(choices)==1:a0=choices[0]
            else:
                # Medoid in full spectrum space; shared anchor cancels.
                p=x[choices]
                take=p.max(0)!=p.min(0)
                a0=choices[cdist(p[:,take],p[:,take],metric='cityblock').sum(1).argmin()] if take.any() else choices[0]
            chosen[r]=a0;values[r]=x[a0]
    return dict(raw=raw,accept=accepted,centre=center,chosen=chosen,y=values)

def _arms(d,ids,model,device,arms=None):
    arms=arms or ARMS
    j,h,l=ids.T
    raw=flow.sample(model,d,ids,device) if any(k in arms for k in ('reg','cfm','ot')) else {}
    height=d['height'][j,h,l];width=d['width'][j,l]
    template=np.stack((np.zeros_like(height),height,width),-1)[:,None]
    raw['template']=template
    if 'full' in arms or 'half' in arms:
        shift=np.array([_weak(d,u,d['detected'][u,v,a]) for u,v,a in ids])
        for key,r in [('half',.5),('full',1.)]:
            raw[key]=template.copy()
            raw[key][:,0,0]=r*shift
    old={(a,b):_peaks(d['bases'][a,b]) for a,b in set(zip(j,h))}
    return {key:_render(d,ids,key,raw[key],old) for key in arms}
def _shortlist(d,gate,act=None,prob=None):
    # The A parent is held fixed when publishing. Calibration uses a separate
    # prespecified Q1-parent shortlist independent of A's internal fit.
    items=[];membership=[]
    for j in range(len(gate)):
        h=0 if act is None else int(act[j]//25)
        valid=np.flatnonzero(d['legal'][j,h,1:])
        if not len(valid):continue
        p,r=gate[j,h,:,:2].T
        # utility ranking uses the joint mass of direct or repairable success
        # with a discount for latent (not yet generated) gains.
        p0=np.zeros(24) if prob is None else prob[j,h,1:]/max(1.e-20,prob[j,h,1:].sum())
        u=p+.5*r+.02*p0
        alt=d['family'][j,h,:,5]/(1+d['family'][j,h,:,4])
        def order(score):return list(valid[np.argsort(-score[valid],kind='stable')])
        first=order(u)[:8]
        second=[]
        for score,limit in [(p,4),(r,3),(alt+.01*u,1),(u,8)]:
            second.extend([k for k in order(score) if k not in second][:min(limit,8-len(second))])
        for k in sorted(set(first+second)):
            items.append((j,h,k));membership.append((k in first,k in second))
    return np.array(items,int).reshape(-1,3),np.array(membership,bool).reshape(-1,2)
def _score(d,ids,outs,refs,cal_only=False):
    j,h,l=ids.T
    before={}
    for a,b in set(zip(j,h)):
        tr=refs[d['i'][a]]
        (tp,fp,_),pairs,_=tr.evaluate(d['bases'][a,b],True)
        hits=set(dict(pairs))
        targets=np.array([r for _,_,t in tr.sections for r in AX[t] if r not in hits])
        before[a,b]=hits,fp,targets
    counts=np.empty((len(j),len(ARMS),2),'i2')
    success=np.zeros((len(j),len(ARMS)),'b')
    target=np.full(len(j),np.nan,'f')
    supported=np.zeros(len(j),bool)
    for m,(a,b,k) in enumerate(ids):
        tr=refs[d['i'][a]]
        old,of,targets=before[a,b];mu=d['nu'][a,b,k]
        supported[m]=tr.mask[int(round((mu-180)/2))]
        if len(targets):
            nearest=targets[abs(targets-mu).argmin()]
            if abs(nearest-mu)<=24:target[m]=nearest
        for u,arm in enumerate(ARMS):
            z=outs[arm]
            (tp,fp,_),pairs,_=tr.evaluate(z['y'][m],True)
            counts[m,u]=tp,fp
            success[m,u]=int(z['chosen'][m]>=0 and old<set(dict(pairs)) and fp<=of)
    return dict(counts=counts,success=success,target=target,supported=supported)

def _predictors(d,ids,gate,outs):
    j,h,l=ids.T
    p,r=gate[j,h,l,:2].T
    nu=d['nu'][j,h,l]
    allx=[]
    for arm in ARMS:
        a=outs[arm]
        slot=np.maximum(0,a['chosen'])
        z=a['raw'][np.arange(len(slot)),slot]
        x=np.stack([logit(p.clip(.0001,.9999)),logit(r.clip(.0001,.9999)),
             d['context'][j,0],d['family'][j,h,l,6]*10.,np.abs(z[:,0])/8.,
             a['accept'].mean(1),a['raw'][:,:,0].std(1)/8.],1)
        allx.append(x)
    return np.stack(allx,1)

def _intervals(d,ids,outs):
    j,h,l=ids.T
    mu=d['nu'][j,h,l]
    raw=np.empty((len(j),2,2,2,2),'f')
    for m,key in enumerate(NET):
        a=outs[key]
        x=a['raw'][:,:,0]+mu[:,None]
        for u,w in enumerate((.50,.80)):
            qs=[.5-w/2,.5+w/2]
            raw[:,m,0,u]=np.quantile(x,qs,axis=1).T
            ok=a['accept'].any(1)
            clean=np.where(a['accept'],x,np.nan)
            raw[:,m,1,u]=np.nan
            if ok.any():raw[ok,m,1,u]=np.nanquantile(clean[ok],qs,axis=1).T
    return raw

def _caldata(groups,q,move,device):
    # An additional cross-fit within the fitting species. In the smallest
    # scope the generator is itself trained on 11/11 crossed proposals.
    others=set(groups)-{q}
    key=driver.scope(others,q)+('_oof' if len(groups)==4 else '')
    dest=BANK/f'cal_{key}_m{move}.npz'
    if dest.exists():return _read(dest)
    model=_refit(others,move,device)
    d=driver.data([key],move,False,True)
    gate=flow.predict(model,d,device)
    ids,_=_shortlist(d,gate)
    outs=_arms(d,ids,model,device)
    features=_predictors(d,ids,gate,outs)
    ranges=_intervals(d,ids,outs)
    refs=_readref(d['i'])
    a=_score(d,ids,outs,refs)
    j,h,l=ids.T
    with np.load(S/'labels'/key/f'a{move}.npz') as archive:
        rescue=archive['repair'][j,h,l+1]
    take=(rescue>=0)&a['supported']
    payload=dict(features=features[take],interval=ranges[take],target=a['target'][take],
                 labels=a['success'][take],gate=gate[j,h,l][take],rescue=rescue[take],
                 specimen=d['i'][j[take]],legal=np.stack([outs[k]['chosen']>=0 for k in ARMS],1)[take])
    _save(dest,**payload)
    print('B_CROSSFIT',key,len(ids),flush=True)
    return payload

def _fitprob(x,y):
    # Platt-style ridge logistic calibration. No class reweighting.
    x=np.column_stack([np.ones(len(x)),x])
    def objective(b):
        t=(x*b).sum(1)
        loss=np.logaddexp(0,t).sum()-(y*t).sum()+2*(b[1:]**2).sum()+.01*b[0]**2
        grad=(x*(expit(t)-y)[:,None]).sum(0)+b*np.r_[.02,np.full(len(b)-1,4.)]
        return loss,grad
    return minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B').x
def _proba(b,x):
    return expit((x*np.asarray(b)[1:]).sum(1)+b[0])
def _calibrate(groups,move,device):
    a=_cat([_caldata(groups,q,move,device) for q in sorted(groups)])
    success=[]
    for u in range(len(ARMS)):
        ok=a['legal'][:,u]
        success.append(_fitprob(a['features'][ok,u],a['labels'][ok,u]).tolist())
    y=a['labels'][:,0].astype(bool);r=a['rescue']
    assert not (y&(r==1)).any()
    pp=a['gate'][:,0]
    q=a['gate'][:,1]/(1.-pp).clip(1.e-7)
    pcoef=_fitprob(logit(pp.clip(.0001,.9999))[:,None],y)
    qcoef=_fitprob(logit(q.clip(.0001,.9999))[~y,None],r[~y])
    spans=np.zeros((2,2,2))
    n=np.zeros_like(spans)
    for i,k,w in itertools.product(range(2),repeat=3):
        lo,hi=a['interval'][:,i,k,w].T
        residual=np.maximum(lo-a['target'],a['target']-hi)
        residual=residual[np.isfinite(residual)]
        n[i,k,w]=len(residual)
        if len(residual):
            rank=min(len(residual)-1,math.ceil((len(residual)+1)*[.5,.8][w])-1)
            spans[i,k,w]=max(0.,float(np.sort(residual)[rank]))
    return dict(success=success,p=pcoef.tolist(),q=qcoef.tolist(),
        delta=spans.tolist(),cal_n=n.tolist(),n=len(pp),n_specimens=len(np.unique(a['specimen'])))
def _postgate(gate,cal):
    p=gate[:,0]
    q=gate[:,1]/(1.-p).clip(1.e-7)
    a=_proba(cal['p'],logit(p.clip(.0001,.9999))[:,None])
    b=_proba(cal['q'],logit(q.clip(.0001,.9999))[:,None])
    return np.stack((a,(1.-a)*b,(1.-a)*(1.-b)),1)

def _gen(d,model,cal,prob,act,device):
    gate=flow.predict(model,d,device)
    ids,policy=_shortlist(d,gate,act,prob)
    output=_arms(d,ids,model,device)
    scores=_scores(d,ids,gate,output,cal)
    return dict(ids=ids,gate=gate,policy=policy,outputs=output,scores=scores)

def _scores(d,ids,gate,outs,cal):
    a=_predictors(d,ids,gate,outs)
    score=np.zeros(a.shape[:2])
    for i,arm in enumerate(ARMS):
        success=_proba(cal['success'][i],a[:,i])
        score[:,i]=np.where(outs[arm]['chosen']>=0,success,-1.)
    return score
def _pick(g,n,rule,arm):
    # A KEEP action is always present. A rejected trajectory or missing
    # candidate cannot compete. A tie is broken by stable family index.
    take=g['policy'][:,POLICIES.index(rule)]
    j=g['ids'][:,0]
    u=ARMS.index(arm)
    chosen=np.full(n,-1,int)
    value=np.full(n,-1.)
    for t in np.flatnonzero(take):
        v=g['scores'][t,u]
        if v>value[j[t]]:
            chosen[j[t]]=t;value[j[t]]=v
    return chosen,value
def _apply(d,act,g,policy):
    n=len(act); arm=policy['arm']
    if arm=='A':
        return dict(y=_original(d,act),action=act.copy(),generated=np.zeros(n,bool))
    j=np.arange(n)
    parent=act//25
    y=d['bases'][j,parent].copy()
    action=parent*25
    generated=np.zeros(n,bool)
    if arm!='keep':
        chosen,value=_pick(g,n,policy['pool'],arm)
        mask=(chosen>=0)&(value>=policy['cut'])
        idx=chosen[mask]
        y[mask]=g['outputs'][arm]['y'][idx]
        action[mask]+=g['ids'][idx,2]+1
        generated[mask]=(y[mask]!=g['outputs']['template']['y'][idx]).any(1)
    return dict(y=y,action=action,generated=generated)

def _fitone(f,q,move,groups,device):
    path=S/'models'/f'b{f}'
    train=set(groups)-{q}
    model=_refit(train,move,device)
    cal=_calibrate(train,move,device)
    _json(path/f'inner{q}.json',dict(model=model.relative_to(S).as_posix(),cal=cal,train=sorted(train)))
    _,name=driver.names(f,q)
    a=_read(S/'oof'/f'a{f}_q{q}.npz')
    d=driver.data([name],move,False,True)
    assert len(a['act'])==len(d['i'])
    g=_gen(d,model,cal,a['prob'],a['act'],device)
    # Score generated actions only after the full reference-free shortlist
    # has been rendered. True labels are not available to the release model.
    refs=_readref(d['i']); vals=_score(d,g['ids'],g['outputs'],refs)
    z=_read(S/'labels'/name/f'a{move}.npz','c species tp fp truth controls'.split())
    i=np.arange(len(d['i']))
    get=lambda k:np.column_stack([z[t].reshape(len(i),-1)[i,k] for t in ('tp','fp')])
    keep=get(a['act']//25*25)
    trial={'A':get(a['act']),'keep':keep}
    for pool,arm in itertools.product(POLICIES,ARMS):
        chosen,p=_pick(g,len(i),pool,arm)
        for cut in CUTS:
            use=(chosen>=0)&(p>=cut)
            counts=keep.copy()
            counts[use]=vals['counts'][chosen[use],ARMS.index(arm)]
            trial[pool,arm,cut]=counts
    return dict(data=d,a=a,g=g,z=z,trial=trial)

def train(f,lock,device='cuda'):
    path=S/'models'/f'b{f}';path.mkdir(parents=True,exist_ok=True)
    dest=path/'lock.json'
    if dest.exists():
        state=_load(dest)
        assert state['move']==lock['move'] and state['tag']==lock['tag']
        return state
    start=time.perf_counter()
    groups=sorted(set(range(4))-{int(f)})
    move=int(lock['move'])
    blocks=[_fitone(f,q,move,groups,device) for q in groups]
    z=_cat([t['z'] for t in blocks])
    W=np.column_stack((z['controls'][:,0],z['truth']))
    records=[]
    for key in blocks[0]['trial']:
        pool,arm,cut=key if isinstance(key,tuple) else ('none',key,0.)
        counts=np.column_stack((np.concatenate([b['trial'][key] for b in blocks]),z['truth']))
        r=decide.rank(counts,W,z['species'],z['c'],0.)
        records.append(dict(fold=f,pool=pool,arm=arm,cut=cut,**r))
    # Exact ties retain A, followed by KEEP and stable enumeration. The full
    # diagnostic menu is computed once for both policies on the same inputs.
    winner=min(records,key=lambda r:r['order'])
    if winner['excess']>0 or winner['order']>=records[0]['order']:winner=records[0]
    _csv(path/'selection.csv',records)
    for q,b in zip(groups,blocks):
        final=_apply(b['data'],b['a']['act'],b['g'],winner)
        _save(S/'oof'/f'f{f}_q{q}.npz',i=b['data']['i'],c=b['z']['c'],**final)
    # Refit once on the whole legal fold; calibrators are learned from
    # predictions generated by models with the queried group held out.
    model=_refit(groups,move,device)
    cal=_calibrate(groups,move,device)
    state=dict(move=move,tag=lock['tag'],model=model.relative_to(S).as_posix(),cal=cal,
               train=groups,policy=winner,baseline=records[0],time_s=time.perf_counter()-start)
    _json(dest,state)
    print('B_LOCK',f,winner,flush=True)
    return state

def _archive(f,name,d,g,cal,prefix):
    # Save trajectory parameters and the selected medoid index. Retain the
    # frozen anchor inputs separately; this is sufficient for exact rendering.
    j,h,l=g['ids'].T
    interval=_intervals(d,g['ids'],g['outputs'])
    gates=g['gate'][j,h,l]
    data=dict(ids=g['ids'],policy=g['policy'],interval=interval,gate=gates,
              event_post=_postgate(gates,cal),success_pred=g['scores'].clip(0.,1.),
              nu=d['nu'][j,h,l],detected=d['detected'][j,h,l],
              i=d['i'][j],name=np.asarray(name),delta=np.array(cal['delta']),cal_n=np.array(cal['cal_n']))
    for key in ARMS:
        for field,v in g['outputs'][key].items():
            if field!='y':data[key+'_'+field]=v
    _save(RESULT/f'f{f}'/(prefix+'.npz'),**data)
def _fixed(f,name,model,device,cal):
    # Fixed-template controls are always the original, no-UOT Loose proposals,
    # including when the locked model itself uses transport.
    d=driver.data([name],0,False,True)
    s=_read(S/'inputs'/name/'shared.npz',['li','Loose','c'])
    act=s['li']
    j=np.where((act>=0)&(s['c']>0))[0]
    ids=np.stack((j,act[j]//25,act[j]%25-1),1)
    # If a Loose output is an exact alias of another full action, recover
    # its physically identical rendered positive proposal for this control.
    valid=d['legal'].copy()
    valid[tuple((ids+np.array([0,0,1])).T)]=True
    d['legal']=valid
    gate=flow.predict(model,d,device)
    outs=_arms(d,ids,model,device)
    assert np.array_equal(outs['template']['y'],s['Loose'][j])
    g=dict(ids=ids,policy=np.ones((len(j),2),bool),gate=gate,outputs=outs,scores=_scores(d,ids,gate,outs,cal))
    _archive(f,name,d,g,cal,'fixed')
def predict(f,name,move,prob,act,device='cuda',diagnostics=False,inner=None):
    path=S/'models'/f'b{f}'
    state=_load(path/'lock.json')
    assert int(move)==state['move']
    params=state if inner is None else _load(path/f'inner{inner}.json')
    model=S/params['model'];cal=params['cal']
    d=driver.data([name],move,False,True)
    policy=state['policy']
    g=None
    if diagnostics or policy['arm'] not in ('A','keep'):
        g=_gen(d,model,cal,prob,act,device)
    if diagnostics:
        assert f in range(4) and inner is None
        _archive(f,name,d,g,cal,'trajectories')
        _fixed(f,name,model,device,cal)
    return _apply(d,np.asarray(act),g,policy)

def _unpack(d,z):
    ids=z['ids']
    j,h,l=ids.T
    out={}
    for arm in ARMS:
        rec={k:z[arm+'_'+k] for k in ('raw','accept','centre','chosen')}
        k=np.maximum(0,rec['chosen'])
        delta,height,width=rec['raw'][np.arange(len(j)),k].T
        b=d['bases'][j,h].copy()
        y=_line(b,d['nu'][j,h,l]+delta,height,width)
        b[rec['chosen']>=0]=y[rec['chosen']>=0]
        rec['y']=b
        out[arm]=rec
    return out

def _fixed_stats(d,z,outs,s,refs,f):
    detail=[];universe=[];jhl=z['ids']
    selected=dict(zip(jhl[:,0],range(len(jhl))))
    for j in np.flatnonzero(s['c']>0):
        i=int(d['i'][j]);tr=refs[i];c=int(s['c'][j])
        nt=sum(len(e) for _,_,e in tr.sections)
        def values(y):
            (t,b,e),hits,_=tr.evaluate(y,True)
            return int(t),int(b),math.sqrt(e),dict(hits)
        def vec(a):
            return ' '.join(map(str,sorted(a)))
        def key():
            return dict(fold=f,j=int(j),i=i,c=c,species=int(s['sp'][j]),nref=nt)
        hp={}
        for k,y in [('D',d['bases'][j,6]),('R1',d['bases'][j,7]),('R2',d['bases'][j,4]),
                    ('W',s['W'][j]),('StageA',s['StageA'][j]),('SpectroFlow',s['y'][j])]:
            t,b,e,hp[k]=values(y)
            universe.append(dict(key(),arm=k,hits=vec(hp[k]),tp=t,fp=b,rmse=e))
        if j not in selected:
            for arm in ARMS:
                t,b,e,hits=values(s['Loose'][j])
                universe.append(dict(key(),arm=arm,hits=vec(hits),tp=t,fp=b,rmse=e))
            continue
        row=selected[j]
        _,h,l=jhl[row];base=d['bases'][j,h]
        tpl=outs['template']['y'][row]
        assert np.array_equal(tpl,s['Loose'][j])
        _,_,_,basehits=values(base)
        _,_,_,old=values(tpl)
        mu=d['nu'][j,h,l]
        targetmask=tr.mask&(np.abs(AX-mu)<=24.)
        for k in ARMS:
            out=outs[k];y=out['y'][row]
            t,b,e,hits=values(y)
            plus=set(hits)-set(old);minus=set(old)-set(hits)
            gain=set(hits)-set(basehits)
            loss=set(basehits)-set(hits)
            match=min([abs(int(r)-hits[r]) for r in gain],default=np.nan)
            local=np.sqrt(np.mean((tr.y[targetmask]-y[targetmask])**2)) if targetmask.any() else np.nan
            med=int(out['chosen'][row])
            detail.append(dict(key(),arm=k,slot=int(l),parent=int(h),
              mu=mu,template_detected=d['detected'][j,h,l],valid_draws=int(out['accept'][row].sum()),
              draws=out['accept'].shape[1],medoid=med,detected=out['centre'][row,med] if med>=0 else np.nan,
              tp=t,fp=b,rmse=e,local_rmse=local,matched_mae=match,hits=vec(hits),
              gained=vec(plus),lost=vec(minus),new_vs_base=vec(gain),lost_vs_base=vec(loss)))
            universe.append(dict(key(),arm=k,hits=vec(hits),tp=t,fp=b,rmse=e))
    return detail,universe

def audit(name,f):
    # No held-out candidate label is evaluated until all core forecasts exist.
    assert all((S/'sealed'/f'f{v}.npz').exists() for v in range(4))
    from common import SP
    from supervise import shifts
    root=RESULT/f'f{f}';lock=_load(S/'models'/f'b{f}'/'lock.json')
    s=_read(S/'sealed'/f'f{f}.npz',['i','c','StageA','y','W','Loose'])
    s['sp']=SP[s['i']]
    refs=_readref(s['i'])
    for prefix in ('fixed','trajectories'):
        path=root/(prefix+'.npz')
        z=_read(path)
        assert name==str(z['name'])
        ids=z['ids'];j,h,l=ids.T
        move=0 if prefix=='fixed' else lock['move']
        d=driver.data([name],move,False,True)
        assert np.array_equal(s['i'],d['i']) and np.array_equal(s['i'][j],z['i'])
        outs=_unpack(d,z)
        if prefix=='fixed':
            detail,universe=_fixed_stats(d,z,outs,s,refs,f)
            _csv(root/'fixed_cases.csv',detail)
            _csv(root/'universe.csv',universe)
            continue
        scored=_score(d,ids,outs,refs)
        # Evaluate the prespecified repairability endpoint only on the locked
        # union of the two shortlists; no fitting, reselection or label return.
        rescue=np.full(len(j),-1,'b')
        before={}
        amp=_read(S/'inputs'/name/'shared.npz',['amp'])['amp']
        for k,(a,b,g) in enumerate(ids):
            if not scored['supported'][k]:continue
            if scored['success'][k,0]:rescue[k]=0;continue
            tr=refs[s['i'][a]]
            if (a,b) not in before:
                base=d['bases'][a,b]
                (_,fp,_),pairs,_=tr.evaluate(base,True)
                ref=AX[np.concatenate([t for _,_,t in tr.sections])]
                before[a,b]=(ref,base,_peaks(base),set(dict(pairs)),fp)
            rescue[k],_=shifts(tr,*before[a,b],outs['template']['y'][k],
                      d['nu'][a,b,g],d['width'][a,g],d['height'][a,b,g],amp)
        _save(root/'outcomes.npz',fold=np.full(len(j),f),i=s['i'][j],c=s['c'][j],sp=s['sp'][j],
              rescue=rescue,**scored)
    print('B_AUDIT',f,len(j),int((rescue==1).sum()),flush=True)

def _finite(x):
    z=np.array(x,float)
    return float(z[np.isfinite(z)].mean()) if np.isfinite(z).any() else np.nan
def _cal_summary(z):
    m=z['supported']&(z['rescue']>=0)
    base=(z['success'][:,0]==1)
    y=np.stack((base,z['rescue']==1,~base&(z['rescue']==0)),1)
    assert np.all(y[m].sum(1)==1)
    trials=[]
    for g in ('gate','event_post'):
        for k,t in enumerate(['direct','rescue','neither']):
            trials.append((t,g,z[g][:,k],y[:,k]))
    for k,t in enumerate(ARMS):
        trials.append((t,'actual_success',z['success_pred'][:,k],z['success'][:,k]))
    rows=[]
    for event,estimator,p,truth in trials:
        for subset,take in [('all',m),('clean',m&(z['c']==0)),('degraded',m&(z['c']>0))]:
            bins=np.clip((p*10).astype(int),0,9)
            for a in range(-1,10):
                ok=take if a<0 else take&(bins==a)
                if not ok.any():continue
                prevalence=truth[ok].mean()
                rows.append(dict(event=event,estimator=estimator,scope=subset,bin=a,n=int(ok.sum()),
                     specimens=len(np.unique(z['i'][ok])),species=len(np.unique(z['sp'][ok])),
                     predicted=p[ok].mean(),observed=prevalence,brier=np.mean((p[ok]-truth[ok])**2),
                     empirical_constant_brier=prevalence*(1.-prevalence),excluded=int((~m).sum())))
    _csv(RESULT/'calibration.csv',rows)
    rows=[]
    for k,method in enumerate(NET):
        accepted=z[method+'_accept'];draws=z[method+'_raw'][:,:,0]
        available=accepted.any(1)
        for sel,group in [('all',m),('clean',m&(z['c']==0)),('degraded',m&(z['c']>0)),
                          ('strong',m&np.isin(z['c'],[2,4]))]:
            for t,level,adjust in itertools.product((0,1),(0,1),(0,1)):
                support=group&available if t else group
                lo,hi=z['interval'][:,k,t,level].T
                adj=z['correction'][:,k,t,level]*adjust
                target=z['target'];ok=support&np.isfinite(target)
                covered=ok&(lo-adj<=target)&(target<=hi+adj)
                n=int(ok.sum())
                if not group.any():continue
                # Position dispersion before and after full-spectrum veto.
                q=accepted if t else np.ones_like(accepted)
                avg=(draws*q).sum(1)/q.sum(1).clip(1)
                spread=np.sqrt(((draws-avg[:,None])**2*q).sum(1)/q.sum(1).clip(1))
                rows.append(dict(method=method,scope=sel,mass=[.5,.8][level],adjusted=adjust,
                    subset='accepted' if t else 'all_draws',n=n,specimens=len(np.unique(z['i'][ok])),
                    species=len(np.unique(z['sp'][ok])),pool=int(group.sum()),no_reference=int((group&~np.isfinite(target)).sum()),
                    denied=int((group&~available).sum()),trajectory_rejection=1.-accepted[group].mean(),
                    no_success=1.-z['success'][group,ARMS.index(method)].mean(),mean_sd=_finite(spread[support]),
                    coverage=covered.sum()/n if n else np.nan,width=_finite((hi-lo+2*adj)[ok]),
                    cal_event_n_min=int(z['cal_samples'][group,k,t,level].min()),
                    cal_event_n_max=int(z['cal_samples'][group,k,t,level].max())))
    _csv(RESULT/'intervals.csv',rows)

def summary():
    detail=[];allrows=[];rec=[];trajectory=[]
    for f in range(4):
        base=RESULT/f'f{f}'
        def readcsv(name):
            with (base/name).open(encoding='utf-8',newline='') as stream:
                return list(csv.DictReader(stream))
        detail.extend(readcsv('fixed_cases.csv'));allrows.extend(readcsv('universe.csv'))
        r=_read(base/'trajectories.npz')
        n=len(r['i']);r.pop('name')
        r['correction']=np.broadcast_to(r.pop('delta'),(n,2,2,2))
        r['cal_samples']=np.broadcast_to(r.pop('cal_n'),(n,2,2,2))
        r['fold']=np.full(n,f)
        trajectory.append(r)
        rec.append({**r,**_read(base/'outcomes.npz')})
    _cal_summary(_cat(rec))
    _save(RESULT/'trajectories.npz',**_cat(trajectory))
    _csv(RESULT/'fixed_cases.csv',detail)
    _csv(RESULT/'universe.csv',allrows)
    def ids(rows,k='hits'):
        return {(int(r['i']),int(x)) for r in rows for x in r[k].split()}
    def slots(rows,k):
        return sum(len(r[k].split()) for r in rows)
    fixed=[];full=[]
    expert=ids([r for r in allrows if r['arm'] in ('D','R1','R2')])
    tpl=ids([r for r in detail if r['arm']=='template'])
    for arm in ARMS:
        t=[r for r in detail if r['arm']==arm]
        gained=slots(t,'gained');lost=slots(t,'lost')
        unique=ids(t)
        fixed.append(dict(arm=arm,n=len(t),specimens=len(set(r['i'] for r in t)),species=len(set(r['species'] for r in t)),
           TP=sum(int(r['tp']) for r in t),FP=sum(int(r['fp']) for r in t),
           gained=gained,lost=lost,net=gained-lost,unique_gain=len(unique-tpl),
           unique_loss=len(tpl-unique),net_unique=len(unique)-len(tpl),
           rmse=_finite([r['rmse'] for r in t]),local_rmse=_finite([r['local_rmse'] for r in t]),
           matched_mae=_finite([r['matched_mae'] for r in t]),
           matched_n=sum(np.isfinite(float(r['matched_mae'])) for r in t),
           no_new_hit=sum(not r['new_vs_base'] for r in t),denied=sum(int(r['medoid'])<0 for r in t),
           trajectory_refusal=1.-sum(int(r['valid_draws']) for r in t)/sum(int(r['draws']) for r in t)))
    template=ids([r for r in allrows if r['arm']=='template'])
    ref=ids([r for r in allrows if r['arm']=='W'])
    for arm in ARMS+['W','StageA','SpectroFlow']:
        t=[r for r in allrows if r['arm']==arm]
        assert len(t)==640
        group={}
        for r in t:
            a=group.setdefault((int(r['species']),int(r['c'])),np.zeros(4))
            a+=np.array([int(r['tp']),int(r['fp']),int(r['nref']),1])
        counts=np.array(list(group.values()))
        assert len(counts)==88*4
        tp,fp,nt,n=counts.T
        unique=ids(t)
        full.append(dict(arm=arm,views=len(t),TP=int(tp.sum()),FP=int(fp.sum()),
            macro_fp=(fp/n).mean(),F1=np.divide(2*tp,tp+fp+nt,out=np.ones_like(tp),where=tp+fp+nt>0).mean(),
            distinct=len(unique),all_missed_recovered=len(unique-expert),
            all_missed_gained_vs_template=len(unique-expert-template),all_missed_lost_vs_template=len(template-expert-unique),
            all_missed_gained_vs_W=len(unique-expert-ref),all_missed_lost_vs_W=len(ref-expert-unique),
            lost_vs_W=len(ref-unique),gained_vs_W=len(unique-ref)))
    _csv(RESULT/'fixed_summary.csv',fixed)
    _csv(RESULT/'full_summary.csv',full)
    print('B_G3',fixed,full,flush=True)

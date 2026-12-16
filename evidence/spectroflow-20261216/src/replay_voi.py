"""Frozen VOI head replay and queue bootstrap from released predictions."""
import os,sys,json,time,math,csv,itertools
from pathlib import Path
for v in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
S=Path(__file__).resolve().parents[1]
V=S/'voi'; T=S/'tables'
WINDOW=182
SEED=2026
Q=(.10,.25,.50)
ARMS=('complete','window')
CONDS=('clean','mask10','mask25','snr20','snr10')

def read(path,keys=None):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in keys or z.files}
def starts(x,m):
    score=np.convolve((~m).astype(int),np.ones(WINDOW,int),'valid')
    if score.max()==0:score=np.convolve(abs(np.diff(x.astype(float),2)),np.ones(WINDOW-2),'valid')
    return int(score.argmax())
def make_features(x,mask,yhat,risk,experts):
    """Columns 0/1: retrieval risk and full-axis predicted count. Last: start/(1814-182)."""
    from frozen.frozen_geometry import segment_indices as peaks
    assert len(yhat)==len(risk)==len(x) and x.shape==mask.shape and experts.shape==(len(x),3,625)
    rows=[]
    for a,m,y,r,b in zip(x,mask,yhat,risk,experts):
        j=starts(a,m)
        ix,p=peaks(y.astype(float),.10)
        weak=peaks(y.astype(float),.04)[0]
        prom=p['prominences']
        row=[r,len(ix),len(weak)-len(ix),np.mean(y),np.max(y),np.std(y),np.linalg.norm(y),
             np.mean(abs(np.diff(y))),np.mean(prom) if len(prom) else 0.,
             np.max(prom) if len(prom) else 0.,np.mean(b.std(0)),np.mean(abs(b-y)),
             np.max(abs(b-y)),np.std([len(peaks(y0,.10)[0]) for y0 in b])]
        for sl in (slice(None),slice(j,j+WINDOW),slice(0,375),slice(375,750),slice(750,None)):
            v=a[sl].astype(float);ok=m[sl]
            adjacent=ok[1:]&ok[:-1];tri=adjacent[:-1]&adjacent[1:]
            row.extend([ok.mean(),v[ok].mean() if ok.any() else 0.,v[ok].std() if ok.any() else 0.,
                        abs(np.diff(v)[adjacent]).mean() if adjacent.any() else 0.,
                        abs(np.diff(v,2)[tri]).mean() if tri.any() else 0.])
        row.append(j/(len(a)-WINDOW));rows.append(row)
    out=np.asarray(rows,'f')
    assert np.isfinite(out).all()
    return out
def options(X):
    # Full restoration and a fixed-width intervention; geometric descriptors and nominal cost.
    a=np.zeros((len(X),2,5),'f')
    a[:,0]=np.column_stack([np.ones(len(X)),np.ones(len(X)),np.zeros(len(X)),1-X[:,14],np.ones(len(X))])
    a[:,1]=np.column_stack([np.zeros(len(X)),np.full(len(X),WINDOW/1814),X[:,-1],1-X[:,19],np.full(len(X),WINDOW/1814)])
    return a

def f1(v):
    t,b,n=np.moveaxis(v,-1,0);den=t+b+n
    return np.divide(2.*t,den,out=np.ones_like(den,dtype=float),where=den!=0)
def numpy_head(w,x):
    def fc(z,key):return z@w[key+'.weight'].T+w[key+'.bias']
    def swish(z):return z/(1+np.exp(np.clip(-z,-50,50)))
    h=swish(fc(np.clip((x-w['mean'])/w['std'],-5,5),'body.0'))
    h=(h-h.mean(1,keepdims=True))/np.sqrt(h.var(1,keepdims=True)+1.e-5)
    h=h*w['body.2.weight']+w['body.2.bias']
    risk=1/(1+np.exp(-np.clip(fc(h,'risk').ravel(),-50,50)))
    hp=np.concatenate((np.repeat(h[:,None],2,axis=1),options(x)),axis=-1)
    a=fc(swish(fc(hp,'gain.0')),'gain.2')
    return dict(risk=risk,df=a[...,0]*.07,dp=a[...,1]*.6)
def bootstrap(groups,B=10000):
    """Resample species within each outer fold, preserving all conditions, views and arms."""
    rng=np.random.default_rng(SEED)
    out=np.ones((B+1,len(groups)),np.int32)
    for f in np.unique(groups):
        idx=np.flatnonzero(groups==f)
        out[1:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=B)
    return out
def possible(sp,before,after):
    # For each species enumerate every assignment of its 1–5 specimens.
    outputs=[]
    for k in np.unique(sp):
        idx=np.flatnonzero(sp==k); n=len(idx)
        masks=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int8)
        values=before[idx].sum(0)+masks@(after[idx]-before[idx])
        vals=np.column_stack((f1(values),values[:,1]/n,values[:,1],values[:,0]))
        outputs.append((idx,masks,vals))
    return outputs
def exact(rank,groups,M,quantiles=Q):
    """All cutoff ties, including equal-cost random, have their exact hypergeometric expectation.

    A resampled species is represented by multiple distinct cluster copies.
    Each copy has the original specimens. Tied slots are drawn without replacement
    over all copies; expected species scores are additive even under dependence.
    """
    _,lev=np.unique(-np.asarray(rank,dtype=float),return_inverse=True)
    lev=lev.ravel();L=int(lev.max())+1; G=len(groups)
    hist=np.zeros((G,L),dtype=np.int32)
    base=np.zeros((G,4));diff=np.zeros((L,G,4))
    # Each adjustment: rank threshold, species index, affected subset size, metrics by selected count.
    adjust=[[] for _ in range(L)]
    for s,(idx,masks,vals) in enumerate(groups):
        base[s]=vals[0]
        v=lev[idx]
        for e in np.unique(v):
            tied=v==e;t=tied.sum();hist[s,e]=t
            ok=(masks[:,~tied]==(v[~tied]<e)).all(1)
            r=masks[:,tied].sum(1)
            conditional=np.stack([vals[ok&(r==k)].mean(0) for k in range(t+1)])
            impact=conditional-conditional[0]
            diff[e,s]=impact[-1]
            adjust[e].append((s,int(t),impact))
    fixed=np.concatenate([base[None],base[None]+diff.cumsum(0)],axis=0)
    # Cumulative rank volume per bootstrap; a BLAS floating product is exact at these small counts.
    cdf=np.rint(M.astype(float)@hist.cumsum(1).astype(float)).astype(np.int32)
    n=cdf[:,-1]
    assert np.all(n>0)
    rows=np.arange(len(n))
    out={}
    for frac in quantiles:
        budget=np.rint(n*frac+1e-10).astype(np.int32).clip(1)
        edge=(cdf<budget[:,None]).sum(1)
        previous=np.where(edge==0,0,cdf[rows,edge-1])
        k=budget-previous;total=cdf[rows,edge]-previous
        assert np.all((k>=1)&(k<=total))
        totals=np.empty((len(n),4))
        for e in np.unique(edge):
            use=np.flatnonzero(edge==e)
            weights=M[use].astype(float)
            result=weights@fixed[e]; probs={}
            for s,t,impact in adjust[e]:
                # Sequence probability times number of possible subsets.
                if t not in probs:
                    p=np.zeros((len(use),t+1))
                    T=total[use];K=k[use]
                    for r in range(1,t+1):
                        a=np.full(len(use),float(math.comb(t,r)))
                        for j in range(r):a*=(K-j)
                        for j in range(t-r):a*=(T-K-j)
                        for j in range(t):a/=np.maximum(T-j,1)
                        p[:,r]=np.where(T>=t,a,0.)
                    probs[t]=p
                result+=weights[:,s,None]*(probs[t]@impact)
            totals[use]=result
        totals[:,:2]/=G
        out[frac]=totals
    return out

def selection(rank,k):
    v=np.partition(np.asarray(rank),-k)[-k];tie=rank==v;p=(rank>v).astype(float)
    p[tie]=(k-p.sum())/tie.sum()
    assert abs(p.sum()-k)<1e-7
    return p
def ranks(X,risk,df,dp):
    net=df-.01*dp
    joint=lambda gain:gain+.02*(risk-.5)
    return dict(random=np.zeros(len(X)),distance=X[:,0],few_peaks=-X[:,1],learned_risk=risk,
                net=net,joint=joint(net),net_p0=df,net_p025=df-.025*dp,
                joint_p0=joint(df),joint_p025=joint(df-.025*dp))
def results_row(arm,cond,pct,policy,x,random):
    ci=lambda z:np.quantile(z[1:],[.025,.975])
    d=x-random
    k=round(pct*160)
    ncond=4 if cond=='four' else 1
    actual=0 if policy=='none' else k
    width=1814 if arm=='complete' else WINDOW
    return dict(arm=arm,condition=cond,policy=policy,k_per160=k,allocated=actual*ncond,
                cost_grid_points=actual*ncond*width,views=160*ncond,species=88,
                macro_f1=x[0,0],macro_fp=x[0,1],total_fp=x[0,2],total_tp=x[0,3],
                delta_f1=d[0,0],ci_lo=ci(d[:,0])[0],ci_hi=ci(d[:,0])[1],
                delta_macro_fp=d[0,1],fp_lo=ci(d[:,1])[0],fp_hi=ci(d[:,1])[1],
                delta_total_fp=d[0,2],total_fp_lo=ci(d[:,2])[0],total_fp_hi=ci(d[:,2])[1],
                delta_tp=d[0,3],paired_repeats=len(x)-1)
def score(X,preds,species,cond,fold,counts,after,ids,B=10000):
    names=np.array(sorted(set(species),key=lambda s:(fold[np.flatnonzero(species==s)[0]],s)))
    strata=np.array([np.unique(fold[species==s]).item() for s in names])
    assert len(names)==88 and np.all(np.bincount(strata)==22)
    lookup={s:j for j,s in enumerate(names)}
    sp=np.array([lookup[s] for s in species])
    M=bootstrap(strata,B)
    assert np.allclose(after[:,:,2],counts[:,None,2]) and len(X)==640
    result=[];alloc=[];diagnostic=[];tic=time.perf_counter()
    for a,arm in enumerate(ARMS):
        total={}
        for c in range(1,5):
            mask=cond==c
            assert mask.sum()==160 and len(set(ids[mask]))==160 and len(np.unique(sp[mask]))==88
            groups=possible(sp[mask],counts[mask],after[mask,a])
            policy=ranks(X[mask],preds['risk'][mask],preds['df'][mask,a],preds['dp'][mask,a])
            none=M@np.stack([vals[0] for _,_,vals in groups]);none[:,:2]/=len(names)
            none={q:none.copy() for q in Q}
            by={'none':none}
            for label,rank in policy.items():
                by[label]=exact(rank,groups,M)
            for label,summary in by.items():
                for q,z in summary.items():
                    result.append(results_row(arm,CONDS[c],q,label,z,by['random'][q]))
                    if (q,label) not in total:total[q,label]=np.zeros_like(z)
                    total[q,label]+=z*np.array([.25,.25,1.,1.])
                    if label=='none':continue
                    p=selection(policy[label],round(160*q))
                    # Marginal selection probabilities must agree for the additive count totals.
                    check=counts[mask].sum(0)+(p@(after[mask,a]-counts[mask]))
                    assert np.allclose(check[:2],z[0,[3,2]])
                    for i,j in enumerate(np.flatnonzero(mask)):
                        alloc.append(dict(arm=arm,condition=CONDS[c],policy=label,k=round(160*q),
                            specimen=ids[j],species=species[j],fold=int(fold[j]),priority=policy[label][i],
                            p_select=p[i],window_start_index=int(round(X[j,-1]*(1814-WINDOW))) if a else 0))
            for j in np.flatnonzero(mask):
                diagnostic.append(dict(arm=arm,condition=CONDS[c],specimen=ids[j],species=species[j],
                    pred_risk=preds['risk'][j],zero_hits=int(counts[j,0]==0),
                    pred_df=preds['df'][j,a],pred_dp=preds['dp'][j,a],ref_count=counts[j,2],
                    initial_tp=counts[j,0],initial_fp=counts[j,1],restored_tp=after[j,a,0],restored_fp=after[j,a,1]))
            print('voi',arm,CONDS[c],B,round(time.perf_counter()-tic,2),flush=True)
        for (q,label),z in total.items():
            result.append(results_row(arm,'four',q,label,z,total[q,'random']))
    return result,alloc,diagnostic

def main():
    import hashlib
    from frozen.frozen_geometry import Truth
    from rescore import REFERENCE, SHA
    release = json.loads((S/'FROZEN.json').read_text(encoding='utf-8'))
    records, predictions, err = [], [], []
    for f in range(4):
        entry = next(r for r in release['releases'] if r['role'] == f'f{f}')
        z = read(S/entry['release'], ['i', 'c', 'y', 'window_y'])
        a = read(S/entry['inputs']/'shared.npz', ['i', 'c', 'x', 'm', 'context', 'bases'])
        ix = z['c'] != 0
        p = read(V/f'priority{f}.npz')
        for k in ('i','c'):
            assert np.array_equal(z[k], a[k])
            assert np.array_equal(z[k][ix], p[k])
        x = make_features(a['x'][ix], a['m'][ix], z['y'][ix], a['context'][ix,0], a['bases'][ix][:,[6,7,4]])
        assert np.allclose(x,p['X'],atol=1e-6,rtol=1e-6)
        head = numpy_head(read(V/f'head{f}.npz'), x)
        for key in head:
            err.append(float(np.abs(head[key] - p[key]).max()))
        records.append(z)
        predictions.append(p)
    assert max(err) < 1e-5
    print("Four heads verified. Largest absolute error", max(err), flush=True)
    # Rank with the published priorities after verifying them, preserving cutoff ties.
    vals = {k:np.concatenate([p[k] for p in predictions]) for k in predictions[0]}
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == SHA
    ref = read(REFERENCE, ['ids','species','fold','y','ym'])
    truth = [Truth(y,m) for y,m in zip(ref['y'],ref['ym'])]
    def get(i,y):
        t = truth[i]
        return (*t.evaluate(y)[:2],sum(len(peaks) for _,_,peaks in t.sections))
    before, after = [], []
    for z in records:
        clean = {i:get(i,y) for i,y,c in zip(z['i'],z['y'],z['c']) if not c}
        ix = z['c'] != 0
        for i,y,window in zip(z['i'][ix], z['y'][ix], z['window_y'], strict=True):
            before.append(get(i,y))
            after.append([clean[i],get(i,window)])
    i = vals['i']
    computed, queue, diagnostic = score(vals['X'], vals, ref['species'][i], vals['c'], ref['fold'][i],
                                        np.array(before), np.array(after), ref['ids'][i])
    def verify(name, items, keys):
        with (T/(name+'.csv')).open(encoding='utf-8-sig',newline='') as h:
            index = {tuple(r[k] for k in keys):r for r in csv.DictReader(h)}
        assert len(items) == len(index)
        error = 0.
        for item in items:
            row = index.pop(tuple(str(item[k]) for k in keys))
            for k,v in item.items():
                if isinstance(v,str):
                    assert row[k] == v
                else:
                    d = abs(float(row[k])-float(v))
                    assert d < 1e-6, (name,k,v,row[k])
                    error = max(error,d)
        assert not index
        print('PASS',name,len(items),'rows. Max abs error',error)
    verify('voi',computed,['arm','condition','policy','k_per160'])
    verify('voi_priority',queue,['arm','condition','policy','k','specimen'])
    verify('voi_outcomes',diagnostic,['arm','condition','specimen'])


if __name__ == '__main__':
    main()

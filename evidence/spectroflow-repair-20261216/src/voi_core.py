"""Frozen scoring and NumPy readout routines for simulated IR restoration."""
import os,sys,json,time,math,csv,itertools
from pathlib import Path
for v in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
S=Path(__file__).resolve().parents[1]
V=S/'runs/voi'; T=S/'tables'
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
    from frozen_geometry import segment_indices as peaks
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

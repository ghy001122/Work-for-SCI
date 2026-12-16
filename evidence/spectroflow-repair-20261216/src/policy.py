"""SF-Repair. Model selection uses complete, strictly inner OOF panels only."""
import numpy as np

def select_candidates(rank, gate_logit, legal):
    """Return the top legal index and its gate probability before thresholding."""
    r,g,ok=np.asarray(rank,float),np.asarray(gate_logit,float),np.asarray(legal)
    if r.shape!=g.shape or r.ndim!=2 or ok.dtype!=bool or ok.shape!=r.shape:
        raise ValueError('expected [N,K] scores and prediction-side bool legality')
    if not np.isfinite(r[ok]).all() or not np.isfinite(g[ok]).all():
        raise ValueError('bad candidate score')
    rows=np.flatnonzero(ok.any(1))
    winner=np.full(len(r),-1,int);p=np.full(len(r),-1.,float)
    if len(rows):
        winner[rows]=np.where(ok[rows],r[rows],-np.inf).argmax(1)
        p[rows]=1/(1+np.exp(-np.clip(g[rows,winner[rows]],-40.,40.)))
    return winner,p

def cuts_from_inner(p, fractions=(.01,.03,.06,.10,.16,.25)):
    """Ties stay together. Absolute numeric cut is frozen, never refit on evaluation rows."""
    p=np.asarray(p)
    if p.ndim!=1 or not np.isfinite(p).all(): raise ValueError('bad vector')
    z=np.sort(p[p>=0])[::-1]
    if not len(z):return []
    return sorted({float(z[min(len(z), max(1, int(np.ceil(len(p)*a))))-1])
                   for a in fractions},reverse=True)

def publish(winner, p, frozen_cut):
    """-1 means KEEP. Use None for a deliberately locked pure anchor."""
    if frozen_cut is None:return np.full(len(winner),-1,int)
    if not 0<=frozen_cut<=1:raise ValueError('bad threshold')
    return np.where((np.asarray(winner)>=0)&(np.asarray(p)>=frozen_cut),winner,-1)

def summarize(species, condition, tp, fp, ref, zero, top1=None):
    """One OOF row per specimen x condition, c=0,1,2,3,4. Only evaluation/supervision."""
    species, c, t, b, n, z=map(np.asarray,(species,condition,tp,fp,ref,zero))
    if any(u.ndim!=1 or len(u)!=len(c) for u in (species,c,t,b,n,z)):
        raise ValueError('different row sets')
    if set(c.tolist())!=set(range(5)):raise ValueError('need all five core conditions')
    if not np.isfinite(np.stack((t,b,n,z))).all() or (n<t).any() or min(t.min(),b.min())<0:
        raise ValueError('invalid counts')
    if not np.isin(z,[0,1]).all():raise ValueError('zero means no detections')
    _,ids=np.unique(species,return_inverse=True)
    size=ids.max()+1
    def sums(x):
        return np.bincount(c.astype(int)*size+ids,weights=x,minlength=5*size).reshape(5,size)
    counts=sums(np.ones_like(t))
    if (counts==0).any() or not np.all(counts==counts[:1]):raise ValueError('incomplete species panel')
    T,B,N=map(sums,(t,b,n))
    den=T+B+N
    f=np.divide(2*T,den,out=np.ones_like(T),where=den>0).mean(1)
    m=(B/counts).mean(1)
    empty=(sums(z)/counts).mean(1)
    q=float('nan')
    if top1 is not None:
        y=np.asarray(top1,float);keep=np.isfinite(y)
        eligible=sums(keep)[0]
        take=eligible>0
        if take.any():q=(sums(np.where(keep,y,0))[0,take]/eligible[take]).mean()
    return dict(clean=f[0],deg=f[1:].mean(),m25=f[2],snr10=f[4],top1=q,
                clean_fp=m[0],macro_fp=m[1:].mean(),raw_fp=b[c!=0].mean(),
                zero=empty[1:].mean(),clean_zero=empty[0])

def inner_utility(v,s):
    """Exploratory decision score vs Smooth. This is not a new acceptance criterion."""
    def delta(k):return v[k]-s[k]
    fp=['clean_fp','macro_fp','raw_fp']
    caps=[1.171,.970,.875]
    room=[.015,.030,.035]
    excess=sum(max(0.,v[k]-max(s[k],h)) for k,h in zip(fp,caps))
    overshoot=sum(max(0.,delta(k)-h) for k,h in zip(fp,room))
    retrieval=delta('top1') if np.isfinite(v['top1']) and np.isfinite(s['top1']) else 0.
    return float(.30*delta('clean')+.70*delta('deg')+.10*min(0.,delta('m25'),delta('snr10'))
                 +.04*retrieval-.10*max(0.,delta('zero'))-.05*max(0.,delta('clean_zero'))
                 -.02*excess-.10*overshoot)

"""Small NumPy reference for one species x condition with independent per-view draws.
No training. Compare a differentiable implementation against this code.
Each element of rows is (valid-slot logits, TP counts, FP counts).
Labels are for loss/score only. N is pooled reference count.
"""
import itertools, numpy as np
def softmax(x):
    e=np.exp(np.asarray(x,dtype=float)-np.max(x))
    return e/e.sum()
def score(rows,N):
    z=np.array([1.]);m=np.array([0.])
    e_fp=0.
    for logits,tp,fp in rows:
        p=softmax(logits)
        t,f=np.asarray(tp,dtype=int),np.asarray(fp,dtype=int)
        assert (t>=0).all() and (f>=0).all() and len(t)==len(f)==len(p) and len(t)>0
        n=t+f
        pj=np.bincount(n,weights=p)
        uj=np.bincount(n,weights=p*t)
        z,m=np.convolve(z,pj),np.convolve(m,pj)+np.convolve(z,uj)
        e_fp+=p@f
    if N==0:return float(z[0]),float(e_fp)
    return float((2*m/(np.arange(len(z))+N)).sum()),float(e_fp)
def logit_gradient(rows,N,fp_penalty=0.):
    # d E[U]/d logit(i,a) = p(i,a) * (E[U|a] - E[U])
    base,fp=score(rows,N)
    result=[]
    for i,(x,t,f) in enumerate(rows):
        values=[]
        for y,z in zip(t,f):
            sub=list(rows)
            sub[i]=([0.],[y],[z])
            b,h=score(sub,N)
            values.append(b-base-fp_penalty*(h-fp))
        result.append(softmax(x)*np.asarray(values))
    return result
def brute(rows,N):
    avg=np.zeros(2)
    for a in itertools.product(*[range(len(r[0])) for r in rows]):
        tp=fp=0;prob=1.
        for j,(x,t,f) in zip(a,rows):
            tp+=t[j];fp+=f[j];prob*=softmax(x)[j]
        s=2*tp/(tp+fp+N) if tp+fp+N else 1.
        avg+=prob*np.array([s,fp])
    return avg
def test():
    gen=np.random.default_rng(2026)
    maxerr=0.;maxgrad=0.
    for i in range(60):
        rows=[];N=0
        for j in range(1+i%4):
            n=0 if i%9==0 else int(gen.integers(1,6))
            N+=n
            k=int(gen.integers(1,6))
            rows.append((gen.normal(size=k),gen.integers(n+1,size=k),gen.integers(4,size=k)))
        b=brute(rows,N)
        maxerr=max(maxerr,abs(np.array(score(rows,N))-b).max())
        lam=.06
        gr=logit_gradient(rows,N,lam)
        for j,(x,_,_) in enumerate(rows):
            for l in range(len(x)):
                def objective():
                    e,c=score(rows,N)
                    return e-lam*c
                h=1e-5; y=x[l];x[l]=y+h;u=objective();x[l]=y-h;v=objective();x[l]=y
                maxgrad=max(maxgrad,abs((u-v)/(2*h)-gr[j][l]))
    assert maxerr<1e-10 and maxgrad<1e-7
    print('PASS: 60 cases including zero references. Max exact value/gradient errors',maxerr,maxgrad)
if __name__=='__main__':test()


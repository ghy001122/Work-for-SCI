"""Independent scoring implementation from the V4 review bundle; no model imports."""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from collections import Counter
AX=180+2*np.arange(625)
def detect(y):
    x=np.asarray(y,dtype=np.float64)
    candidates=find_peaks(x,prominence=.10)[0]
    live=[]
    for i in sorted(candidates,key=lambda k:(-x[k],k)):
        if all(abs(int(i)-int(j))>=4 for j in live):live.append(i)
    return np.array(sorted(live),int)
def target(y,m):
    # Split by missing samples rather than filling gaps or evaluating unsupported endpoints.
    valid=np.where(m)[0]
    parts=np.split(valid,np.where(np.diff(valid)!=1)[0]+1)
    return [(ix,ix[detect(y[ix])]) for ix in parts if len(ix)]
def score(y,truth):
    hit={};spurious=[];refs=[]
    for ix,t in truth:
        p=ix[detect(y[ix])]
        refs.extend(AX[t])
        used=set()
        if len(t) and len(p):
            d=abs(AX[t,None]-AX[p][None])
            cost=np.where(d<=8,d*0.125,min(d.shape)+1.)
            r,c=linear_sum_assignment(cost)
            for a,b in zip(r,c):
                if d[a,b]<=8:hit[int(AX[t[a]])]=int(AX[p[b]]);used.add(b)
        spurious.extend(int(AX[k]) for j,k in enumerate(p) if j not in used)
    return sorted(refs),hit,sorted(spurious)
def unpack(s):
    if pd.isna(s) or s=='':return []
    return [int(v) for v in str(s).split('|')]
def gallery(m,q):
    gx=sorted((i for i,f in enumerate(m['fold']) if f==q and not m['gallery_query'][i]),
              key=lambda i:m['species'][i])
    mask=np.asarray(m['ym'][gx],bool).all(0)
    assert len(gx)==22 and mask.any()
    bank=m['y'][gx][:,mask].astype(float)
    bank/=np.linalg.norm(bank,axis=1,keepdims=True)
    def query(i,y):
        x=np.asarray(y[mask],float)
        j=int(gx[np.argmax(bank@x)]) if np.linalg.norm(x)>0 else -1
        return (int(j>=0 and m['species'][j]==m['species'][i]),str(m['ids'][j]) if j>=0 else '')
    return query

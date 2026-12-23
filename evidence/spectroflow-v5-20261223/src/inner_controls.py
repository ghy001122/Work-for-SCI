"""Training-only S and nested L plus optional role-local control spectra.

Port of the project pilot_locked/{pilot,move,combine}.py numerical functions.
Do NOT import those scripts here: their top-level code opens the full review.
No outer labels, published scores or stress test arrays participate in this code.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gauss, maximum_filter1d
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from redetect import AX,target,detect
from project_io import train_roles
from study_v5 import CONTROLS,summarize,validate_labels

def dot(x,y):
    def z(a):
        a=a-a.mean(1,keepdims=True)
        return a/np.maximum(1e-8,np.linalg.norm(a,axis=1,keepdims=True))
    return z(x)@z(y).T
def similarity(query,donors):
    # Infer low-end zero padding per query as observed support without labels.
    # Exclude a short rim before filtering, including the visible end of a clipped view.
    start=np.argmax(query!=0,axis=1)
    start=np.where(start<30,16,start+3)
    scores=np.zeros((len(query),len(donors),4))
    rough=np.zeros(len(query))
    for st in np.unique(start):
        ids=np.where(start==st)[0]
        X=query[ids,st:-4]; D=donors[:,st:-4]
        rough[ids]=np.median(np.abs(np.diff(X,2,axis=1)),axis=1)/(X.std(axis=1)+1e-6)
        Xs=gauss(X,4,axis=1);Ds=gauss(D,4,axis=1)
        scores[ids,:,0]=dot(Xs,Ds)
        scores[ids,:,1]=dot(np.diff(Xs,axis=1),np.diff(Ds,axis=1))
        scores[ids,:,2]=dot(Xs-gauss(X,28,axis=1),Ds-gauss(D,28,axis=1))
        scores[ids,:,3]=dot(gauss(X,12,axis=1),gauss(D,12,axis=1))
    return scores,rough,start
def features(query,don,x,species,pulse,hits,y,ym,local=True):
    sc,rough,start=similarity(query,x[don])
    sim=sc@np.array([.4,.10,.25,.25])
    n=len(query); g=species[don]
    weights=np.array([1/(g==s).sum() for s in g])
    d=pulse[don]
    # Different bandwidths expose uncertainty of a peak centre.
    fine=gauss(d,1.6,axis=1)*4
    mid=gauss(d,4.5,axis=1)*11
    field=hits[don]
    height=maximum_filter1d(y[don]*d,9,axis=1,mode='constant')
    f=[]
    for metric,temp in [(sim,18),(sim,55),(sc[:,:,0],30),(sc[:,:,1],20),(sc[:,:,2],25),(sc[:,:,3],30)]:
        w=softmax(temp*metric+np.log(weights),axis=1)
        f.extend([w@field,w@height,w@mid])
        f.append((metric.max(1)[:,None]+0*AX))
    w=softmax(26*sim+np.log(weights),axis=1)
    best=sim.argmax(1)
    f.extend([w@fine,w@y[don],field[best],mid[best],height[best],w@ym[don],
              np.broadcast_to(weights@field/weights.sum(),(n,len(AX))),
              w.max(1)[:,None]+0*AX,(rough[:,None]+0*AX),start[:,None]/1814+0*AX,
              np.broadcast_to(AX/1428,(n,len(AX)))])
    if local:
        # A missing coincident IR coordinate must be explicitly signalled.
        ii=(AX-374)//2
        vis=(ii[None,:]>=start[:,None]+15)
        for sigma in [3,12,35]:
            a=gauss(query,sigma,axis=1);b0=gauss(query,45,axis=1)
            z=((a-b0)/(a.std(1,keepdims=True)+1e-6))
            f.extend([vis*z[:,ii.clip(0)],vis*a[:,ii.clip(0)]])
        f.append(vis.astype(float))
    return np.stack(f,axis=-1).astype('float32'),w
def choose(z,mode):
    s=gauss(z,1.3);s[:3]=-1;s[-3:]=-1
    loc=[]
    while True:
        j=int(s.argmax())
        if s[j]<0 or (len(loc) and (mode=='one' or s[j]<.35)):break
        loc.append(j);s[max(0,j-9):j+10]=-1
    return loc
def render(v,loc,z):
    # This is a peak probe. Low-frequency continuum from the donor mixture, fixed profile widths.
    base=gauss(v,16)*.17
    for j in loc:
        a=(AX-AX[j])/5.
        base=base+(.14+.12*z[j])*(.70*np.exp(-np.log(2)*a*a)+.30/(1+a*a))
    return base
def warp(a,p,tau):
    a=a.astype(float)
    k=detect(a);src=np.r_[0,k,len(a)-1];dst=src.copy();opt=[]
    for l,j in enumerate(k,1):
        for h in [-2,-1,1,2]:
            if 0<j+h<len(a)-1 and p[j+h]-p[j]>tau:opt.append((p[j+h]-p[j],l,j+h))
    for u,l,v in sorted(opt,reverse=True):
        if dst[l]==src[l] and v-dst[l-1]>=(4 if l>1 else 1) and dst[l+1]-v>=(4 if l<len(k) else 1):dst[l]=v
    if np.array_equal(dst,src):return a
    w=np.arange(len(a));z=np.interp(np.interp(w,dst,src),w,a)
    if not np.array_equal(detect(z),dst[1:-1]):return a
    return z

def nested_l(training,query_ir,query_s):
    """Fit L on two blocks. Each training query has donors only from the other block.
    query_ir and query_s contain no Raman targets or class identifiers.
    """
    if len(training)!=2:raise ValueError('two training blocks required')
    clean=[]
    for r in training:
        ii=np.flatnonzero(r['c']==0)
        if len(ii)*5!=len(r['i']) or len(set(r['i'][ii]))!=len(ii):raise ValueError('clean rows')
        clean.append(ii)
    key=np.concatenate([r['i'][a] for r,a in zip(training,clean)])
    order=np.argsort(key)
    if len(key)!=len(np.unique(key)):raise ValueError('duplicate training specimen')
    def collect(k):
        return np.concatenate([r[k][a] for r,a in zip(training,clean)])[order]
    x=np.concatenate([r['feed']['ir'][a] for r,a in zip(training,clean)])[order].astype(float)
    species=collect('species');y=collect('y').astype(float);ym=collect('ym').astype(bool)
    pulse=np.zeros_like(y)
    for j in range(len(y)):
        for _,peaks in target(y[j],ym[j]):pulse[j,peaks]=1
    hits=maximum_filter1d(pulse,9,axis=1,mode='constant')
    inp=(x,species,pulse,hits,y,ym)
    xx=[];yy=[];sw=[]
    for row in training:
        local=np.searchsorted(key[order],row['i'])
        don=np.flatnonzero(~np.isin(species,row['species']))
        if len(don)+len(np.unique(local))!=len(y):raise ValueError('species overlap')
        ir=row['feed']['ir'].astype(float)
        z,_=features(ir,don,*inp)
        sample=ym[local]&((np.arange(len(AX))[None,:]+np.arange(len(ir))[:,None])%3==0)
        xx.append(z[sample]);yy.append(hits[local][sample])
        w=np.array([1/(species==s).sum() for s in row['species']])
        sw.append(np.broadcast_to(w[:,None],sample.shape)[sample])
    xx=np.concatenate(xx);sw=np.concatenate(sw);sw/=sw.mean()
    norm=StandardScaler().fit(xx)
    clf=LogisticRegression(C=.03,max_iter=200,tol=1.e-5)
    clf.fit(norm.transform(xx),np.concatenate(yy).astype('int32'),sample_weight=sw)
    ir=query_ir.astype(float)
    z,w=features(ir,np.arange(len(y)),*inp)
    out=np.stack([warp(a,p,0.) for a,p in zip(query_s,z[:,:,0].astype(float))])
    # Retain the historical Q test ONLY inside this comparator. Never feed it to V5.
    a=ir[:,20:]
    sd=np.median(abs(np.diff(a,2,axis=1)),1)/(.67449*np.sqrt(6))
    flag=a.std(1)/(sd+1.e-9)<10**(15/20)
    if flag.any():
        f=z[flag]
        prob=clf.predict_proba(norm.transform(f.reshape(-1,f.shape[-1])))[:,1].reshape(f.shape[:2])
        out[flag]=np.stack([render(v,choose(p,'adaptive'),p) for v,p in zip(w[flag]@y,prob)])
    return out

def read_extras(path,role,fit,row):
    """Optional staged files; never fall back to a full-OOF or external release."""
    if not path.exists():return {}
    with np.load(path,allow_pickle=False) as f:
        if str(f['role'].item())!=role or not np.array_equal(f['fit'],fit):
            raise ValueError('control fit scope or role mismatch')
        if not all(np.array_equal(f[k],row[k]) for k in ('i','c')) or np.intersect1d(fit,row['i']).size:
            raise ValueError('control query mismatch')
        ans={}
        for key in CONTROLS:
            if key in ('S','L') or key not in f:continue
            a=f[key]
            if a.shape!=(len(row['i']),625) or not np.isfinite(a).all():
                raise ValueError('control file contains invalid spectra')
            ans[key]=a
        return ans

def controls_for_fold(out,q,panels):
    """panels must come from Fit.row(t,role), which verifies fold membership."""
    if q not in range(4):raise ValueError('outer fold')
    t='0123'.replace(str(q),'')
    if set(panels)!=set(train_roles(t)):raise ValueError('inner roles only')
    root=Path(out)/'inner'/str(q)/'controls';root.mkdir(exist_ok=True,parents=True)
    observed={c:[] for c in CONTROLS}
    for role,d in panels.items():
        train=[r for k,r in panels.items() if k!=role]
        fit=np.unique(np.concatenate([r['i'] for r in train]))
        if len(fit)!=80 or set(fit)&set(d['i']) or any(set(r['species'])&set(d['species']) for r in train):
            raise ValueError('role-specific training bank')
        extra=Path(out)/'inner_controls'/f'q{q}'/(role+'.npz')
        controls=read_extras(extra,role,fit,d)
        controls['S']=d['s']
        controls['L']=nested_l(train,d['feed']['ir'],d['s'])
        np.savez_compressed(root/(role+'.npz'),role=role,fit=fit,i=d['i'],c=d['c'],**controls)
        for key,pred in controls.items():
            if not np.isfinite(pred).all():raise ValueError('nonfinite control')
            observed[key].append(validate_labels(d,pred))
    return {k:summarize(sum(parts,[])) for k,parts in observed.items() if len(parts)==3}

"""Action-conditional suppression model, scoped to the proposal fit.
No reference or gallery can enter the prediction API. All legal SUPs train
this head, the selected SUP alone trains the subsequent cross-fitted risk.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.signal import peak_widths
import sup_menu as sm

NAMES=('prom','relative_height','log_width','log_nearest','log_count','cos_cost',
       'other_max','roughness','coverage','occurrence','conditional','contrast','effective')
OUTCOMES=('saved','lost','last','retrieval_loss')

def feature_rows(s,actions,companion,h,c):
    s=np.asarray(s,float);pk=sm.peak_indices(s)
    if not actions:return np.empty((0,len(NAMES)))
    w=dict(zip(pk,2.*peak_widths(s,pk)[0]))
    ret=[]
    for q in actions:
        k=q.index
        votes=np.zeros(4) if companion is None else np.asarray(companion[k],float)
        if votes.shape!=(4,):raise ValueError('companion support')
        angle=1.-q.spectrum@s/(np.linalg.norm(q.spectrum)*np.linalg.norm(s))
        ret.append([q.prominence,s[k]/max(1.e-8,s.max()),np.log1p(w[k]),
                    np.log1p(2*np.min(np.abs(pk[pk!=k]-k))),np.log1p(len(pk)),
                    np.log1p(1000*max(0,angle)),s[pk[pk!=k]].max(),np.log1p(h*1000),c,*votes])
    x=np.asarray(ret)
    if not np.isfinite(x).all():raise ValueError('nonfinite suppression inputs')
    return x

def outcomes(s,actions,lab):
    old=lab.score(s);hits=set(old.hits)
    ret=np.full(len(actions),np.nan)
    if lab.gallery is not None:
        _,v=lab.gallery.values(np.stack([s]+[a.spectrum for a in actions]))
        ret=((v[0]>.5)&(v[1:]<=.5)).astype(float)
    rows=[]
    for a,bad in zip(actions,ret):
        new=lab.score(a.spectrum)
        lost=bool(hits-set(new.hits))
        rows.append([new.fp<old.fp and not lost and not (bad==1.),lost,
                     bool(hits and not new.hits),bad])
    return np.asarray(rows,float)

@dataclass(frozen=True)
class Effect:
    mean:np.ndarray
    scale:np.ndarray
    beta:np.ndarray
    samples:np.ndarray

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(NAMES) or not np.isfinite(x).all():
            raise ValueError('bad effect input')
        z=np.clip((x-self.mean)/self.scale,-5.,5.)
        p=expit(np.c_[np.ones(len(x)),z]@self.beta)
        # No eligible gallery observations is unknown, not proof of zero risk.
        return p

def fit_arrays(x,y,species,sid,view,allowed):
    x=np.asarray(x,float);y=np.asarray(y,float)
    n=len(x);sp=np.asarray(species);sid=np.asarray(sid);view=np.asarray(view)
    if not n:return None
    if (x.shape!=(n,len(NAMES)) or y.shape!=(n,4) or any(v.shape!=(n,) for v in (sp,sid,view))
        or not set(sp)<=set(allowed) or not np.isfinite(x).all() or not np.isin(y[:,:3],[0,1]).all()
        or not np.isin(y[:,3][~np.isnan(y[:,3])],[0,1]).all()):
        raise ValueError('out-of-role or invalid effects')
    if any(len(set(sp[sid==k]))!=1 for k in set(sid)):raise ValueError('ambiguous specimen')
    def weights(idx):
        # Species / specimen / view / intervention, not one vote per editable peak.
        from collections import Counter
        ids=[(s,i,k) for s,i,k in zip(sp[idx],sid[idx],view[idx])]
        a=Counter(ids);b=Counter((s,i) for s,i,k in a);d=Counter(s for s,i in b)
        return np.asarray([1/(len(d)*d[s]*b[s,i]*a[s,i,k]) for s,i,k in ids])
    w=weights(np.ones(n,bool));mean=w@x;scale=np.sqrt(w@(x-mean)**2)
    # Avoid extrapolating from constant training columns.
    scale[scale<1.e-6]=1.
    z=np.c_[np.ones(n),np.clip((x-mean)/scale,-5.,5.)]
    beta=np.zeros((z.shape[1],4));samples=[]
    for j in range(4):
        mask=np.isfinite(y[:,j]);samples.append([mask.sum(),np.nansum(y[:,j]),len(set(sp[mask]))])
        if not mask.any():continue
        t=y[mask,j];u=z[mask];w=weights(mask)
        if len(set(t))<2 or len(set(sp[mask]))<2:
            # Bounded intercept for a single-class or single-species endpoint.
            m=len(set(sp[mask])); p=(m*(w@t)+.5)/(m+1)
            beta[0,j]=np.log(p/(1.-p));continue
        penalty=np.r_[.001,np.full(x.shape[1],.05)]
        def obj(b):
            a=u@b
            return w@(np.logaddexp(0.,a)-t*a)+.5*penalty@(b*b),u.T@(w*(expit(a)-t))+penalty*b
        opt=minimize(obj,beta[:,j],jac=True,method='L-BFGS-B')
        if not opt.success:raise ArithmeticError(opt.message)
        beta[:,j]=opt.x
    return Effect(mean,scale,beta,np.asarray(samples,int))

def train(rows,allowed):
    from optiqual_route import quality
    xx=[];yy=[];sp=[];sid=[];v=[]
    for r in rows:
        if r.sp not in allowed:raise ValueError('suppression training scope')
        a=r.pre;acts=sm.sup_pool(a.parent)
        if not acts:continue
        h,c=quality(a.pool.inputs['ir'],a.pool.inputs['observed'])
        xx.extend(feature_rows(a.parent,acts,getattr(a,'companion',None),h,c))
        yy.extend(outcomes(a.parent,acts,r.label))
        sp.extend([r.sp]*len(acts));sid.extend([r.sid]*len(acts));v.extend([r.view]*len(acts))
    return fit_arrays(xx,yy,sp,sid,v,allowed)

def nominate(s,keep,effect,companion,h,c):
    """Lower index of risk preferred. Uses the same policy for every view."""
    candidates=sm.sup_pool(s)
    if not candidates or effect is None:return keep,{}
    x=feature_rows(s,candidates,companion,h,c)
    p=effect.predict(x)
    score={}
    info={}
    for a,e in zip(candidates,p):
        saved,lost,last,flip=e
        # Primary signal is learned outcomes, not an unconditional delete rule.
        risk=2*lost+last+(flip if effect.samples[3,2]>=2 else 0.)-saved
        score[a.index]=float(expit(risk+.25*(keep[a.index]-.5)))
        info[a.index]=np.r_[e,1.,float(effect.samples[3,2]>=2)]
    return score,info

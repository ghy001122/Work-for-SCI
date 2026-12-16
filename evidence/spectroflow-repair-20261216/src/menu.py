"""Prediction-side menu. No labels, indices of samples, species, or condition codes."""
import numpy as np
from scipy.signal import peak_prominences
from anchor.anchor import templates, render_line, weak_shift, peak_indices

NAMES=('Q1','Q2','R','P','R2','G7','D','R1')
def make_menu(s, bases, mu, width, valid, amp):
    """Single query; one ADD to S or one protected whole-spectrum ALT.
    Return a stable list. Index -1 always means KEEP(S), outside this list.
    """
    s=np.asarray(s,np.float32)
    b=np.asarray(bases,np.float32)
    if b.shape!=(8,625) or s.shape!=(625,) or not np.isfinite(b).all():
        raise ValueError("invalid input shape or parent")
    old=peak_indices(s)
    strong=old[peak_prominences(s,old)[0]>=.18] if len(old) else old
    z,ht,pos=templates(s,mu,width,valid,amp)
    seen={s.tobytes():-1}; rows=[]
    def save(y,kind,src,k,center,detected,shift,height):
        key=y.tobytes()
        if key in seen:
            if seen[key]>=0:rows[seen[key]]['aliases'].append((src,int(k)))
            return
        if np.min(y)<-1.e-6 or not np.isfinite(y).all():return
        seen[key]=len(rows)
        rows.append(dict(y=y,kind=kind,src=src,k=k,center=center,
                         detected=detected,shift=shift,height=height,aliases=[(src,int(k))]))
    for k in sorted(z):
        offset=weak_shift(b,pos[k])
        save(z[k],'add','template',k,float(mu[k]),pos[k],0.,ht[k])
        if abs(offset)<1e-8:continue
        for factor,name in [(.5,'half'),(1.,'full')]:
            move=factor*offset
            r=render_line(s,mu[k]+move,width[k],ht[k],amp)
            if r is not None:
                save(r[0],'add',name,k,float(mu[k]+move),r[1],move,ht[k])
    for name,y in zip(NAMES,b):
        if y.tobytes()==s.tobytes():continue
        new=peak_indices(y)
        # Exact full-axis peak coordinate protection. Zero-output ALT is never chosen.
        if not len(new) or not set(strong).issubset(new):continue
        save(y,'alt',name,-1,None,None,0.,0.)
    return rows

def numeric_features(s,bases,context,menu,mu,width,bank_family,x,mask):
    """bank_family [K,17] uses rates. Only donor-side or anchor-independent fields.
    mu, width and the unshifted bank_family must share the same family axis.
    """
    if np.size(context)!=2 or bank_family.shape!=(len(mu),17):raise ValueError("use bank_rates_v1")
    x=np.asarray(x);m=np.asarray(mask,bool); s=np.asarray(s)
    ex=np.asarray(bases)[[6,7,4]]
    orig=set(peak_indices(s))
    args=[]
    for a in menu:
        y=a['y'];k=a['k'];present=set(peak_indices(y))
        v=[*np.ravel(context),len(orig),len(present),len(present-orig),len(orig-present),
           s.max(),s.mean(),y.max(),y.mean(),abs(y-s).mean(),abs(y-s).max(),
           *np.mean(abs(y-ex),axis=1),*np.mean(abs(s-ex),axis=1),
           *(a['src']==nm for nm in ('template','half','full',*NAMES))]
        if a['kind']=='add':
            nu=a['center'];j=int(round((nu-180)/2))
            loc=int(round((nu-374)/2))
            ok=nu>374 and 4<=loc<len(x)-4 and m[loc-4:loc+5].all()
            w=x[loc-4:loc+5] if ok else np.zeros(9)
            # Original voting, hit rate, coverage rate, and unknown flag are invariant to parent.
            v.extend([nu/1428,mu[k]/1428,width[k]/20,a['shift']/8,a['height'],
                      (a['detected']-nu)/8,s[j],*ex[:,j],ok,w.max(),w.mean(),w[4],
                      np.mean(abs(np.diff(w,2))),*bank_family[k,[4,5,7,8,16]]])
        else:
            v.extend([0.]*20)
        args.append(v)
    feat=np.asarray(args,dtype=np.float32).reshape(len(menu),49)
    if not np.isfinite(feat).all():raise ValueError("non-finite predictive feature")
    return feat

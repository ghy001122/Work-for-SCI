"""Candidate generation and IR-only scoring on the original physical axes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from physpec_bridge.geometry import spans, RAMAN, IR

LOG = np.geomspace(IR[0], IR[-1], 1024)
ZERO = np.zeros_like(RAMAN)
X = np.arange(len(RAMAN))
BAND_NAMES = ('full','low','high')

def ramp(x):
    return .5 - .5*np.cos(np.pi*np.clip(x,0,1))

def band_weights():
    ends = ramp((RAMAN-374)/48)*ramp((1428-RAMAN)/48)
    split = ramp((RAMAN-826)/48)
    return np.stack([ends,ends*(1-split),ends*split])

WINDOW = band_weights()

def log_channels(x,mask):
    out=np.zeros((4,len(LOG)),np.float32)
    for lo,hi in spans(mask):
        use=np.flatnonzero((LOG>=IR[lo])&(LOG<=IR[hi-1]))
        if not len(use):
            continue
        vals=np.interp(LOG[use],IR[lo:hi],x[lo:hi])
        out[0,use]=vals
        if len(use)>1:
            out[1,use]=np.gradient(vals)
        out[2,use]=1
        out[3,use[[0,-1]]]=1
    return out

def raman_ir(x,m):
    a=np.zeros(len(RAMAN)); mask=np.zeros(len(RAMAN),bool)
    use=RAMAN>=IR[0]
    a[use]=x[:use.sum()];mask[use]=m[:use.sum()]
    return a,mask

def support_window(mask,band):
    active=mask & (WINDOW[band]>0)
    win=np.zeros(len(RAMAN))
    for l,r in spans(active):
        xx=RAMAN[l:r]
        win[l:r]=WINDOW[band,l:r]*ramp((xx-xx[0])/48)*ramp((xx[-1]-xx)/48)
    return win

def deformation(win,k,kind):
    if k==0:
        return ZERO
    nonlinear=24*np.tanh(RAMAN*np.expm1(.025*k/3*win)/24)
    active=win>0
    if not active.any():
        return ZERO
    if kind==1:
        scale=min(24.,np.median(abs(nonlinear[active]))/np.median(win[active]))
        delta=np.sign(k)*scale*win
    else:
        delta=nonlinear
    for mult in (1,.5,.25,.125):
        if np.all(np.diff(RAMAN+mult*delta)>0):
            return mult*delta
    return None

def push(real,mask,delta):
    dest=X+delta/2
    low=np.floor(dest).astype(int)
    fraction=dest-low
    high=low+(fraction>0)
    if high.max()>=len(real) or low.min()<0 or np.any(mask & (~mask[low]|~mask[high])):
        raise ValueError('Transport outside observed source segment')
    out=(np.bincount(low,weights=real*(1-fraction),minlength=len(real))+
         np.bincount(high,weights=real*fraction,minlength=len(real)))
    if abs(out.sum()-real.sum())>1e-8 or out.min() < -1e-12:
        raise ArithmeticError('Transport violates nonnegative mass conservation')
    return out

def correlation(q,qm,dx,dm,delta,band,common):
    pos=X+delta*.5
    left=np.floor(pos).astype(int); right=np.ceil(pos).astype(int)
    mask=common & dm & qm[left] & qm[right] & (WINDOW[band]>.02)
    if mask.sum()<32:
        return np.zeros(3)
    obs=q[left]+(pos-left)*(q[right]-q[left])
    def corr(a,b):
        a=a-a.mean();b=b-b.mean(); return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
    edge=mask[1:] & mask[:-1]
    level=corr(obs[mask],dx[mask])
    deriv=corr(np.diff(obs)[edge],np.diff(dx)[edge]) if edge.sum()>=8 else 0.
    support=mask.sum()/max((WINDOW[band]>.02).sum(),1)
    return np.array([level,deriv,support])

def build(query,qmask,permutations,donors,gain,background):
    """Each donor supplies IR, IR mask, observed Raman, coverage, fill spectrum, amplitude."""
    query_pairs=[raman_ir(query,qmask)]+[raman_ir(x,m) for x,m in permutations]
    scaled=[]; sources=[]; coverage=[]; irs=[]; masks=[]
    for dx,dm,y,ym,fill,amp in donors:
        if np.any(y[ym]<-1e-10):
            raise ValueError('Negative donor values outside original signal definition')
        real=amp*np.where(ym,y,0).astype(float); filled=amp*np.where(ym,0,fill).astype(float)
        scaled.append(real+filled); sources.append(real);coverage.append(ym)
        a,m=raman_ir(dx,dm);irs.append(a);masks.append(m)
    anchor=gain*scaled[0]+.10*np.asarray(background,float)
    spectra=[anchor]; meta=[[0,0,0,0]]; feat=[np.zeros((len(query_pairs),14))]
    allowed=(RAMAN>374) & (RAMAN<1428)
    seen=set()
    for j,src in enumerate(sources):
        bands=[0,1,2] if j==0 else [1,2]
        for band in bands:
            common=coverage[j] & masks[j] & masks[0] & coverage[0]
            valid=allowed & common & query_pairs[0][1]
            win=support_window(valid,band)
            weight=WINDOW[band]*common
            if not np.any(win>0):
                continue
            base=np.stack([correlation(q,m,irs[0],masks[0],ZERO,band,common) for q,m in query_pairs])
            for kind,k in [(0,0)]+[(kind,k) for kind in (1,2) for k in (-1,1,-2,2,-3,3)]:
                if not kind and j==0:
                    continue
                shift=deformation(win,k,kind)
                if shift is None or (kind and not np.any(shift)):
                    continue
                spec=scaled[j] if not kind else scaled[j]+(push(src,coverage[j],shift)-src)
                pred=anchor+gain*(spec-scaled[0])*(weight if band else 1)
                if np.array_equal(pred,anchor): continue
                key=(j,band,shift.tobytes())
                if key in seen: continue
                seen.add(key)
                if not np.array_equal(pred[RAMAN<=374],anchor[RAMAN<=374]) or pred.min()<-1.e-9:
                    raise ValueError('Changed blind zone or produced negative output')
                s=np.stack([correlation(q,m,irs[j],masks[j],shift,band,common) for q,m in query_pairs])
                delta=(s[:,:2]-base[:,:2])*np.minimum(s[:,2],base[:,2])[:,None]
                disp=shift[win>0]
                stats=[j/4,band/2,kind/2,k/3,np.median(disp)/24,
                       np.percentile(abs(disp),95)/24,abs(disp).max()/24,
                       np.mean(src[win>0]),np.std(src[win>0])]
                feat.append(np.column_stack([delta,s,np.tile(stats,(len(s),1))]))
                spectra.append(pred);meta.append([j,band,kind,k])
    # Stable, predeclared tie order applies to all policies.
    order=sorted(range(1,len(meta)),key=lambda n:(abs(feat[n][0,4+1+4]),meta[n][0],*meta[n][1:],n))
    order=[0]+order
    return np.stack(spectra)[order],np.asarray(meta,dtype=np.int16)[order],np.stack(feat)[order].astype('f')

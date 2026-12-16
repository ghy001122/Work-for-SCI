"""Frozen 'both' rule from the project's PhysRoute-PSG diagnostic (probe.py).
Uses only the prediction-side risk percentile, current expert spectra and masks.
Import the frozen PSG src directory before using this module.
"""
import numpy as np
from scipy.signal import peak_widths
from frozen_geometry import RAMAN, segment_indices

def _peaks(y):
    ix,p=segment_indices(y,0.10)
    return RAMAN[ix],p['prominences']

def _width(y,mu):
    return 2.*peak_widths(y,[int((mu-180)//2)])[0][0]

def _line(mu,w):
    z=np.abs((RAMAN-mu)/w)
    return (.4/(1.+4*z*z)+.6*np.exp(-4*np.log(2)*z*z))*(.5+.5*np.cos(np.pi*np.clip(z-2,0,1)))

def repair(ys,idx,risk,sig,fill,support):
    """One spectrum. sig/fill/support refer only to the chosen anchor."""
    if not np.isfinite(risk) or not 0. <= risk <= 1.:
        raise ValueError("rebuild the risk percentile from the legal fit scope")
    old=ys[idx].astype(float)
    if .25<risk<.75:
        return old,False
    p,prom=_peaks(old)
    left,right=[i for i in range(3) if i!=idx]
    a,h=_peaks(ys[left])
    b,g=_peaks(ys[right])
    if risk>=.75:
        measured=np.maximum(0,sig-fill)*support
        y=old.copy()
        for nu,value in zip(p,prom):
            if np.any(abs(a-nu)<=8) or np.any(abs(b-nu)<=8):
                continue
            ker=_line(nu,_width(old,nu))
            y-=.20*np.minimum(measured,value*ker)
        y=np.maximum(y,old-.20*measured)
        return y,not np.array_equal(y,old)
    pool=[]
    for x,s in zip(a,h):
        for t,r in zip(b,g):
            if abs(x-t)>8 or np.any(abs(x-p)<=8) or np.any(abs(t-p)<=8):
                continue
            pool.append((-min(s,r),(x+t)/2.,(_width(ys[left],x)+_width(ys[right],t))/2.))
    for _,nu,w in sorted(pool):
        y=old+.12*_line(nu,w)
        q,_=_peaks(y)
        if len(q)==len(p)+1 and np.isin(p,q).all():
            return y,True
    return old,False

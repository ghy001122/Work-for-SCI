"""Query-dependent descriptors on observed continuous IR segments."""
import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks, savgol_filter
from .geometry import IR, RAMAN, spans, band


def sg(signal, mask):
    deriv = np.zeros(len(signal))
    ok = np.zeros(len(signal), bool)
    for left, right in spans(mask):
        if right-left>=9:
            deriv[left:right] = savgol_filter(signal[left:right],9,2,deriv=1,delta=2.)
            ok[left:right] = True
    return deriv, ok


class QueryFeatures:
    def __init__(self, query, donor, basis):
        self.x, m = query
        dx, dm = donor
        m, dm = m.astype(bool), dm.astype(bool)
        self.common = m & dm
        self.m = m
        self.dx, a = sg(self.x,m)
        self.dd, b = sg(dx,dm)
        self.sg_mask = a & b
        self.global_ir = np.zeros(8)
        edges = [374,800,1200,1600,4002]
        for i,(l,r) in enumerate(zip(edges,edges[1:])):
            sel = (IR>=l)&(IR<r)
            valid = sel & self.common
            self.global_ir[i+4] = valid.sum()/sel.sum()
            if valid.any():
                self.global_ir[i] = np.sqrt(np.square(self.x[valid]-dx[valid]).mean())
        self.activations = np.zeros(16)
        if m.any():
            # Fit all available IR factors and expose only the 16 paired factors.
            xw = np.asarray(basis[:,m].T, float)
            active = np.linalg.norm(xw,axis=0)>1e-10
            if active.any():
                weights = np.zeros(len(active))
                weights[active] = nnls(xw[:,active],self.x[m].astype(float),maxiter=1000)[0]
                self.activations = weights[:16]
        peaks = []
        self.spans = spans(m)
        for l,r in self.spans:
            ix,props = find_peaks(self.x[l:r],prominence=0.)
            peaks.extend(zip(props["prominences"].tolist(), IR[l+ix].tolist()))
        self.top3 = [k for _,k in sorted(peaks,key=lambda v:(-v[0],v[1]))[:3]]
        self.cache = {}

    def local(self,nu):
        if nu in self.cache:
            return self.cache[nu]
        v = np.zeros(44)
        v[:8] = self.global_ir
        for k,w in enumerate((12,32)):
            seg = self.sg_mask & (abs(IR-nu)<=w)
            if seg.sum()>=2:
                a,b = self.dx[seg],self.dd[seg]
                aa,bb=a-a.mean(),b-b.mean()
                den = np.linalg.norm(aa)*np.linalg.norm(bb)
                if den>1e-14:
                    v[8+k],v[10+k] = aa@bb/den,1
        v[12:28] = self.activations
        if nu>=800:
            windows=[2*nu]
            for a in self.top3:
                windows.extend((a+nu,a-nu))
            for j,centre in enumerate(windows):
                for l,r in self.spans:
                    if IR[l]<=centre<=IR[r-1]:
                        lo=max(l,int(np.searchsorted(IR,centre-32)))
                        hi=min(r,int(np.searchsorted(IR,centre+32,side="right")))
                        weights=np.exp(-.5*((IR[lo:hi]-centre)/8.)**2)
                        v[28+j]=weights@self.x[lo:hi]/weights.sum()
                        v[35+j]=1.
                        break
        v[42] = band(nu)
        local = abs(IR-nu)<=8
        v[43] = self.common[local].mean() if local.any() else 0.
        self.cache[nu]=v
        return v


def foundation_local(base, support, idx):
    l,r = next((l,r) for l,r in spans(support) if l<=idx<r)
    lo,hi = max(l, idx-4), min(r,idx+5)
    a,b = base[lo:idx],base[idx+1:hi]
    z = base[lo:hi]
    return (base[idx],z.mean(),z.std(),z.max(),
            a.mean() if len(a) else base[idx],b.mean() if len(b) else base[idx],
            (base[idx]-base[lo])/(2*(idx-lo)) if idx>lo else 0.,
            (base[hi-1]-base[idx])/(2*(hi-1-idx)) if hi>idx+1 else 0.)

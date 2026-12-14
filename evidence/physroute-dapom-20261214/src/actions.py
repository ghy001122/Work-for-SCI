"""Prediction-only A3/G7/H7 operator bank (protocol §§2–4).

All indices are on the 625-bin prediction axis; separate from target geometry.
The only quantities read from the old role are REQUIRED.  The virtual slot 0
on an all-missing row carries the historical background and is NOT an expert.
"""
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from scipy.signal import find_peaks

sys.path.append(str(Path(__file__).resolve().parents[2]/"rpa-former-20261212"/"src"/"vendor"))
from physpec_bridge.geometry import RAMAN, segment_indices, peak_records, component_parts

REQUIRED = ("ys", "sig", "fill", "bg", "support", "legal", "amp")
EXPERT = np.array([0,1,1,1,2,2,2])
ZERO = np.array([0,1,4])
ZERO_OF = ZERO[EXPERT]
NONZERO = (2,3,5,6)
CAP = 1.25
NC = 160


def peaks(x, h=.10):
    return segment_indices(np.asarray(x, float), h)[0]


def equal_with_tol(a,b):
    return len(a)==len(b) and all(abs(x-y)<=4 for x,y in zip(a,b))


def thresholds(y):
    """All possible sets on positive prominence, with stable height priority.

    Masking out low-prominence maxima *before* suppression is essential.
    Never assume that sets are nested or that distances are transitive.
    """
    y=np.asarray(y,float)
    ix, pr=find_peaks(y,prominence=0)
    yield ()
    p=pr["prominences"]
    order=np.argsort(-y[ix],kind="stable")
    # Python integer masks span all 625 bins and avoid 625 writes per event.
    centres=[int(i) for i in ix]
    blocks=[(127 << j) >> 3 for j in centres]
    bits=[1<<j for j in centres]
    for h in np.unique(p[p>0])[::-1]:
        used=0
        keep=[]
        for r in order[p[order]>=h]:
            if not (bits[r]&used):
                keep.append(centres[r])
                used |= blocks[r]
        yield tuple(sorted(keep))


class _Events:
    def __init__(self, y):
        self.y=y
        self.fixed=tuple(peaks(y))
        self.by_count=None

    def contains(self, dest):
        if not len(dest) or equal_with_tol(self.fixed,dest):
            return True
        if self.by_count is None:
            self.by_count=defaultdict(list)
            for event in thresholds(self.y):
                self.by_count[len(event)].append(event)
        return any(equal_with_tol(event,dest) for event in self.by_count[len(dest)])


def _parts(obs,mask):
    region=mask & (RAMAN>374)
    records=peak_records(obs,region,.04)
    # Keep original order for Q summation. P now occupies column zero.
    if records:
        p=min(range(len(records)), key=lambda j:(abs(records[j].prominence-.10),records[j].index))
        records.insert(0,records.pop(p))
    return records, component_parts(obs,region,records)


def _exchange(parts):
    if len(parts)<2:
        return
    P,Q=parts[0],parts[1:].sum(0)
    A,B=P.sum(),Q.sum()
    if min(A,B)<=1e-10:
        return
    v=P/A-Q/B
    for m in (-min((1-1/CAP)*A,(CAP-1)*B),min((CAP-1)*A,(1-1/CAP)*B)):
        yield m,m/A,m/B,m*v


def _init(y,legal):
    n=len(y)
    slots=(n,7)
    use=np.zeros(slots,bool)
    use[:,ZERO]=legal
    use[~legal.any(1),0]=True
    return dict(y=y[:,EXPERT].copy(),legal=use,dup=np.full(slots,-1,np.int8),
                type=np.zeros(slots,np.int8),rho=np.ones(slots),logrho=np.zeros(slots),
                clip=np.zeros(slots,bool),mA=np.zeros(slots),mB=np.zeros(slots),m=np.zeros(slots),
                own=np.ones(slots,bool),any=np.ones(slots,bool),changed=np.zeros(slots,bool),
                changed_exact=np.zeros(slots,bool),shifted=np.zeros(slots,bool))


def _dedup(bank,i):
    """Retain duplicate legal zero roles, suppress duplicate nonzero slots."""
    row=bank["y"][i]
    use,dup=bank["legal"][i],bank["dup"][i]
    existing=[]
    for slot in (*ZERO,*NONZERO):
        if not use[slot]:
            continue
        same=next((j for j in existing if np.array_equal(row[j],row[slot])),None)
        if same is not None:
            dup[slot]=same
            if slot in NONZERO:
                use[slot]=False
        else:
            existing.append(slot)


def _response(bank,i,slot,k,events,valid):
    dest=tuple(peaks(bank["y"][i,slot]))
    own=events[k].contains(dest)
    bank["own"][i,slot]=own
    bank["any"][i,slot]=own or any(events[j].contains(dest) for j in valid if j!=k)
    original=events[k].fixed
    bank["changed"][i,slot]=not equal_with_tol(original,dest)
    bank["changed_exact"][i,slot]=original!=dest
    # A nearby, nonidentical maximum is a descriptor, not a mode assignment.
    bank["shifted"][i,slot]=any(j not in original and any(abs(j-l)<=4 for l in original) for j in dest)


def generate(z):
    """Batched input, batched numeric arrays only. Type 0/1/2=zero/gain/exchange.

    G_/H_own and _any=True indicate reproducibility, *_changed is the
    equal-cardinality ±4-bin definition. *_dup=-1 iff no duplicate recorded.
    relative[N,3] is the H branch *before* deduplication; all component
    geometry is [N,3,NC], P first, then Q, centres=-1 denotes padding.
    windows are inclusive, and areas are sums on the discrete grid.
    """
    y,sig,fill,bg,support,legal,amp=(np.asarray(z[k]) for k in REQUIRED)
    n=len(y)
    assert y.shape==sig.shape==fill.shape==support.shape==(n,3,625)
    assert bg.shape==(n,625) and amp.shape==legal.shape==(n,3)
    assert y.dtype.kind=="f" and np.isfinite(y).all() and np.min(y)>=-1e-7
    support,legal=support.astype(bool),legal.astype(bool)
    sig,bg=sig.astype(float),bg.astype(float)
    observed=np.where(support,sig,0.)
    err_y=np.max(np.abs(y-(bg[:,None]+sig)),axis=(1,2))
    err_s=np.max(np.abs(sig-(observed+fill)),axis=(1,2))
    err_f=np.max(np.abs(np.where(support,fill,0.)),axis=(1,2))
    assert max(err_y.max(),err_s.max(),err_f.max())<=5e-7, (err_y.max(),err_s.max(),err_f.max())
    G,H=_init(y,legal),_init(y,legal)
    comps=(n,3,NC)
    out=dict(background=~legal.any(1),err_y=err_y,err_s=err_s,err_f=err_f,
             centres=np.full(comps,-1,np.int16),areas=np.zeros(comps),
             left=np.full(comps,-1,np.int16),right=np.full(comps,-1,np.int16),
             prominence=np.zeros(comps),width_bins=np.zeros(comps),
             relative=np.zeros((n,3),bool),possible=np.zeros((n,3),bool),
             sum_err64=np.zeros((n,3)),sum_err_cast=np.zeros((n,3)))
    for i in range(n):
        valid=np.flatnonzero(legal[i])
        if not len(valid):
            assert np.max(abs(y[i,0]-bg[i]))<=5e-7
            continue
        events={j:_Events(y[i,j]) for j in valid}
        for k in (1,2):
            a=float(amp[i,k])
            if not legal[i,k] or not np.isfinite(a) or a<=0:
                continue
            start=ZERO[k]+1
            pair=slice(start,start+2)
            for slot,factor in enumerate((1/CAP,CAP),start):
                raw=a*factor
                clipped=min(2.,max(.025,raw))
                rho=clipped/a
                G["type"][i,slot]=1
                G["legal"][i,slot]=True
                G["clip"][i,slot]=clipped!=raw
                if abs(rho-1.)>1e-10:
                    G["rho"][i,slot]=rho
                    G["logrho"][i,slot]=np.log(rho)
                    G["y"][i,slot]=bg[i]+rho*sig[i,k]
                    _response(G,i,slot,k,events,valid)
            obs=observed[i,k]
            mask=support[i,k]
            rec,parts=_parts(obs,mask)
            if rec:
                sl=i,k,slice(0,len(rec))
                out["centres"][sl]=[p.index for p in rec]
                out["areas"][sl]=parts.sum(1)
                out["left"][sl]=[p.left for p in rec]
                out["right"][sl]=[p.right for p in rec]
                out["prominence"][sl]=[p.prominence for p in rec]
                out["width_bins"][sl]=[p.width/2 for p in rec]
            for slot,(m,ma,mb,dy) in enumerate(_exchange(parts),start):
                out["possible"][i,k]=True
                assert .8-1e-12<=1+ma<=1.25+1e-12 and .8-1e-12<=1-mb<=1.25+1e-12
                assert abs(dy.sum())<=1e-9 and np.min(obs+dy)>=-1e-7
                H["type"][i,slot]=2
                H["legal"][i,slot]=True
                H["m"][i,slot],H["mA"][i,slot],H["mB"][i,slot]=m,ma,mb
                H["y"][i,slot]=y[i,k]+dy
                cast=H["y"][i,slot].astype(float)-y[i,k]
                assert np.all(cast[~mask | (RAMAN<=374)]==0)
                assert abs(cast.sum())<=1e-6*max(1,np.abs(y[i,k]).sum(dtype=float))
                out["sum_err64"][i,k]=max(out["sum_err64"][i,k],abs(dy.sum()))
                out["sum_err_cast"][i,k]=max(out["sum_err_cast"][i,k],abs(cast.sum()))
                _response(H,i,slot,k,events,valid)
            out["relative"][i,k]=not H["own"][i,pair].all()
            if not out["relative"][i,k]:
                for key in G:
                    H[key][i,pair]=G[key][i,pair]
        for b in (G,H):
            _dedup(b,i)
    for key,b in (("G",G),("H",H)):
        assert np.array_equal(b["y"][:,ZERO],y) and b["legal"].any(1).all()
        assert np.isfinite(b["y"]).all() and b["y"].min()>=-1e-7
        out.update({key+"_"+name:x for name,x in b.items()})
    return out


def selftest():
    """Synthetic acceptance checks only. No corpus or target access."""
    n=10
    sig=np.zeros((n,3,625),"f")
    support=np.ones_like(sig,bool)
    legal=np.ones((n,3),bool)
    amp=np.ones((n,3))
    bg=np.zeros((n,625))
    # Exchange reverses which single peak is detected, impossible by gain.
    sig[0,:,200]=.098
    sig[0,:,300]=.110
    sig[1,:,200]=.18                           # singleton
    support[2]=False
    support[2,:,100:102]=True                 # only a two-bin observed run
    sig[2,:,100:102]=.18
    sig[3,:,240]=.11
    amp[3,1:]=[.025,2.]                       # both amplitude limits
    bg[4,114]=.18
    legal[4]=False
    support[4]=False                          # background passthrough
    sig[5,:,150]=.12
    amp[5,1:]=[np.nan,0.]                     # no nonzero actions
    sig[6]=sig[0]
    sig[6,:,97]=.1                            # protected Raman=374
    support[6,:,215:270]=False
    sig[6,:,230]=.17                          # donor gap (fill)
    bg[6,345]=.2
    sig[7,:,150]=.065                         # copy of another zero slot
    sig[7,0,150]=sig[7,1,150].astype(float)*CAP
    sig[8,:,200]=.11
    sig[8,:,300]=.30                          # both actions reproducible
    # row 9 is true silence
    y=(sig+bg[:,None]).astype("f")
    z=dict(sig=sig,bg=bg,fill=np.where(support,0.,sig),ys=y,support=support,legal=legal,amp=amp)
    a=generate(z)
    assert a["relative"][0,1:].all() and a["relative"][6,1:].all()
    assert a["H_m"][0,2]<0<a["H_m"][0,3] and not a["H_any"][0,3]
    assert a["H_dup"][0,6]==3 and a["H_dup"][0,4]==0 and a["H_legal"][0,4]
    assert not a["possible"][[1,2,3,4,5,9]].any()
    assert a["possible"][8,1] and not a["relative"][8,1]
    assert np.array_equal(a["H_y"][8],a["G_y"][8])
    assert a["G_dup"][7,3]==0
    assert a["background"][4] and a["H_legal"][4].tolist()==[True]+[False]*6
    assert not a["G_legal"][[5,9]][:,NONZERO].any()
    assert a["G_clip"][3,[2,6]].all() and not a["G_legal"][3,[2,6]].any()
    assert a["G_legal"][3,[3,5]].all()
    assert np.array_equal(a["H_y"][6,3,[97,230,345]],y[6,1,[97,230,345]])
    assert equal_with_tol([10,33],[14,29]) and not equal_with_tol([10,33],[15,29])
    assert not equal_with_tol([10,33],[14])
    # Include ties and interacting maxima. Reapply the frozen implementation
    # independently for every threshold, checking the integer-mask shortcut.
    rng=np.random.default_rng(2026)
    events=0
    for _ in range(12):
        x=rng.integers(0,16,625).astype(float)/16.
        pr=find_peaks(x,prominence=0)[1]["prominences"]
        ref=[()]+[tuple(peaks(x,h)) for h in np.unique(pr[pr>0])[::-1]]
        assert list(thresholds(x))==ref
        events+=len(ref)-1
    return dict(rows=n,synthetic_only=True,zero_slots=ZERO.tolist(),
                event_spectra=12,positive_events=events,pass_all=True,
                exchange_error64=float(a["sum_err64"].max()),
                exchange_error_cast=float(a["sum_err_cast"].max()),
                tests=["empty","single","short","clip","nonfinite_amp","background",
                       "dedup","gap","protected","exchange","scalar_fallback","event_order"])


if __name__=="__main__":
    import json
    print(json.dumps(selftest(),indent=2))

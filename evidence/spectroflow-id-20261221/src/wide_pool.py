"""Visible-only Raman proposals for one IR query. No training labels enter.

The role adapter supplies only eligible training donors and a training-fold
cap. Donor groups are opaque training species labels, never the query class.
No top-k truncation or inference on other views is performed here. Coverage
and counts refer to these donors, not the historical global bank_rates_v1.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
from scipy.signal import peak_widths, find_peaks

if __package__:
    from . import sup_menu as sm
    from .lightglue_spec import tri_graph, pack_sources
else:
    import sup_menu as sm
    from lightglue_spec import tri_graph, pack_sources

AX=sm.AXIS
IR=np.arange(374.,4002.,2.)


def _binary(a, shape):
    a=np.asarray(a)
    if a.shape != shape or not np.isin(a,(0,1)).all():
        raise ValueError(f"expected binary mask of shape {shape}")
    return a.astype(bool)


def _segments(m):
    return np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2)


def _records(y,m,threshold=.10):
    """Separate detection and FWHM on each uninterrupted interval."""
    out=[]
    for l,r in _segments(m):
        a=y[l:r]
        if threshold==.10:
            k,p=sm._peaks(a)
        else:
            k,p=find_peaks(a,prominence=threshold)
        if len(k):
            widths=2*peak_widths(a,k,rel_height=.5)[0]
            for i,h,w in zip(k,p['prominences'],widths):
                out.append((int(l+i),float(h),float(w),float(a[i])))
    return out


def _groups(keys,n):
    a=np.asarray(keys,dtype=object)
    if a.shape!=(n,) or not all(isinstance(v,(str,int,np.integer)) and
            not isinstance(v,(bool,np.bool_)) and str(v).strip() for v in a):
        raise ValueError("one nonempty legal training group label per donor")
    # Local numbering avoids depending on the absolute training catalog.
    lookup={}
    return np.array([lookup.setdefault(k,len(lookup)) for k in a],int)


def _incidence(index,records,masks,grp,w):
    """One vote per species. Group support uses real contiguous observations.

    +1 if an observed peak in the same valid segment is within +/-8 cm^-1.
    -1 if at least one specimen covers the whole window and none is positive.
     0 otherwise; complementary holes in different records never 'fill' a gap.
    Weight per species = maximum retrieval weight of its specimens.
    """
    n=len(index)
    G=int(grp.max()+1) if len(grp) else 0
    plus=np.zeros((n,G),bool);complete=np.zeros_like(plus)
    strength=np.zeros((n,G));mass=np.zeros(G)
    near=index[:,None]+np.arange(-4,5)
    clipped=near.clip(0,len(AX)-1)
    for j,(r,m,g) in enumerate(zip(records,masks,grp)):
        mass[g]=max(mass[g],w[j])
        complete[:,g]|=((near==clipped)&m[clipped]).all(1)
        # The grid ends of each observed component block cross-gap votes.
        seg=np.cumsum(~m)
        connected=(seg[clipped]==seg[index,None])&m[clipped]&m[index,None]
        pk=np.zeros(len(AX),bool);amp=np.zeros(len(AX))
        for k,pr,b,h in r:
            pk[k]=True
            amp[k]=max(0.,h)
        plus[:,g]|=(connected&pk[clipped]).any(1)
        strength[:,g]=np.maximum(strength[:,g],np.max(amp[clipped]*connected,axis=1))
    panel=np.where(plus,1,np.where(complete,-1,0)).astype('int8')
    if len(mass):
        mass=mass/mass.sum()
    return panel, strength, mass


class DonorTable:
    """One immutable lookup per training bank. Indices are detected grid positions.
    Keep exact continuous-center eligibility for later, including near ties.
    """
    def __init__(self,y,mask,names):
        a=np.asarray(y)
        if a.ndim!=2 or a.shape[1]!=625:raise ValueError('bank shape')
        self.mask=_binary(mask,a.shape)
        self.y=np.where(self.mask,a,0.).astype(float)
        if not np.isfinite(self.y).all() or (self.y<0).any():raise ValueError('bad donor')
        self.names=np.array(names,copy=True)
        self.groups=_groups(names,len(a))
        self.raw=[_records(v,m) for v,m in zip(self.y,self.mask)]
        self.votes,self.strength,_=_incidence(np.arange(len(AX)),self.raw,self.mask,
                                            self.groups,np.ones(len(a)))
        p,n=(self.votes>0).astype(float),(self.votes<0).astype(float)
        pp,nn,pn=p@p.T,n@n.T,p@n.T
        c=pp+nn+pn+pn.T
        w=(c/(c+10.))*np.log((pp+.5)*(nn+.5)/((pn+.5)*(pn.T+.5)))
        self.edges=np.stack([w,c],axis=-1).astype('f')
        self.edges.flags.writeable=False

    def incidence(self,index,weights):
        mass=np.zeros(self.votes.shape[1])
        if len(mass):
            np.maximum.at(mass,self.groups,weights)
            mass/=mass.sum()
        return self.votes[index],self.strength[index],mass


class _Inputs(Mapping):
    """Do not retain an F² graph and a second F² integer copy per view."""
    def __init__(self,data,index,mu,panel,edges):
        self._data=data;self._index=index;self._mu=mu;self._panel=panel;self._edges=edges
    def __len__(self):return len(self._data)+1
    def __iter__(self):
        yield from self._data
        yield 'graph'
    def __getitem__(self,key):
        if key!='graph':return self._data[key]
        if self._edges is None:
            a=tri_graph(self._panel.T,self._mu)
        else:
            j=self._index
            a=self._edges[j[:,None],j[None,:]]
            a[np.abs(self._mu[:,None]-self._mu[None,:])<=16.]=0.
        v=self._data['valid']
        a[~v]=0.;a[:,~v]=0.
        return a


@dataclass(frozen=True,eq=False)
class Pool:
    inputs: Mapping             # numpy network inputs; no leading batch axis
    keep: np.ndarray         # true for S anchor rows
    index: np.ndarray        # zero-based full-axis detected point
    mu: np.ndarray           # original template center in cm^-1
    width: np.ndarray
    height: np.ndarray
    family: np.ndarray       # competing templates with same detection share one id
    simple: np.ndarray       # physical ranking comparator, not a calibrated probability
    panel: np.ndarray        # signed [row, training species]
    aliases: tuple           # source tags for each unique rendered line

    @property
    def support(self):return self.inputs["graph"][...,1].astype(int)

    def proposals(self,keep_probability,score,probs=None):
        """Return kwargs for sup_menu.build_menu; use 3-seed ensemble on common rows."""
        n=len(self.mu)
        keep_probability=np.asarray(keep_probability,dtype=float)
        score=np.asarray(score,dtype=float)
        if keep_probability.shape!=(n,) or score.shape!=(n,) or not np.isfinite(keep_probability[self.keep]).all() or not np.isfinite(score[self.inputs['valid'] & ~self.keep]).all():
            raise ValueError("need one prediction per row of this pool")
        if not ((0<=keep_probability[self.keep])&(keep_probability[self.keep]<=1)).all():
            raise ValueError("anchor retention probabilities out of range")
        if probs is not None:
            probs=np.asarray(probs,dtype=float)
            if probs.shape!=(n,18):
                raise ValueError("use 17 residual bins plus null")
        kp={int(self.index[k]):float(keep_probability[k]) for k in np.flatnonzero(self.keep)}
        lines=[sm.Line(int(self.family[k]),float(self.mu[k]),float(self.width[k]),
                       float(self.height[k]),float(score[k]),None if probs is None else probs[k])
               for k in np.flatnonzero(self.inputs['valid'] & ~self.keep)]
        return dict(keep_prob=kp,lines=lines)


def build_pool(x,mask,S,experts,donor_y,donor_mask,donor_group,*,
               cap,donor_weights=None,extra=None,expert_prom=.05,table=None):
    """Build the untruncated bank for one view.

    x,mask: visible 1814-point IR and binary mask, using role-specific scaling.
    S: 625-point parent, experts: name->spectrum or [E,625]. Deduplicate.
    donor_y, donor_mask: [D,625] eligible training Raman and observation bits.
    donor_group: [D] local training species key; donor_weights: optional
    nonnegative [D] retrieval weights. Pass extra=[(mu,width),...] to retain
    legacy role-legal families. All dimensions are variable, no query target
    arguments exist. Peak observations for experts can be weak (.05 by
    default); anchors, donor detections and all release checks use .10.
    """
    m=_binary(mask,IR.shape)
    x=np.asarray(x,dtype='f')
    if x.shape!=IR.shape or not np.isfinite(x[m]).all():
        raise ValueError("invalid visible IR")
    if not np.isfinite([cap,expert_prom]).all() or cap<=0 or expert_prom<=0:
        raise ValueError("invalid cap or prominence")
    x=np.where(m,x,0.).astype('f')
    s=sm._spectrum(S)
    y=np.asarray(donor_y)
    if y.ndim!=2 or y.shape[1]!=len(AX):
        raise ValueError("need [D,625] donor spectra")
    dm=_binary(donor_mask,y.shape)
    if not np.isfinite(y[dm]).all() or (y[dm]<0).any():
        raise ValueError("donor RMS scaling must be finite and nonnegative on support")
    y=np.where(dm,y,0.).astype(float)
    G=_groups(donor_group,len(y))
    w=np.ones(len(y)) if donor_weights is None else np.asarray(donor_weights,float)
    if w.shape!=(len(y),) or not np.isfinite(w).all() or (w<0).any() or (len(w) and w.sum()<=0):
        raise ValueError("invalid donor weights, pass only eligible training donors")
    ext=np.empty((0,2)) if extra is None else np.asarray(extra,float)
    if ext.size==0:ext=np.empty((0,2))
    if ext.ndim!=2 or ext.shape[1]!=2 or not np.isfinite(ext).all() or (ext[:,1]<=0).any():
        raise ValueError("extra consists of valid center, width pairs")
    if np.any((ext[:,0]<AX[0])|(ext[:,0]>AX[-1])):
        raise ValueError("extra center outside Raman axis")
    full=np.ones_like(s,bool)
    experts=experts.items() if isinstance(experts,Mapping) else enumerate(experts)
    # The same background instance repeated under aliases adds no evidence.
    seen={s.tobytes()};unique=[]
    for key,a in experts:
        spec=sm._spectrum(a)
        if spec.tobytes() in seen:continue
        unique.append((str(key),spec))
        seen.add(spec.tobytes())
    old=_records(s,full)
    if table is not None and (not np.array_equal(table.names,donor_group)
            or not np.array_equal(table.mask,dm) or not np.array_equal(table.y,y)):
        raise ValueError('stale or mismatched donor lookup')
    raw=table.raw if table is not None else [_records(v,bits) for v,bits in zip(y,dm)]
    # Each group contributes at most one source feature at each actual grid
    # point. Distinct widths still compete in the preselection renderer.
    proposals={};tokens={}
    def observe(source,r,emit):
        for k,pr,b,h in r:
            fields=(float(AX[k]),b,h,pr)
            key=(source,k)
            if key not in tokens or fields[2:] > tokens[key][2:]:
                tokens[key]=fields
            if emit:
                proposals.setdefault((float(AX[k]),b),set()).add(source)
    observe('S',old,False)
    for j,(name,a) in enumerate(unique):
        observe(f'expert:{j}:{name}',_records(a,full,expert_prom),True)
    for group,r in zip(G,raw):
        observe(f'donor:{group}',r,True)
    for j,(mu,b) in enumerate(ext):
        proposals.setdefault((float(mu),float(b)),set()).add(f'extra:{j}')
    sources,source_mask=pack_sources((src,k,*v) for (src,k),v in tokens.items())
    # Store one token per physically distinct render; identical detected
    # coordinates compete within one release family. Never filter by a score.
    old_index={row[0] for row in old}
    rows=[(k,AX[k],b,h,pr,True) for k,pr,b,h in old]
    aliases=[{'S'} for _ in old]
    prior={}
    for (mu,b),tags in sorted(proposals.items()):
        for ht in (.12,.18):
            r=sm._render(s,old_index,mu,b,ht,cap)
            if r is not None:break
        if r is None:continue
        code=r.spectrum.tobytes()
        if code in prior:
            aliases[prior[code]].update(tags)
            continue
        k=int((r.detected-180)/2)
        ix,props=sm._peaks(r.spectrum)
        pr=float(props['prominences'][ix==k][0])
        prior[code]=len(rows)
        rows.append((k,mu,b,ht,pr,False))
        aliases.append(set(tags))
    # Keep one masked padding token even for a wholly empty view.
    valid=np.ones(max(1,len(rows)),bool)
    if not rows:
        rows=[(0,180.,0.,0.,0.,False)]
        aliases=[set()]
        valid[0]=False
    index,mu,width,height,prom,keep=map(np.asarray,zip(*rows))
    index=index.astype(int);keep=keep.astype(bool)
    panel,strength,mass=(_incidence(index,raw,dm,G,w) if table is None else table.incidence(index,w))
    panel[~valid]=0
    # Vote rates are already normalized at the donor species level.
    observed=(panel!=0).sum(1)
    rate=((panel>0).sum(1)+.5)/(observed+1.)
    rate=np.where(observed,rate,0.)
    weighted=strength@mass
    ranked=(panel>0)@mass
    near=(index[:,None]+np.arange(-4,5)).clip(0,len(AX)-1)
    consensus=np.mean([a[near].max(1).clip(0,.18) for _,a in unique],axis=0) if unique else np.zeros(len(rows))
    # A fixed comparator adapted from delta_inputs; empirical prior only.
    simple=.42*weighted+.23*ranked+.16*rate+.75*consensus+.15*prom*keep+.04*keep
    simple=np.where(valid,simple,0.).astype('f')
    features=np.stack((mu,width,height,prom,keep,simple),axis=-1).astype('f')
    features[~valid]=0
    inputs=dict(ir=x,observed=m.copy(),families=features,valid=valid,sources=sources,
                source_mask=source_mask)
    inputs=_Inputs(inputs,index,mu,panel,None if table is None else table.edges)
    family=np.where(valid,index,-1)
    return Pool(inputs,keep,index,mu,width,height,family,simple,panel,
                tuple(tuple(sorted(t)) for t in aliases))


def batch_inputs(pools):
    """Pad variable-size inputs for LightGlueSpec, no truncation or labels."""
    pools=list(pools)
    if not pools:raise ValueError("empty batch")
    out={}
    for key in pools[0].inputs:
        arrays=[p.inputs[key] for p in pools]
        shape=np.max([v.shape for v in arrays],axis=0)
        buf=np.zeros((len(pools),*shape),dtype=arrays[0].dtype)
        for i,v in enumerate(arrays):
            buf[(i,)+tuple(slice(0,k) for k in v.shape)]=v
        out[key]=buf
    return out

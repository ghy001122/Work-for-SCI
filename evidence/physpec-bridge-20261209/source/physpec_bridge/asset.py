"""Fold-local donor, dictionary and background assets; prediction does not need target Raman."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from scipy.ndimage import gaussian_filter1d
from specbridge_v2.data import Donors, amplitude, distance, feature
from .geometry import RAMAN, Truth, band, component_parts, peak_records
from .features import QueryFeatures
from .candidates import action_set


class FastDonors(Donors):
    """Reuse the V2 donor policy; vectorize its five foreign-species witnesses."""
    def pool(self, species):
        if species in self.cache:
            return self.cache[species]
        d=self.data
        rows=self.fit_rows[d.species[self.fit_rows]!=species]
        # All absent query species see the very same donor population.
        key=species if len(rows)!=len(self.fit_rows) else None
        if key not in self.cache:
            labels=d.species[rows]
            table=d.distance[np.ix_(rows,rows)]
            names=np.unique(labels)
            if len(names)<6:
                raise ValueError("Density correction needs six distinct library species")
            closest=np.column_stack([table[:,labels==s].min(1) for s in names])
            closest[labels[:,None]==names[None,:]]=np.inf
            hub=np.sort(closest,axis=1)[:,:5].mean(1)
            masks=d.mask[rows]
            fill=np.where(masks,d.raman[rows],0.).astype(float).sum(0)/np.maximum(masks.sum(0),1)
            self.cache[key]=(rows,fill.astype("f"),hub,masks.any(0))
        return self.cache[key]

    def query_retrieval(self,x,m,known_index=None):
        d=self.data
        rows,mu,density,support=self.pool(None)
        dist=d.distance[known_index,rows] if known_index is not None else distance(x,m,d.ir[rows],d.ir_mask[rows])
        order=np.lexsort((d.ids[rows],dist))
        shortlist=order[np.isfinite(dist[order])][:10]
        if not len(shortlist):
            raise ValueError("No overlapping IR for any training donor")
        cs=rows[shortlist]
        base=(-dist[shortlist] if self.method=="S0" else -2*dist[shortlist]+density[shortlist])
        fs=np.stack([feature(x,m,d.ir[j],d.ir_mask[j],np.where(d.mask[j],d.raman[j],mu),d.mask[j]) for j in cs])
        ranker=self.ranker
        scores=base if ranker is None else base+.25*np.ptp(dist[shortlist])*np.tanh(
            ((fs-ranker["mu"])/ranker["sd"])@ranker["coef"]+ranker["intercept"])
        best=np.lexsort((d.ids[cs],-scores))[0]
        return int(cs[best]),fs[best],cs,base,mu,support


class FoldStats:
    def __init__(self,data,rows):
        observed={i:peak_records(data.raman[i],data.mask[i],.10) for i in rows}
        self.observed=observed
        occupancy=[]
        by_band=[[] for _ in range(6)]
        by_comp={}
        for name in sorted(set(data.species[rows])):
            items=rows[data.species[rows]==name]
            coverage=np.zeros(625,bool)
            for i in items:
                for p in observed[i]:
                    coverage[max(0,p.index-4):p.index+5]=True
                    b=band(RAMAN[p.index])
                    by_band[b].append((p.prominence,p.width))
                    comp=int((RAMAN[p.index]-180)//16)
                    by_comp.setdefault(comp,[]).append(p.width)
            occupancy.append(coverage)
        self.support=np.sum(occupancy,axis=0)
        self.prior=self.support/len(occupancy)
        allpeaks=np.asarray(sum(by_band,[]),float)
        if not len(allpeaks):
            raise ValueError("No observed training peaks for fold-specific render priors")
        self.heights=[]
        self.widths=np.zeros(625)
        for b,peaks in enumerate(by_band):
            population=np.asarray(peaks) if peaks else allpeaks
            self.heights.append(np.quantile(population[:,0],[.25,.50,.75]))
        for i,k in enumerate(RAMAN):
            widths=by_comp.get(int((k-180)//16),[])
            if len(widths)<5:
                widths=[p[1] for p in by_band[band(k)]]
            if not widths:
                widths=allpeaks[:,1]
            self.widths[i]=np.median(widths)


def paired_dictionary(data,rows,seed,cache_dir):
    opts={}
    if cache_dir:
        loc=Path(cache_dir)/"paired_dictionary"
        loc.mkdir(parents=True,exist_ok=True)
        mask=np.zeros(len(data.ids),bool)
        mask[rows]=True
        path=loc/f"s{seed}-r16-{np.packbits(mask).tobytes().hex()}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if not np.array_equal(z["fit_ids"],data.ids[rows]):
                    raise ValueError("Dictionary cache roster or order differs")
                return z["basis"],z["proto"]
    from specbridgex.a_dictionary import dictionary
    import torch
    values=(data.ir[rows],data.ir_mask[rows],data.raman[rows],data.mask[rows],data.codes[rows])
    with torch.enable_grad():
        basis,proto,_=dictionary(*(torch.as_tensor(x,device="cpu") for x in values),rank=16,seed=seed)
    basis,proto=basis.numpy(),proto.numpy()
    if cache_dir:
        with NamedTemporaryFile(dir=loc,suffix=".npz",delete=False) as file:
            np.savez_compressed(file,basis=basis,proto=proto,fit_ids=data.ids[rows])
            tmp=file.name
        os.replace(tmp,path)
    return basis,proto


def training_background(data,rows):
    means=[]
    areas=[]
    for s in np.unique(data.species[rows]):
        ids=rows[data.species[rows]==s]
        count=data.mask[ids].sum(0)
        total=np.where(data.mask[ids],data.raman[ids],0).sum(0,dtype=float)
        means.append(np.divide(total,count,out=np.full(625,np.nan),where=count>0))
        areas.append(np.mean(np.where(data.mask[ids],data.raman[ids],0).sum(1,dtype=float)))
    means=np.stack(means)
    count=np.isfinite(means).sum(0)
    valid=count>0
    prior=np.nansum(means,axis=0)/np.maximum(count,1)
    # 24 cm-1 = 12 bins. Mask-normalized lowpass preserves a constant background.
    lp=gaussian_filter1d(prior*valid,12.)/np.maximum(gaussian_filter1d(valid.astype(float),12.),1e-15)
    lp=np.where(valid,lp,0.)
    return lp*(np.mean(areas)/lp.sum()) if lp.sum()>0 else lp


class Assets:
    def __init__(self,data,fit_rows,foundation,seed,cache_dir=None):
        method={"S0p_B10":"S0p","S4_B10":"S4","S0′":"S0p"}.get(foundation,foundation)
        if method not in ("S0p","S4"):
            raise ValueError(f"Unknown action foundation: {foundation}")
        self.data,self.rows,self.method=data,np.sort(np.asarray(fit_rows,int)),method
        self.fit_species=set(data.species[self.rows])
        self.seed=seed
        from specbridge_v2.training import learn_ranker
        ranker=learn_ranker(data,self.rows) if method=="S4" else None
        self.bank=FastDonors(data,self.rows,method,ranker)
        self.scale=self.bank.fit_scale()
        self.stats=FoldStats(data,self.rows)
        self.basis,self.proto=paired_dictionary(data,self.rows,seed,cache_dir)
        self.background=training_background(data,self.rows)
        self._primary={}
        self._proposals={}

    def save(self,path):
        """Seal learned arrays and exact fit identities alongside a registered library."""
        path=Path(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        payload=dict(format=np.array(1),seed=self.seed,method=self.method,fit_rows=self.rows,
                     fit_ids=self.data.ids[self.rows],basis=self.basis,proto=self.proto,background=self.background)
        payload.update({"scale_"+k:v for k,v in self.scale.items()})
        if self.bank.ranker is not None:
            payload.update({"ranker_"+k:v for k,v in self.bank.ranker.items()})
        with NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:
            np.savez_compressed(f,**payload)
            name=f.name
        os.replace(name,path)

    @classmethod
    def load(cls,data,path):
        self=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as z:
            if int(z["format"])!=1:
                raise ValueError("Unknown sealed asset version")
            self.data,self.rows,self.method=data,z["fit_rows"],str(z["method"])
            if not np.array_equal(z["fit_ids"],data.ids[self.rows]):
                raise ValueError("Deployment asset library mismatch")
            self.fit_species=set(data.species[self.rows])
            self.seed=int(z["seed"])
            self.basis,self.proto,self.background=z["basis"],z["proto"],z["background"]
            self.scale={k[6:]:z[k] for k in z.files if k.startswith("scale_")}
            ranker={k[7:]:z[k] for k in z.files if k.startswith("ranker_")}
            self.bank=FastDonors(data,self.rows,self.method,ranker or None)
            self.stats=FoldStats(data,self.rows)
        self._primary={}
        self._proposals={}
        return self

    def base_input(self,index,background=None):
        i=int(index)
        if self.data.species[i] in self.fit_species:
            raise ValueError("Query species occurred in the fitted donor/dictionary/scale assets")
        d=self.data
        return self._query_input(self.data.ir[i],self.data.ir_mask[i],background,i)

    def external_input(self,ir,ir_mask,background=None):
        """IR-only inference across a prescreened unseen-species roster."""
        x=np.asarray(ir)
        m=np.asarray(ir_mask)
        if x.shape!=(1814,) or m.shape!=(1814,) or m.dtype!=bool or not np.isfinite(x[m]).all():
            raise ValueError("Invalid external IR or observed mask")
        return self._query_input(np.where(m,x,0),m,background,None)

    def _query_input(self,x,m,background,index):
        d=self.data
        j,features,cs,base,mu,support=self.bank.query_retrieval(x,m,index)
        a=float(amplitude(self.scale,features))
        if j not in self._primary:
            peaks=peak_records(d.raman[j],d.mask[j],.035)
            self._primary[j]=(peaks,component_parts(d.raman[j],d.mask[j],peaks))
        # Use the registered V2 density score over its nearest-ten candidate gate.
        order=cs[np.lexsort((d.ids[cs],-base))]
        seen={d.species[j]}
        others=[]
        density_seen=set()
        species_rank=0
        for other in order:
            name=d.species[other]
            if name in density_seen:
                continue
            density_seen.add(name)
            species_rank+=1
            if species_rank>5:
                break
            if species_rank>=2 and name not in seen:
                others.append(int(other))
                seen.add(name)
        extra=[]
        for other in others:
            for p in self.stats.observed[other]:
                extra.append(("other",p.index,p.prominence,f"o{other}.{p.index}",str(d.species[other])))
        for k,(nu,area,width,valid) in enumerate(self.proto):
            if valid and area>0:
                offsets=np.abs(RAMAN-nu)
                admissible=np.flatnonzero(support)
                idx=int(admissible[offsets[admissible].argmin()])
                extra.append(("dictionary",idx,float(area)/max(width,1.),f"d{k}.{idx}",f"dict{k//3}"))
        pred=a*np.where(d.mask[j],d.raman[j],mu).astype(float)
        return FoundationInput(self,index,j,others,np.asarray(support,bool),a,pred,
                               self.background if background is None else np.asarray(background,float),
                               *self._primary[j],extra,np.stack((x,m)).astype("f"))


class FoundationInput:
    def __init__(self,assets,index,donor_index,other_rows,support,amplitude,pred,background,peaks,parts,extra,query):
        self.assets,self.index,self.donor_index=assets,index,donor_index
        self.other_rows,self.support,self.amplitude=other_rows,support,amplitude
        self.pred,self.background=pred,background
        self.primary_peaks,self.parts,self.extra=peaks,parts,extra
        d=assets.data
        self.query=query
        self.donor_ir=np.stack((d.ir[donor_index],d.ir_mask[donor_index])).astype("f")
        self._qfeat=None

    def base(self,g,c):
        return .90*c*g*self.pred+.10*self.background

    def build(self,g,c,reserve=1,query_ir=None,uncapped=False):
        if query_ir is not None:
            new=np.asarray(query_ir)
            if new.shape==(2,1814):
                if not np.array_equal(new[1],self.query[1]):
                    raise ValueError("Fixed-mask intervention received a changed query mask")
                new=new[0]
            if new.shape!=(1814,):
                raise ValueError("Expected fixed-mask query intensity on the 1814 point grid")
            q=np.stack((new,self.query[1])).astype("f")
            qf=QueryFeatures(q,self.donor_ir,self.assets.basis)
        else:
            q=self.query
            if self._qfeat is None:
                self._qfeat=QueryFeatures(q,self.donor_ir,self.assets.basis)
            qf=self._qfeat
        return action_set(self,g,c,qf,q,reserve,uncapped)


def fit_g(fi_list,indices,roster,budget):
    """Original c=1 gain policy, with one real macro FP/recall evaluation per point."""
    budget=float({"fp100":1.,"fp130":1.30}.get(budget,budget))
    indices=np.asarray(indices,int)
    if len(fi_list)!=len(indices) or any(f.index!=i for f,i in zip(fi_list,indices)):
        raise ValueError("Gain fit FI list must correspond exactly to the calibration roster")
    d=roster.table
    names,inv,n=np.unique(roster.species[indices],return_inverse=True,return_counts=True)
    gains=np.r_[.025,np.arange(1,21)*.05]
    fp=np.zeros((len(gains),len(names)))
    tp=np.zeros_like(fp)
    total=np.zeros(len(names))
    for j,(fi,i) in enumerate(zip(fi_list,indices)):
        if not hasattr(fi,"_gain_counts"):
            truth=Truth(d["raman"][i],d["raman_mask"][i])
            fi._gain_counts=np.array([truth.evaluate(fi.base(g,1.))[:2] for g in gains])
            fi._gain_true=sum(len(t) for _,_,t in truth.sections)
        group=inv[j]
        tp[:,group]+=fi._gain_counts[:,0]
        fp[:,group]+=fi._gain_counts[:,1]
        total[group]+=fi._gain_true
    fps=(fp/n).mean(1)
    rec=(tp[:,total>0]/total[total>0]).mean(1) if (total>0).any() else np.zeros(len(gains))
    ok=np.flatnonzero(fps<=budget+1e-12)
    k=min(ok,key=lambda t:(-rec[t],fps[t],gains[t])) if len(ok) else min(range(len(gains)),key=lambda t:(fps[t],-rec[t],gains[t]))
    return float(gains[k])

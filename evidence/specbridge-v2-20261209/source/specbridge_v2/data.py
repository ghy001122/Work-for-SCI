"""Species-isolated single-donor geometry and the frozen seven-feature amplitude estimator."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from specbridgex.a_data import editable, observed_spans, read_npz


class Cohort:
    def __init__(self, bundle, seed, baseline_map=None):
        self.bundle, self.seed = Path(bundle), int(seed)
        root = self.bundle / "dec07audit"
        self.kit = root / "work/s0-v32-20261202/SpectroGen_S0"
        self.runs = root / "runs/autodl"
        z = read_npz(self.kit / "train_with_source_params.npz")
        self.ids, self.species, self.folds = (z[k] for k in ("sample_id","species","fold"))
        self.ir, self.ir_mask, self.raman, self.mask = (z[k] for k in ("ir","ir_mask","raman","raman_mask"))
        self.ir_axis, self.axis = z["ir_axis"], z["raman_axis"]
        if (set(z["split"]) != {"train"} or len(set(self.ids)) != 160 or len(set(self.species)) != 88
                or not np.array_equal(self.ir_axis, np.arange(374,4002,2))
                or not np.array_equal(self.axis, np.arange(180,1430,2))):
            raise ValueError("Unexpected development identity or spectral coordinates")
        self.halves = np.full(len(self.ids), -1)
        self.index = {s:i for i,s in enumerate(self.ids)}
        self.codes = np.unique(self.species,return_inverse=True)[1]
        assignments = self.runs / "s1-r1-seed2026-20261202/first_round/assignments.csv"
        for row in csv.DictReader(assignments.open(encoding="utf-8-sig")):
            i = self.index[row["sample_id"]]
            if self.halves[i]!=-1 or self.species[i]!=row["species"] or self.folds[i]!=int(row["fold"]):
                raise ValueError("Conflicting score identity")
            self.halves[i] = int(row["scored_half"])
        if not np.isin(self.halves,(0,1)).all():
            raise ValueError("Missing score half")
        manifest = baseline_map or os.environ.get("SPB_V2_BASELINES")
        paths = json.loads(Path(manifest).read_text(encoding="utf-8-sig")) if manifest else {}
        paths = paths.get("seeds",paths).get(str(seed),{})
        default = self.runs / "s0-v32-seed2026-20261202-oof/b_oof.npz"
        source = paths.get("b") or paths.get("B") or (str(default) if seed==2026 else "")
        if isinstance(source,dict):
            source = source.get("path")
        if not source or (str(seed) not in str(source) and seed!=2026):
            raise ValueError(f"No verified frozen B supplied for seed {seed}: {source}")
        self.baseline_path = str(source)
        b = read_npz(source)
        if "seed" in b and not np.all(b["seed"]==seed):
            raise ValueError("Frozen B seed mismatch")
        lookup = {s:i for i,s in enumerate(b["sample_id"])}
        ix = np.asarray([lookup[s] for s in self.ids])
        if (len(lookup)!=len(self.ids) or not np.array_equal(self.folds,b["fold"][ix])
                or not np.array_equal(self.species,b["species"][ix])
                or not np.array_equal(self.axis,b["raman_axis"])):
            raise ValueError("Frozen B roster mismatch")
        self.b = b["pred"][ix].astype("f")
        self.distance = np.stack([distance(x,m,self.ir,self.ir_mask) for x,m in zip(self.ir,self.ir_mask)])


def distance(x,m,y,valid):
    overlap = m & valid
    n = overlap.sum(1)
    delta = np.asarray(y,dtype=float)-np.asarray(x,dtype=float)
    return np.sqrt(np.divide(np.where(overlap,delta**2,0).sum(1), n,
                             out=np.full(len(y),np.inf), where=n>0))


def feature(x,m,d,dm,spectrum,coverage):
    common = m & dm
    edges = common[1:] & common[:-1]
    rms = lambda a: np.sqrt(np.mean(np.square(a,dtype=float)))
    ratio = lambda a,b: np.log((rms(a)+1e-5)/(rms(b)+1e-5))
    return np.array([ratio(x[common],d[common]), ratio(np.diff(x)[edges],np.diff(d)[edges]) if edges.any() else 0.,
                     rms(x[common]-d[common]), np.log(rms(spectrum)+1e-5),coverage.mean(),m.mean(),common.mean()])


def fit_amplitude(x,target,species):
    _, g, n = np.unique(species,return_inverse=True,return_counts=True)
    w0 = 1./n[g]
    w0 /= w0.mean()
    mu = np.average(x,weights=w0,axis=0)
    sd = np.sqrt(np.average((x-mu)**2,weights=w0,axis=0)).clip(1e-6)
    z = np.column_stack((np.ones(len(x)),(x-mu)/sd))
    y = np.log(np.clip(target,.025,2))
    b = np.zeros(z.shape[1])
    for _ in range(35):
        w = w0*np.minimum(1.,.35/np.maximum(abs(y-z@b),1e-10))
        bn = np.linalg.solve(z.T@(w[:,None]*z)+np.diag([0.]+[10.]*(len(b)-1)), z.T@(w*y))
        delta = abs(b-bn).max()
        b = bn
        if delta < 1e-9:
            break
    return dict(mu=mu,sd=sd,b=b)


def amplitude(params,features):
    z = (features-params["mu"])/params["sd"]
    return np.exp(np.clip(params["b"][0]+z@params["b"][1:],np.log(.025),np.log(2.)))


class Donors:
    def __init__(self,data,fit_rows,method,ranker=None):
        self.data, self.fit_rows, self.method = data,np.asarray(fit_rows),method
        self.ranker = ranker
        self.cache = {}
        self.shapes = {}

    def pool(self, species):
        d = self.data
        if species not in self.cache:
            rows = self.fit_rows[d.species[self.fit_rows]!=species]
            if len(rows)==0:
                raise ValueError("No foreign training donor")
            masks=d.mask[rows]
            mu=np.where(masks,d.raman[rows],0).astype(float).sum(0)/np.maximum(masks.sum(0),1)
            density=np.zeros(len(rows))
            if self.method!="S0":
                names=np.unique(d.species[rows])
                for k,j in enumerate(rows):
                    witnesses=[d.distance[j,rows[d.species[rows]==name]].min()
                               for name in names if name!=d.species[j]]
                    if len(witnesses)<5:
                        raise ValueError("Density correction requires five distinct foreign witness species")
                    density[k]=np.mean(np.sort(witnesses)[:5])
            self.cache[species]=rows,mu.astype("f"),density,masks.any(0)
        return self.cache[species]

    def choices(self,i,x=None,m=None):
        d=self.data
        rows,mean,hub,support=self.pool(d.species[i])
        dist=d.distance[i,rows] if x is None else distance(x,m,d.ir[rows],d.ir_mask[rows])
        order=np.lexsort((d.ids[rows],dist))
        shortlist=order[np.isfinite(dist[order])][:10]
        if not len(shortlist):
            raise ValueError("No common observed IR with legal donor")
        cs=rows[shortlist]
        base=-dist[shortlist] if self.method in ("S0","S4_no_density") else -2*dist[shortlist]+hub[shortlist]
        xq,mq=(d.ir[i],d.ir_mask[i]) if x is None else (x,m)
        feats=np.stack([feature(xq,mq,d.ir[j],d.ir_mask[j],
                                np.where(d.mask[j],d.raman[j],mean),d.mask[j]) for j in cs])
        return cs,base,feats,mean,support,float(np.ptp(dist[shortlist]))

    def lookup(self,i,x=None,m=None):
        d=self.data
        cs,base,fs,mu,support,span=self.choices(i,x,m)
        score=base
        if self.ranker is not None and span>0:
            v=(fs-self.ranker["mu"])/self.ranker["sd"]
            score=base+.25*span*np.tanh(v@self.ranker["coef"]+self.ranker["intercept"])
        k=np.lexsort((d.ids[cs],-score))[0]
        return int(cs[k]),fs[k],mu,support

    def fit_scale(self):
        d=self.data
        features,targets=[],[]
        for i in self.fit_rows:
            j,f,mu,_=self.lookup(i)
            mask=d.mask[i]
            donor=np.where(d.mask[j],d.raman[j],mu)[mask].astype(float)
            features.append(f)
            targets.append(donor@d.raman[i,mask]/max(donor@donor,1e-12))
        return fit_amplitude(np.stack(features),targets,d.species[self.fit_rows])

    def shape(self,j):
        if j not in self.shapes:
            d=self.data
            p,r,f,c,v,_=editable(d.raman[j],d.mask[j])
            axis=np.arange(d.axis.size)
            move=np.broadcast_to(axis,(9,len(axis))).copy()
            for left,right in observed_spans(d.mask[j]):
                new=axis[None,left:right]+np.arange(-4,5)[:,None]
                move[:,left:right]=np.where((new>=left)&(new<right),new,axis[None,left:right])
            self.shapes[j]=p,r,f,c,v,move
        return self.shapes[j]

    def prepare(self,indices,scale,query_ir=None,query_mask=None,fixed=None,amplitude_frozen=True):
        d=self.data
        result={}
        for k,i in enumerate(indices):
            x=d.ir[i] if query_ir is None else query_ir[k]
            m=d.ir_mask[i] if query_mask is None else query_mask[k]
            if fixed is None:
                j,fs,mu,support=self.lookup(i,None if query_ir is None and query_mask is None else x,m)
            else:
                j=int(fixed["donor_index"][k])
                _,mu,_,support=self.pool(d.species[i])
                fs=feature(x,m,d.ir[j],d.ir_mask[j],np.where(d.mask[j],d.raman[j],mu),d.mask[j])
            a=amplitude(scale,fs)
            if fixed is not None and amplitude_frozen:
                a=fixed["amplitude"][k]
            parts,residue,features,centres,valid,shift=self.shape(j)
            fill=np.where(d.mask[j],0.,mu)
            vals=dict(x=x,m=m,dx=d.ir[j],dm=d.ir_mask[j],parts=parts*a,
                      residue=residue*a,fill=fill*a,features=features,centres=centres,valid=valid,
                      shift=shift,support=support,coverage=d.mask[j],donor_index=j,amplitude=a,training_mean=mu)
            for key,val in vals.items():
                result.setdefault(key,[]).append(val)
        return {k:np.stack(v) for k,v in result.items()}

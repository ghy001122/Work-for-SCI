"""Species-cross-fitted event calibration and thresholded spectrum synthesis."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, brentq
from scipy.special import expit, logit
from .scoring import AXIS, summarize

GRID=tuple(i/20 for i in range(21))+(float("inf"),)
POINTS={"fp130":1.3,"fp100":1.0,"raw050":None}
OFF=float("inf")


def block(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def subset(data,rows):
    n=len(data["sample_id"])
    return {k:v[rows] if v.ndim and len(v)==n and k not in ("raman_axis","ir_axis") else v for k,v in data.items()}


def labels(data,roster):
    """Event labels use only truth of the selected calibration rows."""
    idx=roster.indices(data["sample_id"])
    result={}
    for head in ("donor","birth"):
        scores=data[head+"_prob"]
        truth=np.full(scores.shape,np.nan)
        for row,i in enumerate(idx):
            c=data[head+"_cm"][row]
            legal=data[head+"_valid"][row].astype(bool) & np.isfinite(c)
            for lo,hi,t in roster.segments[i]:
                elig=np.flatnonzero(legal & (c>=AXIS[lo]) & (c<=AXIS[hi-1]))
                truth[row,elig]=0.
                if len(elig) and len(t):
                    dist=abs(t[:,None]-c[elig])
                    valid=dist<=8.
                    a,b=linear_sum_assignment(np.where(valid,dist/8.,min(dist.shape)+1))
                    truth[row,elig[b[valid[a,b]]]]=1.
        result[head]=truth
    return result


def offsets(data,roster):
    y=labels(data,roster)
    species=data["species"]
    fit=[]
    for head in ("donor","birth"):
        valid=np.isfinite(y[head])
        if not valid.any():
            fit.append(0.)
            continue
        # Equal total contribution per species with observable proposals.
        weights=np.zeros(valid.shape)
        for sp in np.unique(species):
            mask=valid & (species==sp)[:,None]
            if mask.any(): weights[mask]=1./mask.sum()
        weights=weights[valid]
        logits=logit(np.clip(data[head+"_prob"][valid].astype(float),1e-6,1.-1e-6))
        target=y[head][valid]
        def derivative(bias):
            return (weights*(expit(logits+bias)-target)).sum()+bias
        fit.append(float(brentq(derivative,-60.,60.)))
    return tuple(fit)


def adjust(data,bias):
    out=dict(data)
    for head,b in zip(("donor","birth"),bias):
        out[head+"_prob"]=expit(logit(np.clip(data[head+"_prob"].astype(float),1e-6,1.-1e-6))+b)
    return out


def crossfit(data,roster):
    species=data["species"]
    groups={s:i%3 for i,s in enumerate(sorted(set(species)))}
    allocated=np.array([groups[s] for s in species])
    result=dict(data)
    for head in ("donor","birth"): result[head+"_prob"]=np.empty_like(data[head+"_prob"],dtype=float)
    trace=[]
    for g in range(3):
        keep=allocated!=g
        if np.any(~keep) and np.any(keep):
            bias=offsets(subset(data,keep),roster)
            sub=adjust(subset(data,~keep),bias)
            for head in ("donor","birth"): result[head+"_prob"][~keep]=sub[head+"_prob"]
            trace.append(dict(group=g,fit_species=sorted(set(species[keep])),held_species=sorted(set(species[~keep])),bias=bias))
        else: raise ValueError("Three nonempty within-adaptation species folds required")
    return result,trace


class Composer:
    def __init__(self,data):
        self.data=data
        self.rows=[]
        for i in range(len(data["sample_id"])):
            heads=[]
            for h in ("donor","birth"):
                probs=data[h+"_prob"][i]
                cm=data[h+"_cm"][i]
                parts=data[h+"_parts"][i]
                valid=data[h+"_valid"][i].astype(bool)&np.isfinite(cm)&(parts.sum(1)>0)
                loc=np.flatnonzero(valid)
                order=np.lexsort((loc,cm[loc],-parts[loc].sum(1),-probs[loc]))
                heads.append(loc[order])
            self.rows.append(tuple(heads))

    def render(self,td,tb,variant="correct",utility_floor=0.,details=False):
        d=self.data
        result=d["base"].copy().astype(float)
        record=[]
        for i,(old,new) in enumerate(self.rows):
            p=d["donor_prob"][i]; q=d["birth_prob"][i]
            oc=d["donor_cm"][i]; nc=d["birth_cm"][i]
            kept=[]
            for j in old:
                if p[j]<td: break
                if all(abs(oc[j]-oc[k])>=8 for k in kept): kept.append(j)
            admitted=[]
            exchanged=False
            for j in new:
                if q[j]<tb: break
                if (nc[j]<374 and variant!="low_frequency_open") or not 180<=nc[j]<=1428: continue
                if any(abs(nc[j]-nc[k])<=8 for k in admitted): continue
                conflict=[k for k in kept if abs(nc[j]-oc[k])<=8]
                if conflict:
                    if len(conflict)!=1 or exchanged: continue
                    replace=conflict[0]
                    utility=float(q[j]-p[replace])
                    if utility<=utility_floor: continue
                    kept.remove(replace)
                    exchanged=True
                admitted.append(j)
            parts=d["donor_parts"][i]
            if variant in ("gain_only","equal_area","identity"):
                orig=d["original_parts"][i]
                gain=d["gain"][i]
                if variant=="equal_area":
                    mass=orig[kept].sum(axis=1)
                    if len(kept) and mass.sum()>0:
                        rbar=np.dot(mass,gain[kept])/mass.sum()
                        result[i]+=rbar*orig[kept].sum(axis=0)
                    else: result[i]+=orig[old].sum(axis=0)
                elif variant=="identity": result[i]+=orig[kept].sum(axis=0)
                elif not kept: result[i]+=orig[old].sum(axis=0)
                else: result[i]+=(orig[kept]*gain[kept,None]).sum(axis=0)
            else: result[i]+=parts[kept].sum(axis=0)
            if admitted: result[i]+=d["birth_parts"][i,admitted].sum(axis=0)
            if details:
                record.append(dict(sample_id=str(d["sample_id"][i]),donor_indices=kept,birth_indices=admitted,
                                   exchange=exchanged,empty_retain_mask=not kept))
        return (result,record) if details else result


def select(data,roster,birth,utility_floor=0.):
    composer=Composer(data)
    idx=roster.indices(data["sample_id"])
    evaluated={}
    def assess(td,tb):
        if (td,tb) not in evaluated:
            s,_,_=roster.measure(idx,composer.render(td,tb,utility_floor=utility_floor),ledger=False)
            _,met=summarize(s)
            evaluated[td,tb]=(met["actual_fp"],met["recall"])
        return evaluated[td,tb]
    def best(pairs,budget):
        options=[(d,b,*assess(d,b)) for d,b in pairs]
        feasible=[row for row in options if row[2]<=budget+1e-12]
        if feasible: return max(feasible,key=lambda r:(r[3],-r[2],r[0],r[1])),True
        return min(options,key=lambda r:(r[2],-r[3],-r[0],-r[1])),False
    choices={}
    for point,budget in POINTS.items():
        if budget is None:
            choices[point]=dict(td=.5,tb=.5 if birth else OFF,strategy="raw",feasible=None)
            continue
        donor,ok=best(((d,OFF) for d in GRID),budget)
        chosen,good,strategy=donor,ok,"donor_only"
        narrow,part_ok=best(((d,OFF) for d in GRID),.8*budget)
        if birth and part_ok:
            full,full_ok=best(((narrow[0],b) for b in GRID),budget)
            if full_ok and (not ok or (full[3],-full[2],full[0],full[1])>(donor[3],-donor[2],donor[0],donor[1])):
                chosen,good,strategy=full,True,"dual"
        choices[point]=dict(td=chosen[0],tb=chosen[1],feasible=bool(good),strategy=strategy,
                            adapt_fp=chosen[2],adapt_recall=chosen[3],donor_full_td=donor[0],
                            donor_full_feasible=bool(ok),partial_feasible=bool(part_ok),partial_td=narrow[0])
    return choices,evaluated


def scan_path(td,tb):
    """One fixed scan index per half. Branch point 21, frozen point 42."""
    descending=list(reversed(GRID))
    d=descending.index(td)
    b=descending.index(tb)
    for step in range(64):
        if step<=21: yield descending[min(step,d)],OFF
        elif step<=42: yield td,descending[min(step-21,b)]
        else: yield td,descending[min(b+step-42,21)]

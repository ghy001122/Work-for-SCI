"""Cross-fit absolute action thresholds on one adaptation roster using true published spectra."""
from dataclasses import dataclass
from functools import reduce
from math import gcd
import numpy as np
import pandas as pd

from specbridge_v2.scoring import summarize
from .training import expected_utility

QUANTILES=(.50,.60,.70,.75,.80,.825,.85,.875,.90,.91,.92,.93,.94,.95,.96,.97,.975,.98,.985,.99,.995,.999)
C_VALUES=(.92,1.)
W_VALUES=(.25,.75)
BUDGETS={"fp130":1.30,"fp100":1.}
FROC_OFFSETS=(-23,-8,-4,-2,-1,0,1,2,4,8,23)


def composite(metrics):
    return (metrics["macro_f1"]-.18)/.02+(.122-metrics["rmse"])/.002


def choose_checkpoint(records):
    per_species=records.groupby(["step","species"])[["rmse","macro_f1","actual_fp","top1"]].mean()
    options=per_species.groupby("step").mean().reset_index().to_dict("records")
    for x in options:
        x["Q"]=composite(x)
    ok=[x for x in options if x["actual_fp"]<=1.30]
    top_available=all(np.isfinite(x["top1"]) for x in options)
    def rank(x):
        return -x["Q"],x["actual_fp"],-x["top1"] if top_available else 0.,x["step"]
    choice=min(ok,key=rank) if ok else min(options,key=lambda x:(x["actual_fp"],*rank(x)))
    return int(choice["step"]),bool(ok)


def tau_grid(utilities,species):
    positive=[np.asarray(u)[np.isfinite(u)&(u>0.)] for u in utilities]
    bysp={}
    for j,(values,sp) in enumerate(zip(positive,species)):
        if len(values):
            bysp.setdefault(sp,[]).append(j)
    if not bysp:
        return np.array([0.]+[np.inf]*23)
    denominators, all_values=[],[]
    for indexes in bysp.values():
        for j in indexes:
            all_values.append(positive[j])
            denominators.append(len(indexes)*len(positive[j]))
    # All quantile weights are rational. Exact integer accumulation preserves the
    # lower empirical quantile at CDF breakpoints such as 0.90.
    common=reduce(lambda a,b:a//gcd(a,b)*b,denominators,1)
    x=np.concatenate(all_values)
    w=np.concatenate([np.full(len(a),common//d,dtype=object) for a,d in zip(all_values,denominators)])
    order=np.argsort(x,kind="stable")
    cdf=np.cumsum(w[order])
    quantile=np.searchsorted(cdf*1000,np.asarray([round(q*1000)*cdf[-1] for q in QUANTILES],dtype=object),side="left")
    return np.r_[0.,x[order[np.minimum(quantile,len(x)-1)]],np.inf]


def parameter_rank(row):
    return (-row["Q"],-row["recall"],row["actual_fp"],row["mean_actions"],-row["tau"],
            -row["c_base"],row["w_mse"],row["slot"])


def select_workpoint(grid,budget):
    limit=BUDGETS[budget] if isinstance(budget,str) else budget
    feasible=[r for r in grid if r["actual_fp"]<=limit]
    if feasible:
        chosen=min(feasible,key=parameter_rank)
    else:
        chosen=min(grid,key=lambda r:(r["actual_fp"],*parameter_rank(r)))
    return dict(chosen,infeasible=not bool(feasible))


def serialized_thresholds(rows):
    """Keep an explicit abstain token in human-readable ledgers and numeric precision alongside."""
    frame=pd.DataFrame(rows)
    if "tau" in frame:
        vals=frame["tau"].astype(float)
        frame["tau_numeric"]=vals
        frame["tau"]=vals.map(lambda x:"ALL_OFF" if np.isposinf(x) else repr(float(x)))
    return frame


@dataclass
class ReleaseContext:
    item: object
    scores: np.ndarray
    u: np.ndarray
    best: object

    def choose(self,tau,k=3):
        if np.isinf(tau):
            return ()
        return tuple(self.item.choose(self.best,self.u,self.scores[:,1],tau,max_k=k))


def contexts(items,outputs,w):
    result=[]
    for item,z in zip(items,outputs):
        u=expected_utility(z,w)
        result.append(ReleaseContext(item,z,u,item.best_by_k(u,z[:,1])))
    return result


def build_scored_table(items_by_c,predictor):
    return {c:(items,predictor(items)) for c,items in items_by_c.items()}


def calibrate(scored,roster,ids,budget,extra=None):
    """ids is exclusively the adaptation half; data spent here cannot score this direction."""
    all_rows=[]
    thresholds={}
    sp=roster.species[ids]
    for c,(items,z) in scored.items():
        metrics_cache=[{} for _ in ids]
        for w in W_VALUES:
            ctx=contexts(items,z,w)
            slots=tau_grid([v.u for v in ctx],sp)
            thresholds[c,w]=slots
            for slot,tau in enumerate(slots):
                bundles=[v.choose(tau) for v in ctx]
                # Each specimen needs at most one full rescoring per unique selected set.
                missing=[j for j,b in enumerate(bundles) if b not in metrics_cache[j]]
                if missing:
                    predictions=np.stack([items[j].render(bundles[j]) for j in missing])
                    samples=roster.measure(np.asarray(ids)[missing],predictions,ledger=False)[0]
                    for j,row in zip(missing,samples.to_dict("records")):
                        metrics_cache[j][bundles[j]]=row
                samples=pd.DataFrame([cache[b] for cache,b in zip(metrics_cache,bundles)])
                _,m=summarize(samples)
                na=pd.DataFrame({"species":sp,"n":[len(b) for b in bundles]}).groupby("species").n.mean().mean()
                all_rows.append(dict(c_base=c,w_mse=w,tau=float(tau),slot=slot,point=budget,
                            mean_actions=float(na),Q=composite(m),**m,**(extra or {})))
    if len(all_rows)!=96:
        raise AssertionError("Every budget must have all 96 nominal slots")
    chosen=select_workpoint(all_rows,budget)
    chosen["taus"]=thresholds[chosen["c_base"],chosen["w_mse"]]
    for r in all_rows:
        r["feasible"]=r["actual_fp"]<=BUDGETS[budget]
        r["selected"]=(r["slot"],r["c_base"],r["w_mse"])==(chosen["slot"],chosen["c_base"],chosen["w_mse"])
    return chosen,all_rows


def arrays_at_point(contexts_,chosen,fi,rows,swapped):
    tau,slot=chosen["tau"],chosen["slot"]
    if len(contexts_)!=len(fi) or len(fi)!=len(swapped):
        raise ValueError("Different correct/swap/foundation rosters")
    output={k:[] for k in ("pred","swap","no_action_same_cg","no_action_c1_same_g","k1","k2",
                            "gaussian","action_count","rawU0","event_froc_preds","event_froc_tau")}
    events=[]
    path=chosen["taus"][np.clip(slot+np.array(FROC_OFFSETS),0,23)]
    for j,(ctx,other) in enumerate(zip(contexts_,swapped)):
        ids=ctx.choose(tau)
        cache={}
        def render(actions):
            if actions not in cache:
                cache[actions]=ctx.item.render(actions)
            return cache[actions]
        output["pred"].append(render(ids))
        output["swap"].append(other.item.render(other.choose(tau)))
        output["no_action_same_cg"].append(ctx.item.base)
        output["no_action_c1_same_g"].append(fi[j].base(chosen["g"],1.))
        output["action_count"].append(len(ids))
        output["k1"].append(render(ctx.choose(tau,1)))
        output["k2"].append(render(ctx.choose(tau,2)))
        output["rawU0"].append(render(ctx.choose(0.)))
        output["gaussian"].append(ctx.item.render(ids,eta=0.))
        output["event_froc_preds"].append(np.stack([render(ctx.choose(t)) for t in path]))
        output["event_froc_tau"].append(path)
        for label,context,action_ids in (("correct",ctx,ids),("swap",other,other.choose(tau))):
            for a in action_ids:
                atom=context.item.atoms[a]
                events.append(dict(row_index=int(rows[j]),ir_condition=label,atom_id=atom.uid,
                         action=atom.kind,level=atom.level,center_cm=atom.center,
                         sources="|".join(atom.sources),enhance=atom.height>0,width_cm=atom.width,delta_height=atom.height,
                         frozen_single=context.item.render((a,)),
                         pred_delta_tp=float(context.scores[a,0]),pred_delta_fp=float(context.scores[a,1]),
                         pred_delta_mse_scaled=float(context.scores[a,2]),utility=float(context.u[a])))
    arrays={k:np.asarray(v) for k,v in output.items()}
    arrays.update({k:np.full(len(fi),chosen[k]) for k in ("c_base","g","tau","w_mse","infeasible","slot")})
    arrays["tau_slot"]=arrays["slot"]
    arrays["adaptation_fp"]=np.full(len(fi),chosen["actual_fp"])
    arrays["adaptation_feasible"]=~arrays["infeasible"]
    if not np.array_equal(arrays["pred"],arrays["event_froc_preds"][:,FROC_OFFSETS.index(0)]):
        raise AssertionError("Event FROC frozen point differs from the release")
    return arrays,events

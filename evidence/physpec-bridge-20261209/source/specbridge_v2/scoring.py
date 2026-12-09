"""Score released spectra once, preserving the official peak assignment and false peaks."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

AXIS = np.arange(180., 1430., 2.)
OOF = "s0-v32-seed2026-20261202-oof"


def write_table(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        frame.to_csv(stream, index=False)
        tmp = stream.name
    os.replace(tmp, path)


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        tmp = stream.name
    os.replace(tmp, path)


class Roster:
    def __init__(self, bundle):
        old = Path(bundle) / "dec07audit"
        kit = old / "work/s0-v32-20261202/SpectroGen_S0"
        sys.path.insert(0, str(kit.resolve()))
        from reference_metrics import _peak_centres
        self.centres = _peak_centres
        runs = old / "runs/autodl"
        with np.load(kit / "train_with_source_params.npz", allow_pickle=False) as data:
            assert set(data["split"]) == {"train"}
            self.table = {k: data[k] for k in ("sample_id","species","fold","raman","raman_mask","raman_axis")}
        t = self.table
        self.ids, self.species, self.folds = (t[k] for k in ("sample_id","species","fold"))
        assert len(set(self.ids)) == 160 and len(set(self.species)) == 88 and np.array_equal(t["raman_axis"], AXIS)
        self.lookup = {sid:i for i,sid in enumerate(self.ids)}
        expanded = pd.read_csv(runs / OOF / "donor_comparison/expanded_strata.csv")
        hard = expanded.loc[expanded.expanded_neighbor == 0]
        self.hard = set(zip(hard.sample_id, hard.true_cm))
        self.queries = set(pd.read_csv(runs / "s3-ablations-20261202/retrieval/query_ranks.csv").sample_id)
        assign = pd.read_csv(runs / "s1-r1-seed2026-20261202/first_round/assignments.csv").set_index("sample_id")
        self.halves = assign.loc[self.ids].scored_half.to_numpy()
        self.swap_ids = assign.loc[self.ids].substituted_ir.to_numpy()
        assert len(self.hard) == 341 and len(self.queries) == 72
        self.segments = []
        for y, mask in zip(t["raman"], t["raman_mask"]):
            bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1,2)
            self.segments.append([(int(l),int(h),self.centres(y[l:h],AXIS[l:h],.1,8.)) for l,h in bounds])

    def indices(self, ids):
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate specimen in evaluation")
        return np.asarray([self.lookup[s] for s in ids],dtype=int)

    def measure(self, indices, predictions, ledger=True, prominence=.10):
        if predictions.shape != (len(indices),625) or not np.isfinite(predictions).all():
            raise ValueError("Incomplete/nonfinite published spectrum")
        samples, truth, unmatched = [], [], []
        for i, pred in zip(indices, predictions):
            sid, sp, fold = self.ids[i], self.species[i], int(self.folds[i])
            mask = self.table["raman_mask"][i]
            error = pred[mask].astype(float) - self.table["raman"][i,mask].astype(float)
            tp = fp = fn = 0
            for lo, hi, t in self.segments[i]:
                p = self.centres(pred[lo:hi].astype(float), AXIS[lo:hi], prominence, 8.)
                pairs = {}
                if len(t) and len(p):
                    distance = abs(t[:,None] - p[None,:])
                    allowed = distance <= 8.
                    rows, cols = linear_sum_assignment(np.where(allowed,distance / 8.,min(distance.shape)+1.))
                    pairs = {int(a):int(b) for a,b in zip(rows,cols) if allowed[a,b]}
                tp += len(pairs)
                fp += len(p)-len(pairs)
                fn += len(t)-len(pairs)
                if ledger:
                    assigned = set(pairs.values())
                    truth.extend((sid,sp,fold,w,(sid,w) in self.hard, j in pairs,
                                  p[pairs[j]] if j in pairs else np.nan) for j,w in enumerate(t))
                    unmatched.extend((sid,sp,fold,w) for j,w in enumerate(p) if j not in assigned)
            samples.append((sid,sp,fold,tp,fp,fn,float(np.sqrt(np.mean(error**2)))))
        samples = pd.DataFrame(samples,columns="sample_id species fold tp fp fn rmse".split())
        truth = pd.DataFrame(truth,columns="sample_id species fold true_cm hard341 hit pred_cm".split())
        unmatched = pd.DataFrame(unmatched,columns="sample_id species fold pred_cm".split())
        return samples,truth,unmatched

    def ranks(self,indices,pred,inner=False):
        from report.race_report import retrieval
        if not inner:
            # Use the frozen gallery even when reporting a single outer fold.
            folds = set(self.folds[indices])
            whole = np.flatnonzero(np.isin(self.folds,list(folds)))
            if set(whole)!=set(indices):
                raise ValueError("Official retrieval needs the complete fold")
            t = {k:(v if k=="raman_axis" else v[indices]) for k,v in self.table.items()}
            rows, summary = retrieval(pred,t,self.queries,{})
            return pd.DataFrame(rows),summary["top1"]
        # Build a one-reference-per-species roster solely in this inner holdout.
        s = self.species[indices]
        first = [min(np.flatnonzero(s==sp),key=lambda j:self.ids[indices[j]]) for sp in sorted(set(s))]
        gallery = indices[first]
        valid = self.table["raman_mask"][gallery].all(0)
        g = self.table["raman"][gallery][:,valid].astype(float)
        norms = np.linalg.norm(g,axis=1)
        if not valid.any() or (norms==0).any():
            return pd.DataFrame(), None
        g /= norms[:,None]
        rows=[]
        for j in sorted(set(range(len(s)))-set(first)):
            v=pred[j,valid]
            rank=None
            if np.linalg.norm(v)>0:
                order=np.argsort(-(g@v),kind="stable")
                rank=int(np.flatnonzero(self.species[gallery[order]]==s[j])[0]+1)
            rows.append(dict(sample_id=self.ids[indices[j]],species=s[j],rank=rank,top1=int(rank==1)))
        frame=pd.DataFrame(rows)
        return frame,float(frame.groupby("species").top1.mean().mean()) if len(frame) else None


def summarize(samples):
    by = samples.groupby("species",sort=True)
    s = by[["tp","fp","fn"]].sum()
    s["fold"]=by.fold.first()
    s["rmse"]=by.rmse.mean()
    s["n"]=by.size()
    s["actual_fp"]=s.fp/s.n
    denom=2*s.tp+s.fp+s.fn
    s["macro_f1"]=(2*s.tp/denom).fillna(1.)
    s["recall"]=s.tp/(s.tp+s.fn)
    keys=["rmse","macro_f1","actual_fp","recall"]
    return s.reset_index(), {k:float(s[k].mean()) for k in keys}


def paired(ref, cand, sample_ref, sample_cand, unmatched_ref, unmatched_cand):
    events=ref.merge(cand, on=["sample_id","species","fold","true_cm","hard341"],suffixes=("_ref","_cand"),validate="one_to_one",how="outer",indicator=True)
    if not (events["_merge"]=="both").all(): raise ValueError("Different truth peak rosters")
    samples=sample_ref.merge(sample_cand,on=["sample_id","species","fold"],suffixes=("_ref","_cand"),validate="one_to_one")
    if len(samples)!=len(sample_ref) or len(samples)!=len(sample_cand): raise ValueError("Different sample rosters")
    rows=[]
    for name,test in [("all", lambda x: np.ones(len(x),bool)),("800-1200",lambda x:(x>=800)&(x<1200)),("1200-exact",lambda x:x==1200),("180-374",lambda x:(x>=180)&(x<374))]:
        band=events[test(events.true_cm)]
        gained=band.hit_cand & ~band.hit_ref
        lost=band.hit_ref & ~band.hit_cand
        common=band[band.hit_ref & band.hit_cand]
        row=dict(band=name,n_spectra=len(samples),n_truth=len(band),gained=int(gained.sum()),lost=int(lost.sum()),net_tp=int(gained.sum()-lost.sum()),hard_gained=int((gained & band.hard341).sum()),hard_lost=int((lost & band.hard341).sum()),common=len(common))
        for tag,unmatch in [("ref",unmatched_ref),("cand",unmatched_cand)]:
            fs=unmatch[test(unmatch.pred_cm)].groupby("sample_id").size()
            count=samples.sample_id.map(fs).fillna(0)
            row.update({f"fp_{tag}":int(count.sum()),f"macro_fp_{tag}":float(count.groupby(samples.species).mean().mean()),
                        f"tp_{tag}":int(band[f"hit_{tag}"].sum()),
                        f"common_mae_{tag}":(common[f"pred_cm_{tag}"]-common.true_cm).abs().mean(),
                        f"capped_distance_{tag}":(band[f"pred_cm_{tag}"]-band.true_cm).abs().fillna(8.).clip(upper=8.).mean()})
        row["delta_macro_fp"]=row["macro_fp_cand"]-row["macro_fp_ref"]
        rows.append(row)
    return pd.DataFrame(rows),events.drop(columns="_merge")

"""Mask-independent event publication and training-only static event calibration."""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from .a_data import editable, measured_peaks


def peak_match(truth, pred, tolerance=4):
    if not len(truth) or not len(pred):
        return np.array([],dtype=int), np.array([],dtype=int)
    dx = np.abs(np.asarray(truth)[:,None]-np.asarray(pred)[None,:])
    # The forbidden assignment cost exceeds the largest possible valid total.
    cost = np.where(dx<=tolerance,dx, 1e6)
    i,j = linear_sum_assignment(cost)
    valid = dx[i,j]<=tolerance
    return i[valid],j[valid]


def _components(y):
    obs = np.ones(y.shape,dtype=bool)
    peaks = measured_peaks(y,obs,.035)
    if not peaks:
        return y.copy(), np.zeros((0,len(y)),dtype="f"), np.zeros((0,3),dtype="f"), np.zeros(0)
    parts, continuous, _, centres, _, _ = editable(y,obs,top=len(peaks))
    feature = np.column_stack(([p[2] for p in peaks],np.log1p(2*parts.sum(1)),[2*p[1] for p in peaks]))
    return continuous,parts,feature,centres


def fit_static(prediction, target, mask):
    """Fit one three-feature L2=1 event model from genuine nested OOF spectra."""
    x, y = [], []
    for draft, truth, valid in zip(prediction,target,mask):
        _,_,feat,centres = _components(draft)
        forleft = np.searchsorted(np.arange(180.,1430.,2.),centres)
        if not len(feat):
            continue
        eligible = valid[forleft]
        centres = forleft[eligible]
        real = [p[0] for p in measured_peaks(truth,valid)]
        _, hits = peak_match(real,centres)
        z = np.zeros(len(centres),dtype=float)
        z[hits] = 1.
        x.append(feat[eligible])
        y.append(z)
    if not x or not sum(map(len,x)):
        raise ValueError("No observed events in the shared 66-species publisher calibration")
    features = np.concatenate(x).astype(float)
    design = np.column_stack((features,np.ones(len(features))))
    labels = np.concatenate(y)
    if not np.any(labels) or np.all(labels):
        # Finite one-class fallback, recorded as the exact intercept-only smooth rate.
        rate = (labels.sum()+.5)/(len(labels)+1)
        return np.asarray([0.,0.,0.,np.log(rate/(1-rate))])
    def objective(beta):
        eta = design @ beta
        penalty = np.r_[beta[:3],0.]
        loss = np.logaddexp(0,eta).sum() - labels@eta + .5*(beta[:3]@beta[:3])
        gradient = design.T @ (expit(eta) - labels) + penalty
        return loss,gradient
    solved = minimize(objective,np.zeros(4),jac=True,method="L-BFGS-B")
    if not solved.success:
        raise RuntimeError(f"Static event calibration failed: {solved.message}")
    return solved.x


def base_event_set(spectrum, beta, *, local_score=None, source_fraction=None):
    continuous,parts,features,centres = _components(spectrum)
    matrix = np.column_stack((features,np.ones(len(features))))
    score = expit(matrix @ np.asarray(beta))
    if local_score is not None:
        area = parts.sum(1)
        trust = (parts*source_fraction[None]).sum(1)/np.maximum(area,1e-8)
        confidence = (parts*local_score[None]*source_fraction[None]).sum(1)/np.maximum(area*trust,1e-8)
        score = score*(1-trust)+trust*confidence
    return continuous, parts, centres, score


def _pack_events(parts,centres,scores):
    return [(float(scores[j]),float(2*parts[j].sum()),float(centres[j]),j)
            for j in range(len(centres)) if np.isfinite(centres[j]) and parts[j].sum()>0]


def publish(events, birth, cutoff):
    """Re-render one frozen context, base proposals take precedence within resolution."""
    floor, old, centers, scores = events
    new, new_centers, new_scores = birth
    spectrum = floor.copy()
    kept = set()
    anchors = []
    if cutoff in ("ALL_OFF",float("inf")):
        return spectrum, kept
    cutoff = float(cutoff)
    for label, parts, c, s in (("base",old,centers,scores),("birth",new,new_centers,new_scores)):
        rank = sorted(_pack_events(parts,c,s),key=lambda t:(-t[0],-t[1],t[2],t[3]))
        for priority, _, centre, j in rank:
            if priority>=cutoff and all(abs(centre-previous)>=8 for previous in anchors):
                spectrum += parts[j]
                anchors.append(centre)
                kept.add((label,j))
    return spectrum, kept


def release_arms(output, beta, thresholds, *, log_events=False):
    def arr(value):
        return value.detach().cpu().numpy()

    base,score,mass,birth,c,p,w,area = map(arr, (output[k] for k in (
        "base","model_score","source_fraction","birth_parts","centre",
        "birth_probability","width","area")))
    result = np.zeros((len(thresholds),*base.shape),dtype="f")
    events_by_sample = []
    for i,y in enumerate(base):
        ir_events = base_event_set(y,beta,local_score=score[i],source_fraction=mass[i])
        anticipated = (birth[i],c[i],p[i])
        provenance = []
        for t,cutoff in enumerate(thresholds):
            pred,kept = publish(ir_events,anticipated,cutoff)
            result[t,i] = pred
            if log_events:
                _, old, centers, scores = ir_events
                provenance.append(dict(threshold=str(cutoff), base=[
                    [float(centers[j]),float(2*old[j].sum()),float(scores[j]),("base",j) in kept]
                    for j in range(len(old))], birth=[
                    [float(c[i,j]),float(area[i,j]),float(p[i,j]),float(w[i,j]),("birth",j) in kept]
                    for j in range(len(c[i]))]))
        events_by_sample.append(provenance)
    return result, events_by_sample


def write_events(path, ids, rows):
    with path.open("w", encoding="utf8") as f:
        for sid, data in zip(ids,rows):
            f.write(json.dumps(dict(sample_id=str(sid),settings=data),ensure_ascii=False,allow_nan=False)+"\n")

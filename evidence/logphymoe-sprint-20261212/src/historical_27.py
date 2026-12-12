"""Training-side feasibility of a coherent, area-preserving donor frequency warp."""
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import grey_opening

OUT = Path(__file__).parent
DATA = OUT.parent / "pilot_inputs/train_with_source_params.npz"
sys.path.insert(0,str(DATA.parent))
from reference_metrics import _peak_centres, _match_offsets
WORK_GRID = (-8.0, 0.0, 8.0)  # cm^-1 at each of three equally spaced interior knots
WARPS = sorted(itertools.product(WORK_GRID, repeat=3), key=lambda t: (sum(abs(v) for v in t), t))
assert WARPS[0] == (0.0, 0.0, 0.0)


def segments(mask):
    changes = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def centered_cosine(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-12 else -1.0


def choose_donor(q, species, ir, valid, ids):
    best = None
    for d in range(len(species)):
        if species[d] == species[q]:
            continue
        shared = valid[q] & valid[d]
        if shared.sum() < 0.9 * valid[q].sum():
            continue
        key = (-centered_cosine(ir[q, shared], ir[d, shared]), ids[d])
        if best is None or key < best[0]:
            best = key, d
    if best is None:
        raise ValueError("No legal donor.")
    return best[1]


def fold_mean(y, valid, species, exclude):
    by_species = []
    for s in np.unique(species):
        if s == exclude:
            continue
        sel = species == s
        count = valid[sel].sum(axis=0)
        mean = np.divide(np.where(valid[sel], y[sel], 0).sum(axis=0), count,
                         out=np.full(y.shape[1], np.nan), where=count > 0)
        by_species.append(mean)
    mats = np.array(by_species)
    count = np.isfinite(mats).sum(axis=0)
    return np.divide(np.nansum(mats, axis=0), count, out=np.zeros(y.shape[1]), where=count > 0)


def peak_component(y, mask):
    out = np.zeros_like(y)
    for l, r in segments(mask):
        values = y[l:r]
        base = grey_opening(values, size=min(len(values), 41), mode="nearest")
        out[l:r] = np.maximum(values - base, 0)
    return out


def peaktable(y, valid):
    peaks = []
    for l, r in segments(valid):
        centres = _peak_centres(y[l:r], 2*np.arange(l,r), 0.1, 8.0)
        peaks.append(centres)
    return peaks


def counts(truth_peaks, pred_peaks):
    tp = npred = ntrue = 0
    for a, b in zip(truth_peaks, pred_peaks, strict=True):
        ntrue += len(a)
        npred += len(b)
        if len(a) and len(b):
            tp += len(_match_offsets(a,b,8.0))
    return np.array([tp, npred - tp, ntrue - tp], dtype=int)


def f1(c):
    tp, fp, fn = c
    den = 2 * tp + fp + fn
    return 2 * tp / den if den else 0.0


def build_warps(grid, valid, qir, dir_, donor_peak, original, draman):
    # IR is an intensity curve. Only Raman peak mass undergoes conservative bin remapping.
    segs = [(i,j) for i,j in segments(valid) if (j-i)*2 >= 128]
    predictions, ir_scores, mass_errors = [], [], []
    for displacement in WARPS:
        y = original.copy()
        aligned_ir = dir_.copy()
        mass_err = 0.0
        if displacement != WARPS[0]:
            for l, r in segs:
                edges = np.r_[grid[l:r] - 1, grid[r-1] + 1]
                knots = np.linspace(edges[0], edges[-1], 5)
                mapped = knots + np.r_[0, displacement, 0]
                assert np.all(np.diff(mapped) > 0)
                xinv = np.interp(edges, mapped, knots)
                cum = np.r_[0, np.cumsum(donor_peak[l:r] * 2)]
                shifted = np.diff(np.interp(xinv, edges, cum)) / 2
                mass_err = max(mass_err, abs(np.sum(shifted-donor_peak[l:r])*2))
                y[l:r] = draman[l:r] - donor_peak[l:r] + shifted
                ctr_inv = np.interp(grid[l:r], mapped, knots)
                aligned_ir[l:r] = np.interp(ctr_inv, grid[l:r], dir_[l:r])
        use = np.zeros_like(valid)
        for l, r in segs:
            use[l:r] = True
        score = centered_cosine(qir[use], aligned_ir[use]) if use.any() else 0.0
        predictions.append(y)
        ir_scores.append(score)
        mass_errors.append(mass_err)
    return predictions, ir_scores, mass_errors, segs


def main():
    with np.load(DATA, allow_pickle=False) as data:
        sel = data['fold'] != 0  # all raw intensities subset directly to outer training species
        ids, species, ir, im, y, ym = [data[key][sel].copy() for key in
                                         ['sample_id','species','ir','ir_mask','raman','raman_mask']]
        ra, ia = data['raman_axis'], data['ir_axis']
    ir = ir.astype(float)
    y = y.astype(float)
    assert np.allclose(np.diff(ra), 2) and np.allclose(np.diff(ia), 2)
    inside = (ra >= ia[0]) & (ra <= ia[-1])
    common_idx = np.searchsorted(ia, ra[inside])
    assert np.array_equal(ia[common_idx], ra[inside])
    aligned_ir = np.zeros((len(ir), len(ra)), dtype=float)
    aligned_im = np.zeros(aligned_ir.shape, dtype=bool)
    aligned_ir[:, inside], aligned_im[:, inside] = ir[:,common_idx], im[:,common_idx]
    means = {s: fold_mean(y, ym, species, s) for s in np.unique(species)}
    results = []
    for q, qid in enumerate(ids):
        d = choose_donor(q, species, ir, im, ids)
        assert species[q] != species[d]
        donor = np.where(ym[d], y[d], means[species[q]])
        valid = aligned_im[q] & aligned_im[d] & ym[d]
        predictions, ir_scores, errors, segs = build_warps(
            ra, valid, aligned_ir[q], aligned_ir[d], peak_component(y[d], ym[d]), donor, y[d])
        truth_peaks = peaktable(y[q], ym[q])
        cs = [counts(truth_peaks, peaktable(p, ym[q])) for p in predictions]
        best_ir = int(np.argmax(ir_scores))
        # F1 oracle for individual specimens only; not an upper bound on species-macro effect.
        best_ref = int(np.argmax([f1(c) for c in cs]))
        for arm, i in [('identity',0),('IR_choice',best_ir),('Raman_assisted',best_ref)]:
            c = cs[i]
            rmse = float(np.mean((predictions[i][ym[q]]-y[q][ym[q]])**2)**.5)
            results.append(dict(arm=arm, sample_id=str(qid),species=str(species[q]),
                                donor=str(ids[d]),donor_species=str(species[d]),
                                tp=int(c[0]),fp=int(c[1]),fn=int(c[2]),rmse=rmse,
                                knots='|'.join(str(v) for v in WARPS[i]),identity=(i==0),
                                max_abs_shift=max(abs(v) for v in WARPS[i]),ir_score=ir_scores[i],
                                mass_err=errors[i],warped_candidate_domain_cm1=int(sum(r-l for l,r in segs)*2)))
    with (OUT/'rows.csv').open('w') as handle:
        writer=csv.DictWriter(handle, fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    summary = {'n_specimens':len(ids), 'n_species':len(np.unique(species)), 'distinct_donors':len({r['donor'] for r in results}), 'arms':{}}
    per = defaultdict(dict)
    arms = ['identity','IR_choice','Raman_assisted']
    for arm in arms:
        subset = [r for r in results if r['arm']==arm]
        pooled = []
        for s in sorted(set(species)):
            rs = [r for r in subset if r['species']==s]
            c = np.sum([[r[k] for k in ['tp','fp','fn']] for r in rs],axis=0)
            avg_rmse=np.mean([r['rmse'] for r in rs])
            pp = {'tp':int(c[0]),'fp':int(c[1]),'fn':int(c[2]),'f1':float(f1(c)),'fp_per_spec':float(c[1]/len(rs)),'rmse':float(avg_rmse)}
            per[s][arm] = pp
            pooled.append(pp)
        vals = np.array([v['f1'] for v in pooled]);delta = vals-np.array([per[s]['identity']['f1'] for s in sorted(set(species))])
        summary['arms'][arm] = dict(tp=sum(r['tp'] for r in subset),fp=sum(r['fp'] for r in subset),fn=sum(r['fn'] for r in subset),
                                    macro_f1=vals.mean(),macro_fp_per_spec=np.mean([v['fp_per_spec'] for v in pooled]),
                                    macro_rmse=np.mean([v['rmse'] for v in pooled]),macro_delta=delta.mean(),
                                    species_win_tie_loss=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
                                    nonidentity=sum(not r['identity'] for r in subset), max_mass_error=max(r['mass_err'] for r in subset),
                                    domain_cm1_range=[min(r['warped_candidate_domain_cm1'] for r in subset),max(r['warped_candidate_domain_cm1'] for r in subset)])
    with (OUT/'species.csv').open('w') as handle:
        fields=['species','arm','tp','fp','fn','f1','fp_per_spec','rmse','delta_to_identity']
        writer=csv.DictWriter(handle, fieldnames=fields);writer.writeheader()
        for s, row in per.items():
            for arm,p in row.items():
                writer.writerow(dict(species=s,arm=arm,**p,delta_to_identity=p['f1']-row['identity']['f1']))
    print(json.dumps(summary,ensure_ascii=False,indent=2));(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()

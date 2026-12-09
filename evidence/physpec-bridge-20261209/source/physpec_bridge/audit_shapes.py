"""Full-spectrum shape audits on the common measured Raman support."""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from scipy.spatial.distance import jensenshannon

from specbridge_v2.scoring import AXIS


def _correlation(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _peak_features(roster, y, mask, si):
    rows = []
    for lo, hi in _spans(mask):
        seg = y[lo:hi].astype(float)
        if si:
            indices, _ = find_peaks(seg, height=.05, prominence=.02)
        else:
            locs = roster.centres(seg, AXIS[lo:hi], .10, 8.0)
            indices = np.searchsorted(AXIS[lo:hi], locs)
        if len(indices):
            widths = peak_widths(seg, indices, rel_height=.5)[0] * 2.
            rows.extend(zip(AXIS[lo + indices], seg[indices], widths, np.repeat(lo, len(indices))))
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def _js(fit, truth, prediction, weights):
    fit = fit[np.isfinite(fit)]
    if not len(fit):
        return np.nan
    edges = np.unique(np.quantile(fit, np.linspace(0, 1, 11)))
    inner_edges = edges[1:-1]
    def hist(values):
        assignments = np.where(np.isfinite(values), 1 + np.searchsorted(inner_edges, values, side='right'), 0)
        return np.bincount(assignments, weights=weights, minlength=len(inner_edges) + 2)
    return float(jensenshannon(hist(truth), hist(prediction), base=2.) ** 2)


def _macro(series, species):
    valid = series.notna()
    return series[valid].groupby(species[valid]).mean().mean(), int(valid.sum()), species[valid].nunique()


def add_peak_means(summary, details):
    summary=summary.copy()
    measure_keys=[f'{prefix}_{label}_{metric}' for prefix in ('official','si') for label in ('truth','pred') for metric in ('height','fwhm')]
    records=[]
    for fold in summary.fold:
        specimens=details if str(fold)=='all' else details[details.fold==int(fold)]
        record={}
        for key in measure_keys:
            record[key],record[key+'_n_specimens'],record[key+'_n_species']=_macro(specimens[key],specimens.species)
        records.append(record)
    for key in records[0]:summary[key]=[v[key] for v in records]
    summary['si_height_threshold']=.05;summary['si_prominence_threshold']=.02
    summary['official_prominence_threshold']=.10;summary['official_min_distance_cm']=8.
    return summary


def shape_audit(roster, indices, pred, truth_ledger):
    t = roster.table
    rows, aggregates = [], []
    for pos, i in enumerate(indices):
        mask = t['raman_mask'][i]
        p, y = pred[pos, mask].astype(float), t['raman'][i, mask].astype(float)
        dp = np.diff(pred[pos].astype(float))[mask[1:] & mask[:-1]] / 2.
        dy = np.diff(t['raman'][i].astype(float))[mask[1:] & mask[:-1]] / 2.
        norm = np.linalg.norm(y) * np.linalg.norm(p)
        item = dict(sample_id=roster.ids[i], species=roster.species[i], fold=roster.folds[i],
                    common_bins=int(mask.sum()), pearson_r=_correlation(p, y), derivative_r=_correlation(dp, dy),
                    sam_rad=float(np.arccos(np.clip(np.dot(p, y) / norm, -1., 1.))) if norm > 0 else np.nan,
                    sigma_pred_over_sigma_true=np.std(p) / np.std(y) if len(y) and np.std(y) > 0 else np.nan)
        for si, prefix in [(False, 'official'), (True, 'si')]:
            true_peaks = _peak_features(roster, t['raman'][i], mask, si)
            pred_peaks = _peak_features(roster, pred[pos], mask, si)
            for label, peaks in [('truth', true_peaks), ('pred', pred_peaks)]:
                item[f'{prefix}_{label}_n'] = len(peaks)
                for col, name in [(1, 'height'), (2, 'fwhm')]:
                    item[f'{prefix}_{label}_{name}'] = np.mean(peaks[:, col]) if len(peaks) else np.nan
            if si:
                distances = []
                for center, _, _, span in true_peaks:
                    candidates = pred_peaks[pred_peaks[:, 3] == span, 0]
                    if len(candidates): distances.append(np.min(np.abs(candidates - center)))
                item['si_appd_nearest_cm'] = np.mean(distances) if distances else np.nan
                item['si_n_matched_nearest'] = len(distances)
        rows.append(item)
    details = pd.DataFrame(rows)
    for fold, part in details.groupby('fold'):
        names = part.species
        weights = 1 / names.map(names.value_counts()).to_numpy()
        official = truth_ledger[truth_ledger.fold == fold]
        matched = official[official.hit]
        common_error = (matched.pred_cm - matched.true_cm).abs()
        item = dict(fold=fold, n_specimens=len(part), n_species=names.nunique(), n_true_peaks=len(official),
                    n_matched_peaks=len(matched), n_predicted_peaks=part.official_pred_n.sum(),
                    appd_matched_cm=common_error.mean(), matched_true_coverage=len(matched)/len(official) if len(official) else np.nan,
                    n_common_bins=part.common_bins.sum(), n_zero_variance_true=int(part.sigma_pred_over_sigma_true.isna().sum()))
        for key in ['sigma_pred_over_sigma_true', 'pearson_r', 'derivative_r', 'sam_rad', 'si_appd_nearest_cm']:
            item[key], item[key+'_n_specimens'], item[key+'_n_species'] = _macro(part[key], names)
        for prefix in ['official', 'si']:
            for feature in ['height', 'fwhm']:
                fit = details[details.fold != fold][f'{prefix}_truth_{feature}'].to_numpy()
                item[f'{prefix}_{feature}_js'] = _js(fit, part[f'{prefix}_truth_{feature}'].to_numpy(),
                                                     part[f'{prefix}_pred_{feature}'].to_numpy(), weights)
        aggregates.append(item)
    summary = pd.DataFrame(aggregates)
    total = dict(fold='all', n_specimens=len(details), n_species=details.species.nunique())
    for col in summary.columns:
        if col in total: continue
        if col.startswith('n_') or col.endswith(('_n_specimens','_n_species')):
            total[col] = summary[col].sum()
        elif col.endswith('_js'):
            total[col] = summary[col].mean()
        elif col in details:
            total[col] = _macro(details[col], details.species)[0]
    matched = truth_ledger[truth_ledger.hit]
    total['appd_matched_cm'] = (matched.pred_cm - matched.true_cm).abs().mean()
    total['matched_true_coverage'] = len(matched)/len(truth_ledger) if len(truth_ledger) else np.nan
    return add_peak_means(pd.concat([summary, pd.DataFrame([total])], ignore_index=True),details), details


def update_peak_means(run):
    """Upgrade summaries from their archived per-specimen measurements without another peak search."""
    from specbridge_v2.scoring import write_table
    from .report_arm import update_global
    for record in sorted((run/'scores').glob('seed-*/*/SCORED.json')):
        folder=record.parent
        for filename in ['baseline_physics.csv','baseline_physics_si.csv']:
            path=folder/filename
            if not path.is_file():continue
            table=pd.read_csv(path)
            prefix='si_' if '_si.' in filename else 'official_'
            if prefix+'pred_height_n_specimens' in table:continue
            outputs=[]
            for point,part in table.groupby('point',sort=False):
                details=pd.read_csv(folder/str(point)/'baseline_physics_specimens.csv')
                merged=add_peak_means(part,details)
                for key in merged:
                    if key.startswith(prefix):part=part.assign(**{key:merged[key].to_numpy()})
                outputs.append(part)
            write_table(path,pd.concat(outputs,ignore_index=True))
    update_global(run,['baseline_physics.csv','baseline_physics_si.csv'])


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',required=True,type=Path);a=p.parse_args()
    update_peak_means(a.run)

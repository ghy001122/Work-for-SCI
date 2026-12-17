"""Generate short supplement from released G1 tables. No method selection."""
from pathlib import Path
import csv
from statistics import fmean
from collections import Counter
R=Path(__file__).resolve().parents[1];T=R/'tables'


def read(stem):
    with (T/(stem+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def text():
    a={(r['method'],r['condition']):r for r in read('core')}
    pairs={(r['condition'],r['comparator'],r['metric']):r for r in read('core_paired')}
    success={(r['condition'],r['method'],r['action']):r for r in read('core_routes')}
    lines=[
        '# Internal prediction and control interpretation','',
        'We scored complete Raman predictions at 2 cm⁻¹ intervals from 180 to 1,428 cm⁻¹. Each score used the continuous support segments of the measured target, whereas inference used the complete predicted axis. On each segment the detector used prominence 0.10, a minimum separation of four bins and a stable tie rule. A one-to-one assignment maximized the number of matches within 8 cm⁻¹ inclusive and then minimized their total absolute distance. A change in the matched reference set need not imply the insertion or deletion of a predicted peak.','',
        'Each species and condition pooled matches, false detections and references over its specimens. Peak F1 was twice the number of matches divided by the sum of matches, false detections and references. Two empty sets scored one. We averaged false detections per spectrum, supported RMSE and failure indicators within species. RMSE was calculated per spectrum before averaging. Each species and then each of the four degraded conditions received equal weight. False-only views contain at least one detection and no match. Their denominator includes all views. The separate total counts retain specimen weighting.','',
        'The clean retrieval gallery used non-query records in the same evaluation fold and the intersection of their target masks. A query was eligible only when a gallery counterpart of the same species existed. Cosine similarity to the gallery determined the assigned species. An all-zero query failed. We averaged the hit proportion within each of the 38 eligible species, accounting for 72 queries. The gallery is an evaluation resource only.','',
        'Intervals use 10,000 paired species resamples with replacement within the four folds, preserving every specimen and condition of the selected species and keeping predictors fixed. Seed 2026 determines the resampling stream. The reported limits are its 2.5th and 97.5th percentiles. The signs in core_paired.csv are always Ω minus the comparator. The raw count contrasts resample totals, whereas the rate contrasts resample species averages.','',
        'The common development track uses a fold-scoped LP background. B and B_G retain their historical calibration. The matching B_G archive covers clean input only. The historical S, W and Repair rows use the earlier development path, which included opposite-half calibration. Their absolute results provide historical context. Wbudget uses an internally fixed weak-peak threshold and falls back to S. Its compliance is judged on the released views. The comparator Simple shares the proposed neural candidate menu. SimpleOwn chooses its configuration separately on the training side.','',
        'The ungated Joint row uses the top score on the original Repair menu, with K only for an empty menu. The F_T and F_ADD rows are separate counterfactuals. Each uses the highest-ranked legal proposal from one branch and falls back to K when no proposal exists. These rows describe proposal quality without the arbiter and are excluded from model selection. All three use the same incoming views but the original and redesigned menus differ. The comparison does not identify the separate causal effect of branch specialization.','',
        'A safe gain requires at least one newly matched reference, no lost matched reference, and no increase in false positives. For additions the new full-axis detection also needs target support. An alternative with fewer false positives and an unchanged matched set is separately counted as a reduction only. The detailed action table reports both quantities.','',
        '## Locked measurements','']
    for cond in ['clean','degraded']:
        r=a['Omega',cond]
        lines.append(f'For {cond} input, Ω achieved macro F1 {float(r["f1"]):.6f}, macro false detections {float(r["macro_fp"]):.6f}, recall {float(r["recall"]):.6f} and RMSE {float(r["rmse"]):.6f}. It changed {r["changed_S"]} of {r["views"]} S spectra. The matched-reference ledger records {r["gain"]} gains and {r["loss"]} losses, with {int(r["d_fp"]):+d} false detections relative to S.')
        lines.append('')
        for ctrl in ['S','W','Simple','Repair','R2']:
            p=pairs[cond,ctrl,'f1']
            omit=[float(p['omit_fold'+str(f)]) for f in range(4)]
            lines.append(f'- Against {ctrl}, ΔF1 was {float(p["delta"]):+.6f} (95% interval {float(p["lo95"]):+.6f} to {float(p["hi95"]):+.6f}). Deleting one fold yielded {min(omit):+.6f} to {max(omit):+.6f}.')
        lines.append('')
    lines.extend(['## Proposal and release counts across degraded views','',
       '| Path | ADD choices | T choices | Safe gains | Pure FP reductions | Net TP | Net FP |',
       '|---|---:|---:|---:|---:|---:|---:|'])
    for method in ('Joint','F_T','F_ADD','Simple','Omega'):
        g=lambda k:success['degraded',method,k]
        y=g('all')
        lines.append(f'| {method} | {g("ADD")["selected"]} | {g("T")["selected"]} | {y["safe_gain"]} | {y["safe_fp_reduction_only"]} | {y["net_tp"]} | {y["d_fp"]} |')
    e=Counter(r['event'] for r in read('core_retrieval'))
    lines.extend(['',f'For the 72 eligible clean gallery queries, Ω retained {e["retained"]} correct S assignments, gained {e["gained"]}, lost {e["lost"]} and left {e["still_wrong"]} incorrect. The query counts have different weights from the species-macro retrieval score.',''])
    j=next(r for r in read('core_jitter') if r['condition']=='all' and r['repeat']=='pooled')
    times=read('core_jitter_timing')
    lines.extend([
        '## Perturbation sensitivity','',
        f'Three independent perturbations added zero-mean Gaussian noise with standard deviation 0.005 only at observed normalized IR positions, clipping to [0, 1]. Across {j["views"]} paired comparisons with the unperturbed release, the winning slot changed in {float(j["slot_change"]):.2%}. The complete predicted peak set was unchanged at exact coordinates in {float(j["exact_same"]):.2%} and under one-to-one matching within 8 cm⁻¹ in {float(j["matching_same"]):.2%}. Mean tolerance-based Jaccard agreement was {float(j["jaccard_8"]):.6f}. Two empty sets have agreement one. Slot stability does not imply candidate identity because the menu is regenerated. The pooled perturbation performance table averages each metric over the three repeats.','',
        f'The 12 perturbation jobs recorded {sum(float(r["upstream_s"]) for r in times):.2f} cumulative seconds for upstream processing and {sum(float(r["prediction_s"]) for r in times):.2f} for the locked model, or {fmean(float(r["ms_per_view"]) for r in times):.2f} ms per view across the recorded batches. Overlapping jobs contribute their own durations. This is a cost of the measured pipeline with cached training assets. It excludes reference scoring, fitting, instrument time and end-to-end service overhead.','',
        'Sources include tables/core.csv, core_paired.csv, core_routes.csv, core_retrieval.csv, core_jitter.csv and core_jitter_timing.csv. The raw evidence is in scores/core_views.csv, core_routes.csv and core_stability.csv.'])
    (T/'core_note.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':text()

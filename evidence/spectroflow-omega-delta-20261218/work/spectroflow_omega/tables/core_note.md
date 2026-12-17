# Internal prediction and control interpretation

We scored complete Raman predictions at 2 cm⁻¹ intervals from 180 to 1,428 cm⁻¹. Each score used the continuous support segments of the measured target, whereas inference used the complete predicted axis. On each segment the detector used prominence 0.10, a minimum separation of four bins and a stable tie rule. A one-to-one assignment maximized the number of matches within 8 cm⁻¹ inclusive and then minimized their total absolute distance. A change in the matched reference set need not imply the insertion or deletion of a predicted peak.

Each species and condition pooled matches, false detections and references over its specimens. Peak F1 was twice the number of matches divided by the sum of matches, false detections and references. Two empty sets scored one. We averaged false detections per spectrum, supported RMSE and failure indicators within species. RMSE was calculated per spectrum before averaging. Each species and then each of the four degraded conditions received equal weight. False-only views contain at least one detection and no match. Their denominator includes all views. The separate total counts retain specimen weighting.

The clean retrieval gallery used non-query records in the same evaluation fold and the intersection of their target masks. A query was eligible only when a gallery counterpart of the same species existed. Cosine similarity to the gallery determined the assigned species. An all-zero query failed. We averaged the hit proportion within each of the 38 eligible species, accounting for 72 queries. The gallery is an evaluation resource only.

Intervals use 10,000 paired species resamples with replacement within the four folds, preserving every specimen and condition of the selected species and keeping predictors fixed. Seed 2026 determines the resampling stream. The reported limits are its 2.5th and 97.5th percentiles. The signs in core_paired.csv are always Ω minus the comparator. The raw count contrasts resample totals, whereas the rate contrasts resample species averages.

The common development track uses a fold-scoped LP background. B and B_G retain their historical calibration. The matching B_G archive covers clean input only. The historical S, W and Repair rows use the earlier development path, which included opposite-half calibration. Their absolute results provide historical context. Wbudget uses an internally fixed weak-peak threshold and falls back to S. Its compliance is judged on the released views. The comparator Simple shares the proposed neural candidate menu. SimpleOwn chooses its configuration separately on the training side.

The ungated Joint row uses the top score on the original Repair menu, with K only for an empty menu. The F_T and F_ADD rows are separate counterfactuals. Each uses the highest-ranked legal proposal from one branch and falls back to K when no proposal exists. These rows describe proposal quality without the arbiter and are excluded from model selection. All three use the same incoming views but the original and redesigned menus differ. The comparison does not identify the separate causal effect of branch specialization.

A safe gain requires at least one newly matched reference, no lost matched reference, and no increase in false positives. For additions the new full-axis detection also needs target support. An alternative with fewer false positives and an unchanged matched set is separately counted as a reduction only. The detailed action table reports both quantities.

## Locked measurements

For clean input, Ω achieved macro F1 0.223947, macro false detections 1.177841, recall 0.180290 and RMSE 0.122855. It changed 156 of 160 S spectra. The matched-reference ledger records 0 gains and 10 losses, with -19 false detections relative to S.

- Against S, ΔF1 was -0.006206 (95% interval -0.014434 to +0.000725). Deleting one fold yielded -0.007615 to -0.003891.
- Against W, ΔF1 was -0.006893 (95% interval -0.015148 to +0.000127). Deleting one fold yielded -0.008669 to -0.004511.
- Against Simple, ΔF1 was +0.000000 (95% interval +0.000000 to +0.000000). Deleting one fold yielded +0.000000 to +0.000000.
- Against Repair, ΔF1 was -0.006206 (95% interval -0.014434 to +0.000725). Deleting one fold yielded -0.007615 to -0.003891.
- Against R2, ΔF1 was +0.021067 (95% interval -0.028358 to +0.074264). Deleting one fold yielded +0.002180 to +0.033967.

For degraded input, Ω achieved macro F1 0.151021, macro false detections 0.884943, recall 0.120937 and RMSE 0.128015. It changed 479 of 640 S spectra. The matched-reference ledger records 4 gains and 15 losses, with -19 false detections relative to S.

- Against S, ΔF1 was -0.003282 (95% interval -0.007648 to +0.000880). Deleting one fold yielded -0.004886 to -0.000307.
- Against W, ΔF1 was -0.004173 (95% interval -0.009275 to +0.000779). Deleting one fold yielded -0.004977 to -0.001904.
- Against Simple, ΔF1 was -0.008844 (95% interval -0.015748 to -0.002611). Deleting one fold yielded -0.010827 to -0.006229.
- Against Repair, ΔF1 was -0.002904 (95% interval -0.007312 to +0.001344). Deleting one fold yielded -0.004383 to +0.000196.
- Against R2, ΔF1 was -0.006882 (95% interval -0.025819 to +0.011050). Deleting one fold yielded -0.013633 to -0.002196.

## Proposal and release counts across degraded views

| Path | ADD choices | T choices | Safe gains | Pure FP reductions | Net TP | Net FP |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 23 | 617 | 20 | 6 | 22 | 130 |
| F_T | 0 | 616 | 15 | 34 | 1 | 79 |
| F_ADD | 640 | 0 | 116 | 0 | 116 | 519 |
| Simple | 254 | 263 | 40 | 33 | 25 | 180 |
| Omega | 11 | 468 | 4 | 34 | -11 | -19 |

For the 72 eligible clean gallery queries, Ω retained 32 correct S assignments, gained 1, lost 1 and left 38 incorrect. The query counts have different weights from the species-macro retrieval score.

## Perturbation sensitivity

Three independent perturbations added zero-mean Gaussian noise with standard deviation 0.005 only at observed normalized IR positions, clipping to [0, 1]. Across 2400 paired comparisons with the unperturbed release, the winning slot changed in 7.67%. The complete predicted peak set was unchanged at exact coordinates in 80.00% and under one-to-one matching within 8 cm⁻¹ in 84.54%. Mean tolerance-based Jaccard agreement was 0.880892. Two empty sets have agreement one. Slot stability does not imply candidate identity because the menu is regenerated. The pooled perturbation performance table averages each metric over the three repeats.

The 12 perturbation jobs recorded 501.02 cumulative seconds for upstream processing and 327.53 for the locked model, or 345.23 ms per view across the recorded batches. Overlapping jobs contribute their own durations. This is a cost of the measured pipeline with cached training assets. It excludes reference scoring, fitting, instrument time and end-to-end service overhead.

Sources include tables/core.csv, core_paired.csv, core_routes.csv, core_retrieval.csv, core_jitter.csv and core_jitter_timing.csv. The raw evidence is in scores/core_views.csv, core_routes.csv and core_stability.csv.

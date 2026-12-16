# G3. Donor-bank scaling, conditional generation and candidate selection

## What this experiment tests

The fixed experiment holds the 208 historical Loose proposals constant across 117 specimens and 67 species. The remaining 432 degraded views retain their Loose spectra in every arm. The B readout experiment uses the frozen historical Stage A parent and a separate shortlist for each view. Neither exercise changes the main RepairNet predictions. No conditional flow was used to publish a line in the main experiment or in the diagnostic B readout, which retained full physical shifts in folds 0–1 and templates in folds 2–3.

For each cross-fitting block, eligible donors were counted from the identities in the upstream fitted pool. The corrected B input replaces hit and coverage counts with the hit fraction among supported species and the coverage fraction among eligible species, and adds an empty-coverage flag. Fitting and inference use 65 inputs. The pre-existing parent spectra, geometric solutions, particle draws, detector, widths and line bounds were retained. There were six 44-species fits and four 66-species fits with seed 2026, 24 epochs and 1,752 optimizer updates in total. Updating the four B heads required 57.05 seconds of model fitting on a Tesla V100, excluding generation and calibration. No new A model was fitted for this diagnostic.

The 44-species models used cross-fitted queries with 22-species banks. Their predictions on the third group of 22 species generated the inner calibration panels with 44-species banks. Calibration used the historical cross-fitted A parent for each view and rebuilt both shortlists. The 66-species models used cross-fitted 44-species banks and evaluated the outer group with a 66-species bank. Current readouts retain the historical pool, arm and numerical cutoff in each fold. These choices assess the combined effects of scaling, refitting, calibration on the selected parent and shortlist renewal. The effect of any single change is not identified.

## Fixed proposals

Each flow used 16 common normal draws per candidate, four Euler steps, full-spectrum peak protection, and the L1 medoid among legal spectra. If all draws failed, the parent was retained. We also rendered all nine constant shifts in the range −8 to +8 cm⁻¹ at 2 cm⁻¹ spacing. Zero shift exactly reproduced the template. The sign of a parameter shift can differ from the direction of the newly detected maximum. No offset was selected for release.

| Model | New / lost reference matches | Net | Macro F1 on 640 views | TP / FP |
|---|---:|---:|---:|---:|
| Loose template | 0 / 0 | 0 | 0.175141 | 356 / 737 |
| Half physical shift | 6 / 2 | +4 | 0.176549 | 360 / 733 |
| Full physical shift | 9 / 4 | +5 | 0.175866 | 361 / 732 |
| Historical CFM and OT-CFM, each | 15 / 7 | +8 | 0.176352 | 364 / 728 |
| Refitted regression | 13 / 4 | +9 | 0.178213 | 365 / 726 |
| Refitted CFM and OT-CFM, each | 9 / 6 | +3 | 0.176697 | 359 / 734 |

Each refitted flow attained the gross-gain target of eight and missed the stretch target of twelve. Net changes by fold were +5, +1, −4 and +1. Across the 208 views, deduplication by specimen and reference center left seven gained and three lost identities. The paired F1 difference from the template was +0.001557 with a descriptive 95% interval of [−0.001932, +0.005037]. The corresponding difference from the refitted regression was −0.001516 [−0.002797, −0.000472]. All fixed-proposal arms exceeded the total FP budget of 560. The findings do not support a performance advantage for either flow or for optimal-transport coupling.

The number of OT-CFM detections shifted toward lower wavenumbers fell from 172 to 120. For 85 proposals with an observed, previously unmatched local reference within ±24 cm⁻¹ of the proposal, mean absolute center error changed from 10.894 cm⁻¹ for the template to 10.753 cm⁻¹ for refitted OT-CFM. Mean absolute errors in the composite peak height and half-prominence width changed from 0.320 and 10.520 cm⁻¹ to 0.325 and 10.709 cm⁻¹. The 123 other proposals have no such target. Height here is the relative spectrum value at the detected maximum. The additive component height and nominal width are reported separately.

## Candidate calibration and release

Across all 54,733 distinct legal edits in the five ordinary views, 42,312 historical coverage inputs exceeded the fitted ±6 SD range. The corrected coverage fraction crossed that limit for 260 edits. On the original degraded union of 7,208 candidates, 7,169 had reference support. The raw direct-success mean changed from 0.723281 to 0.106086 at an observed rate of 0.112010. The raw Brier score fell from 0.497296 to 0.099759 and remained slightly above the empirical same-panel constant of 0.099464. After calibration the Brier score was 0.098301 and candidate AUC was 0.5967. The direct-success model estimates template success. Its secondary conditional head estimates whether a failed template could be repaired within the protected geometric search. The unconditional repairability probability had a calibrated Brier score of 0.074671 against a constant of 0.075409. A separate success model scored the spectrum actually produced by each arm. Refitted OT-CFM attained 0.096119 against its own empirical constant of 0.097618.

On that same candidate panel, 5,268 supported proposals had no nearby unmatched reference. One of the 1,901 with a local reference had no retained OT-CFM draw after refitting. On the other 1,900, 50% interval coverage rose from 10.21% to 51.11% with mean width increasing from 5.13 to 22.32 cm⁻¹. At 80%, coverage rose from 25.32% to 80.63% and mean width rose from 11.18 to 37.75 cm⁻¹. These intervals use a held-out residual expansion and refer to the latent line center. The widths preclude a claim of accurate localization at the ±8 cm⁻¹ matching tolerance.

The old and revised B readers had 361 and 395 degraded views with an available success in the locked pool. Successful top choices numbered 107 and 124, respectively. Holding the original shortlist constant gave 111 after refitting. The revised reader issued 134 edits, including one with unknown center support, versus 47 historically. Its new matches against the historical Stage A parent rose from 14 to 31 with no matched identities lost. Compared with the historical B publication, F1 rose from 0.152820 to 0.159106, a paired change of +0.006286 [0.000968, 0.012037], while total FP rose from 481 to 548. Clean macro FP reached 1.388258, above 1.171. The cost and the continuing dependence on the historical parents limit this technical correction.

## Reproduction

In `g3_fixed_summary.csv` and `g3_b_release.csv`, `macro_rmse` matches G1. Within each species and condition the per-spectrum RMSE values are averaged, followed by equal weighting of species and conditions. The historical `rmse` column is retained as an alias for `view_mean_rmse`, the arithmetic mean of individual RMSE values over views. Neither column pools squared errors over all spectral points before taking the square root.

From this evidence directory run `python -B src/g3replay.py` to recompute 18 fixed arms, calibration and paired release contrasts from the recorded outcomes. The archive does not regenerate the trajectories or the original shortlist.

The full proposal records are in `g3_fixed_cases.csv` and `g3_universe.csv`. Pairing uses 10,000 species bootstrap draws within outer fold, seed 2026. See `g3_fixed_summary.csv`, `g3_fixed_folds.csv`, `g3_paired.csv`, `g3_b_views.csv`, `g3_b_release.csv` and `g3_b_paired.csv`. The candidate tables distinguish `original` for the archived heads, `refit_same` for corrected predictions on the old lists, and `revised` for the regenerated lists. The `issued` flag in `refit_same` refers to the fixed-list replay. It is excluded from the publication comparison. Intervals on issued rows describe the same proposal under hypothetical flow rendering. They do not imply that a flow was selected. The full candidate and interval records are compressed CSVs. Their summaries are `g3_calibration.csv`, `g3_reliability.csv`, `g3_ranking.csv` and `g3_intervals.csv`. `g3_bank.csv` and `g3_training.csv` record normalization and fitting diagnostics.

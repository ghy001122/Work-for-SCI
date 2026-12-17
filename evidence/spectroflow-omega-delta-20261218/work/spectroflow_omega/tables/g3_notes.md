# Reconstructing recovery, shift and uncertainty

## Findings on the locked spectra

On 640 degraded views, Ω gained four matches and lost 15 relative to S. The gains occurred in Beryl at 686 cm⁻¹ and Clinochlore at 552 cm⁻¹ after a T1 replacement, in Laumontite at 218 cm⁻¹ after a full physical shift, and in Clinozoisite at 920 cm⁻¹ after a template addition. All 15 losses occurred on T1 views. The net change was −11 TP (95% species bootstrap interval −23 to −1) and −19 FP (−36 to −2). Relative to S, the 11 additions cost nine false peaks while the 63 T1 replacements removed 28 false peaks.

Ω and S recovered the same nine identities among the historical 537. The current and historical common-miss lists overlapped at 522 identities. All nine recoveries lay outside the current common-miss list. Neither system recovered any of its 541 identities. Among the 640 views, 517 admitted a safe addition somewhere in the physical menu. Only 133 retained that opportunity in the highest-ranked family. Of 11 actual ADD decisions, two supplied a safe gain.

Moving the top template by regression changed 640 spectra, 421 detected coordinate sets and 36 admissible matching graphs. Among 604 unchanged graphs, 62 had a change of paired coordinates and none changed TP. Overall, 28 views changed matched reference identities and 33 changed F1. On 167 views with a unique local reference, mean absolute center error increased from 7.653 to 8.022 cm⁻¹. The paired change was +0.370 cm⁻¹ (−0.275 to +1.010). The fixed regression arm lost eight net matches (−20 to +5), including ten render failures in the denominator. Neither of the two regression actions actually released gained an identity over its template.

The 24 cm⁻¹ association matched 443 of 3,176 degraded reference occurrences. Among matched occurrences, empirical coverage was 84.2% and 93.9% for nominal 80% and 90%. Across all reference occurrences, coverage fell to 11.7% and 13.1%. The split side analysis covered 65 and 70 of the 73 eligible test species conditionally. With missed peaks included, all eight split quantiles were infinite. Only one of 88 species had every reference occurrence associated. For the 830 assessable full-axis detections, presence Brier loss was 0.224643 against a descriptive same-panel prevalence loss of 0.223545. The highest-scored tenth contained 84 detections and 46 matches among its 83 assessable detections.

## Execution order

Run the following commands in the Omega directory with the saved predictions and calibration locks. Scoring requires the original private spectra and the archived donor panels. The first command also rebuilds Figure 3. The second independently reconstructs the numerical endpoints and coverage from the score ledgers. The final command regenerates the bank summary from its event ledgers.

```
python -B src/omega_g3.py score
python -B src/omega_g3_replay.py
python -B src/omega_g3_bank.py score
python -B src/omega_g3_bank.py replay
```

The pre-seal operation was `python -B src/omega_g3_uq.py calibrate` on fixed inner and direct predictions only. The main empirical interval pools all five training-side views across 66 held-out species per outer fold. It is descriptive. The auxiliary interval uses a fixed first-round direct policy fitted on 44 species. The next group of 22 species supplies calibration, with the remaining 22 used only for evaluation. No expansion of the donor bank occurs between those two panels.

## Peak-level evidence

* `scores/g3_views.csv` retains the reference identities gained, lost, kept or assigned to a different detected peak. `scores/g3_reference_peaks.csv.gz` has one row per degraded reference occurrence. The key in `scores/g3_identities.csv` is the specimen and reference wavenumber. The subsets called historical and current in that ledger refer to independent definitions of a common miss across all four degraded views by D, R1 and R2.
* `tables/g3_identity_summary.csv` separates actual releases from any family that could have matched a reference. The stricter reachable-new count requires a supported detection, no lost reference, no rise in false positives, and no hit by S in any degraded view. Candidate reachability uses realized template, weak half-step, weak full-step and regression renderings. These counterfactual matches did not select a family.
* `tables/shift.csv` compares the same preselected family on every degraded view. Continuous localization uses a single as-yet-unmatched reference within 16 cm⁻¹ of the original template, requiring support at the template center. Failures use S for detection and the template for localization. An edge records a reference index and detected-peak index within one supported segment. A different distance may change the optimal assignment even if the admissible graph remains fixed.
* `tables/g3_swap.csv` separates distinct identities gained on a released regression view relative to its own template from the stricter requirement that the identity be absent after substituting all released regression views. The reverse counts preserve template-only matches. `tables/g3_historical_208.csv` keeps the archived Loose comparison separate, including its untouched views.
* Differences in `tables/g3_paired.csv` use 10,000 draws of species within fold with seed 2026 and the 2.5th and 97.5th percentiles. Counts are added over cluster copies. MAE differences divide the resampled error sum by the eligible target count. Fold and leave-one-fold-out estimates use the same estimand.

## Interpreting uncertainty

The main analysis associates peaks one-to-one within 24 cm⁻¹, maximizing the match count and then minimizing total distance. It reports localization among associated targets and coverage with missed targets counted as failures. A separate ridge logistic model estimates the probability that a full-axis predicted peak both survives the reference support and matches within 8 cm⁻¹, conditional on assessability. It uses nine prediction features listed in the calibration locks. Unsupported detections are excluded from its Brier score and retained in the selection denominator of the precision–coverage curve.

The split side analysis assigns one maximum error to each species. Conditional scores use only its widely associated references, excluding species with none. Joint scores assign infinity to each miss. An infinite quantile returns the complete outcome space. Formal coverage under this rule gives no assurance that all true peaks were detected. The split interpretation requires exchangeable species within the relevant population. It does not extend to the main model or the external cohort.

## Bank-size diagnostic

The evidence in `tables/g3_bank.csv` concerns the fixed round-one F head. The predictor is the sigmoid of the three-seed mean family logit. The training loss also includes within-view ranking, so this score requires an empirical calibration check. F was trained on out-of-group features from smaller banks. The bank transitions were 11→22, 22→44, 44→66 and 66→88. The first two evaluation sizes contain overlapping held-out queries, with three training panels per query at each size. The 66-species bank uses the strict outer run. The 88-species bank applies to retrospective external observations. The candidate population, training scope and reference measurements change. These are descriptive transfer diagnostics.

* The unit of bank support is a legal family in one query view and one model. Support is the fraction of eligible donor species with known positive or negative evidence. The hit rate uses only known donors. No support has a separate indicator. Actual clipping uses the training means and scales stored in the first-round checkpoint and the network's ±5 limit. The shadow column counts clipping that unnormalized counts would incur against their own training distribution at the same limit. No predictions were made with the shadow counts.
* The event is at least one safe legal rendering in the same target set used by the F head. The set comprises nine centers at two-unit spacing between −8 and +8 cm⁻¹ plus distinct half- and full-step physical shifts. A positive requires an added reference identity, no lost match, no increase in false peaks and measured support at the new detection. A family without a verified positive remains unknown if any legal rendering lacks support. Score summaries exclude unknowns and retain their counts. The top family is selected using only its frozen logit. The template-only column scores its unshifted proposal.
* For external specimens the same family is counted once in support statistics and independently against every measured wavelength for event statistics. Single- and multi-wavelength strata, equal-specimen Brier scores, per-wavelength estimates and two nested cohorts are reported separately. Scores describe hypotheses in the candidate set before arbitration.
* `tables/g3_bank_historical.csv` separately describes the old direct-success reader in the Repair archive. It used a ±6 limit. The original shortlist is fixed across heads. Clipping is measured over five views and calibration by condition stratum. The raw-count and rate readers differ in fitting as well as feature scale. Their target is template success, whereas the current F head targets a family with at least one safe rendering.

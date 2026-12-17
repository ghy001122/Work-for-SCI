# Supplementary analysis | Pairwise discrimination and the first line emitted

[Development study](../../spectroflow_delta/manuscript/main.md) · [Protocol](../../spectroflow_delta/protocol/PLAN.md) · [Reproduction](README.md) · [Value index](numbers.csv)

## Scope

We examined the frozen SpectroFlow-Δ predictions to identify where a more discriminating candidate score failed to improve the first decision. These analyses were performed after the primary comparison. They use grouped development predictions, training-side out-of-fold scores and the previously released retrospective counts. No additional model was trained or selected. The separate species test was left closed. All bounds below condition on outcomes. They quantify restrictions imposed by a finite set of choices and cannot establish prospective performance.

![Supplementary figure on candidate ranking and finite-action limits](figures/preview.png)

**Supplementary Figure S1. Candidate ranking and limits of the available decisions.** (A) Differences between the locked blend and the fixed physical score on matched degraded views. Intervals are descriptive 95% paired species bootstrap intervals with resampling within fold. (B) Clean retrieval from the released spectra (filled points) and from outcome-aware choices (open points). The latter include the original five actions, the same actions plus standalone unshifted versions of the two accepted templates, and the same actions plus all standalone templates. Labels count queries. The axis gives each species equal weight. The dashed line marks the prespecified target. (C) Locked deployment out-of-fold performance and ideal choices between the released action and its parent, or among all legal actions. Vertical marks indicate targets. (D) Best simulated reacquisition outcome at each distance from the actual allocation, with or without the false-positive cap. One replacement exchanges two decisions within the same condition. The constrained curve begins at the first feasible allocation.

[Vector figure](figures/S1.pdf) · [Editable SVG](figures/S1.svg) · [High-resolution raster](figures/S1.png) · [A](figures/S1A.csv) · [B](figures/S1B.csv) · [C](figures/S1C.csv) · [D](figures/S1D.csv)

## Selection after physical rendering

We reconstructed the training label on the internal held-out spectra using the detector coordinate of each unshifted template. A positive label required a previously unmatched reference within 8 cm⁻¹ and a fully observed nine-point neighborhood. We separately rendered and redetected each line. A safe addition gained a match, preserved all parent matches and did not increase the false-positive count. Among 19,771 additions with complete neighborhoods, all 1,809 positives and 17,962 negatives agreed with the rendering criterion. This diagnostic applies to single unshifted additions. It does not cover suppression or interactions in multi-line edits.

We compared the physical score, the three-seed neural output before explicit score blending, and the frozen blend on the same 536 degraded views containing both supported positive and negative candidates. The neural branch retained its physical features. Candidates were ranked before applying the target mask. Within-view AUC was evaluated on supported candidates with half credit for ties. We averaged views within species and condition, available conditions within species, and species within the cohort. Estimates and intervals were paired at species level, using 10,000 draws within the original four folds.

| Score | ROC AUC | Safe first | Safe within three | Safe within ten |
|---|---:|---:|---:|---:|
| Fixed physical | 0.616206 | 0.263163 | 0.470265 | 0.774621 |
| Neural output | 0.626283 | 0.179830 | 0.409470 | 0.756629 |
| Locked blend | 0.645819 | 0.230350 | 0.452604 | 0.797585 |

The neural output changed first-choice safety by -0.083333 relative to the physical score (95% interval -0.130871 to -0.037973). Explicit blending recovered +0.050521 (+0.015388 to +0.089349). Even after retrospectively restricting both first choices to supported candidates, the signed difference between the blend and the physical score was -0.029972. Target support was unavailable to the actual selector.

For each score, we sorted the negative candidates from highest to lowest. A negative candidate contributes the fraction of positives ranked above it, with half credit for ties, divided by the number of negatives in that view. Summing contributions recovers AUC. The two rankings can place different candidates in a given band. The blend improved AUC by +0.029612 (+0.012458 to +0.047097). Its contribution differences were +0.00000088 for the highest-scoring negative, -0.000174 for negatives ranked second and third, +0.007335 for ranks four through ten, and +0.022451 thereafter. Of the 36 views where only the physical score selected a safe first line, the blend still achieved higher AUC on 16. The ranking gain was concentrated among lower-scoring negatives.

The same weakness was visible before evaluation. The neural first-choice rate was lower than that of the fixed physical score on all five overlapping training panels. The blend improved AUC in all five, but improved first-choice safety in only two. The panels are dependent. In the deployment training panel, the first-choice rates were 0.260393, 0.163745 and 0.241762 in the order shown in the table. These are label-based training diagnostics, distinct from the held-out renderings.

[Paired estimates](ranking_depth.csv) · [Neural output](branch.csv) · [Inner panels](inner_ranks.csv) · [Label agreement](label_agreement.csv)

## Loss of parent detections and localization

On the deployment training panel, 14 of 46 clean peaks selected for removal had a reference match. Their mean retention score was 0.120871. On the four held-out folds, the corresponding fraction was 0.346154 and the mean score was 0.112554. Treating these scores as calibrated probabilities would understate the cost of deletion. A locked comparison of proposal generation and action prices gave a mean degraded F1 contrast of -0.014429 for proposals and +0.018904 for prices. Prices depend on the scale of the scores. These contrasts do not isolate a causal effect of network architecture.

For 193 fixed proposals with a single residual reference within 16 cm⁻¹, mean absolute error increased by +0.238270 cm⁻¹. Proposals within 8 cm⁻¹ lost 7 matches and gained none. The remaining proposals gained 7 and lost 3. Reverting an outcome-aware subset of shifts would require at least 19 reversions for both a reduction in mean error and a positive net change in matches. This calculation keeps the proposed family fixed and does not establish a prospective displacement rule.

## What the finite action set permits

For each training panel we retained all previously evaluated hard readouts. Let \(z_j\) denote the four F1 margins of readout \(j\), and \(s_j\) its three false-positive slacks, each defined to be nonnegative on passage. For any probability distribution over whole readouts satisfying \(\mathbb E[s]\ge0\), any nonnegative vector \(u\) with unit sum and any nonnegative vector \(v\),

\[
\min_i \mathbb E[z_i]\ \le\ u^\top\mathbb E[z]+v^\top\mathbb E[s]\ \le\ \max_j (u^\top z_j+v^\top s_j).
\]

We found separating weights by linear programming and evaluated all rows using decimal arithmetic. The right-hand side was negative for every panel. On the deployment panel it was -0.00888712 for the neural readouts and -0.00782724 including controls. This result covers randomization over entire policies in expectation. It does not cover individual routing, averaging spectra or fitting a different score. Even perfect per-view vetoes left the deployment Mask25 ceiling at 0.142406. The expanded legal menu increased that ceiling to 0.192673.

For the clean gallery we enumerated attainable triples of matched peaks, false positives and correct retrievals for each specimen. We removed dominated triples, pooled specimens within species and optimized the sum of species-level rational F1 scores under the clean false-positive limit. A second implementation used Euclidean distance on normalized spectra and enforced every individually attainable retrieval success before maximizing within-species F1. Both implementations yielded a five-action ceiling of 0.508772 (35 correct queries), below 0.515. Allowing the second accepted line to appear alone without a shift raised the ceiling to 0.521930 (36 correct queries). The added query belonged to a species with two queries, so its weight was 1/76. This single observation determines feasibility in the expanded set. No such action was added to the deployed system.

Using all standalone unshifted additions, 30 of the 39 parent retrieval errors admitted a safe line. Only 7 of 1,183 templates met the safety and retrieval criteria together. The blend ranked none first. Additions alone could not reduce clean macro false positives below 1.306250.

Under the separate stress protocol the parent and edited outputs were both empty in 192 views, imposing a macro empty-rate floor of 0.112318. In the retrospective external cohorts, ideal specimen-level choices between these outputs attained upper bounds of 0.123467 and 0.126100. Independent choices across wavelengths increased the bounds by only 0.000110 and 0.000109. At 25% simulated reacquisition, the best attainable F1 under a strict reduction in false positives was 0.237826. The first feasible point for the two point constraints required 17 within-condition replacements. We did not establish simultaneous feasibility of the bootstrap bound or of a nested priority ordering across all budgets.

[Separating weights](separators.csv) · [Action limits](capacity/capacity.csv) · [Retrieval proof](gallery_check/check.csv) · [Stress](stress.csv) · [External](transfer/bounds.csv) · [Reacquisition](voi/edits.csv)

These findings distinguish errors in ranking, deletion and action availability. The intervals condition on the fitted models and have no multiplicity adjustment. No hindsight bound is a validation result. The data do not establish superiority over a strong physical rule, independent benefit from center refinement or readiness for prospective reacquisition.

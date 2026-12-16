# G5 · Simulated IR reacquisition

At 40 of 160 specimens per condition, the refitted joint priority yielded macro F1 0.174494 after full restoration. Uniform sampling at the same budget yielded 0.178891. The paired difference was -0.004397 with a 95% descriptive interval of [-0.014441, +0.008965]. Relative to random selection, true positives changed by -12.5, total false positives by +19.5, and species-mean false positives per spectrum by +0.010073. The point-estimate criterion of at least +0.010 F1 with neither false-positive measure increasing was not met. The joint priority had a positive difference from random selection at 1 of three budgets.

At the same allocation, holding the earlier joint order fixed gave F1 0.179143 for the original system, 0.191660 for the smooth reference S and 0.189845 for Repair. The S-specific random expectation was 0.180342. Using the refitted order instead of the earlier one with Repair held fixed changed F1 by -0.015351 [-0.022403, +0.003747]. Using the 182-point window with the refitted joint priority changed F1 by -0.003354 [-0.011017, +0.003549] versus window-specific random selection.

The full-recovery contrast with random selection included 28 species with positive, 24 with zero and 36 with negative changes. Leaving out each fold in turn and reranking gave a range of -0.011409 to +0.000707. Removing the largest positive contributor (Edenite) and reranking gave -0.004239.

## Comparison at a fixed number of actions

Each queue contains 160 specimens. F1 and species-mean false positives per spectrum are averaged over the four conditions. Counts and nominal grid positions are summed. Differences are relative to uniform selection for the same predictor, restoration type and budget. Intervals are descriptive.

| Predictor | Queue | Recovery | Policy | Slots per queue | F1 | ΔF1 | 95% interval | Macro FP | TP | FP | Grid positions |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| old | fixed | complete | joint | 40 | 0.179143 | +0.013518 | [-0.002636, +0.019974] | 0.884233 | 331 | 526 | 290240 |
| S | fixed | complete | joint | 40 | 0.191660 | +0.011319 | [-0.003909, +0.017548] | 0.941004 | 351 | 555 | 290240 |
| Repair | fixed | complete | joint | 40 | 0.189845 | +0.010954 | [-0.004313, +0.017132] | 0.961080 | 351 | 572 | 290240 |
| Repair | refit | complete | none | 40 | 0.162501 | -0.016390 | [-0.027256, -0.006821] | 0.950521 | 310 | 550 | 0 |
| Repair | refit | complete | random | 40 | 0.178891 | +0.000000 | [+0.000000, +0.000000] | 1.000864 | 352.5 | 584.5 | 290240 |
| Repair | refit | complete | distance | 40 | 0.175723 | -0.003168 | [-0.014326, +0.007848] | 1.070028 | 345.333 | 626 | 290240 |
| Repair | refit | complete | few_peaks | 40 | 0.186388 | +0.007497 | [-0.001691, +0.016973] | 1.108173 | 374.36 | 662.425 | 290240 |
| Repair | refit | complete | learned_risk | 40 | 0.184064 | +0.005173 | [-0.007947, +0.016751] | 1.095265 | 365 | 659 | 290240 |
| Repair | refit | complete | net | 40 | 0.171709 | -0.007182 | [-0.019021, +0.004788] | 0.901326 | 316 | 526 | 290240 |
| Repair | refit | complete | joint | 16 | 0.162794 | -0.006316 | [-0.011278, +0.000859] | 0.969081 | 308 | 569 | 116096 |
| Repair | refit | complete | joint | 40 | 0.174494 | -0.004397 | [-0.014441, +0.008965] | 1.010938 | 340 | 604 | 290240 |
| Repair | refit | complete | joint | 80 | 0.201822 | +0.006960 | [-0.006900, +0.019913] | 1.121780 | 402 | 666 | 580480 |
| old | fixed | window | joint | 40 | 0.156174 | +0.000150 | [-0.007731, +0.007174] | 0.839489 | 300 | 486 | 29120 |
| S | fixed | window | joint | 40 | 0.168192 | +0.000228 | [-0.006755, +0.004711] | 0.945833 | 320 | 545 | 29120 |
| Repair | fixed | window | joint | 40 | 0.167842 | +0.000704 | [-0.006429, +0.005439] | 0.970739 | 324 | 566 | 29120 |
| Repair | refit | window | none | 40 | 0.162501 | -0.004638 | [-0.010421, -0.000175] | 0.950521 | 310 | 550 | 0 |
| Repair | refit | window | random | 40 | 0.167139 | +0.000000 | [+0.000000, +0.000000] | 0.975130 | 323 | 568.25 | 29120 |
| Repair | refit | window | distance | 40 | 0.166404 | -0.000735 | [-0.007918, +0.007799] | 0.982481 | 316 | 574 | 29120 |
| Repair | refit | window | few_peaks | 40 | 0.171751 | +0.004612 | [+0.000352, +0.009074] | 1.036533 | 336.021 | 605.955 | 29120 |
| Repair | refit | window | learned_risk | 40 | 0.169734 | +0.002595 | [-0.005394, +0.008381] | 1.027415 | 330 | 604 | 29120 |
| Repair | refit | window | net | 40 | 0.163365 | -0.003773 | [-0.009807, +0.006036] | 0.918040 | 306 | 536 | 29120 |
| Repair | refit | window | joint | 16 | 0.160042 | -0.004323 | [-0.008779, +0.001936] | 0.947491 | 305 | 549 | 11648 |
| Repair | refit | window | joint | 40 | 0.163784 | -0.003354 | [-0.011017, +0.003549] | 0.971686 | 315 | 568 | 29120 |
| Repair | refit | window | joint | 80 | 0.177549 | +0.005840 | [-0.008139, +0.012273] | 1.054072 | 349 | 606 | 58240 |

## Interpretation and cost

These simulations restore values from the original recording and cannot establish the benefit, time or monetary cost of an actual repeat measurement. A full action spans 1,814 nominal grid positions and a local action spans 182. At the primary budget this corresponds to 72,560 versus 7,280 positions per condition and 290,240 versus 29,120 across four conditions. Newly covered positions are counted separately. A denoising action may improve the observed values without extending support.

The fixed queue requires a complete earlier SpectroFlow prediction and its fitted priority head, even when applied to S or Repair. Its cost cannot be attributed to S or Repair alone. Predictor changes and ordering changes are reported separately. The refitted queue uses the initial Repair output and observable IR quality. Intervention scores are kept separate from all no-intervention generation results.

## Methods and provenance

The risk head estimates the probability of zero matched peaks. The two gain outputs estimate changes in pooled within-species F1 and false positives per spectrum upon replacing one specimen. Each outer fold used 480 degraded cross-fitted training observations from 66 species across the other three groups. Each training query drew on an upstream library of the two remaining groups. Training labels used only these inner queries. The predictors use the fixed mean of the three upstream Repair logits per output, followed by the locked per-fold rule. Each value-of-information head follows the previous fixed single-seed recipe with seed 2026, 32 hidden units, 120 AdamW updates and no model selection.

All four fits used Tesla V100-PCIE-32GB with 2,691 parameters per head. Log-reported fit times totaled 2.532 s. Weight-change norms ranged from 3.1179 to 3.4957.

Full restoration used the clean prediction for the same specimen. The partial intervention chose the leftmost 182-point window with maximal missing support from the current IR alone. For fully observed spectra it chose maximal absolute second differences, again breaking ties to the left. The native IR was reprocessed and normalized after restoration. All 16 scoped input projections matched the reprocessed IR, validity masks and positions exactly. New decisions were generated separately for those projections.

The fixed joint priority is g − 0.01d + 0.02(p − 0.5), where g and d are the predicted gains and p is the predicted zero-hit probability. The net score omits the risk term. Whole-species sampling with replacement within each fold used 10,000 paired draws and seed 2026. Each replicate and deletion reranks its entire queue after rounding its budget to the nearest specimen with half values rounded upward. The exact finite-population expectation over boundary ties accounts for nonlinear species F1. Each tied subset of j out of m tied specimens of one species receives probability C(T−m, k−j)/C(T,k), with T total tied specimens and k remaining slots. Allocation probabilities in the CSV are marginal probabilities only.

## Reproduction

From this evidence directory run `python -I -B src/voi_verify.py` to reconstruct the 480 point estimates from the ledgers. Run `python -B src/replay_voi.py` to check the four heads and rebuild all six output tables including the intervals from the frozen panel. See the [public guide](../README.md).

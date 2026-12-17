# Supplementary material

[Main article](main.md) · [Computational protocol](../evidence/README.md) · [Claim index](../evidence/claims.csv)

## S1. Cross-fitting and selection

We constructed menus out of fold from both the physical library and the learned proposal heads. Each held-out group contributed an entire panel for the policy comparison. Selection did not pool scores from outer tests. The full-library model used cross-predictions across the four development groups. The one-group bridge uses two opposing halves. A released outer prediction uses the scoped low-pass background and fixed proxy rules throughout. The published development archives used opposite-half calibration. Our application to the retrospective cohort uses the archived deployment background, deployed router and a modal proxy for G7. This change of upstream model complicates the interpretation of transfer.

**Table S1. Out-of-fit training results per excluded fold or deployment.** Excess sums the positive violations relative to all three caps. The last three columns show degraded F1 without adjusting their realized false counts. [Complete search](../tables/selection.csv) · [Policy lock](../locks/GENERATOR.json)

| Excluded | Recipe | Offset | Excess | Clean F1 | Degraded F1 | S | W | Simple |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | precision | 0.168710 | 0.193777 | 0.155950 | 0.151186 | 0.154379 | 0.161408 |
| 1 | 1 | precision | 0.000000 | 0.199022 | 0.120169 | 0.118976 | 0.126874 | 0.123848 |
| 2 | 1 | precision | 0.097665 | 0.171426 | 0.102618 | 0.096445 | 0.117676 | 0.119050 |
| 3 | 1 | precision | 0.166381 | 0.125491 | 0.108315 | 0.107682 | 0.108751 | 0.121204 |
| Deployment | 1 | precision | 0.020387 | 0.223947 | 0.152446 | 0.156409 | 0.156633 | 0.160220 |

**Table S1b. Feasibility of the neural decision policies on training species.** Each round contributed six offsets for the three-seed ensemble. The last column counts feasible policies that exceeded S, W and the Simple policy selected within the same round on both clean and degraded F1. Training panels overlap, so these counts cannot be pooled as independent replications. [Per-round results](../tables/selection_feasibility.csv) · [Reconstruction from the saved decision weights](../evidence/selection_check.json)

| Excluded | Species | Policies | Feasible R1 | Feasible R2 | Feasible R3 | Feasible total | Above all controls |
|---|---|---|---|---|---|---|---|
| 0 | 66 | 18 | 0 | 0 | 0 | 0 | 0 |
| 1 | 66 | 18 | 5 | 0 | 0 | 5 | 0 |
| 2 | 66 | 18 | 0 | 0 | 0 | 0 | 0 |
| 3 | 66 | 18 | 0 | 0 | 0 | 0 | 0 |
| Deployment | 88 | 18 | 0 | 0 | 0 | 0 | 0 |

We recomputed the hard decisions and counts with a separate implementation using cached out-of-fit features and the saved network weights. The keep action supplied S and the training records supplied W. The false-peak count limit scaled with panel size. At 550 per 640 degraded views, a panel of 480 views allowed at most 412 false detections. All reconstructed choices matched the original selection records. Even against S alone, no feasible policy improved F1 in both conditions.

Within each of the three rounds, the menu generator and the decision model used fixed optimization lengths. In round order, first-stage widths were 32, 48 and 48 and learning rates were 0.001, 0.0025 and 0.0035. Graph shrinkages were 10, 5 and 18. Decision widths were 16, 32 and 24, learning rates 0.001, 0.004 and 0.007, temperatures 1, 0.60 and 0.38 and multiplier steps 0.05, 0.022 and 0.009. AdamW used weight decay 0.01 and gradient clipping at norm 1. The first stage used 48 full-panel updates and the second 64. The count recursion used double precision.

The first recipe used the basic family features and loss. The next two expanded evidence and emphasized positive safe additions, replacement losses, net match changes and displacement. The second subtracted 0.17 times predicted loss probability from replacement utility. The third applied an additional reward of 0.14 per predicted false detection removed and a loss-probability penalty of 0.10. It admitted a quality-dependent residual parent as another replacement candidate. A separate quality control reused the first recipe. Perturbation consistency used weight 0.05 on aligned heads, with gradients stopped on the original input.

For a feasible policy the internal criterion weighted clean F1 by 0.30, the degraded mean by 0.50 and Mask25 and SNR10 each by 0.10. Where no eligible policy met all limits, we used the minimum summed relative violation. Only the panel excluding fold one had a feasible selected neural policy. The selected precision offset penalized all T actions by 0.10, T1 by another 0.10 and each addition by 0.45 relative to keeping S. The same result across panels follows from independent selection. The internal evidence did not establish superiority over all controls. The locked comparison followed exhaustion of the authorized rounds.

## S2. Conditions and controls

**Table S2. Internal species-macro peak F1 by condition and degraded counts.** The last column is degraded RMSE. [All rows](../tables/core.csv) · [Fold scores](../tables/core_folds.csv)

| Policy | Clean | Mask10 | Mask25 | SNR20 | SNR10 | Mean degraded | TP | FP | RMSE |
|---|---|---|---|---|---|---|---|---|---|
| Ω | 0.223947 | 0.198808 | 0.135330 | 0.195197 | 0.074749 | 0.151021 | 280 | 550 | 0.128015 |
| S | 0.230152 | 0.202934 | 0.136748 | 0.202206 | 0.075324 | 0.154303 | 291 | 569 | 0.127958 |
| R2 | 0.202879 | 0.203407 | 0.117425 | 0.182426 | 0.128354 | 0.157903 | 299 | 603 | 0.127981 |
| Simple | 0.223947 | 0.192854 | 0.144166 | 0.196292 | 0.106150 | 0.159865 | 316 | 749 | 0.127987 |
| SimpleOwn | 0.225511 | 0.200819 | 0.136995 | 0.205169 | 0.074926 | 0.154477 | 296 | 581 | 0.128041 |
| Repair | 0.230152 | 0.201425 | 0.136748 | 0.202206 | 0.075324 | 0.153926 | 291 | 575 | 0.127978 |
| direct | 0.223947 | 0.197424 | 0.142267 | 0.195197 | 0.082541 | 0.154358 | 289 | 612 | 0.128040 |
| T0 | 0.230049 | 0.202319 | 0.138474 | 0.202206 | 0.077390 | 0.155097 | 293 | 578 | 0.128020 |
| AB | 0.223947 | 0.198882 | 0.133603 | 0.195197 | 0.072683 | 0.150092 | 278 | 546 | 0.128017 |
| Qres | 0.223750 | 0.198808 | 0.133470 | 0.193331 | 0.074749 | 0.150090 | 278 | 547 | 0.128004 |
| NoConsistency | 0.223947 | 0.198808 | 0.133470 | 0.195197 | 0.074749 | 0.150556 | 279 | 551 | 0.128005 |
| seed2026 | 0.223947 | 0.199424 | 0.133603 | 0.195197 | 0.072683 | 0.150227 | 278 | 543 | 0.128013 |
| seed2027 | 0.223947 | 0.197639 | 0.131777 | 0.195197 | 0.074749 | 0.149841 | 278 | 561 | 0.128003 |
| seed2028 | 0.223947 | 0.198808 | 0.136262 | 0.195197 | 0.074533 | 0.151200 | 282 | 555 | 0.128001 |
| S_archive | 0.225694 | 0.195156 | 0.140188 | 0.198383 | 0.124033 | 0.164440 | 309 | 530 | 0.128497 |
| W_archive | 0.225634 | 0.194716 | 0.140964 | 0.220026 | 0.124716 | 0.170105 | 332 | 585 | 0.128566 |
| Repair_archive | 0.225694 | 0.194247 | 0.140188 | 0.198540 | 0.117029 | 0.162501 | 310 | 550 | 0.128487 |

Direct removes the final preset utility offsets. T0 disallows the relaxed deletion. AB replaces the third single-line alternative with a joint trial of the first two. Qres permits the quality residual, and NoConsistency omits consistency supervision. SimpleOwn selects its proposal configuration independently. Single-seed rows vary the arbiter over the shared ensemble menu. The archived rows use a different background and calibration and cannot isolate editor improvements.

Three fresh Gaussian perturbations used standard deviation 0.005 on observed, normalized IR with clipping to the unit interval. Across 1920 degraded comparisons, the slot changed at rate 0.058854, tolerance-based Jaccard agreement was 0.914531 and mean perturbed F1 was 0.147413. Two empty sets received agreement one. Regenerating the menu can change a candidate even when its slot stays fixed. [Stability](../tables/core_jitter.csv)

## S3. Donor scale, events and calibration

**Table S3. Fixed first-recipe family scores.** Known and unknown count family observations. Support measures the fraction of eligible donor species contributing an observed positive or negative. Clipping uses the fitted ±5 scale. Shadow clipping uses raw observed counts against their own training distributions. [Source](../tables/g3_bank.csv)

| Bank | Known | Unknown | Support | Clipped | Shadow | Brier | Top precision |
|---|---|---|---|---|---|---|---|
| 22 | 50392 | 345 | 0.988319 | 0.005440 | 1.000000 | 0.143652 | 0.191856 |
| 44 | 49129 | 346 | 0.988471 | 0.009884 | 1.000000 | 0.140607 | 0.220303 |
| 66 | 16167 | 112 | 0.987680 | 0.005099 | 0.964678 | 0.137843 | 0.265743 |
| 88 | 13697 | 720 | 0.988449 | 0.003901 | 0.003901 | 0.169190 | 0.294278 |

Each bank used a head trained with out-of-group evidence from smaller libraries. The first two banks reuse queries across three panels per query. The largest bank covers external observations, including repeated wavelengths. A positive family supplied a safe rendering among the training-grid offsets and distinct physical steps. A family with no verified success and at least one unknown support outcome stayed unknown. The top-family score is a ranking quantity, with empirical calibration assessed separately. No model used shadow counts for release.

In the [historical Repair diagnostic](../tables/g3_bank_historical.csv) the raw-count and rate-based readers gave Brier errors of 0.497296 and 0.099759 on 7169 assessable degraded proposals. The readers differ in fitting as well as scale, and the target here is unshifted template success. The large historical difference does not estimate the causal effect of normalization on Ω.

A training-side logistic model scored predicted-peak presence separately. Among 830 assessable detections the Brier error was 0.224643, compared with 0.223545 for the observed constant rate. The latter is an in-sample reference. At the top decile, 46 of 83 assessable detections matched. We retained unsupported detections in the denominator of the selection fraction. [Calibration](../tables/g3_calibration.csv) · [Selective precision](../tables/g3_precision_coverage.csv) · [Reliability plot](../figures/g3_reliability.svg)

## S4. Proposal accounting and split inference

**Table S4. Degraded decisions on common views.** Joint is the earlier ungated ranking. F_T and F_ADD force the leading proposal of one branch where feasible, retaining the parent otherwise. A safe event gains at least one identity and costs no match or additional false detection. A pure reduction leaves the matched set intact. [Source](../tables/core_routes.csv)

| Path | T | ADD | Safe gains | Pure FP reductions | Net TP | Net FP | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Joint | 617 | 23 | 20 | 6 | +22 | +130 | 0.131129 | 0.162413 |
| F_T | 616 | 0 | 15 | 34 | +1 | +79 | 0.124863 | 0.156353 |
| F_ADD | 0 | 640 | 116 | 0 | +116 | +519 | 0.172839 | 0.178905 |
| Simple | 263 | 254 | 40 | 33 | +25 | +180 | 0.132339 | 0.159865 |
| Ω | 468 | 11 | 4 | 34 | -11 | -19 | 0.120937 | 0.151021 |

The full-axis test tries heights 0.12 and 0.18 within the training-derived cap. A cosine window tapers the profile from two to three donor widths. Final target support may remove a candidate or change matching. The fixed localization analysis had 460 cases without a target, 9 with multiple targets and 4 without center support. Invalid releases reverted to the parent for scoring and used the template center for localization. An older [fixed proposal comparison](../tables/g3_historical_208.csv) used a different parent and is excluded from the present shift estimate.

For empirical localization we used observed finite errors from training-side cross-predictions. For split inference with outer group f, the next group cyclically supplied calibration and the other two supplied the fixed direct first-recipe generator. This side analysis uses the four degraded views from stream zero. Primary evaluation uses stream three and the selected precision offset. A species contributes its maximum error among wide matches for conditional inference. The joint analysis scores any miss as infinite. With m eligible calibration species the order statistic has rank ceil((m + 1)(1 − α)), with infinity above the sample. Exchangeability is required for new species in the corresponding population. Conditional inference excludes species without associated targets. The main selected estimator has no split-conformal claim. [Calibration and test denominators](../tables/uq.csv)

In an earlier [reference-assisted exercise](../tables/historical_bounds.csv), choosing among K, strict T and three local candidates using known outcomes gave a degraded upper bound of 0.243427 without a global false-peak limit. That menu could reach 97 historical misses. On the separate [historical T1 panel](../tables/historical_T1.csv), forcing the old replacement ranking gained 35 and lost 42 matches while adding 197 false detections. Neither exercise constitutes prospective performance. The current first choice, fixed renderings and hard decisions use different scopes and are tabulated separately.

## S5. Computation and reconstruction

**Table S5. Cumulative optimizer time and maximum recorded GPU allocation.** Primary counts refer to the designated first-recipe F and H tasks. The remaining tasks include smaller bridge fits, other permitted configurations, controls and acquisition heads. Time excludes feature preparation and transfers. [Per-fit record](../tables/training.csv)

| Stage | Fits | Primary | Seconds | Peak bytes | Minimum update norm sum |
|---|---|---|---|---|---|
| all | 717 | 48 | 528.413 | 555612672 | 1.02664 |
| F | 180 | 33 | 277.464 | 555612672 | 16.25695 |
| H | 165 | 15 | 106.205 | 46124032 | 4.69103 |
| Quality | 45 | 0 | 6.134 | 85032448 | 6.33945 |
| Simple | 99 | 0 | 57.526 | 45584384 | 1.02664 |
| VOI_f | 12 | 0 | 4.276 | 18690048 | 2.85459 |
| VOI_proxy | 216 | 0 | 76.808 | 18312192 | 2.80010 |

On a single CPU thread, a batch of 8 prepared clean IR inputs from fold zero took 2.076 seconds for retrieval through release, including weight loading. The amortized time was 259.514 ms per input. Imports and library preparation took another 4.493 and 1.426 seconds, respectively. The three first-stage networks contained 65598 parameters in total and the three arbiters 5670. The separate quality networks were inactive in the selected policy. All 8 spectra matched the lock pointwise. This small batch does not characterize device-independent latency. [Measurement](../tables/native.csv)

## S6. Simulated acquisition and queue uncertainty

The six transitions distinguish first gain and continuing failure among initially unsuccessful spectra, and total loss, increasing, decreasing or unchanged hit count among initially successful spectra. We trained the head to predict these events and signed count changes. Priority combines the event-weighted training mean of the marginal F1 change with 0.05 times the probability of first gain minus total loss, plus 0.02 times predicted net hits minus 0.02 times predicted excess false detections. No restored signal was available at ranking.

We used training-only opposing halves of 11 species for proxy selection. Three feature sets with 18, 41 and 61 observed inputs added band summaries, interaction terms and predicted-peak support. A restoration at 25% received half the selection weight, and the other two budgets each received one quarter. The four selected recipes were 1, 1, 3, 1 in fold order. Proxy heads differ from final heads in training sample size. [Selection](../tables/voi_selection.csv) · [Directed outcomes](../tables/voi_directional.csv)

**Table S6. Whole-panel differences from uniform allocation.** All intervals use the corresponding resampled queues. [All contrasts](../tables/voi_paired.csv)

| Queue | Budget % | ΔF1 | Interval | ΔFP | Interval |
|---|---|---|---|---|---|
| global | 10 | -0.003675 | [-0.008916, +0.002633] | +34.60 | [+11.77, +60.40] |
| global | 25 | -0.008035 | [-0.016375, +0.005642] | +54.50 | [+19.60, +94.12] |
| global | 50 | +0.002464 | [-0.011249, +0.013486] | +76.00 | [+37.65, +112.21] |
| within fold | 10 | +0.000433 | [-0.005788, +0.005073] | +39.60 | [+18.17, +52.92] |
| within fold | 25 | +0.000452 | [-0.010293, +0.011171] | +60.50 | [+34.17, +96.14] |
| within fold | 50 | +0.007147 | [-0.006471, +0.018715] | +77.00 | [+34.42, +118.03] |

At 25%, triage relative to ordering by current no-hit risk gave a difference of -0.008986 [-0.017263, +0.004779]. The distance order uses retrieval distance alone. The few-peak order prioritizes the smallest number of full-axis detections from the same model. The historical fixed order requires a second prediction path. In the absence of ties, the realized queues determine the transition counts exactly. The simulation assumes the full clean input becomes available after one action.

## S7. Influence of each outer fold

**Table S7. Paired F1 differences and deletion sensitivity.** Columns headed by a minus sign omit that fold. [Core](../tables/core_paired.csv) · [Stress](../tables/stress_paired.csv) · [State transitions](../figures/FigS2_transitions.svg)

| Reference | Condition | Ω difference | Interval | −0 | −1 | −2 | −3 |
|---|---|---|---|---|---|---|---|
| S | clean | -0.006206 | [-0.014434, +0.000725] | -0.007615 | -0.007483 | -0.005833 | -0.003891 |
| S | degraded | -0.003282 | [-0.007648, +0.000880] | -0.004412 | -0.003522 | -0.004886 | -0.000307 |
| S | stress | -0.008390 | [-0.018286, -0.001017] | -0.010188 | -0.004784 | -0.011130 | -0.007456 |
| W | clean | -0.006893 | [-0.015148, +0.000127] | -0.008669 | -0.007642 | -0.006749 | -0.004511 |
| W | degraded | -0.004173 | [-0.009275, +0.000779] | -0.004977 | -0.004898 | -0.004914 | -0.001904 |
| W | stress | -0.013049 | [-0.023465, -0.004438] | -0.015773 | -0.010581 | -0.013266 | -0.012575 |
| Simple | clean | +0.000000 | [+0.000000, +0.000000] | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| Simple | degraded | -0.008844 | [-0.015748, -0.002611] | -0.008294 | -0.010827 | -0.010026 | -0.006229 |
| Simple | stress | -0.011523 | [-0.021245, -0.004237] | -0.014191 | -0.009450 | -0.011268 | -0.011185 |
| R2 | clean | +0.021067 | [-0.028358, +0.074264] | +0.002180 | +0.018972 | +0.029149 | +0.033967 |
| R2 | degraded | -0.006882 | [-0.025819, +0.011050] | -0.003578 | -0.008121 | -0.002196 | -0.013633 |
| R2 | stress | -0.015428 | [-0.037362, +0.006135] | -0.014679 | -0.019188 | -0.011281 | -0.016566 |

The stress weights were 1/12 for each low-end mask, 1/8 for each other location, and 1/4 each for noise and the combined condition. The additional high-SNR conditions at 26–28 dB were descriptive only. Counts sum original views and therefore weight repeated noise draws differently from the macro means.

## S8. Retrospective wavelength strata

**Table S8. Primary external cohort by excitation.** Denominators overlap across rows. The two corrected specimen axes in the wider sensitivity panel were R250003 and R250132. [Source](../tables/external.csv)

| nm | Species | Observations | S F1 | Ω F1 | Gained | Lost | ΔFP | Ω RMSE |
|---|---|---|---|---|---|---|---|---|
| 532 | 293 | 379 | 0.122723 | 0.118581 | 0 | 11 | -27 | 0.140790 |
| 780 | 202 | 245 | 0.101555 | 0.098869 | 0 | 6 | -20 | 0.149866 |
| 785 | 92 | 110 | 0.119346 | 0.117993 | 0 | 1 | -8 | 0.135841 |

A sensitivity calculation reweighted measured 532 nm peak heights by the ratio of the fourth powers of scattered frequencies at the two excitations and renormalized the common shares. It changed mean absolute share error by -0.001570 [-0.002290, -0.000850] at 780 nm and -0.001230 [-0.002059, -0.000403] at 785 nm. It assumes matched modes, nonresonant scattering and comparable temperature, response and geometry. The calculation did not alter predictions. Neither the simulation nor the retrospective paired data estimate prospective laboratory benefit.

## S9. Frozen Gaussian comparator on the same perturbed measurements

The archive initially contained only the clean internal predictions of B_G. After the main evaluation we recovered all four original Gaussian fold models. We checked that the held-out specimens and the training roster matched the development split. With the epoch-200 checkpoints in evaluation mode, we used the original stripe codec and one CUDA draw per specimen keyed by specimen ID and seed 2026. The exact input arrays and masks came from the frozen Ω view files. There was no optimization, calibration or seed selection. We kept the original clean reference predictions in Table 1. The maximum absolute discrepancy in their GPU reproduction was 2.980e-08. Peak sets, one-to-one assignments and eligible retrieval decisions agreed throughout. The supplementary arrays were saved separately before scoring. They do not change the primary endpoints.

**Table S9. Gaussian comparator and paired Ω minus B_G contrasts.** The last column is a 95% interval from the same fold-stratified species bootstrap as the main analysis. [All cells and diagnostic noise levels](../tables/bg_replay.csv) · [Paired differences](../tables/bg_replay_paired.csv) · [Reproduction check](../evidence/bg_replay.json) · [Specimen checks](../tables/bg_replay_parity.csv)

| Condition | Views | B_G F1 | FP/view | RMSE | Recall | TP | FP | ΔF1 | Interval |
|---|---|---|---|---|---|---|---|---|---|
| clean | 160 | 0.046852 | 1.163068 | 0.126310 | 0.031958 | 26 | 176 | +0.177095 | [+0.113348, +0.245069] |
| degraded | 640 | 0.039671 | 0.786316 | 0.134277 | 0.027811 | 79 | 474 | +0.111350 | [+0.072561, +0.151981] |
| mask10 | 160 | 0.016106 | 0.078788 | 0.131186 | 0.010604 | 7 | 15 | +0.182702 | [+0.128631, +0.240158] |
| mask25 | 160 | 0.021444 | 0.188636 | 0.132411 | 0.014263 | 8 | 32 | +0.113886 | [+0.072551, +0.159188] |
| snr20 | 160 | 0.057496 | 1.360227 | 0.130014 | 0.039995 | 29 | 200 | +0.137702 | [+0.078092, +0.199816] |
| snr10 | 160 | 0.063639 | 1.517614 | 0.143499 | 0.046383 | 35 | 227 | +0.011110 | [-0.032554, +0.057586] |
| Four categories | 1760 | 0.033244 | 0.743482 | 0.130786 | 0.022978 | 175 | 1173 | +0.132977 | [+0.090238, +0.179190] |
| Low05 | 160 | 0.015054 | 0.202841 | 0.129388 | 0.009989 | 5 | 31 | +0.158551 | [+0.103302, +0.218907] |
| Low15 | 160 | 0.016106 | 0.166856 | 0.130226 | 0.010604 | 7 | 26 | +0.162280 | [+0.115201, +0.214698] |
| Low20 | 160 | 0.015518 | 0.156818 | 0.131609 | 0.010231 | 6 | 30 | +0.104547 | [+0.067382, +0.145159] |
| Mid10 | 160 | 0.043969 | 1.086364 | 0.125851 | 0.030334 | 25 | 164 | +0.154302 | [+0.094625, +0.216203] |
| High10 | 160 | 0.053759 | 1.226894 | 0.129466 | 0.038514 | 28 | 185 | +0.142246 | [+0.080534, +0.204861] |
| SNR15 | 480 | 0.049921 | 1.509343 | 0.134411 | 0.034717 | 82 | 670 | +0.090092 | [+0.040187, +0.142875] |
| Mask10+20 | 480 | 0.018631 | 0.132449 | 0.130665 | 0.012497 | 22 | 67 | +0.151749 | [+0.105121, +0.204191] |

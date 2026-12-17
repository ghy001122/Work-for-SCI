# Predicting relative Raman spectra from IR measurements of unseen mineral species

[中文首页](README.md) · [Δ manuscript](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) · [Mechanism supplement](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) · [Ω manuscript](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) · [Tables, figures and code](evidence/spectroflow-omega-delta-20261218/README.md) · [Chinese review](reports/spectroflow-omega-delta.md)

**18 December 2026 · Can a better candidate ranking recover more distinct peaks?** A constrained neural editor improved average within-spectrum discrimination over a physical score. It chose a safe first line less often. Across 640 degraded inputs it added 42 matches and lost 40 compared with its physical parent. Repeated matches increased by 17, while the number of distinct reference peaks recovered **fell from 157 to 142**.

The project retains the original [PhysRoute-Former study](reports/physroute-former.md) as the frozen method. The most defensible paper now examines how candidate evidence, physical constraints and final decisions affect peak recovery at a fixed false-peak budget. The [Δ draft](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) and [post-lock supplement](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) develop this argument. The [Ω draft](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) and [its supplement](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/supplement.md) document the precursor. The drafts share data and should be read together. Neither editor qualified to replace the earlier method.

## What was measured

This project asks which Raman lines can be recovered from an infrared measurement on the same specimen when its species is absent from the training library. The target is a relative spectrum. The different responses measured by IR and Raman limit what can be inferred. Library co-occurrence, visible IR and nonnegative line profiles constrain plausible predictions without uniquely determining polarizability or crystal selection rules.

Starting from the [SpectroGen supplementary material](https://doi.org/10.1016/j.matt.2025.102434) and [RRUFF](https://www.rruff.net/about/), matching by specimen identifier recovered 224 pairs across 126 species. IDs do not establish a shared sampling spot or orientation. The development study uses 88 species, 160 specimens and 794 measured reference peaks. One clean view and four simulated degradations per specimen stay in the same fold. Low-frequency gaps cover 10% or 25% of the IR range. Gaussian noise is tested at 20 or 10 dB.

Four groups each hold out 22 species. Inner fits rotate 44 training and 22 validation species, followed by fitting on 66 species. Deployment uses training-side cross-fits over all 88 species. Three seeds enter the ensemble. Target Raman, target support, identities and degradation labels are unavailable at inference. The development species have been studied before. Intervals use paired species resampling, stratified by fold internally, conditional on fitted models and without multiplicity correction.

[Scoring](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/review_tools/spectra.py) uses continuous measured support, prominence 0.10 and minimum separation 8 cm⁻¹. One-to-one matching first maximizes the number of pairs within ±8 cm⁻¹, then minimizes distance. Counts are pooled within a species and condition. Species and degraded conditions receive equal weights. Raw TP and FP sum across views. Clean retrieval uses 72 queries from 38 species with another gallery specimen.

## What changed after Repair

[Repair](reports/spectroflow-repair.md) had reduced empty predictions, but most of the benefit came from the smooth parent. The newer studies rebuilt the parent and controls using role-specific libraries and a low-pass background for reduced training scopes. The earlier opposite-half calibration produced a different Smooth baseline. Compare systems **within** each release.

- **Ω** learned separate utilities for parent risk, replacement outcomes and candidate families. Dynamic programming calculated expected species-level peak F1 on a finite menu. The weak-peak replacement was used 63 times. It gained two matches and lost 15. None of the 15 affected views saved a false detection. [Actions](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/t1_tradeoff.csv) · [Model and selection](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/evidence/README.md)
- **Δ** combined aligned donor families, multiscale retrieval, a three-state library of presence, observed absence and missing support, signed co-occurrence, local IR convolutions and cross-peak attention. It predicted retention, recoverability and bounded displacement. A physical renderer supplied up to five choices per view. The model could keep, attenuate, add, exchange or add two lines. [Computation](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/evidence/README.md) · [Physical rendering](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/delta_menu.py)
- **Controls** isolate different decisions. Rule ranks the same initial pool independently and may form different alternatives. Simple sees the same emitted spectra as Δ and uses an affine readout. NoShift keeps the selected action and removes the displacement. R2 is a strong standalone expert. [Definitions](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/protocol/CONTROL.md) · [Locked choices](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/locks/GENERATOR.json)

| Same upstream protocol | Clean F1 | Clean Top-1 | Degraded F1 | Degraded TP / FP | All FP caps |
|---|---:|---:|---:|---:|:---:|
| Smooth parent S | 0.230152 | 0.482456 | 0.154303 | 291 / 569 | No |
| R2 | 0.202879 | 0.429825 | 0.157903 | 299 / 603 | No |
| Ω | 0.223947 | 0.469298 | 0.151021 | 280 / 550 | No |
| Rule | 0.211591 | 0.429825 | 0.153188 | 285 / 484 | Yes |
| Simple | 0.215799 | 0.456140 | 0.140576 | 234 / 450 | Yes |
| NoShift | 0.203341 | 0.403509 | 0.159180 | 295 / 533 | Yes |
| **Δ** | **0.204029** | **0.403509** | **0.157664** | **293 / 535** | **Yes** |

The three caps are 1.171 clean and 0.960 degraded macro false detections per spectrum, and 550 degraded false detections in total. Ω met 7 of 46 main criteria and Δ met 12. Neither met any of the eight stretch criteria. These are related engineering criteria. [All thresholds and decisions](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/comparison.csv) · [15 methods](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core.csv) · [Paired estimates](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_paired.csv)

The degraded F1 difference for Δ versus S was +0.003361 [−0.012136, +0.018164], with 34 fewer false detections. Against Rule it was +0.004476 [−0.008117, +0.018677], with eight more matches and **51 more false detections**. The gain over Simple was +0.017089 [+0.000972, +0.032166] with 85 additional false detections. At 10 dB Δ improved over S in all four folds, averaging +0.042916. Its difference from Rule was only +0.003724. Clean F1 declined by 0.026123 versus S.

## Why the ranking improvement stopped short

![Observed rank differences and outcome-aware bounds for retrieval, policy choice and simulated reacquisition](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/figures/preview.png)

A safe addition gains a match, preserves existing matches and adds no false detection. On the same 536 views with both safe and unsafe candidates, physical, neural and blended scores gave AUCs of 0.6162, 0.6263 and 0.6458. Safe first choices were 26.32%, 17.98% and 23.04%. The explicit physical score recovered some of the neural deficit. Negative candidates at rank 11 or lower accounted for 0.022451 of the 0.029612 AUC increase. Single-line training labels agreed with actual re-detection for all 19,771 fully supported templates. These observations narrow the explanations without identifying a causal effect of the training loss. [Rank decomposition](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/ranking_depth.csv) · [Labels](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/label_agreement.csv) · [Seeds](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/seed_evidence/README.md)

The deletion cost was substantial. Of 78 removed clean detections, 27 had been true matches. Holding the candidate family fixed, displacement increased mean absolute position error by 0.238270 cm⁻¹ on 193 eligible views. Crossing locked proposal and price choices showed that more permissive decisions could mask weaker proposals. The highest degraded F1 in the cross, 0.175531, required 677 false detections and violated all three caps. [Identities](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/g3_coverage_vs_repeat.csv) · [Crossed results](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/exchange.csv) · [Component estimates](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/exchange_effects.csv)

In the figure, panel A reports paired observations. Open symbols in B and C and the curves in D require knowledge of outcomes. Even picking the best of five actions per query could only reach 50.88% species-macro Top-1 in this gallery, below the 51.5% target. Allowing one more single-line alternative changed that conclusion by one query. At a simulated 25% reacquisition quota, the actual ranking trailed random selection by 0.002989 F1. [Gallery](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/gallery_check/check.csv) · [Reacquisition](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/voi.csv) · [Timing](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/native/README.md)

## How far did it transfer?

The [first external study](reports/table4-external.md) had already examined the 532/780/785 nm targets. The later [303-species and 305-species analyses](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/external.csv) are overlapping retrospective comparisons. Δ reached 0.114309 and 0.117002 versus 0.115610 and 0.118295 for S. Each analysis lost 19 net matches.

A [separately locked test](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/PROTOCOL.md) used 9 specimens of 8 additional species from the same archive. IR inventory metadata had been examined previously. The Raman targets were scored once after predictions were sealed. Δ reached 0.140584 versus 0.160029 for S, a difference of −0.019444 [−0.083333, +0.025000]. Only two species had nonzero differences. Neither equivalence nor cross-site generalization follows. [Original event](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/UNBLIND_EVENT.json) · [Specimen-level cases](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/cases.pdf) · [Primary endpoint](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/RESULT.json)

## Reproduce and review

[Review guide with sparse download instructions](evidence/spectroflow-omega-delta-20261218/README.md) · [All ten main tables](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/panels.csv) · [925 indexed values](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv) · [Ω graphics](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/figures/) · [Δ graphics](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/figures/) · [Publication scope](evidence/spectroflow-omega-delta-20261218/PUBLICATION_SCOPE.json)

From the repository root, the first command needs only the Python 3.12 standard library. Full replay uses CPU and archived inputs. A successful driver exits 0 while reproducing both original performance failures. Training from raw measurements and reopening the isolated targets are outside the scope of this release.

~~~sh
python -B -I -X utf8 evidence/spectroflow-omega-delta-20261218/check.py
python -m pip install -r evidence/spectroflow-omega-delta-20261218/requirements-extra.txt
python -B -I -X utf8 evidence/spectroflow-omega-delta-20261218/review.py --all
~~~

## Earlier experiments

[Original baseline](reports/spectrogen-v32.md) · [S4 and external Table 4](reports/table4-external.md) · [Registration and neural ranking](reports/logphymoe-sprint.md) · [Physical routing](reports/physroute-former.md) · [Seven actions](reports/physroute-dapom.md) · [Peak generation](reports/physroute-psg.md) · [PhyEx](reports/phyex-former-v2.md) · [SpectroFlow](reports/spectroflow.md) · [Repair](reports/spectroflow-repair.md) · [Chronology](docs/progress.md)

<details>
<summary>Expand the 16 December 2026 snapshot for earlier comparisons, graphics and replay commands</summary>

## 16 December 2026 · SpectroFlow-Repair

**Does a neural editor recover real Raman peaks from incomplete IR?** On 640 degraded views of 160 specimens from 88 mineral species, Repair reduced the previous system’s empty predictions from 148 to 106. Compared with its own Smooth starting spectrum, it gained three matches, lost two and added 20 false positives. The evidence favors retaining Smooth and strong rules as essential comparators. It does not establish neural superiority.

| Four-degradation comparison | Macro peak F1 | TP / FP | Repair minus comparator, descriptive 95% species interval |
|---|---:|---:|---:|
| Previous SpectroFlow | 0.152820 | 292 / 481 | +0.009681 [−0.000099, +0.019997] |
| Smooth | 0.164440 | 309 / 530 | −0.001939 [−0.004208, −0.000025] |
| Matched MLP | 0.164438 | 311 / 545 | −0.001937 [−0.004393, +0.000120] |
| **Repair** | **0.162501** | **310 / 550** | Reference for differences |

Each candidate attends to IR patches and competing edits. A separate gate may accept the first choice. The release includes all 45,399 core alternatives and their rendered peak assignments. Of 537 distinct peaks missed by all three experts in every degraded condition, 403 were reachable, five ranked first in diagnostic scoring and one reached the locked output. [Five case replays](evidence/spectroflow-repair-20261216/tables/event_probe.md) show how displacements help one specimen and why two previously detected peaks fell outside the protection rule.

![Local spectra for the three gains and two losses](evidence/spectroflow-repair-20261216/figures/Fig2.png)

The internal comparisons are grouped development estimates. All 394 external predictions kept Smooth in an already disclosed cohort. The refitted prioritization rule also fell short of random selection by 0.004397 F1 at 25% simulated full IR restoration. Only 7/20 primary and 1/9 stretch criteria passed. [All outcomes](evidence/spectroflow-repair-20261216/tables/targets.csv) · [Evidence map](evidence/spectroflow-repair-20261216/claims.csv) · [Scope](evidence/spectroflow-repair-20261216/PUBLICATION_SCOPE.json)

Start with `python -I -B evidence/spectroflow-repair-20261216/review.py` at the repository root. The [replay guide](evidence/spectroflow-repair-20261216/README.md) links four main tables, three supplementary tables, five figures, raw counts, locks and CPU checks.

## Previous study · SpectroFlow

**Across 640 degraded views, the frozen system produced 69 fewer false peaks and one more true match than the original PhysRoute router.** We predict a relative Raman spectrum from a measured IR spectrum of the same specimen. The model sees its validity mask and a training library. Neither mineral identity nor the query Raman spectrum or its support is used to select an action. The objective is to recover useful peaks for mineral species absent from the donor library.

The model selects a whole spectrum and can add a protected pseudo-Voigt line. Training differentiates through the distribution of matched peak counts after detection. The second stage estimates which proposals could benefit from refinement. The four selected profiles were two physical projections and two templates. The neural deformation arms were evaluated on fixed proposals and were never selected for the released systems. [Fold decisions](evidence/spectroflow-20261216/tables/paper_S2.csv) · [Implementation](evidence/spectroflow-20261216/METHODS.md)

| Question | Finding | Evidence |
|---|---|---|
| What changed? | Of 291 original matches, 254 survived, 37 were lost and 38 were gained. Species-macro F1 rose from 0.151748 to 0.152820. The paired 95% interval for the difference was −0.009878 to +0.011990. The fraction of views with no detections rose from 16.09% to 22.49% after macro averaging. | [Performance](evidence/spectroflow-20261216/tables/performance.csv) · [Paired differences](evidence/spectroflow-20261216/tables/paired.csv) |
| Why did it fail to beat the rules? | Smooth met all three false-positive constraints and scored 0.164440. The four-category stress F1 was 0.141441, 0.034620 below W. In fold 3, low-amplitude D-equivalent choices accounted for 40 of the 41 net matches lost against W in ordinary degradations. | [Failure analysis](evidence/spectroflow-20261216/tables/fold3_notes.md) · [Stress](evidence/spectroflow-20261216/tables/paper_2.csv) |
| Did flow refinement recover peaks? | Each flow gained 15 and lost 7 matches against the same template on 208 permissive proposals. This diagnostic exceeded the false-positive budget. The locked system recovered 7 of the 537 distinct specimen–peak identities missed by all three experts under all four degradations. | [Fixed candidates](evidence/spectroflow-20261216/results/g3/fixed_summary.csv) · [Seven recoveries](evidence/spectroflow-20261216/tables/recovered.csv) |
| Did the model transfer? | The 303-species retrospective F1 was 0.103859. The overlapping 305-species sensitivity estimate was 0.106183. Both were below the selected historical controls. | [External comparisons](evidence/spectroflow-20261216/tables/external_paired.csv) |
| Could a second IR measurement help? | Simulating 40 complete restorations among 160 specimens per degradation gained 0.013518 over random allocation, with 14.75 fewer expected false peaks. The interval crossed zero (−0.002636 to +0.019974). A 182-bin window gained only 0.000150. | [Restoration policies](evidence/spectroflow-20261216/tables/paper_5.csv) · [All budgets](evidence/spectroflow-20261216/tables/voi.csv) |

The 160 specimens represent 88 species and 800 repeated views in a grouped development study. Historical upstream models retained opposite-half calibration. The external archive had already been disclosed. Uncertainty intervals describe within-study variation. The evidence supports a study of the trade-off between missed and false peaks. It does not establish general superiority, a new blind validation or a benefit from physical remeasurement in the laboratory.

![SpectroFlow and rule-based alternatives under false-positive limits](evidence/spectroflow-20261216/figures/fig2_performance.png)

Run `python -I -B evidence/spectroflow-20261216/review.py` from the repository root to check 29 targets using the standard library. The [review guide](evidence/spectroflow-20261216/README.md) includes optional CPU weight replay, peak re-detection, paired intervals and restoration ranking.

## Earlier study · PhyEx-Former v2

PhyEx-Former v2 combined fixed response repair with a learned selector of donor-derived spectral lines. Neither the peak recovery nor the false-positive criterion for replacing the original method was met. [Methods](evidence/phyex-former-v2-20261216/reports/METHODS.md) · [Findings](evidence/phyex-former-v2-20261216/reports/RESULTS.md)

### Which stage changed the PhyEx v2 spectra?

At `fp130 / near`, the final policy raised mean degraded peak F1 from 0.151748 to 0.154822. The difference was **+0.003074** (descriptive within-fold species bootstrap 95% interval −0.000963 to +0.009491). The policy retained 290 of 291 original matches, gained ten and lost one, with seven fewer false positives. Four species improved, 81 tied and three declined. Omitting Baryte reduced the difference to +0.000235. [Species changes](evidence/phyex-former-v2-20261216/tables/primary_species_changes.csv) · [Peak changes](evidence/phyex-former-v2-20261216/tables/primary_peak_changes.csv)

The fixed repair control improved F1 by 0.009643. Locked fallback removed 0.006569 of that gain. The dual-axis selector changed candidate rankings under direct IR substitutions, but **released no secondary line** at the primary setting. A secondary operating point released six lines, all adding false positives. Vote and prior ranking on the same pool both gave higher primary F1 point estimates than the full policy. The two initialization seeds were inner selection options, not independent replications. [Full comparison](evidence/phyex-former-v2-20261216/tables/primary_summary.csv) · [Decisions](evidence/phyex-former-v2-20261216/tables/primary_paths.csv) · [Criteria](evidence/phyex-former-v2-20261216/tables/verdict.json)

![Released spectra: suppression, recovery of an expert match and an extra false peak](evidence/phyex-former-v2-20261216/figures/fig3_spectra.png)

The only new match missed by all three experts in the same view was at 988 cm⁻¹ in Baryte under Mask25. It appeared after a neighboring response was attenuated. The same reference identity already had expert support under Mask10. In a separate simulation using 160 review slots, ordering nonempty predictions by retrieval distance was expected to flag 117.07 misleading views versus 90.85 at random. This did not test human correction. [Review simulation](evidence/phyex-former-v2-20261216/tables/table4_review.csv)

## Earlier peak-set study

PSG groups measured Raman lines from up to 12 training species. A neural set decoder uses visible IR windows, line overlap and evidence shared across donors to predict a score, bounded position and nonnegative area for each group. A pseudo-Voigt profile adds each selected component subject to a check on the existing predicted peaks.

Two edits recovered peaks in separate **inner validation** folds. They matched reference peaks at 608 and 1072 cm⁻¹ with no extra false peaks. On the 800 evaluation views at `fp130 / near`, 400 reverted to the original model during selection, 305 had an infinite threshold and 95 had a finite threshold above all scores. All released spectra were identical to the original model. [Validation edits](evidence/physroute-psg-20261214/tables/validation_edits.csv) · [Thresholds](evidence/physroute-psg-20261214/tables/release_counts.csv)

![Inner validation recovery and a missed evaluation peak](evidence/physroute-psg-20261214/figures/Fig3.png)

A post hoc join found that all three experts missed 2,705 of the original router's 2,885 missed peak occurrences. In 2,100 of those 2,705 cases a donor group lay within 20 cm⁻¹ on the same measured segment. This geometric criterion combines the allowed shift and matching tolerance. It does not establish detectable intensity or a unique assignment. The 3,176 reference occurrences include the same 794 peaks under four perturbations. [Crosswalk](evidence/physroute-psg-20261214/tables/miss_crosswalk.csv) · [Methods and interpretation](evidence/physroute-psg-20261214/reports/FINAL_PAPER_NUMBERS.md)

## What can an IR measurement tell us?

The task is to predict a relative Raman spectrum of the same mineral specimen when its species is absent from the fitting library. IR and Raman probe different responses. Even paired measurements need not share a location or crystal orientation. We measure how many reference peaks are recovered, how many spurious peaks are introduced and how well the resulting spectrum fits the measured domain.

The study started with [SpectroGen](https://doi.org/10.1016/j.matt.2025.102434). We paired measurements by specimen identifier, recovering 224 pairs from 126 species. The development comparison uses 160 specimens from 88 species in four species-disjoint folds. Each outer training set contains 66 species, including 22 for selection before refitting. The other 22 species are split into two groups of 11 for reciprocal calibration and scoring. These data have been used repeatedly for development. The router results describe seed 2026. [Data provenance](docs/data-and-evidence.md) · [Baseline reproduction](reports/spectrogen-v32.md)

## What changed the prediction?

Three experts retrieve a training donor, align supported spectral components and combine them with a frozen neural background. D uses the original registration, R1 compares the mutually observed IR domain, and R2 uses robust scaling and conditional derivatives. The original router encodes the IR, operator state and candidate differences, then selects one complete spectrum. No query Raman intensities or species identifiers enter the choice.

![Three experts, original router and tested extension](evidence/physroute-dapom-20261214/figures/Fig1.png)

The primary setting is `fp130`. Degradation averages weight low-end masking of 10% and 25% and noise at 20 and 10 dB equally. Counts pool within species before computing peak F1, then species receive equal weight. TP and FP below are integer totals across 640 degraded views of 160 specimens.

| Method | Clean F1 | Degraded F1 | Degraded RMSE | Recall | TP | FP |
|---|---:|---:|---:|---:|---:|---:|
| D | 0.21679 | 0.09140 | 0.14505 | 0.08747 | 221 | 954 |
| R1 | 0.21939 | 0.15397 | 0.12861 | 0.11929 | 318 | 652 |
| R2 | 0.19779 | 0.15832 | 0.12865 | 0.12476 | 316 | 623 |
| Original rule | 0.21579 | 0.13924 | 0.12894 | 0.10742 | 273 | 517 |
| **Original PhysRoute** | **0.21397** | **0.15175** | **0.12868** | **0.11822** | **291** | **550** |
| Stronger rule (Rule*) | 0.22051 | 0.15330 | 0.12853 | 0.11867 | 321 | 664 |
| DAPOM matched MLP policy | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 284 | 564 |
| DAPOM graph policy | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 284 | 569 |
| PSG, matched MLP and deterministic edits (each) | 0.21397 | 0.15175 | 0.12868 | 0.11822 | 291 | 550 |
| PhyEx fixed repair control (P) | 0.21499 | 0.16139 | 0.12857 | 0.12744 | 308 | 539 |
| Same-pool vote | 0.21217 | 0.15678 | 0.12858 | 0.12293 | 307 | 554 |
| Same-pool prior | 0.21835 | 0.15732 | 0.12857 | 0.12336 | 307 | 552 |
| PhyEx-Former v2 (F) | 0.21397 | 0.15482 | 0.12866 | 0.12045 | 300 | 543 |
| SpectroFlow smooth control | 0.22569 | 0.16444 | 0.12850 | 0.12926 | 309 | 530 |
| SpectroFlow | 0.20081 | 0.15282 | 0.12883 | 0.11982 | 292 | 481 |
| **SpectroFlow-Repair** | **0.22569** | **0.16250** | **0.12849** | **0.12901** | **310** | **550** |

PhyEx v2 [Table 1 · performance](evidence/phyex-former-v2-20261216/tables/table1_performance.csv) · [Table 2 · contrasts](evidence/phyex-former-v2-20261216/tables/table2_paired.csv) · [Table 3 · edits](evidence/phyex-former-v2-20261216/tables/table3_edits.csv) · [Table 4 · simulated review](evidence/phyex-former-v2-20261216/tables/table4_review.csv)

PSG [Table 1 · clean](evidence/physroute-psg-20261214/tables/Table1_clean.csv) · [Table 2 · degradation](evidence/physroute-psg-20261214/tables/Table2_degraded.csv) · [Table 3 · mechanisms](evidence/physroute-psg-20261214/tables/Table3_mechanism.csv) · [Table 4 · coverage and original-model transfer](evidence/physroute-psg-20261214/tables/Table4_coverage.csv)

DAPOM [Table 1 · clean](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [Table 2 · robustness](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [Table 3 · mechanisms](evidence/physroute-dapom-20261214/tables/Table3_mechanisms.csv) · [Table 4 · retrospective transfer](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv)

- **Retrieval and amplitude interact.** Under 25% masking, the four combinations of original or revised retrieval and amplitude estimation yielded 9, 9, 21 and 67 true peaks, with 70, 79, 30 and 144 false peaks. The F1 interaction was +0.08242. The starting cell used the amplitude-stabilized R0a. [Paired intervention](evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv)
- **The comparator matters.** Relative to the original rule, PhysRoute gained 0.01251 in degraded F1 (descriptive species-paired 95% interval 0.00329 to 0.02396). Only 10 of 88 species improved, 76 tied and 2 worsened. It recovered 18 additional true peaks at the cost of 33 false peaks. R1, R2 and Rule* achieved higher mean F1. [Original contrasts](evidence/physroute-dapom-20261214/tables/legacy/paired.csv)
- **Availability and use differ.** The graph and MLP policies reverted to the original router in folds 0 and 3. In folds 1 and 2 the graph released exactly the Rule* spectra on all 400 primary views, including clean inputs. Across all four folds, the extended graph lost 0.00713 F1 relative to PhysRoute (−0.01658 to −0.00007). Of 640 degraded views, 90 could exhibit a peak pattern outside the original threshold sweep if all folds allowed redistribution. Only 21 such opportunities were enabled, and none was used. No relative-intensity action reached release at either operating point. [Decisions](evidence/physroute-dapom-20261214/configs/verdict.json) · [Paired results](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [Ordered replay](evidence/physroute-dapom-20261214/tables/fourstep_summary.csv)

## External evidence

The original [pre-specified evaluation](reports/table4-external.md) concerned S4_B10 against two local baseline reproductions. It supported a peak F1 gain at a union F1 of 0.10935. Joint improvement in whole-spectrum RMSE was unsupported. The archive was subsequently reused. Original PhysRoute achieved a **retrospective** F1 of 0.11227 on 303 species, 392 specimens and 734 observations at 532, 780 or 785 nm. The original rule produced identical spectra. A [sensitivity analysis](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) after two coordinate-order repairs included 305 species and gave 0.11473. DAPOM, PSG and PhyEx v2 were not evaluated on these external specimens.

SpectroFlow subsequently used the same archive retrospectively. See the [303/305 comparison](evidence/spectroflow-20261216/tables/paper_4.csv).

[Repair transfer](evidence/spectroflow-repair-20261216/tables/paper_S3.csv) yielded 0.115610 on 303 species and 0.118295 on the nested 305-species panel. Every output equalled Smooth, including the two restored inputs.

## Reproducing the results

The [SpectroFlow replay guide](evidence/spectroflow-20261216/README.md) covers all six read-only entry points. Start with `python -I -B evidence/spectroflow-20261216/review.py`.

### Verify the preceding PhyEx v2 study locally

Use Python 3.12 with assertions enabled, from the repository root. The first command needs only the standard library. The other checks reproduce the 64 inner checkpoint decisions, 96 threshold or fallback records, fixed repairs and 23 CSV tables including all four main tables.

```bash
python -I -B evidence/phyex-former-v2-20261216/score_replay.py
python -m pip install -r requirements-replay.txt
python -B evidence/phyex-former-v2-20261216/check_selection.py
python -B evidence/phyex-former-v2-20261216/replay.py spectra
```

[Optional CPU inference and figures](evidence/phyex-former-v2-20261216/README.md) · [Scope](evidence/phyex-former-v2-20261216/PUBLICATION_SCOPE.json) · [Earlier PSG replay](evidence/physroute-psg-20261214/README.md) · [Seven actions](evidence/physroute-dapom-20261214/README.md) · [Original model](reports/physroute-former.md). The snapshot supports verification using archived candidates, not an end-to-end refit from raw measurements.

</details>

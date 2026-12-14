# PhysRoute-Former · Predicting relative Raman spectra from infrared measurements

[中文首页](README.md) · [Peak-set study and replay](evidence/physroute-psg-20261214/README.md) · [Study history](docs/progress.md) · [Original model](reports/physroute-former.md) · [Seven actions](reports/physroute-dapom.md) · [Latest report](reports/physroute-psg.md)

**14 December 2026.** We retained the original three-expert PhysRoute-Former. Across 640 degraded views, it recovered 70 more reference peaks and introduced 404 fewer false peaks than the original registration method D. The fixed R2 expert had the highest degraded F1 in the table below and produced 73 more false peaks than PhysRoute. Both the seven-action study (DAPOM) and the subsequent peak-set study (PSG) are complete.

## Can donors supply missing peaks?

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

PSG [Table 1 · clean](evidence/physroute-psg-20261214/tables/Table1_clean.csv) · [Table 2 · degradation](evidence/physroute-psg-20261214/tables/Table2_degraded.csv) · [Table 3 · mechanisms](evidence/physroute-psg-20261214/tables/Table3_mechanism.csv) · [Table 4 · coverage and original-model transfer](evidence/physroute-psg-20261214/tables/Table4_coverage.csv)

DAPOM [Table 1 · clean](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [Table 2 · robustness](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [Table 3 · mechanisms](evidence/physroute-dapom-20261214/tables/Table3_mechanisms.csv) · [Table 4 · retrospective transfer](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv)

- **Retrieval and amplitude interact.** Under 25% masking, the four combinations of original or revised retrieval and amplitude estimation yielded 9, 9, 21 and 67 true peaks, with 70, 79, 30 and 144 false peaks. The F1 interaction was +0.08242. The starting cell used the amplitude-stabilized R0a. [Paired intervention](evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv)
- **The comparator matters.** Relative to the original rule, PhysRoute gained 0.01251 in degraded F1 (descriptive species-paired 95% interval 0.00329 to 0.02396). Only 10 of 88 species improved, 76 tied and 2 worsened. It recovered 18 additional true peaks at the cost of 33 false peaks. R1, R2 and Rule* achieved higher mean F1. [Original contrasts](evidence/physroute-dapom-20261214/tables/legacy/paired.csv)
- **Availability and use differ.** The graph and MLP policies reverted to the original router in folds 0 and 3. In folds 1 and 2 the graph released exactly the Rule* spectra on all 400 primary views, including clean inputs. Across all four folds, the extended graph lost 0.00713 F1 relative to PhysRoute (−0.01658 to −0.00007). Of 640 degraded views, 90 could exhibit a peak pattern outside the original threshold sweep if all folds allowed redistribution. Only 21 such opportunities were enabled, and none was used. No relative-intensity action reached release at either operating point. [Decisions](evidence/physroute-dapom-20261214/configs/verdict.json) · [Paired results](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [Ordered replay](evidence/physroute-dapom-20261214/tables/fourstep_summary.csv)

## External evidence

The original [pre-specified evaluation](reports/table4-external.md) concerned S4_B10 against two local baseline reproductions. It supported a peak F1 gain at a union F1 of 0.10935. Joint improvement in whole-spectrum RMSE was unsupported. The archive was subsequently reused. Original PhysRoute achieved a **retrospective** F1 of 0.11227 on 303 species, 392 specimens and 734 observations at 532, 780 or 785 nm. The original rule produced identical spectra. A [sensitivity analysis](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) after two coordinate-order repairs included 305 species and gave 0.11473. Neither DAPOM nor PSG was deployed on these specimens.

## Verify locally

Run these commands from the repository root with Python 3.12 and assertions enabled. The first needs only the standard library and the CSV files. With dependencies installed, verify the archived counts, inner selection, reciprocal calibration and 22 tables from sealed spectra and archived controls. External rows retain their original denominators and retrospective status.

```bash
python -I -B evidence/physroute-psg-20261214/check_core.py
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-psg-20261214/src/replay.py
python -B evidence/physroute-psg-20261214/src/check_selection.py
python -B evidence/physroute-psg-20261214/src/rescore_public.py
```

[Optional weight and figure replay](evidence/physroute-psg-20261214/README.md) covers three validation checkpoints and three refits. See the [publication scope](evidence/physroute-psg-20261214/PUBLICATION_SCOPE.json) and [earlier DAPOM replay](evidence/physroute-dapom-20261214/README.md). The public inputs support verification without the laboratory archives, historical baseline weights or remote infrastructure.

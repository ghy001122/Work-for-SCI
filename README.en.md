# PhysRoute-Former · Predicting relative Raman spectra from infrared measurements

[中文首页](README.md) · [Final evidence and replay](evidence/physroute-dapom-20261214/README.md) · [Study history](docs/progress.md) · [Original model](reports/physroute-former.md) · [Final comparison](reports/physroute-dapom.md)

**Research status, 14 December 2026.** We retained the original three-expert PhysRoute-Former for reporting. The final extension allowed the router to adjust donor intensity or redistribute intensity between measured peak components. It did not pass the engineering criteria for replacement. Development has closed. The archived results include unsuccessful comparisons and fold-level fallbacks.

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
| Matched MLP policy | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 284 | 564 |
| Extended graph policy | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 284 | 569 |

[Table 1 · clean](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [Table 2 · robustness](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [Table 3 · mechanisms](evidence/physroute-dapom-20261214/tables/Table3_mechanisms.csv) · [Table 4 · retrospective transfer](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv)

- **Retrieval and amplitude interact.** Under 25% masking, the four combinations of original or revised retrieval and amplitude estimation yielded 9, 9, 21 and 67 true peaks, with 70, 79, 30 and 144 false peaks. The F1 interaction was +0.08242. The starting cell used the amplitude-stabilized R0a. [Paired intervention](evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv)
- **The comparator matters.** Relative to the original rule, PhysRoute gained 0.01251 in degraded F1 (descriptive species-paired 95% interval 0.00329 to 0.02396). Only 10 of 88 species improved, 76 tied and 2 worsened. It recovered 18 additional true peaks at the cost of 33 false peaks. R1, R2 and Rule* achieved higher mean F1. [Original contrasts](evidence/physroute-dapom-20261214/tables/legacy/paired.csv)
- **Availability and use differ.** The graph and MLP policies reverted to the original router in folds 0 and 3. In folds 1 and 2 the graph released exactly the Rule* spectra on all 400 primary views, including clean inputs. Across all four folds, the extended graph lost 0.00713 F1 relative to PhysRoute (−0.01658 to −0.00007). Of 640 degraded views, 90 could exhibit a peak pattern outside the original threshold sweep if all folds allowed redistribution. Only 21 such opportunities were enabled, and none was used. No relative-intensity action reached release at either operating point. [Decisions](evidence/physroute-dapom-20261214/configs/verdict.json) · [Paired results](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [Ordered replay](evidence/physroute-dapom-20261214/tables/fourstep_summary.csv)

## External evidence

The original [pre-specified evaluation](reports/table4-external.md) concerned S4_B10 against two local baseline reproductions. It supported a peak F1 gain at a union F1 of 0.10935. Joint improvement in whole-spectrum RMSE was unsupported. The archive was subsequently reused. Original PhysRoute achieved a **retrospective** F1 of 0.11227 on 303 species, 392 specimens and 734 observations at 532, 780 or 785 nm. The original rule produced identical spectra. A [sensitivity analysis](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) after two coordinate-order repairs included 305 species and gave 0.11473. The extended graph was never deployed on these specimens.

## Verify locally

From the repository root, with Python 3.12 and assertions enabled, start with the standard-library check. The next commands verify the eight sealed files and recompute the internal peak matches, paired analyses and paper tables. Historical controls and transfer rows come from their archived records.

```bash
python -I -B evidence/physroute-dapom-20261214/check_core.py
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-dapom-20261214/src/replay.py
python -B evidence/physroute-dapom-20261214/src/rescore_public.py
```

For optional CPU inference from four refit checkpoints and figure regeneration, see [reproduction commands](evidence/physroute-dapom-20261214/README.md) and the [publication scope](evidence/physroute-dapom-20261214/PUBLICATION_SCOPE.json). The repository supports verification from derived inputs. Raw archives, historical baseline training weights and remote execution infrastructure are excluded.

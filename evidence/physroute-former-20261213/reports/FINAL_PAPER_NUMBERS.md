# PhysRoute-Former: Observation-Conditioned Physics-Expert Transformers for IR-to-Raman Spectral Synthesis of Unseen Minerals

## Abstract for the manuscript

A missing or noisy infrared band can change both the reference mineral retrieved for Raman synthesis and the amplitude assigned to its lines. We constructed three observation-conditioned physical experts sharing a frozen neural background. A Transformer used the visible infrared signal, operator state and candidate spectra to select one complete spectrum. In four species-disjoint folds of a development set comprising 160 specimens from 88 mineral species, PhysRoute-Former achieved a clean macro peak F1 of 0.21397, compared with 0.21679 for the original registration expert. Averaged over two masking and two noise conditions, F1 reached 0.15175 versus 0.09140 for that expert and 0.13924 for a fixed routing rule. The paired gain over the rule was +0.01251 (descriptive 95% bootstrap interval 0.00329 to 0.02396), with 0.969 versus 0.915 false peaks per spectrum. A fixed robust expert attained 0.15832. On a previously examined external cohort of 392 specimens from 303 species, the model and the rule both achieved 0.11227. A distance threshold fixed on development data retained 164 specimens (41.8%) with F1 0.16225. The results support conditional synthesis for prioritizing follow-up measurements, with a limited contribution from learned routing and no demonstrated external advantage over the rule.

## Reading key and attribution

All abstract results refer to **Seed 2026, fp130**. The released role is `PhysRoute` throughout. The internal folds hold out species from fitting; these 88 species have been used repeatedly for development. `D` is the frozen single_log registration expert, `old_F` the earlier RPA model, `Fixed` the expert chosen within each training split, `Rule` the locked observable rule and `MatchedMLP` the alternative router using the same information. `R1` and `R2` are separately evaluated fixed operators. None is an oracle that switches identities across conditions. Presentation rounding only; use the original CSVs in `tables/` for calculations.

### Table 1 · Clean observations

`Table1_clean.csv`: point=fp130, condition=clean. Counts are pooled over specimens; F1, recall, RMSE and false peaks per spectrum are species-weighted. Top-1 is restricted to eligible gallery queries; its denominator is distinct. Do not derive macro F1 from pooled counts.

| model | condition | macro_f1 | rmse | actual_fp | recall | top1 | zero_rate | tp | fp | fn | n_specimens | n_species | n_top1 | n_top1_species |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | clean | 0.21679 | 0.12418 | 1.11913 | 0.17548 | 0.50877 | 0.06761 | 117 | 166 | 677 | 160 | 88 | 72 | 38 |
| R1 | clean | 0.21939 | 0.12399 | 1.16534 | 0.17561 | 0.50877 | 0.05341 | 116 | 177 | 678 | 160 | 88 | 72 | 38 |
| R2 | clean | 0.19779 | 0.12523 | 1.08182 | 0.15346 | 0.44298 | 0.08049 | 107 | 162 | 687 | 160 | 88 | 72 | 38 |
| Fixed | clean | 0.21384 | 0.12406 | 1.13239 | 0.17157 | 0.50877 | 0.08182 | 114 | 172 | 680 | 160 | 88 | 72 | 38 |
| Rule | clean | 0.21579 | 0.12423 | 1.06364 | 0.17478 | 0.50877 | 0.08466 | 117 | 160 | 677 | 160 | 88 | 72 | 38 |
| MatchedMLP | clean | 0.20958 | 0.12540 | 1.04129 | 0.16954 | 0.50877 | 0.09886 | 111 | 153 | 683 | 160 | 88 | 72 | 38 |
| PhysRoute | clean | 0.21397 | 0.12465 | 1.10227 | 0.17374 | 0.50877 | 0.07330 | 115 | 165 | 679 | 160 | 88 | 72 | 38 |
| old_F | clean | 0.21609 | 0.12423 | 1.09545 | 0.17486 | 0.50877 | 0.07045 | 118 | 169 | 676 | 160 | 88 | 72 | 38 |
| B | clean | 0.04549 | 0.12711 | 1.01799 | 0.03082 | 0.05263 | 0.25833 | 23 | 155 | 771 | 160 | 88 | 72 | 38 |
| B_G | clean | 0.04685 | 0.12631 | 1.16307 | 0.03196 | 0.05263 | 0.22917 | 26 | 176 | 768 | 160 | 88 | 72 | 38 |

### Table 2 · Incomplete and noisy observations

`Table2_robustness.csv`: point=fp130, condition=degraded_mean. Each original specimen contributes four perturbed views. Their results receive equal weight; mean counts are per condition. No extra independent subjects are created. Zero rate denotes no detected peaks.

| model | condition | macro_f1 | rmse | actual_fp | recall | top1 | zero_rate | tp | fp | fn | n_specimens | n_species | n_top1 | n_top1_species |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | degraded_mean | 0.03358 | 0.13311 | 0.75582 | 0.02352 | 0.05263 | 0.46908 | 15 | 116 | 779 | 160 | 88 | 72 | 38 |
| D | degraded_mean | 0.09140 | 0.14505 | 1.54986 | 0.08747 | 0.24397 | 0.42334 | 55.25000 | 238.50000 | 738.75000 | 160 | 88 | 72 | 38 |
| Fixed | degraded_mean | 0.10921 | 0.12982 | 0.67836 | 0.08558 | 0.28344 | 0.38532 | 56 | 101.75000 | 738 | 160 | 88 | 72 | 38 |
| MatchedMLP | degraded_mean | 0.12848 | 0.12935 | 0.83442 | 0.09819 | 0.32511 | 0.22836 | 61.25000 | 121 | 732.75000 | 160 | 88 | 72 | 38 |
| PhysRoute | degraded_mean | 0.15175 | 0.12868 | 0.96922 | 0.11822 | 0.32675 | 0.16094 | 72.75000 | 137.50000 | 721.25000 | 160 | 88 | 72 | 38 |
| R1 | degraded_mean | 0.15397 | 0.12861 | 1.07315 | 0.11929 | 0.33936 | 0.11875 | 79.50000 | 163 | 714.50000 | 160 | 88 | 72 | 38 |
| R2 | degraded_mean | 0.15832 | 0.12865 | 1.07382 | 0.12476 | 0.36020 | 0.13149 | 79 | 155.75000 | 715 | 160 | 88 | 72 | 38 |
| Rule | degraded_mean | 0.13924 | 0.12894 | 0.91463 | 0.10742 | 0.32346 | 0.20464 | 68.25000 | 129.25000 | 725.75000 | 160 | 88 | 72 | 38 |
| old_F | degraded_mean | 0.09882 | 0.13696 | 1.13007 | 0.08656 | 0.25822 | 0.40436 | 57 | 174.25000 | 737 | 160 | 88 | 72 | 38 |

The same file, four individual conditions for the released router and rule:

| model | condition | macro_f1 | rmse | actual_fp | recall | top1 | zero_rate | tp | fp | fn | n_specimens | n_species | n_top1 | n_top1_species |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rule | mask10 | 0.10319 | 0.13071 | 0.58144 | 0.08167 | 0.28509 | 0.47822 | 51 | 78 | 743 | 160 | 88 | 72 | 38 |
| Rule | mask25 | 0.14165 | 0.13161 | 0.99640 | 0.11008 | 0.25877 | 0.09034 | 67 | 144 | 727 | 160 | 88 | 72 | 38 |
| Rule | snr20 | 0.18012 | 0.12566 | 1.15398 | 0.14237 | 0.44737 | 0.07670 | 97 | 163 | 697 | 160 | 88 | 72 | 38 |
| Rule | snr10 | 0.13198 | 0.12777 | 0.92670 | 0.09557 | 0.30263 | 0.17330 | 58 | 132 | 736 | 160 | 88 | 72 | 38 |
| PhysRoute | mask10 | 0.15309 | 0.12899 | 0.87178 | 0.12276 | 0.35746 | 0.26742 | 71 | 125 | 723 | 160 | 88 | 72 | 38 |
| PhysRoute | mask25 | 0.14110 | 0.13184 | 0.98504 | 0.10972 | 0.23246 | 0.09413 | 66 | 141 | 728 | 160 | 88 | 72 | 38 |
| PhysRoute | snr20 | 0.19078 | 0.12591 | 1.10663 | 0.15115 | 0.43421 | 0.08807 | 100 | 153 | 694 | 160 | 88 | 72 | 38 |
| PhysRoute | snr10 | 0.12203 | 0.12798 | 0.91345 | 0.08925 | 0.28289 | 0.19413 | 54 | 131 | 740 | 160 | 88 | 72 | 38 |

### Table 3 · Paired contrasts, routes and cost

`Table3_mechanisms.csv`, panel=paired (`paired.csv`, population=internal, metric=macro_f1). Each difference is PhysRoute minus the named reference on the same species. The interval resamples whole species 10,000 times within folds and preserves paired perturbations; the four fold columns are point differences. The intervals are descriptive and do not establish noninferiority or an independent replication.

| condition | reference | delta | lo | hi | n | positive | tie | negative | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | B | 0.16848 | 0.10624 | 0.23611 | 88 | 40 | 39 | 9 | 0.10793 | 0.20969 | 0.19794 | 0.15837 |
| clean | B_G | 0.16712 | 0.10447 | 0.23478 | 88 | 40 | 40 | 8 | 0.13632 | 0.22104 | 0.19094 | 0.12019 |
| clean | D | -0.00282 | -0.01585 | 0.00667 | 88 | 3 | 82 | 3 | -0.02020 | -0.00404 | 0 | 0.01295 |
| clean | Fixed | 0.00014 | -0.01311 | 0.01034 | 88 | 7 | 78 | 3 | -0.02020 | -0.00120 | 0.00899 | 0.01295 |
| clean | MatchedMLP | 0.00439 | -0.00031 | 0.01063 | 88 | 3 | 83 | 2 | 0 | 0.00462 | 0 | 0.01295 |
| clean | R1 | -0.00542 | -0.01926 | 0.00458 | 88 | 7 | 77 | 4 | -0.01919 | -0.00120 | 0.00899 | -0.01027 |
| clean | R2 | 0.01618 | -0.03440 | 0.07128 | 88 | 20 | 51 | 17 | 0.04940 | 0.03349 | 0.01995 | -0.03813 |
| clean | Rule | -0.00181 | -0.01419 | 0.00682 | 88 | 2 | 85 | 1 | -0.02020 | 0 | 0 | 0.01295 |
| clean | old_F | -0.00211 | -0.01515 | 0.00721 | 88 | 3 | 83 | 2 | -0.02020 | -0.00120 | 0 | 0.01295 |
| degraded_mean | B | 0.11817 | 0.08204 | 0.15715 | 88 | 51 | 26 | 11 | 0.03883 | 0.15895 | 0.16204 | 0.11285 |
| degraded_mean | D | 0.06035 | 0.03842 | 0.08399 | 88 | 49 | 19 | 20 | 0.04997 | 0.04195 | 0.06728 | 0.08219 |
| degraded_mean | Fixed | 0.04254 | 0.02442 | 0.06278 | 88 | 40 | 35 | 13 | 0.04997 | 0.01090 | 0.02710 | 0.08219 |
| degraded_mean | MatchedMLP | 0.02327 | 0.01041 | 0.03824 | 88 | 18 | 66 | 4 | 0.01080 | 0.04251 | 0 | 0.03979 |
| degraded_mean | R1 | -0.00223 | -0.01559 | 0.01139 | 88 | 17 | 51 | 20 | -0.02878 | 0.01090 | 0.02710 | -0.01812 |
| degraded_mean | R2 | -0.00657 | -0.02187 | 0.00956 | 88 | 23 | 39 | 26 | -0.03224 | -0.01150 | 0.01486 | 0.00259 |
| degraded_mean | Rule | 0.01251 | 0.00329 | 0.02396 | 88 | 10 | 76 | 2 | 0.01026 | 0 | 0 | 0.03979 |
| degraded_mean | old_F | 0.05293 | 0.03253 | 0.07541 | 88 | 44 | 27 | 17 | 0.04997 | 0.01090 | 0.06867 | 0.08219 |

Panel=route, reference=Rule (`routing_effects.csv`). An expert switch counts as a spectral edit only if it changes the published array. Across 640 perturbed views the router changed 123 spectra and added a net +18 true and +33 false peaks. Benefits concentrated in Mask10; Mask25 had no positive species-level F1 example. Figure 3 retains the empty group.

| condition | n | unique_3 | use_D | use_R1 | use_R2 | switches | changed | gained | lost | net_tp | net_fp | shared_tp | delta_appd_cm | mean_regret | control_regret |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 160 | 160 | 81 | 69 | 10 | 37 | 37 | 2 | 4 | -2 | 5 | 113 | 0 | 2.82464 | 2.62309 |
| mask10 | 160 | 160 | 35 | 112 | 13 | 42 | 42 | 20 | 0 | 20 | 47 | 51 | 0 | 4.57831 | 6.76054 |
| mask25 | 160 | 160 | 1 | 158 | 1 | 2 | 2 | 1 | 2 | -1 | -3 | 65 | 0 | 1.52874 | 1.45472 |
| snr10 | 160 | 160 | 0 | 39 | 121 | 39 | 39 | 3 | 7 | -4 | -1 | 51 | -0.15686 | 1.50577 | 1.12200 |
| snr20 | 160 | 160 | 3 | 37 | 120 | 40 | 40 | 5 | 2 | 3 | -10 | 95 | 0.02105 | 2.17906 | 2.51667 |

Panels=cross, intervention, reach, menu, amplitude and constraints are diagnostic. For the 160 Mask25 specimens, 9, 9, 21 and 67 peaks were recovered under X00, X01, X10 and X11, respectively (`cross_scores.csv`, subset=common). The original R0a configuration is X00, not D. At most 118 of the 794 reference peaks were matched by at least one of the three released candidates, and the learned routing policy recovered 66 (`reachability.csv`, all regions). This union is a reachability measure, not an attainable single-spectrum score. See `MECHANISM_REPORT.md` for matched subsets and failures.

Panel=cost (`native_cost.csv`): arm=neural is PhysRoute, r is Rule, mlp is MatchedMLP. One V100, separate processes, batch size one, three warm-up queries, 40 measured queries from fold 0. Timings include a single frozen background forward pass, all required candidate construction and selection; initialization is separate. They do not establish speed on a different device or a claim of clinical or analytical readiness.

| arm | backbone | neural | physical_heads | parameters | weights_bytes | library_bytes | head_bytes | device | n | batch | warmup | init_seconds | p50_ms | p95_ms | peak_gpu_bytes | max_abs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 405267203 | 0 | 0 | 405267203 | 1621081212 | 0 | 0 | Tesla V100-PCIE-32GB | 40 | 1 | 3 | 14.21424 | 8.72054 | 9.23681 | 1673642496 | 1.49e-08 |
| D | 405267203 | 0 | 0 | 405267203 | 1621081212 | 1065019 | 0 | Tesla V100-PCIE-32GB | 40 | 1 | 3 | 7.20269 | 21.07554 | 21.97548 | 1673642496 | 1.58e-08 |
| mlp | 405267203 | 113978 | 40 | 405381221 | 1621586115 | 1065019 | 1619 | Tesla V100-PCIE-32GB | 40 | 1 | 3 | 9.88138 | 263.98949 | 281.08966 | 1674136576 | 1.49e-08 |
| neural | 405267203 | 101350 | 40 | 405368593 | 1621536375 | 1065019 | 1619 | Tesla V100-PCIE-32GB | 40 | 1 | 3 | 8.86957 | 259.40161 | 279.53670 | 1674087936 | 1.49e-08 |
| r | 405267203 | 0 | 40 | 405267243 | 1621081212 | 1065019 | 1619 | Tesla V100-PCIE-32GB | 40 | 1 | 3 | 8.36355 | 258.38632 | 269.94291 | 1673642496 | 1.49e-08 |

### Table 4 · Retrospective transfer and selective prediction

`Table4_transfer.csv`: panel=performance, cohort=303, point=fp130, wavelength=0 denotes the species union, not a laser setting. Per-specimen predictions are reused across wavelengths. The common denominator excludes R250003 and R250132 to match the original comparisons. Earlier roles are historical controls; their results here are not a second blind test. Independent retrieval Top-1 is unavailable.

| model | wavelength | n_species | n_specimens | n_obs | macro_f1 | rmse | actual_fp | recall | tp |
|---|---|---|---|---|---|---|---|---|---|
| B | 0 | 303 | 392 | 734 | 0.05687 | 0.14295 | 0.79393 | 0.03934 | 133 |
| B_G | 0 | 303 | 392 | 734 | 0.04079 | 0.14395 | 0.90623 | 0.02967 | 128 |
| C | 0 | 303 | 392 | 734 | 0.11217 | 0.14519 | 1.49195 | 0.08886 | 402 |
| D | 0 | 303 | 392 | 734 | 0.11217 | 0.14519 | 1.49195 | 0.08886 | 402 |
| Fixed | 0 | 303 | 392 | 734 | 0.11217 | 0.14519 | 1.49195 | 0.08886 | 402 |
| MatchedMLP | 0 | 303 | 392 | 734 | 0.11083 | 0.14453 | 1.47582 | 0.08770 | 401 |
| PhysRoute | 0 | 303 | 392 | 734 | 0.11227 | 0.14516 | 1.49892 | 0.08896 | 404 |
| R1 | 0 | 303 | 392 | 734 | 0.11435 | 0.14363 | 1.41525 | 0.09145 | 386 |
| R2 | 0 | 303 | 392 | 734 | 0.09457 | 0.14490 | 1.14282 | 0.07151 | 305 |
| Rule | 0 | 303 | 392 | 734 | 0.11227 | 0.14516 | 1.49892 | 0.08896 | 404 |
| S4_B10 | 0 | 303 | 392 | 734 | 0.10935 | 0.14518 | 1.49675 | 0.08717 | 399 |
| old_A | 0 | 303 | 392 | 734 | 0.11217 | 0.14519 | 1.49195 | 0.08886 | 402 |
| old_F | 0 | 303 | 392 | 734 | 0.10581 | 0.14546 | 1.42318 | 0.08289 | 380 |
| old_Transformer | 0 | 303 | 392 | 734 | 0.11450 | 0.14537 | 1.52582 | 0.09267 | 390 |

Released model by wavelength: cohort 303 is primary. `SI_transfer305.csv` gives the repaired sensitivity analysis for 305 species, including the two additional specimens. Never add wavelength denominators to obtain the union.

| cohort | wavelength | n_species | n_specimens | n_obs | macro_f1 | rmse | actual_fp | recall | tp |
|---|---|---|---|---|---|---|---|---|---|
| 303 | 532 | 293 | 379 | 379 | 0.11747 | 0.14139 | 1.50631 | 0.09597 | 212 |
| 303 | 780 | 202 | 245 | 245 | 0.10537 | 0.15053 | 1.38119 | 0.08109 | 123 |
| 303 | 785 | 92 | 110 | 110 | 0.10558 | 0.13673 | 1.73007 | 0.08271 | 69 |
| 303 | 0 | 303 | 392 | 734 | 0.11227 | 0.14516 | 1.49892 | 0.08896 | 404 |
| 305 | 532 | 295 | 381 | 381 | 0.11999 | 0.14143 | 1.50627 | 0.09919 | 217 |
| 305 | 780 | 202 | 245 | 245 | 0.10537 | 0.15053 | 1.38119 | 0.08109 | 123 |
| 305 | 785 | 92 | 110 | 110 | 0.10558 | 0.13673 | 1.73007 | 0.08271 | 69 |
| 305 | 0 | 305 | 394 | 736 | 0.11473 | 0.14518 | 1.49893 | 0.09212 | 409 |

Panel=paired (`paired.csv`, population=external, cohort=303, wavelength=0, metric=macro_f1). Paired species resampling retains the wavelength structure. Do not import the original S4 study's 97.5% intervals into this analysis.

| reference | n | delta | lo | hi | positive | tie | negative |
|---|---|---|---|---|---|---|---|
| B | 303 | 0.05540 | 0.03413 | 0.07670 | 110 | 154 | 39 |
| B_G | 303 | 0.07148 | 0.05084 | 0.09287 | 112 | 146 | 45 |
| D | 303 | 0.00010 | -0.00012 | 0.00042 | 1 | 301 | 1 |
| Fixed | 303 | 0.00010 | -0.00012 | 0.00042 | 1 | 301 | 1 |
| MatchedMLP | 303 | 0.00144 | 0 | 0.00365 | 2 | 301 | 0 |
| R1 | 303 | -0.00209 | -0.01185 | 0.00722 | 29 | 244 | 30 |
| R2 | 303 | 0.01770 | -0.00367 | 0.03788 | 81 | 182 | 40 |
| Rule | 303 | 0 | 0 | 0 | 0 | 303 | 0 |
| S4_B10 | 303 | 0.00292 | -0.00455 | 0.01053 | 7 | 290 | 6 |
| old_F | 303 | 0.00645 | -0.00013 | 0.01354 | 31 | 245 | 27 |
| old_Transformer | 303 | -0.00223 | -0.01630 | 0.01023 | 32 | 241 | 30 |

Panel=risk (`risk_results.csv`, population=common392, condition=union). Lower partial area is better. Selection uses the distance cut from development data, not a threshold fitted to these results. Retaining 164 of 392 specimens changes the evaluated population and increases false peaks from 1.499 to 1.620 per spectrum. Do not present the conditional score as a full-cohort gain or a safety guarantee.

| ranking | section | raw_area | paurc | full_loss |
|---|---|---|---|---|
| distance | area | 0.60165 | 0.85950 | 0.88743 |
| consensus | area | 0.60884 | 0.86977 | 0.88743 |
| dual | area | 0.60243 | 0.86061 | 0.88743 |
| triple | area | 0.60269 | 0.86098 | 0.88743 |
| random | area | 0.62120 | 0.88743 | 0.88743 |

| ranking | section | coverage | n_species | n_specimens | n_obs | rejected | macro_f1 | rmse | actual_fp | recall |
|---|---|---|---|---|---|---|---|---|---|---|
| distance | threshold | 0.41837 | 127 | 164 | 300 | 228 | 0.16225 | 0.14659 | 1.62008 | 0.13325 |

### Supplement · fp100

`Table1_clean.csv` and `Table2_robustness.csv`, point=fp100. The secondary operating point is reported without re-selecting the model.

| model | condition | macro_f1 | rmse | actual_fp | recall | top1 | zero_rate | tp | fp | fn | n_specimens | n_species | n_top1 | n_top1_species |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | clean | 0.19698 | 0.12561 | 0.80114 | 0.15613 | 0.49561 | 0.16269 | 95 | 119 | 699 | 160 | 88 | 72 | 38 |
| R1 | clean | 0.20032 | 0.12548 | 0.85985 | 0.15828 | 0.48246 | 0.16629 | 93 | 125 | 701 | 160 | 88 | 72 | 38 |
| R2 | clean | 0.18337 | 0.12665 | 0.79413 | 0.13641 | 0.42982 | 0.18182 | 91 | 121 | 703 | 160 | 88 | 72 | 38 |
| Fixed | clean | 0.19748 | 0.12562 | 0.79848 | 0.15638 | 0.49561 | 0.20038 | 92 | 118 | 702 | 160 | 88 | 72 | 38 |
| Rule | clean | 0.19918 | 0.12578 | 0.75133 | 0.15778 | 0.49561 | 0.20265 | 95 | 113 | 699 | 160 | 88 | 72 | 38 |
| MatchedMLP | clean | 0.18805 | 0.12683 | 0.73617 | 0.14955 | 0.49561 | 0.21970 | 87 | 110 | 707 | 160 | 88 | 72 | 38 |
| PhysRoute | clean | 0.19697 | 0.12626 | 0.81269 | 0.15618 | 0.48246 | 0.17992 | 92 | 120 | 702 | 160 | 88 | 72 | 38 |
| old_F | clean | 0.19918 | 0.12576 | 0.75587 | 0.15778 | 0.49561 | 0.20038 | 95 | 115 | 699 | 160 | 88 | 72 | 38 |
| B | clean | 0.04549 | 0.12711 | 1.01799 | 0.03082 | 0.05263 | 0.25833 | 23 | 155 | 771 | 160 | 88 | 72 | 38 |
| B_G | clean | 0.04685 | 0.12631 | 1.16307 | 0.03196 | 0.05263 | 0.22917 | 26 | 176 | 768 | 160 | 88 | 72 | 38 |
| B | degraded_mean | 0.03358 | 0.13311 | 0.75582 | 0.02352 | 0.05263 | 0.46908 | 15 | 116 | 779 | 160 | 88 | 72 | 38 |
| D | degraded_mean | 0.07772 | 0.13807 | 1.11804 | 0.07123 | 0.23739 | 0.52959 | 44 | 170.75000 | 750 | 160 | 88 | 72 | 38 |
| Fixed | degraded_mean | 0.09026 | 0.13050 | 0.44659 | 0.06834 | 0.28344 | 0.51378 | 42.25000 | 65.75000 | 751.75000 | 160 | 88 | 72 | 38 |
| MatchedMLP | degraded_mean | 0.12271 | 0.12995 | 0.58400 | 0.09125 | 0.32072 | 0.33475 | 52.50000 | 85 | 741.50000 | 160 | 88 | 72 | 38 |
| PhysRoute | degraded_mean | 0.14617 | 0.12937 | 0.68291 | 0.10952 | 0.33772 | 0.24853 | 64.50000 | 97 | 729.50000 | 160 | 88 | 72 | 38 |
| R1 | degraded_mean | 0.13772 | 0.12929 | 0.75767 | 0.10256 | 0.34594 | 0.23902 | 63.50000 | 112.75000 | 730.50000 | 160 | 88 | 72 | 38 |
| R2 | degraded_mean | 0.14322 | 0.12936 | 0.79754 | 0.10982 | 0.34923 | 0.23712 | 64.75000 | 115.25000 | 729.25000 | 160 | 88 | 72 | 38 |
| Rule | degraded_mean | 0.12798 | 0.12970 | 0.63670 | 0.09508 | 0.31908 | 0.30933 | 56 | 91 | 738 | 160 | 88 | 72 | 38 |
| old_F | degraded_mean | 0.08094 | 0.13553 | 0.85232 | 0.06945 | 0.25822 | 0.54044 | 43 | 130.75000 | 751 | 160 | 88 | 72 | 38 |

## Claims for the discussion

Physical conditioning enters retrieval, amplitude estimation and constrained transport. The router combines an observation-aware Conformer, operator-conditioned feature modulation, separate shape and amplitude features, a six-node attention graph and expert-specific utilities. It selects among legal spectra rather than inventing unsupported peaks. Credit the source architectures and the frozen background model; the contribution is their task-specific coupling and its controlled comparison. The network's incremental evidence is the contrast with the locked rule and matched MLP, not the entire gain over D. The candidate bank misses most reference peaks; severe masking, false positives, limited development diversity, a single split seed and retrospective transfer limit the scope of the claims. The proposed use is experimental prioritization, not replacement of measured Raman spectra.

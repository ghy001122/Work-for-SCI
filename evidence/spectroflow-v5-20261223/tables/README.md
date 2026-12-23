# Reading the V5 results · 结果表导航

[Study report](../../../reports/spectroflow-v5.md) · [Replay](../README.md) · [Definitions](../../../docs/study-protocol.md) · [Table inventory](inventory.csv)

74 selected tables with 5,744 data rows. Rows across tables are repeated summaries of the same research panels. They do not add independent observations. The original study produced 118 CSV tables. This subset excludes dense traces, training logs and redundant intermediate exports.

**Start with [T1](T1.csv), [T2](T2.csv) and [T3](T3.csv).** Each uses one set of frozen releases. Tables in this folder belong to V5, even when a comparator has an older name. Numbers in parentheses in the report indicate their own units.

- **计量单位**　样本按种、标本、工况或波长区分。一条参考峰以标本及参考波数去重。先按物种和工况汇总计数，再取物种等权 F1。空谱率和有峰零命中率都以全部视图为分母。
- **T / TP** counts matched reference events. **U** counts distinct specimen–line identities. **R** counts matches beyond the first. **FP** counts unmatched predictions. **mfp**, **cfp** and **dfp** are macro FP per view overall, clean and degraded. **total** in T1 means pooled degraded FP. **budget** requires all three limits.
- **Comparators**　[Method key](../../../docs/background-and-methods.md) maps the named systems. `IDPlus` is ID+, `Delta` is Δ. `NoShift` holds the chosen route fixed. `no_warp`, `no_birth` and `pointwise` are separate refits. `S` supplies the parent and `L` is the routed linear comparator. In `contrast` the sign is V5 minus control. In `T3` gains and losses use S. In `T5` the differences use the matching random policy.
- **Uncertainty**　`lo` and `hi` delimit paired percentile intervals for differences and marginal intervals for individual estimates. Raw pooled counts do not recover the macro F1. Missing cells indicate inapplicable or undefined quantities, never inferred zeroes.
- **Records**　[Six scoring ledgers and two candidate tables](../ledger_sources.csv) preserve their complete CSV contents under gzip. All hash values refer to the specified compressed or uncompressed bytes. Treat observation IDs as strings.

## Main results · 五张主表

T1 compares methods on one panel. T2 separates fixed stress from new noise. T3 traces identity changes. T4 covers retraining, retrieval, external shifts and coverage. T5 compares global and fold-balanced allocation.

| File | Rows | Columns |
|---|---:|---:|
| [T1](T1.csv) | 12 | 11 |
| [T2](T2.csv) | 20 | 17 |
| [T3](T3.csv) | 16 | 20 |
| [T4](T4.csv) | 28 | 13 |
| [T5](T5.csv) | 6 | 15 |

## Protocol and search · 判据与选择

Use family, metric and target together. Thresholds repeat at more demanding levels. The inner screen includes four sets of six controls coded as round 0. No outer outcome enters the search.

| File | Rows | Columns |
|---|---:|---:|
| [scientific_targets](scientific_targets.csv) | 70 | 13 |
| [gate_counts](gate_counts.csv) | 8 | 4 |
| [gate_groups](gate_groups.csv) | 5 | 3 |
| [arm_recipes](arm_recipes.csv) | 6 | 34 |
| [inner_screen](inner_screen.csv) | 44 | 20 |
| [inner_decisions](inner_decisions.csv) | 12 | 17 |
| [route_counts](route_counts.csv) | 5 | 9 |
| [summary_stats](summary_stats.csv) | 1 | 41 |

## Matched controls · 同轨主评估

Read the condition and fold as part of the key. Fold −1 pools outer estimates. Paired intervals in contrast.csv resample species, not views. The ladder also includes single seeds and ablations. Heterogeneous training inputs limit causal comparisons.

| File | Rows | Columns |
|---|---:|---:|
| [ladder](ladder.csv) | 28 | 25 |
| [contrast](contrast.csv) | 92 | 10 |
| [core_overall](core_overall.csv) | 56 | 13 |
| [core_folds](core_folds.csv) | 140 | 19 |
| [core_conditions](core_conditions.csv) | 140 | 11 |
| [conditions_by_fold](conditions_by_fold.csv) | 560 | 12 |
| [rmse_diff](rmse_diff.csv) | 16 | 10 |
| [stress_overall](stress_overall.csv) | 28 | 7 |
| [stress_folds](stress_folds.csv) | 112 | 8 |
| [stress_categories](stress_categories.csv) | 112 | 6 |
| [stress_units](stress_units.csv) | 196 | 9 |
| [seed_summary](seed_summary.csv) | 12 | 25 |
| [seed_routes](seed_routes.csv) | 768 | 11 |
| [retrieval_contrast](retrieval_contrast.csv) | 28 | 11 |
| [retrieval_flips](retrieval_flips.csv) | 72 | 31 |
| [specificity](specificity.csv) | 18 | 7 |
| [specificity_within](specificity_within.csv) | 6 | 9 |

## Identity and edits · 逐峰与候选

Across degradations, a line is one specimen at one reference wavenumber. Check eligible and selected rows separately. Candidate safety uses measured outcomes only after predictions are frozen. The oracle cannot be deployed. The moved and adjacent_16 groups overlap but have different definitions.

| File | Rows | Columns |
|---|---:|---:|
| [identity_counts](identity_counts.csv) | 48 | 6 |
| [identity_frequency](identity_frequency.csv) | 75 | 4 |
| [identity_paired](identity_paired.csv) | 45 | 27 |
| [identity_condition_overlap](identity_condition_overlap.csv) | 12 | 20 |
| [path_effects](path_effects.csv) | 60 | 16 |
| [decision_effects](decision_effects.csv) | 6 | 25 |
| [path_union_summary](path_union_summary.csv) | 19 | 12 |
| [route_degraded](route_degraded.csv) | 4 | 15 |
| [route_effects](route_effects.csv) | 20 | 16 |
| [mechanism_summary](mechanism_summary.csv) | 6 | 20 |
| [beyond_menu](beyond_menu.csv) | 8 | 7 |
| [oracle_summary](oracle_summary.csv) | 12 | 12 |
| [f1_attribution](f1_attribution.csv) | 36 | 13 |
| [motion_hits](motion_hits.csv) | 388 | 15 |
| [motion_effects](motion_effects.csv) | 18 | 12 |
| [motion_drift](motion_drift.csv) | 24 | 8 |

## Perturbations and budgets · 扰动与误报

σ is in grid samples. White and smoothed noise share paired draws. The fixed study inputs are distinct from new draws. For price curves use the realized costs and compare all three dimensions. Sensitivity varies predicted prominence and matching tolerance while retaining reference identities.

| File | Rows | Columns |
|---|---:|---:|
| [noise_transfer](noise_transfer.csv) | 27 | 36 |
| [noise_repeats](noise_repeats.csv) | 135 | 20 |
| [noise_interactions](noise_interactions.csv) | 12 | 9 |
| [noise_preservation](noise_preservation.csv) | 4 | 5 |
| [event_audit](event_audit.csv) | 1 | 14 |
| [equal_fp_inner](equal_fp_inner.csv) | 16 | 23 |
| [equal_fp](equal_fp.csv) | 35 | 27 |
| [sensitivity](sensitivity.csv) | 660 | 24 |
| [sensitivity_summary](sensitivity_summary.csv) | 4 | 8 |

## Transfer and uncertainty · 外推与区间

External denominators refer to nested panels. Wavelength effects use the same specimen at two excitations. Band widths are in relative intensity units. An infinite joint position radius is uninformative. A missing matched-only estimate is undefined.

| File | Rows | Columns |
|---|---:|---:|
| [external_summary](external_summary.csv) | 10 | 17 |
| [external_waves](external_waves.csv) | 30 | 14 |
| [wavelength_effect](wavelength_effect.csv) | 2 | 11 |
| [paired_wavelength](paired_wavelength.csv) | 342 | 6 |
| [band_summary](band_summary.csv) | 4 | 10 |
| [band_details](band_details.csv) | 16 | 15 |
| [strict_uq_scores](strict_uq_scores.csv) | 176 | 4 |
| [uq](uq.csv) | 16 | 12 |
| [position_uq](position_uq.csv) | 16 | 18 |

## Simulated acquisition · 模拟恢复

Read the queue, policy and budget together. The global and equal-fold policies use the same total number of seats. Ties give fractional expected counts. Acquisition replaces the complete IR input in simulation.

| File | Rows | Columns |
|---|---:|---:|
| [voi_budget](voi_budget.csv) | 24 | 15 |
| [voi_contrast](voi_contrast.csv) | 18 | 9 |
| [voi_equal_fold](voi_equal_fold.csv) | 192 | 11 |
| [voi_quota](voi_quota.csv) | 384 | 9 |
| [direction_impact](direction_impact.csv) | 6 | 12 |

## Computation · 参数与成本

Warm single-specimen CPU times are in ms. Total latency is summarized after adding stages for each specimen. The sampled device peak and the framework allocation peak have different scopes. Training totals include the nested fits.

| File | Rows | Columns |
|---|---:|---:|
| [parameters](parameters.csv) | 5 | 20 |
| [efficiency](efficiency.csv) | 45 | 25 |
| [latency](latency.csv) | 160 | 14 |
| [training_time](training_time.csv) | 1 | 11 |
| [train_cost](train_cost.csv) | 5 | 4 |

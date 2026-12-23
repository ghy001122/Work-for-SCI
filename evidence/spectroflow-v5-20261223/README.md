# SpectroFlow-V5 · Standalone scoring archive

[中文研究报告](../../reports/spectroflow-v5.md) · [English study overview](../../README.en.md) · [Tables](tables/README.md) · [Figures](figures/README.md) · [Code map](src/README.md) · [Scope](PUBLICATION_SCOPE.json) · [Checksums](manifest.csv)

**23 December 2026.** The full-grid model did not qualify for either performance tier. It introduced candidates containing 65 reference peaks absent from the earlier menu. Two reached the selected output. The degraded F1 difference from the routed linear comparator was −0.03471. Read the [per-target gaps](tables/scientific_targets.csv) alongside [the actual costs](tables/equal_fp.csv).

**中文速读。** 本目录可独立下载和离线复算。六张评分账本保留评分计数及峰位，另两张表记录旧六槽和 V5 的候选命中。验证器会重算评分、配对区间、模型选择和真峰去向。复算通过只证明这些归档记录相符。下方命令无需历史目录、权重、GPU 或私有数据。

## Download only this study

The full repository contains older, larger studies. The following commands obtain this directory and the top-level files. Add `docs` and `reports` to the sparse paths to read the historical discussions locally.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ghy001122/Work-for-SCI.git
cd Work-for-SCI
git sparse-checkout set evidence/spectroflow-v5-20261223
cd evidence/spectroflow-v5-20261223
```

All commands below run from this evidence directory. The tested interpreter was Python 3.12.4. Use a fresh environment with NumPy 1.26.4, pandas 2.2.2 and SciPy 1.13.1. The first check uses only the standard library. Network access is unnecessary after installing the dependencies.

```bash
python -B verify.py --hash-only
python -m pip install -r requirements.txt
python -B verify.py
```

The verifier uses a temporary folder for the decompressed ledgers and paired estimates. It writes nothing into the archive. A verification error raises an exception and returns a nonzero exit code. The expected successful result has **both** `REPLAY PASSED` and scientific outcomes `tier1 = NOT_MET` and `tier2 = NOT_MET`.

## What is being checked?

1. **Contents.** [manifest.csv](manifest.csv) lists all released files in this folder except itself. [ledger_sources.csv](ledger_sources.csv) records row counts, uncompressed sizes and SHA-256 values. Each gzip file restores the original CSV bytes. The [selection of 74 tables](tables/inventory.csv) is byte-identical to its original tabular exports. The [publication scope](PUBLICATION_SCOPE.json) distinguishes those files from the complete local archive.
2. **Training-side choice.** [study_v5.py](src/study_v5.py) evaluates the search sequence and rank for 20 completed trials and checks the six comparators per fold. It validates all four [fold locks](locks/) and the vote for deployment C. It takes the inner metrics as inputs. It does not rebuild the inner training banks or the neural predictions.
3. **Scores.** [reproduce.py](src/reproduce.py) and [ledger_rules.py](src/ledger_rules.py) recompute 95 values from recorded hits and decisions. They include first-match accuracy, the four stress categories, the position counterfactual, the external panels and tied fixed-size queues. The stored [unrounded results](replay/independent.json) include two legacy W contrasts for reference. The primary W comparisons use the matched panel.
4. **Decisions.** [check_goal.py](src/check_goal.py) applies the operators in [criteria.json](src/criteria.json) at full precision. The verifier checks each [decision row](replay/all_gates.csv), the [family counts](tables/gate_counts.csv) and [three additional targets](replay/tiers.json). For values it allows absolute numerical error up to 10⁻¹². It requires exact agreement on status.
5. **Paired uncertainty.** [diagnostics.py](src/diagnostics.py) rebuilds 92 contrast rows using 10,000 paired species draws with internal fold stratification. It regenerates 238 pairs at 532/780 nm and 104 at 532/785 nm. One specimen can appear in both analyses. A pair is a repeated measurement, not a new species.
6. **Opportunity and release.** [verify.py](verify.py) reconstructs T, U, R, gains, losses and historical hits for each method in [T3](tables/T3.csv). It checks eligible and selected candidates against the released records, tests preservation of the parent’s matched set and FP count, and recombines feasible TP/FP counts within each species and condition to recover the reference-assisted maxima. No oracle choices enter the evaluated predictions.

## Units and denominators

| Compressed file | Unit and scope | Stored rows |
|---|---|---:|
| [core_views](scores/core_views.csv.gz) | 16 methods × 160 specimens × 5 conditions | 12,800 |
| [stress_views](scores/stress_views.csv.gz) | 16 methods × 1,760 stress views including repeats | 28,160 |
| [g3_reference_views](scores/g3_reference_views.csv.gz) | 794 reference identities × 4 degradations | 3,176 |
| [g3_shift_views](scores/g3_shift_views.csv.gz) | Selected routes with and without movement | 640 |
| [external_observations](scores/external_observations.csv.gz) | S and V5 × 736 specimen–excitation records | 1,472 |
| [voi_views](scores/voi_views.csv.gz) | Simulated actions on 160 specimens × 4 degradations | 640 |
| [path_views](scores/path_views.csv.gz) | Five V5 paths for each original or degraded view, including unavailable paths | 4,000 |
| [old_menu](scores/old_menu.csv.gz) | Recorded earlier candidates before the eligibility filter | 4,213 |

The first six are the scoring inputs. The last two support post-lock auditing. Treat identifiers as text, including leading zeroes. In peak columns the vertical bar separates wavenumbers in cm⁻¹. A blank list has no hits. `matched_reference_cm` and `matched_prediction_cm` are aligned. In candidate tables, `refs` is the matched subset. An invalid path may have score `-inf`. Filter on `valid` for V5 and `eligible` for ID+. The all-zero parent logit is a relative reference. `chosen` gives the actual choice. Available and selected sets answer different questions. Unobserved gallery outcomes are undefined.

## Scope of the result

The [local delivery result](replay/delivery.json) records checks on the original study, including assets outside this release. It documents how a complete experiment can fail its performance tests. The public checker does not verify manuscript text, raw spectra, detector outputs against continuous signals, model weights, fitted logits, new perturbation generation or timing. The remaining diagnostic tables are recorded estimates with checksums unless listed above. [Figure regeneration](figures/README.md) is separate.

Measurements trace to the [SpectroGen archive](https://doi.org/10.1016/j.matt.2025.102434) and [RRUFF](https://www.rruff.net/). The [earlier ID+ snapshot](https://github.com/ghy001122/Work-for-SCI/tree/eacd9ebf596b3dc328fb0137c634b9b89ab591a4/evidence/spectroflow-id-20261221) documents the preceding experiment. Its shared-menu linear ranker differs from V5’s routed L. Earlier split histories and external evaluations are described in the [study timeline](../../docs/progress.md). No fresh independent confirmation is claimed.

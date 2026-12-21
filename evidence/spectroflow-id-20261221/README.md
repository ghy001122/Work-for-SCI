# SpectroFlow-ID+ · Evidence and CPU replay

[中文终局研究报告](../../reports/spectroflow-id.md) · [English overview](../../README.en.md) · [Tables and definitions](tables/README.md) · [All 65 decisions](replay/all_gates.csv) · [Scope](PUBLICATION_SCOPE.json) · [Checksums](manifest.csv)

**21 December 2026.** The fourth version of SpectroFlow-ID+ tested whether better donor matching, wider peak proposals and protection of existing matches could improve on the same parent S. The editor met the three false-positive limits but covered 24 fewer distinct reference peaks. Neither numerical tier qualified. It passed 13/46 primary requirements, 6/7 additional comparisons, 0/8 stretch goals and 0/4 further challenges.

**中文速读。** 本目录可以单独复算。六张逐视图或逐峰账本保留评分所需字段，另有五份对照来自上一版公开 Δ，不从 ID+ 的账本反推。程序可复核评分与实际选型。模型重训和从连续光谱重新检峰需要额外资产。英文稿中的五张主表及五十三张补表按原编号保留，点击[表格索引](tables/README.md)可查逐表口径。

## Get just this snapshot

For a small checkout from GitHub, use a recent version of Git in an empty parent directory. Git downloads the files in this evidence directory and the top-level files.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ghy001122/Work-for-SCI.git
cd Work-for-SCI
git sparse-checkout set evidence/spectroflow-id-20261221
cd evidence/spectroflow-id-20261221
```

If you already have the repository, change directly to `evidence/spectroflow-id-20261221`. Every remaining command assumes this directory. The verified environment was Python 3.12.4, NumPy 1.26.4 and pandas 2.2.2. The checksum check uses only Python's standard library.

```bash
python -B verify.py --hash-only
python -m pip install -r requirements.txt
python -B verify.py
```

The program works offline once dependencies are installed. It expands the eleven gzip files in a temporary directory. It never changes the archived score files. No model checkpoints, network connection or GPU are needed. A successful replay returns 0. The underlying scientific test failed, so the original [scientific gate CLI](src/check_goal.py) returns 1 for these scores. Its error status for incomplete verification is 2.

To compare against the five **original** Delta ledgers instead of their projections, use a checkout that also contains the [previous snapshot](../spectroflow-omega-delta-20261218/README.md). This optional run verifies each original input's SHA-256 before comparison.

```bash
python -B verify.py --baseline ../spectroflow-omega-delta-20261218/work/spectroflow_delta/scores
```

## What verification establishes

1. [verify.py](verify.py) checks every file in [manifest.csv](manifest.csv), which excludes the manifest itself. [ledger_sources.csv](ledger_sources.csv) gives each uncompressed input hash, source path, original hash, row filter and exact column list. Projected fields retain their original string precision. The previous inputs come from [abdaf14](https://github.com/ghy001122/Work-for-SCI/tree/abdaf1400abf6fcad22f5a0b6ee2b8534e559a3f/evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/scores). The parent commit identifies the comparison data. It does not contain this ID+ experiment.
2. [reproduce.py](src/reproduce.py) recomputes 55 unrounded values from six record sets, including the fixed-budget resampling calculation. It verifies frozen S, W, R2, B and B_G on their applicable panels, the reference labels and the ranking by retrieval distance. The previous Simple and NoShift belong to a different menu and are excluded from this equality check.
3. [check_goal.py](src/check_goal.py) compares those results against the [independent score file](replay/independent.json) and [primary scores](scores/primary.json). The 55 values consist of 46 main outcomes, seven strict contrasts and two historical W contrasts kept for context. Stretch goals and the four new challenges reuse metrics with different thresholds. The wrapper tests every row of [all_gates.csv](replay/all_gates.csv), including its operator, target and direction. The largest difference from the original scores was about 1.14 × 10⁻¹³. [Tier results](replay/tier_report.json) · [Metric agreement](replay/agreement.csv)
4. Given [20 stored inner summaries](scores/inner_trials.csv), [study.py](src/study.py) recovers the selections A4_NOISE, A3, A1 and A2. The complete recipe IDs tie, so A1 is selected for deployment. The verifier compares the results with the archived locks. This step does not repeat the training or discover new hyperparameters.
5. [identity_audit.py](src/identity_audit.py) checks the 794 reference identities across 640 degraded inputs and repeats the paired species bootstrap. The verifier also subtracts the corresponding S counts for each actual ID+ action. It checks the issued counts and net matches and false positives in [Table S17](tables/TS17.csv). Other tables, figures and original run receipts are supplied for inspection and checksum validation. The wrapper does not regenerate all of them.

Expected counts from the identity audit follow. T = U + R.

| Method | T, matches | U, unique identities | R, repeats | FP |
|---|---:|---:|---:|---:|
| S | 291 | 157 | 134 | 569 |
| Delta | 293 | 142 | 151 | 535 |
| IDPlus | 242 | 133 | 109 | 433 |

The action totals relative to S are 432 keeps, 20 substitutions (+3 TP, −11 FP), 184 attenuations (−52 TP, −128 FP) and four additions (0 TP, +3 FP). An identity is the pair of specimen ID and reference wavenumber. The [identity intervals](tables/identity_paired.csv) use direct species draws. [Table S53](tables/TS53.csv) explains small differences from a separate implementation with multinomial weights.

## Find the scoring records

Each file is a standard gzip-compressed CSV. Read it with pandas or a gzip reader. The [source register](ledger_sources.csv) distinguishes preserved tables from column and method projections. Row totals below count method-specific records, so they exceed the numbers of independent observations.

| Ledger | Rows | Unit and purpose |
|---|---:|---|
| [Core](scores/core_views.csv.gz) | 22,400 | 28 methods × 160 specimens × 5 IR conditions. Includes reference and matched positions, clean retrieval where eligible and actual decisions |
| [Stress](scores/stress_views.csv.gz) | 12,320 | 7 methods × 1,760 views. Average repetitions and cells before giving four categories equal weight |
| [Peak identity](scores/g3_reference_views.csv.gz) | 3,176 | 794 fixed reference positions × 4 degraded views. Historical status and measured outcomes are evaluation fields |
| [Displacement](scores/g3_shift_views.csv.gz) | 1,280 | 640 paired views for the fixed template and displaced alternative |
| [External](scores/external_observations.csv.gz) | 2,208 | S, Δ and ID+ for 736 excitation-specific measurements of 394 specimens. Removing two repaired specimens recovers the 303-species primary panel |
| [Reacquisition](scores/voi_views.csv.gz) | 640 | Frozen initial and full-input consequences with priorities. The budgets select 16, 40 or 80 specimens separately per condition |

Action codes in the IDPlus core rows are 0 for retention, 1 for substitution, 2 for weak-component suppression and 3–5 for single-line insertion slots. Blank Top-1 entries are ineligible, not errors. Empty predicted spectra have no detected peaks. False-only spectra contain at least one detection and no matched line. Blank matched-position fields indicate zero matches. Matched wavenumbers in a list are separated by vertical bars. External comparisons are retrospective. The two external panels overlap. No new measurements or new blind targets were acquired for ID+.

## Inspect the computation

| Stage | Where to look |
|---|---|
| Scope, selection, hyperparameters | [Eligibility criteria](src/criteria.json) · [Recipes](src/recipes.json) · [Round allocation](src/funding.py) · [Fold locks](locks/) · [Deployment](locks/deployment.json) |
| Training-side data flow | [Donor and query roles](src/project_bridge.py) · [Nested fitting](src/nested_fit.py) · [Role-specific fitting](src/role_fit.py) · [Proposal training](src/proposal_fit.py) |
| IR quality and candidate pool | [Roughness and route](src/optiqual_route.py) · [IR-conditioned donors](src/donor_condition.py) · [Wide pool](src/wide_pool.py) · [Companion lines](src/companion.py) |
| Neural and physical evidence | [Matching and reranking](src/lightglue_spec.py) · [Displacement distribution](src/dfine_shift.py) · [Geometry labels](src/geometry_labels.py) · [Weak-line risk](src/hierarchy.py) |
| Choosing one spectrum | [Actions](src/fidelity_actions.py) · [Third slot](src/marginal.py) · [Expected F1 and union losses](src/toppush_union_dp.py) · [Pipeline](src/pipeline.py) |
| Frozen-model consequences | [Fixed-size acquisition](src/voi_poisson.py) · [Allocation](tables/TS30.csv) · [Empirical and split calibration](calibration/uq.csv) |
| Review the evidence | [Full-precision scores](scores/metrics.csv) · [Paired effects](scores/paired_f1.csv) · [Identity contrasts](tables/identity_paired.csv) · [References](sources/references.bib) · [Source register](sources/references_check.csv) |

The network files are research source for inspection. They require additional training data, libraries and upstream assets. The minimal requirements file covers only the count replay. The stored q0 configuration uses a coverage exponent of 0.75 and multiplies the learned noise cutoff by 0.78. See the [locked configuration](locks/q0.json) and [route fit](src/role_fit.py).

## What stayed outside this release

The [original redetection receipt](replay/redetection.json) covers 89,600 scored spectra, 1,280 fixed-family spectra and 2,016 retrieval queries. The [reload receipt](replay/reload.json) covers 37 generators and 15,434 output rows including training-side predictions. Those were separate tests on the complete research assets. The 719 files in the [original storage count](replay/storage_totals.csv) refer to the private study archive, not the number of files here.

The public subset omits raw spectra, full prediction arrays, checkpoints, private logs, account and machine configuration, review correspondence and the full unsubmitted manuscript. The table index includes all main and supplementary numerical panels. Figures [1](figures/F1.svg), [2](figures/F2.svg), [3](figures/F3.svg) and [5](figures/F5.svg) use aggregate or derived data with matching CSV sources. Figure 4 would expose individual measured traces and is intentionally absent. For original measurement access, see the [data provenance](../../docs/data-and-evidence.md).

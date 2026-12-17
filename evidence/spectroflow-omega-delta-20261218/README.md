# SpectroFlow Ω & Δ · frozen evidence and offline review

[中文图文评审](../../reports/spectroflow-omega-delta.md) · [English overview](../../README.en.md) · [46 paired criteria](work/spectroflow_omega/continuation_delta/comparison.csv) · [研究裁决](work/spectroflow_omega/continuation_delta/DELIVERY.md) · [Release scope](PUBLICATION_SCOPE.json) · [SHA-256 inventory](manifest.csv)

**As of 18 December 2026, neither editor met the acceptance criteria.** Ω met 7/46 main criteria and Δ met 12/46. Each met 0/8 stretch criteria. The two drafts cover related studies on overlapping specimens. They share a development cohort, a physical parent and retrospective benchmarks. Please treat the drafts as research records, with the second draft and its post-lock supplement providing the latest interpretation.

## Choose a question

| Question | Primary source | Cross-check |
|---|---|---|
| How were the physical parent, donor libraries and action-level objective built? | [Ω manuscript](work/spectroflow_omega/manuscript/main.md) · [Supplement](work/spectroflow_omega/manuscript/supplement.md) · [References](work/spectroflow_omega/manuscript/references.bib) | [Ω evidence index](work/spectroflow_omega/evidence/README.md) · [Protocol](work/spectroflow_omega/protocol/criteria.json) |
| Did a learned peak editor help over the parent and strong alternatives? | [Δ manuscript](work/spectroflow_delta/manuscript/main.md) · [Controls](work/spectroflow_delta/protocol/CONTROL.md) · [Δ evidence index](work/spectroflow_delta/evidence/README.md) | [All 15 rows per condition](work/spectroflow_delta/tables/core.csv) · [Paired results](work/spectroflow_delta/tables/core_paired.csv) · [Raw fold totals](work/spectroflow_delta/tables/core_folds.csv) |
| Which lines did the model recover or erase? | [Gain and loss by operation](work/spectroflow_delta/tables/candidate_decomposition.csv) · [Peak ledger](work/spectroflow_delta/scores/g3_identities.csv) | [First versus repeat hits](work/spectroflow_delta/tables/g3_coverage_vs_repeat.csv) · [Matching identities](work/spectroflow_delta/scores/g3_repeat_identity.csv) |
| Why did a higher AUC fail to produce safer first choices? | [English post-lock supplement](work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) · [中文机制复核](work/spectroflow_omega/continuation_delta/README.md) | [Fixed branches](work/spectroflow_omega/continuation_delta/branch.csv) · [Rank depth](work/spectroflow_omega/continuation_delta/ranking_depth.csv) · [Crossed prices](work/spectroflow_delta/tables/exchange.csv) · [Seeds](work/spectroflow_omega/continuation_delta/seed_evidence/README.md) |
| How far do the results transfer? | [Retrospective cohorts](work/spectroflow_delta/tables/external.csv) · [Matched wavelengths](work/spectroflow_delta/tables/paired_wave.csv) | [Separate 8-species comparison](work/spectroflow_delta/independent/RESULTS.md) · [Protocol](work/spectroflow_delta/independent/PROTOCOL.md) · [One original event](work/spectroflow_delta/independent/UNBLIND_EVENT.json) |
| What did the decisions cost? | [End-to-end CPU measurement](work/spectroflow_omega/continuation_delta/native/README.md) · [Stress](work/spectroflow_delta/tables/stress.csv) · [Uncertainty](work/spectroflow_delta/tables/uq.csv) | [Simulated reacquisition](work/spectroflow_delta/tables/voi.csv) · [Outcome-aware bound](work/spectroflow_omega/continuation_delta/voi/README.md) · [Δ fit accounting](work/spectroflow_delta/tables/run.csv) |

## Tables and artwork

The [panel inventory](work/spectroflow_omega/continuation_delta/paper_tables/panels.csv) covers ten main tables in thirteen CSV panels. For each of [925 indexed numbers](work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv), use `study` to select the Ω or Δ directory. Open `source_from_study`, find the one-based data row `source_data_row` excluding the header and read `column`. Compare `raw` with the rounded `printed` entry and `manuscript_line`. Compute differences before rounding. The indices cover registered occurrences, including repeats.

| Draft | Tables in reading order | Vector figures |
|---|---|---|
| Ω | [1](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table1A.csv) · [2](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table2A.csv) · [3A](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table3A.csv) · [3B](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table3B.csv) · [3C](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table3C.csv) · [4A](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table4A.csv) · [4B](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table4B.csv) · [5](work/spectroflow_omega/continuation_delta/paper_tables/Omega_Table5A.csv) | [Method](work/spectroflow_omega/figures/Fig1_method.pdf) · [Performance](work/spectroflow_omega/figures/Fig2_paired.pdf) · [Recovery](work/spectroflow_omega/figures/Fig3_recovery.pdf) · [Transfer](work/spectroflow_omega/figures/Fig4_transfer.pdf) · [Reacquisition](work/spectroflow_omega/figures/Fig5_voi.pdf) |
| Δ | [1](work/spectroflow_omega/continuation_delta/paper_tables/Delta_Table1A.csv) · [2](work/spectroflow_omega/continuation_delta/paper_tables/Delta_Table2A.csv) · [3](work/spectroflow_omega/continuation_delta/paper_tables/Delta_Table3A.csv) · [4](work/spectroflow_omega/continuation_delta/paper_tables/Delta_Table4A.csv) · [5](work/spectroflow_omega/continuation_delta/paper_tables/Delta_Table5A.csv) | [Method](work/spectroflow_delta/figures/Fig1_method.pdf) · [Performance](work/spectroflow_delta/figures/Fig2_paired.pdf) · [Recovery](work/spectroflow_delta/figures/Fig3_recovery.pdf) · [Transfer](work/spectroflow_delta/figures/Fig4_transfer.pdf) · [Reacquisition](work/spectroflow_delta/figures/Fig5_voi.pdf) |

[Ω source graphics](work/spectroflow_omega/figures/) · [Δ source graphics](work/spectroflow_delta/figures/) · [Δ print PNGs](work/spectroflow_omega/continuation_delta/print/) · [S1](work/spectroflow_omega/continuation_delta/figures/S1.pdf) and source [A](work/spectroflow_omega/continuation_delta/figures/S1A.csv) [B](work/spectroflow_omega/continuation_delta/figures/S1B.csv) [C](work/spectroflow_omega/continuation_delta/figures/S1C.csv) [D](work/spectroflow_omega/continuation_delta/figures/S1D.csv) · [Both changed specimens in the separate test](work/spectroflow_delta/independent/cases.pdf)

## Offline replay

This directory is self-contained for the checks below. Use a short checkout path, especially on Windows. To download just this snapshot from the repository, run the following in an empty parent directory. For a fixed snapshot, check out its commit in the new clone before entering the evidence directory.

~~~sh
git clone --filter=blob:none --sparse https://github.com/ghy001122/Work-for-SCI.git science
cd science
git sparse-checkout set evidence/spectroflow-omega-delta-20261218
cd evidence/spectroflow-omega-delta-20261218
~~~

Use a separate Python 3.12 environment with assertions enabled. The first command uses only the standard library. Dependency installation can require a network connection. The checks run locally on CPU and do not download assets.

~~~sh
python -B -I -X utf8 check.py
python -m pip install -r requirements.txt
python -B -I -X utf8 review.py
~~~

To include the optional weight and figure checks, install [the additional dependencies](requirements-extra.txt) instead of the base file and run one command below. A CPU build of PyTorch 2.5.1 is sufficient. `--all` already includes all the default steps.

~~~sh
python -m pip install -r requirements-extra.txt
python -B -I -X utf8 review.py --all
~~~

| Entry | What an independent reader can verify |
|---|---|
| [check.py](check.py) | Hashes and sizes of all listed files, Ω's 21 named releases, the 47 Δ seal hashes, 10 additional source hashes, event binding, 7,920 species records against all 90 core rows, three budget checks per method and all target comparisons. The manifest excludes itself. Counts of bound items can overlap. |
| [verify.py](verify.py) | The [spectral scorer](work/spectroflow_omega/continuation_delta/review_tools/spectra.py) re-detects peaks and recomputes assignments for G1–G4. [G5](work/spectroflow_omega/continuation_delta/review_tools/voi.py) uses stored view outcomes and recalculates random expectations and species resampling. The [validator](work/spectroflow_omega/continuation_delta/review_tools/validate.py) additionally checks the 144 cross-wavelength rows, selected uncertainty fields, indexed draft numbers and the separate test from the existing 45 identities and 63 model–observation rows. |
| [review.py](review.py) | Runs both checks, re-evaluates [3,175 selection records](work/spectroflow_delta/src/check_selection.py), reconstructs [34 G1–G4 endpoints](work/spectroflow_delta/src/eval_replay.py) from ledger rows and checks the [training-panel feasibility analysis](work/spectroflow_omega/continuation_delta/readout.py). |
| `--models` | Adds [240 Ω selections](work/spectroflow_omega/src/replay_selection.py), [Δ CPU replay](replay_delta.py) from four frozen feature batches through peak scoring, actions and rendering for 800 inputs per arm, all 3,200 crossed records, the [rank decomposition](work/spectroflow_omega/continuation_delta/ranks.py), [retrieval bound](work/spectroflow_omega/continuation_delta/gallery_check/verify.py) and [seed checks](work/spectroflow_omega/continuation_delta/review_tools/seed_check.py). |
| `--figures` | [Re-renders Δ Figs. 1–4](work/spectroflow_omega/continuation_delta/review_tools/print_figures.py), compares the associated CSVs, copies the archived Fig. 5 and checks resolution. Fonts may vary. |

**Expected outcome.** The full driver prints `PASS | 11 review steps` and exits 0. Both original performance checkers return 1 inside the validator because the hypotheses missed their targets. An assertion, missing input or nonzero exit from the driver itself indicates a replay problem. Compare with the [original receipt](work/spectroflow_omega/continuation_delta/receipts/20261217T160623775988Z/verification.json). New outputs appear in timestamped subdirectories of [receipts](work/spectroflow_omega/continuation_delta/receipts/), outside the frozen inventory. The replay never calls training or unblinding.

## Limits of the snapshot

The [release record](PUBLICATION_SCOPE.json) distinguishes selected original files, derived inputs and portable adaptations. The published replay starts from fitted weights and cached candidate features or from sealed spectra and scoring records. The full upstream reconstruction, historical training environment, raw spectroscopy archives, isolated target files, proxy fits, scheduler and exact device timing are outside its scope. Original experiment scripts remain available to inspect algorithms. Some depend on unshipped assets, include write operations or refer to the historical project root. Use the commands on this page for the public snapshot. No new experiments were run for this release.

本目录的公开命令只复核既有预测和结果。原工作区命令、旧稿中的封存状态与时点性说明均按各自阶段理解。303/305 种队列是嵌套回顾，另登记的同档案 8 种 9 件已评分一次。仓库未提供可再作独立盲测的目标。

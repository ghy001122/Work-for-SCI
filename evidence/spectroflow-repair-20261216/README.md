# SpectroFlow-Repair · frozen research evidence

**SF-Repair-01 · 16 December 2026** · [中文图文评审](../../reports/spectroflow-repair.md) · [中文数值摘要](RESULTS.md) · [Methods](METHODS.md) · [Claim map](claims.csv) · [Release scope](PUBLICATION_SCOPE.json)

**The editor recovered three matches, lost two and introduced 20 additional false peaks relative to its own Smooth starting spectrum.** Across 640 degraded views, Repair's macro F1 was 0.162501 versus 0.164440 for Smooth and 0.164438 for the matched MLP. The earlier SpectroFlow system scored 0.152820. Its 148 empty views fell to 106 with Repair, but a simple fallback also restored detections in 50 views. The system-level comparison includes a change of starting spectrum. It cannot identify the contribution of the new attention layers.

The experiment used the same 160 specimens of 88 species for grouped development. The external archive was previously disclosed. **All 394 external outputs kept Smooth**. No external improvement can be credited to the new editor. The study is frozen, including every fallback and all negative results. Keep Smooth and strong rules as essential controls. [Original snapshot](https://github.com/ghy001122/Work-for-SCI/tree/bc5a4c949e2b21f015e556a6738bce20442e8a37/evidence/spectroflow-20261216) · [First external evaluation](../../reports/table4-external.md)

## Questions and source data

The paper tables are rounded presentation extracts. Use the source files for arithmetic. In this directory Table 4 describes **simulated IR restoration**. The earlier PhySpec-Bridge Table 4 describes a different external evaluation.

| Question | Display table | Full precision and records |
|---|---|---|
| G1 · What does each predictor recover without new measurements? | [1 · Operating points](tables/paper_1.csv) | [Performance](tables/performance.csv) · [budgets](tables/budgets.csv) · [views](tables/views.csv) |
| Does the editor improve the exact spectrum it edits? | [2 · Paired effects](tables/paper_2.csv) | [Differences](tables/paired.csv) · [transitions](tables/transitions.csv) · [peak identities](tables/identities.csv) · [edits](tables/actions.csv) |
| How many reference peaks are within reach? | [Five individual events](tables/five_events.csv) | [Menu](tables/menu.csv) · [all-miss set](tables/hard_menu.csv) · [withdrawals and shifts](tables/event_probe.md) · [recovered identities](tables/recovered.csv) |
| G3 · Does conditional refinement beat physical projection and regression? | [3 · Fixed proposals](tables/paper_3.csv) | [All 18 variants](tables/g3_fixed_summary.csv) · [fixed pairs](tables/g3_paired.csv) · [calibration](tables/g3_calibration.csv) · [interpretation](tables/g3_notes.md) |
| G5 · Does the queue improve upon uniform selection at equal cost? | [4 · Restoration](tables/paper_4.csv) | [480 rows](tables/voi.csv) · [priorities](tables/voi_priority.csv) · [outcomes](tables/voi_outcomes.csv) · [pairing](tables/voi_paired.csv) · [assumptions](tables/voi_note.md) |
| How stable are locked decisions? | [S1 · Conditions and seeds](tables/paper_S1.csv) · [S2 · Locks](tables/paper_S2.csv) | [Folds](tables/core_folds.csv) · [inner choices](tables/selection.csv) · [training](tables/training.csv) · [per-scope locks](locks/) |
| G2 and G4 · How far does the comparison transfer? | [S3 · Stress and transfer](tables/paper_S3.csv) | [Stress](tables/stress.csv) · [paired](tables/stress_paired.csv) · [external scores](tables/external_scores.csv) · [external pairs](tables/external_paired.csv) · [wavelengths](tables/external_wavelength_summary.csv) |

**Seven of 20 primary thresholds and one of nine stretch thresholds passed.** The primary passes comprise three false-positive limits, two gross-gain counts on permissive fixed proposals and two comparisons with historical external point estimates. Both external absolute targets failed. See [all decisions](tables/targets.csv), [original criteria](input/context/targets_original.csv) and the [prior public table](../spectroflow-20261216/tables/targets.csv).

## Figures

| Figure | View and print | Source CSV |
|---|---|---|
| 1 · System and editor effects | [PNG](figures/Fig1.png) · [PDF](figures/Fig1.pdf) | [Absolute](figures/Fig1_absolute.csv) · [paired](figures/Fig1_differences.csv) |
| 2 · Gains, losses and local spectra | [PNG](figures/Fig2.png) · [PDF](figures/Fig2.pdf) | [Edits](figures/Fig2_edits.csv) · [spectra](figures/Fig2_spectra.csv) |
| 3 · Ranking, calibration and refinement | [PNG](figures/Fig3.png) · [PDF](figures/Fig3.pdf) | [Menu](figures/Fig3_menu.csv) · [probabilities](figures/Fig3_probability.csv) · [flows](figures/Fig3_flow.csv) |
| 4 · Controlled stress | [PNG](figures/Fig4_stress.png) · [PDF](figures/Fig4_stress.pdf) | [Data](figures/Fig4_stress_source.csv) · [caption](figures/Fig4_stress_caption.md) |
| 5 · Retrospective transfer and restored IR | [PNG](figures/Fig5_transfer.png) · [PDF](figures/Fig5_transfer.pdf) | [Data](figures/Fig5_transfer_source.csv) · [caption](figures/Fig5_transfer_caption.md) |

## Read-only replay

Use a checkout containing this directory **and the sibling dependencies below**. Commands run from the repository root. The first command needs only Python's standard library. All checks use assertions, so keep Python optimization disabled. No entry point below fits a model, downloads an archive or changes a decision.

```bash
python -I -B evidence/spectroflow-repair-20261216/review.py
```

This checks the [file manifest](tables/manifest.csv), source links, the five directly copied archive seals, 66 training traces, 130 inner choices and all 29 criteria against their historical definitions. It also runs an independent finite-population calculation of the 480 G5 point estimates from three CSVs. The manifest excludes itself and does not cover the two older sibling snapshots.

For the numerical checks, use Python 3.12 and the pinned [numerical dependencies](../../requirements-replay.txt) in an isolated environment. The commands below use only CPU arrays and the recorded locks.

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/spectroflow-repair-20261216/src/replay.py
python -B evidence/spectroflow-repair-20261216/src/rescore.py
python -B evidence/spectroflow-repair-20261216/src/replay_menu.py
python -B evidence/spectroflow-repair-20261216/src/event_probe.py
python -B evidence/spectroflow-repair-20261216/src/replay_voi.py
```

| Entry | What is checked |
|---|---|
| [replay.py](src/replay.py) | Restore all 37 sealed prediction archives, reconstruct 2,041 core values and 144 paired fields, recount stress and external records, verify 18 fixed arms and calibration from ledgers, then verify G5 point estimates. |
| [rescore.py](src/rescore.py) | Run the frozen detector and assignment on 20,960 internal core and 62,720 stress method-view rows. Compare TP, FP, every reference assignment, unmatched coordinates, RMSE and eligible core retrieval. Includes 480 supplementary stress views distinct from the 1,760 primary views. |
| [replay_menu.py](src/replay_menu.py) | Re-render and score all 45,399 core edits. Check donors, predicted action scores, success labels, the 516 → 32 diagnostic counts and the 403 → 5 → 1 all-miss identities. |
| [event_probe.py](src/event_probe.py) | Withdraw five individual decisions, verify five issued spectra and re-render four counterfactual shifts. All 14 records can be compared with [the ledger](tables/event_probe.csv). |
| [replay_voi.py](src/replay_voi.py) | Recompute four priority heads from the saved feature panel, then reconstruct six CSVs including the 10,000-draw paired intervals and deletion diagnostics. |

For full neural inference from the archived predictive inputs, add CPU-compatible PyTorch 2.5.1. Use the second invocation for a single fold containing Dravite. The full run also covers it.

```bash
python -m pip install torch==2.5.1
python -B evidence/spectroflow-repair-20261216/src/replay_weights.py
python -B evidence/spectroflow-repair-20261216/src/replay_weights.py t023_q1
```

The [weight replay](src/replay_weights.py) checks library membership, reconstructs Smooth and legal menus, and uses 30 outer and deployment checkpoints to verify 10 outputs per row across 800 core, 2,240 stress, 640 restored-window and 394 deployment rows. These are 4,074 repeated evaluation rows. The 8,394 rows in the complete archive index also include inner predictions. The weight check does not fit or rerun the 36 inner checkpoints. It reads the roster for species exclusion, with no reference intensity used to choose an action.

## Scope and provenance

- [Configuration](configs/actual.json), [prediction seal](SEALED.json), [G3 seal](locks/g3/sealed.json), [queue lock](locks/voi/inference.json), [weights and traces](runs/) and [original study receipt](reproduce/verified.json) preserve the executed decisions. Paths inside historical receipts describe the original study. The public scripts resolve paths relative to their own files. The receipt predates the additional release checks.
- Five main archives are byte copies. In the other 32, each output stores only rows differing from S. The [decoder](src/archives.py) uses [per-archive metadata](archive_index.json) to verify array names, dtypes, shapes, order and bytes. The 37 original archives used 245,687,091 bytes. They use 107,481,142 here. All 37 NPZ files re-encoded to their sealed SHA-256 values on the release system with NumPy 1.26.4. Other ZIP encoders may change container bytes. Array mismatches fail the check.
- Keep [prior SpectroFlow inputs](../spectroflow-20261216/inputs/), [prior predictions](../spectroflow-20261216/sealed/), [historical criteria](../spectroflow-20261216/tables/targets.csv), and the [RPA cache](../rpa-former-20261212/cache/) files `inputs2026.npz` and `history_clean_p0.npz` at their repository paths. [New inputs](inputs/) store the missing fields, the window panels, and B and Loose stress controls.
- This release supports frozen inference and scoring from derived inputs. It excludes the original instrument ZIPs, private upstream training environment, unreleased manuscript and operational credentials. The external arithmetic starts from recorded reference assignments. G3 uses the archived proposal outcomes and probabilities. The public checks do not parse the original external targets, regenerate the G3 trajectories, refit all stages, or provide an independent experimental replication. [Data provenance](../../docs/data-and-evidence.md).

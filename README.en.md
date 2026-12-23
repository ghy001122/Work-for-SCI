# Predicting Raman spectra of unseen mineral species from a single infrared measurement

[中文首页](README.md) · [Detailed report in Chinese](reports/spectroflow-v5.md) · [Methods](docs/background-and-methods.md) · [History](docs/progress.md) · [Results and definitions](evidence/spectroflow-v5-20261223/tables/README.md) · [CPU replay](evidence/spectroflow-v5-20261223/README.md)

**Which measured Raman peaks survive the trip from a model’s candidate spectra to its final prediction?** We hold out entire mineral species and predict the relative Raman spectrum of the specimen that supplied the infrared observation. We count false detections alongside true ones and track each reference line across repeated input perturbations.

## SpectroFlow-V5 · 23 December 2026

**The full-grid model proposed new lines but lost distinct peaks overall.** SpectroField-Former (V5) predicted events at 625 positions and selected one of five complete spectra. Under four degradations, it made 64 fewer true detections and 20 more false detections than the routed linear comparator L. The paired species-macro F1 difference was −0.03471 [95% interval −0.05980, −0.00970]. All four outer folds favored L.

| Matched evaluation | Clean F1 | Degraded F1 | Stress F1 | TP / FP | Distinct / repeat | All FP limits met |
|---|---:|---:|---:|---:|---:|:---:|
| B_G | 0.04685 | 0.03967 | 0.03324 | 79 / 474 | 53 / 26 | Yes |
| S | 0.23015 | 0.15430 | 0.17461 | 291 / 569 | 157 / 134 | No |
| R2 | 0.20288 | 0.15790 | 0.18165 | 299 / 603 | 145 / 154 | No |
| Δ | 0.20403 | 0.15766 | 0.17214 | 293 / 535 | 142 / 151 | Yes |
| ID+ | 0.22055 | 0.14433 | 0.16646 | 242 / 433 | 133 / 109 | Yes |
| L | 0.23712 | 0.18461 | 0.18162 | 346 / 540 | 180 / 166 | No |
| **V5** | 0.20018 | 0.14990 | 0.17194 | 282 / 560 | 148 / 134 | No |

Counts refer to the degraded panel. S is the training-library parent. L uses a linear event predictor and a fixed input-quality rule. L also exceeded the clean false-positive limit. Earlier neural editors Δ and ID+ met all three limits. The local SpectroGen comparison B_G uses a different information set. [Full ladder](evidence/spectroflow-v5-20261223/tables/T1.csv) · [Paired intervals](evidence/spectroflow-v5-20261223/tables/contrast.csv) · [Operating costs](evidence/spectroflow-v5-20261223/tables/equal_fp.csv)

### Where did the missing lines go?

- **Candidate space.** Across all eligible alternatives the previous six-slot menu covered 299 distinct reference lines. V5 covered 255, including 65 outside that menu. Only two of these additional lines reached the final output. [Identity sets](evidence/spectroflow-v5-20261223/tables/beyond_menu.csv)
- **Selection.** In 87 of 640 degraded views a candidate could add a correct line while retaining every S hit and incurring no extra false calls. Such a candidate outranked S in one view and won the final comparison in none. Determining this opportunity requires the measured answer. [Reference-assisted analysis](evidence/spectroflow-v5-20261223/tables/oracle_summary.csv)
- **Actual predictions.** V5 gained two distinct lines and lost eleven relative to S. Repeat detections stayed at 134. White noise at 10 dB accounted for 83.97% of the mean degraded F1 gap to L. [Peak accounting](evidence/spectroflow-v5-20261223/tables/T3.csv) · [Noise and masking](evidence/spectroflow-v5-20261223/tables/T2.csv)

![SpectroField-Former, nested species splits and F1 estimates for twelve methods](evidence/spectroflow-v5-20261223/figures/F1.svg)

The whiskers are marginal 95% intervals. The dashed line marks L. Use the paired differences for comparisons. [Aggregate figures and redraw instructions](evidence/spectroflow-v5-20261223/figures/README.md)

## Study design

1. **Align measured records.** We linked IR and Raman records from the [SpectroGen supplementary archive](https://doi.org/10.1016/j.matt.2025.102434) by RRUFF specimen ID. This establishes specimen identity, with no guarantee that the two probes sampled the same microscopic region.
2. **Hold out species.** Each outer fold holds 22 of 88 species apart. The other 66 supply three rotations of 44 species for fitting and 22 for selection. Five rounds per fold led to E, D (mask and stress), C and C. A vote fixed C for the all-species deployment fit. Each run used three seeds. No outer or external outcome selected the recipe.
3. **Generate one spectrum.** A reliability network processes missing support and lagged correlations. A donor-conditioned Conformer predicts an event field and line shapes. A constrained decoder proposes a parent, a shifted trace, a softened trace, a new synthesis and a blend. The arbiter compares candidates without the query Raman, its species label or the test gallery. [Implementation](evidence/spectroflow-v5-20261223/src/README.md)
4. **Score the released trace.** We redetect peaks on contiguous support using prominence 0.10, spacing 8 cm⁻¹ and one-to-one matching within ±8 cm⁻¹. We pool counts within species and condition and average F1 across species and conditions. One identity is one specimen and reference wavenumber. The 160 specimens give 794 reference identities and 3,176 degraded reference events.
5. **Check the scope.** The 88 species have been used for development across studies. The 303- and 305-species panels are nested, previously examined records from the same archive. Transfer yielded F1 of 0.11227 and 0.11454. The effect relative to S was negative in each panel, with intervals crossing zero. At 25% simulated restoration the global policy scored 0.15924 against 0.16295 for random allocation. [Transfer, retrieval and refits](evidence/spectroflow-v5-20261223/tables/T4.csv) · [Acquisition](evidence/spectroflow-v5-20261223/tables/T5.csv)

**Status.** The study, three retraining ablations, locked evaluation, post-lock analyses and research manuscript are complete. Both scientific tiers failed. V5 met 14/58 required criteria, 14/70 across all groups and 1/3 additional targets. The project retains its earlier frozen [PhysRoute-Former](reports/physroute-former.md). No operating point tested established a gain at equal or lower cost. The sequence-context contrast against the retrained pointwise control was −0.00218 [−0.00721, 0.00206] under degradation. The manuscript has not been submitted. [All decisions](evidence/spectroflow-v5-20261223/tables/scientific_targets.csv)

## Verify the results

From the repository root, use an isolated Python environment and a CPU. For a small checkout see the [standalone instructions](evidence/spectroflow-v5-20261223/README.md).

```bash
python -m pip install -r evidence/spectroflow-v5-20261223/requirements.txt
python -B evidence/spectroflow-v5-20261223/verify.py
```

The replay checks 95 estimates, 70 decisions and three extra targets, the selection locks, 92 paired contrast rows, 342 paired wavelength rows and candidate outcomes. `REPLAY PASSED` checks consistency with stored records. Both scientific verdicts remain `NOT_MET`. This public subset supports scoring and inspection. Training, inference and peak detection from the continuous traces require additional assets.

## Earlier research

[Local SpectroGen comparison](reports/spectrogen-v32.md) → [species separation](reports/specbridge-v2.md) → [donor alignment](reports/physpec-bridge.md) and the [first external test](reports/table4-external.md) → [whole-spectrum routing](reports/physroute-former.md) → [local peak repair](reports/spectroflow-repair.md) → [Ω and Δ](reports/spectroflow-omega-delta.md) → [ID+](reports/spectroflow-id.md) → [V5 evidence](evidence/spectroflow-v5-20261223/README.md).

The [previous ID+ release](https://github.com/ghy001122/Work-for-SCI/tree/eacd9ebf596b3dc328fb0137c634b9b89ab591a4) and the [earlier Δ draft](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) retain their original scope. For comparisons across generations, prefer the outcomes re-evaluated on a common panel.

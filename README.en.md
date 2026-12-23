# Predicting Raman spectra of unseen mineral species from a single infrared measurement

[中文首页](README.md) · [Full report in Chinese](reports/spectroflow-dho.md) · [Methods](docs/background-and-methods.md) · [Table index](evidence/spectroflow-dho-20261223/README.md) · [Aggregate checks](evidence/spectroflow-dho-20261223/verify.py) · [Project history](docs/progress.md)

**Which Raman lines can a model recover from the same specimen's measured infrared spectrum, and how many false peaks does it introduce?** We hold out entire mineral species. The output is a relative-intensity spectrum. We detect peaks again on the issued spectrum and track which measured lines survive repeated perturbations. A candidate containing the right peak can still lose to a worse alternative.

## SpectroFlow-DHO · 23 December 2026

**The constrained neural editor fell short of the prespecified comparator L on all four folds.** Across four input corruptions, species-macro peak F1 was 0.17096 for DHO and 0.18461 for L. The paired difference was −0.01365 (95% interval −0.02529 to −0.00275). DHO produced 14 fewer matches and 39 more false detections. It outscored V5 by 0.02106, with a paired interval spanning zero, and exceeded two historical false-positive limits.

| System | Clean F1 | Degraded F1 | Stress F1 | TP / FP | Distinct / repeat hits | All historical FP limits met |
|---|---:|---:|---:|---:|---:|:---:|
| B | 0.04549 | 0.03358 | 0.03107 | 60 / 464 | 37 / 23 | Yes |
| B_G | 0.04685 | 0.03967 | 0.03324 | 79 / 474 | 53 / 26 | Yes |
| S | 0.23015 | 0.15430 | 0.17461 | 291 / 569 | 157 / 134 | No |
| Δ | 0.20403 | 0.15766 | 0.17214 | 293 / 535 | 142 / 151 | Yes |
| ID+ | 0.22055 | 0.14433 | 0.16646 | 242 / 433 | 133 / 109 | Yes |
| V5 | 0.20018 | 0.14990 | 0.17194 | 282 / 560 | 148 / 134 | No |
| L | 0.23712 | 0.18461 | 0.18162 | 346 / 540 | 180 / 166 | No |
| L+ | 0.23712 | 0.17756 | 0.18382 | 337 / 569 | 176 / 161 | No |
| **DHO** | 0.20771 | 0.17096 | 0.17407 | 332 / 579 | 175 / 157 | No |

Counts cover the 640 degraded inputs. Historical limits were 1.171 and 0.960 species-weighted false calls per spectrum on clean and degraded inputs, and 550 total false calls on degraded inputs. L exceeded the clean limit. The current targets also imposed stricter degraded limits. B and B_G are local implementations under this protocol. Use the [same-panel comparison](evidence/spectroflow-dho-20261223/tables/systems.csv), [budget checks](evidence/spectroflow-dho-20261223/tables/systems.csv) and [paired differences](evidence/spectroflow-dho-20261223/tables/contrasts.csv) together.

![Degraded F1, matches, false detections and distinct peaks on held-out species](evidence/spectroflow-dho-20261223/comparison.svg)

## What changed and where the losses arose

**Identifiability.** A reduced A–B–A harmonic family has identical infrared frequency and weight for eight different Raman frequencies. This counterexample illustrates why a prior matters. Its bound applies only to that family. The line renderer uses a tapered damped harmonic oscillator response as a shape prior. Its fitted width does not estimate a vibrational lifetime. [Study parameters](evidence/spectroflow-dho-20261223/study.json)

**Prediction.** The training library supplies a parent S. L switches between a donor-voted shift and logistic reconstruction using an IR quality rule. L+ also considers missing low-frequency coverage and lagged differences. The new editor draws centers from the earlier six slots and five V5 paths. It can keep L+, exchange one peak at fixed discrete area, or add a line only on a grid with no detections. BiMode-TransportFormer scores rendered alternatives using source risk, full-band IR context and competition among actions. Some recipes also use retained-peak co-occurrence, donor anchors and unbalanced transport. [Results guide](evidence/spectroflow-dho-20261223/README.md)

**Choice.** Of 640 degraded inputs, 168 had a legal action that could add a true hit while retaining earlier hits under the diagnostic count rule. Such an action ranked first 30 times and was selected 13 times. These opportunities require measured Raman after scoring. The editor made 115 changes, with five fewer hits and ten more false detections than L+. Eight of twelve edited cases that initially matched the strongest measured peak lost it. [Opportunities](evidence/spectroflow-dho-20261223/tables/opportunities.csv) · [Edits](evidence/spectroflow-dho-20261223/tables/actions.csv)

**Attribution.** A linear head with the same actions kept every L+ spectrum in the internal panel. DHO minus that head was −0.00660 (−0.01520 to 0.00116). DHO gained one hit over a paired Gaussian redraw with five rejected redraws retained as fallbacks. These comparisons do not establish a reliable neural or line-shape gain. [Attribution](evidence/spectroflow-dho-20261223/tables/contrasts.csv) · [Control decisions](evidence/spectroflow-dho-20261223/tables/decisions.csv)

## Study design and interpretation

We reconstructed same-specimen pairs by [RRUFF](https://www.rruff.net/about/) identifier from the [SpectroGen supplement](https://doi.org/10.1016/j.matt.2025.102434). The internal panel contains 160 specimens of 88 species, with 794 distinct reference peaks. The 514 nm, zero-degree setting does not ensure a common crystal orientation. Each input is either clean, masked over the lowest 10% or 25% of the grid, or perturbed by white noise at 20 or 10 dB. The model cannot use target identity, target support, excitation or corruption labels. [Cohort counts](evidence/spectroflow-dho-20261223/tables/cohorts.csv)

- Each outer fold held out 22 species. The other 66 underwent three 44-to-22 rotations. Upstream fits for training queries used disjoint blocks of 22. We averaged scores from three seeds and selected recipes and thresholds internally. There were 423 seed-level fits, including controls and deployment. [Locks](evidence/spectroflow-dho-20261223/tables/folds.csv) · [Fits](evidence/spectroflow-dho-20261223/study.json)
- Within each contiguous reference segment, prominence was 0.10 and minimum spacing 8 cm⁻¹. Matching was one-to-one within ±8 cm⁻¹. With H reference lines, pooled F1 within species and condition was 2TP/(H + TP + FP), or 1 for two empty sets. Species and conditions received equal weight. We used 10,000 paired species resamples, stratified by internal fold. Intervals condition on the fits, data and perturbations. The other comparisons are descriptive.
- Clean F1 was 0.20771 and species-macro retrieval accuracy was 39.04% across 38 query species. Stress F1 was 0.17407 for 1,760 views. DHO beat L in one of nine noise cells over 7,200 inputs, with an interval spanning zero. Repeated corruptions do not increase the number of independent specimens. [Stress](evidence/spectroflow-dho-20261223/tables/systems.csv) · [Noise](evidence/spectroflow-dho-20261223/tables/noise.csv)

## External evidence and current status

The previously opened, nested cohorts had 303 and 305 species. DHO scored 0.12552 and 0.12814, respectively, reaching both absolute F1 thresholds. Each cohort had three fewer matches than L. The highest eligible edit score was 1.37384 against a deployment threshold of 2.30130. **All 394 predictions were identical to L+.** Neither external score can be attributed to neural editing. [Deployment audit](evidence/spectroflow-dho-20261223/study.json) · [External results](evidence/spectroflow-dho-20261223/tables/external.csv)

Across 342 excitation pairs from 340 specimens, DHO matched 133 of 1,526 shared lines at the same predicted center. At equal predicted peak counts, own minus cross-species recall was +0.07228 across 336 common pairs. The improvement in this gap over L was +0.00085 with an interval spanning zero. Same-species substitution did not establish specimen specificity. [Wavelength results](evidence/spectroflow-dho-20261223/tables/wavelengths.csv) · [Swap statistics](evidence/spectroflow-dho-20261223/tables/swaps.csv)

The study is frozen and a draft has been checked. No submission has been made. All five groups missed one or more primary requirements. No independently eligible new species were available. Prior use of these data limits generalization claims. The results do not justify replacing measured Raman spectra. [All 76 criteria](evidence/spectroflow-dho-20261223/tables/goals.csv) · [Eligibility](evidence/spectroflow-dho-20261223/study.json)

## Check the reported aggregates

Use Python 3.10 or later. No external packages are required. See the [sparse checkout and table guide](evidence/spectroflow-dho-20261223/README.md).

```bash
python -B evidence/spectroflow-dho-20261223/verify.py
```

The public check verifies the summary files, four-condition means, identity and false-positive accounting, point differences and all 76 decisions. The public DHO release contains only group summaries. It cannot recover individual records, resample the paired intervals or reproduce the original training. `SUMMARY CHECKS PASSED` verifies arithmetic. The scientific groups remain `NOT_MET` and independent new species remain `UNTESTED`.

## Earlier research

[Local SpectroGen evaluation](reports/spectrogen-v32.md) → [species separation](reports/specbridge-v2.md) → [donor alignment](reports/physpec-bridge.md) and the [first external test](reports/table4-external.md) → [whole-spectrum routing](reports/physroute-former.md) → [local peak repair](reports/spectroflow-repair.md) → [Ω and Δ](reports/spectroflow-omega-delta.md) → [ID+](reports/spectroflow-id.md) → [V5](reports/spectroflow-v5.md) → [DHO](reports/spectroflow-dho.md).

The [previous V5 snapshot](https://github.com/ghy001122/Work-for-SCI/tree/27a44a30f2bea53f6f93ea7a7f98d1dbb5cfefd2) preserves the earlier endpoint definitions and interpretation. Prefer comparisons on the same evaluation panel.

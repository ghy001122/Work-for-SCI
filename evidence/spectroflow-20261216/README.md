# SpectroFlow · Public evidence and CPU replay

[中文图文报告](../../reports/spectroflow.md) · [中文完整结果](RESULTS.md) · [English overview](../../README.en.md) · [Methods](METHODS.md) · [Protocol](protocol.json) · [Frozen index](FROZEN.json) · [Scope](PUBLICATION_SCOPE.json)

**SF-final-20261216 · Fixed development analysis and retrospective transfer.** The main comparison gained one net peak match and removed 69 false positives against the original router. The smooth rule did better on macro F1 within all three false-positive limits. Neural deformation did not enter the released system. A simulated 25% restoration budget passed its point-estimate criterion, with an interval crossing zero. See the [29 numerical tests](tables/targets.csv).

## Five questions and their evidence

| Question | Readable summary | Full-precision data | Figure and caption |
|---|---|---|---|
| How many real and false peaks changed? | [1 · Core comparison](tables/paper_1.csv) | [Performance](tables/performance.csv) · [Paired](tables/paired.csv) · [View-level results](tables/views.csv) · [Peak identity](tables/identities.csv) | [System](figures/fig1_architecture.png) · [Caption](figures/fig1_caption.md) · [Data](figures/fig1_data.csv) |
| Does the policy handle different distortions? | [2 · Stress](tables/paper_2.csv) | [Units and categories](tables/stress.csv) · [Views](tables/stress_views.csv) · [Fold 3](tables/fold3_notes.md) | [Performance](figures/fig2_performance.png) · [Caption](figures/fig2_caption.md) · [Stress](figures/fig3_stress.png) · [Caption](figures/fig3_caption.md) |
| Can conditional refinement help the same proposal? | [3 · Fixed proposals](tables/paper_3.csv) | [Cases](results/g3/fixed_cases.csv) · [All arms](results/g3/full_summary.csv) · [Calibration](results/g3/calibration.csv) · [Seven actual recoveries](tables/recovered.csv) | [Refinement](figures/fig4_flow.png) · [Caption and sources](figures/fig4_caption.md) |
| Did the system transfer across excitation wavelengths? | [4 · Transfer](tables/paper_4.csv) | [All scores](tables/external_scores.csv) · [Paired](tables/external_paired.csv) · [Observation counts](tables/external_observations.csv) · [Wavelength pairs](tables/external_wavelength_pairs.csv) | [Transfer and restoration](figures/fig5_transfer_voi.png) · [Caption](figures/fig5_caption.md) |
| Which inputs merit restoration? | [5 · Restoration](tables/paper_5.csv) | [Policies](tables/voi.csv) · [Priorities](tables/voi_priority.csv) · [Before and after](tables/voi_outcomes.csv) | [Panel A](figures/fig5a_data.csv) · [B](figures/fig5b_data.csv) · [C](figures/fig5c_data.csv) · [D](figures/fig5d_data.csv) |

[Screened designs](tables/paper_S1.csv) · [Locked fold policies](tables/paper_S2.csv) · [Selection records](tables/selection.csv) · [Stage B](tables/stageb_selection.csv) · [Training](tables/training.csv) · [Transport](tables/transport_notes.md) · [Pretraining](pretrain/README.md) · [Native timing limitations](tables/native_timing.json)

## Run from the repository root

For a small checkout, the following commands fetch this snapshot and one earlier file containing the internal 160-specimen references. For exact long-term reproduction, use the same commit for both paths. An existing full checkout already contains both.

```sh
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/ghy001122/Work-for-SCI.git
cd Work-for-SCI
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone /evidence/spectroflow-20261216/ /evidence/rpa-former-20261212/cache/inputs2026.npz
git checkout main
```

### 1 · Standard library only

```sh
python -I -B evidence/spectroflow-20261216/review.py
```

Python 3.12 was used. Keep assertions enabled. [review.py](review.py) reads the [manifest](tables/manifest.csv), verifies sizes and SHA-256 checksums, confirms the historical external seal, pools core and stress counts, compares fixed proposals, reconstructs the all-miss denominator and both external unions, and checks all 29 primary and stretch rows against the frozen decision. [verify_voi.py](src/verify_voi.py) is also invoked. It enumerates within-species replacement patterns under sampling without replacement, checking 80 primary numerical fields against the published allocation and outcomes. The auxiliary 10%, 50% and window policies are fully rebuilt in step 3.

Expected findings include **254 retained, 38 gained, 37 lost, −69 FP, 7 of 537 recovered**. G1, G2 and G4 fail. G3 is partial. G5 passes on the primary point estimates only. No stretch goal passed.

### 2 · Independent aggregation and paired uncertainty

```sh
python -B evidence/spectroflow-20261216/src/verify.py
python -B evidence/spectroflow-20261216/src/intervals.py
```

Tested with NumPy 1.26.4, SciPy 1.13.1 and pandas 2.2.2. The first command reconciles all 18 core methods with the peak identities, scores and training inventory. The second uses the [species table](tables/species.csv), [stress species table](tables/stress_species.csv) and [external species table](tables/external_species.csv) for 18 ordinary, 14 stress and 36 external paired F1 summaries, including each self-comparison where present. It reconstructs two-sided descriptive 95% intervals with 10,000 paired species draws. Internal draws are stratified by fold. A paired species stays intact across conditions. The two external cohorts overlap.

### 3 · Re-detect peaks and replay restoration

```sh
python -B evidence/spectroflow-20261216/src/rescore.py
python -B evidence/spectroflow-20261216/src/replay_voi.py
```

Both commands read the [earlier internal cache](../rpa-former-20261212/cache/inputs2026.npz) after checking its SHA-256. No additional target data are fetched. The detector is the frozen [continuous-segment implementation](src/frozen/frozen_geometry.py). The first command rechecks all 14,400 core rows, including exact peak matches, extra peaks, RMSE and the eligible Top-1 queries. It rechecks counts and RMSE for five stress methods on 8,800 primary rows and 2,400 diagnostic rows. The other pressure-test controls remain available in the source tables.

The second re-creates predictive features from the observed IR, physical experts and final spectrum. It verifies four NumPy heads against archived priorities, then uses the published priorities to preserve ties. The clean and restored-window predictions are rescored. The program reranks each bootstrap queue and compares 330 policy summaries, 38,400 priority rows and 1,280 restoration outcomes. This checks decisions and effects given frozen outputs. It does not regenerate the window spectra from raw acquisitions.

### 4 · Fitted CPU weights

```sh
python -B evidence/spectroflow-20261216/src/replay_frozen.py
```

This step also uses PyTorch 2.5.1+cpu. It loads 30 refitted Stage A and MLP checkpoints and five selected Stage B checkpoints with `weights_only=True`, reads prediction-side arrays and locks, and compares probabilities, actions and spectra. Run without arguments for 800 ordinary views, 2,240 stress views (including diagnostics) and 394 external specimens. With `0` as an argument it checks only the first ordinary fold. The default tolerance for probability and spectral errors is 10⁻⁵, with zero action disagreements required. In the tested CPU environment the largest released spectral difference was zero across 3,434 rows. The original [research receipt](tables/weight_replay.json) covers 800 + 394 only. Stress replay was added in this public edition.

## What each row represents

- **Core.** The 160 development specimens from 88 mineral species each supply a clean observation, low-end masks at 10% and 25%, and noise at 20 and 10 dB. The IR grid is 374–4000 cm⁻¹ at 2 cm⁻¹. A 625-bin relative Raman prediction covers 180–1428 cm⁻¹. The reference and prediction are detected separately inside each valid measured segment, prominence 0.10, spacing 8 cm⁻¹ and one-to-one matching within ±8 cm⁻¹. For each species and condition, F1 = 2TP / (TP + FP + reference count), with an empty–empty score of one. The macro result weights species and conditions equally. Raw counts sum repeated views. Top-1 is restricted to 72 eligible queries across 38 species.
- **Identity.** Join core tables by `fold,row` or `i,condition`. In `identities.csv`, `nu` is the reference wavenumber. Method columns are assigned prediction wavenumbers, zero for a miss. The stable identity is `i,nu`. The same-view flag `outside` and the four-degradation flag `all_miss` have different denominators. [G3 fixed cases](results/g3/fixed_cases.csv) compare deformations of the same permissive proposal, independently of deployment.
- **Stress.** Group `i,unit,repeat` within species before averaging. Low05/15/20, Mid10/High10, SNR15 and Mask10+20 form four equally weighted categories. The last two have three noise draws. SNR26/27/28 add 480 diagnostic views excluded from the 1,760 primary views.
- **External.** Join by `observation_id,model`, keeping IDs as strings. There are 394 predictions per role and 736 references across wavelengths. The 303-species comparison excludes the two repaired specimens. Pool counts within species and wavelength, average available wavelengths within each species, then species equally. `wavelength=0` denotes the union. The [access record](tables/external_access.json) describes a retrospective association with already disclosed targets. There is no external retrieval gallery.
- **Actions.** `sealed/*.npz` uses `y` for predicted relative intensities. The earlier RPA cache uses `y` for internal reference intensities. `act` and `final_act` use `25 × parent + slot`, with slot zero denoting no edit. Parents in order are Q1, Q2, R, P, R2, G7, D and R1. `inputs/*/shared.npz` contains normalized IR and support, retrieval context, donor incidence and heights, parent spectra and widths. `a0.npz` contains legal actions and zero-transport proposal features. See [release-to-file map](tables/releases.csv).

## Provenance and limitations

These are derived study outputs and an inference snapshot. The raw SpectroGen supplements, external ZIP archives, native training libraries and all historical intermediate states are outside this release. The internal reference file is shared with the earlier public RPA snapshot. Source attribution and scope are recorded in the [data guide](../../docs/data-and-evidence.md), [SpectroGen paper](https://doi.org/10.1016/j.matt.2025.102434) and [RRUFF project](https://www.rruff.net/about/). No rights over upstream data are asserted here.

The [projection ledger](projections.csv) records original and public hashes and field names for the nine reduced input bundles and four reduced stress seals. Each retained NPY member was byte-compared with its original. All four ordinary seals and the external seal are unchanged. The SHA-256 [manifest](tables/manifest.csv) covers this directory except the manifest itself. Compare it with the same Git commit. The code under `src` includes reference implementations for the model and candidate logic. The supported read-only entry points are those above. The original private orchestration, retraining environment and manuscript are not part of this repository.

Aggregate checks and the generator replay start at distinct stages. This release allows reproduction from frozen candidate features, predictions and scored outcomes. It cannot rerun the complete data collection, retraining, original GPU timing or external target extraction. The [frozen study](FROZEN.json) remains a grouped development result and a retrospective comparison.

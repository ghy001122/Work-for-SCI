# Predicting Raman spectra of unseen mineral species from a single infrared measurement

[中文首页](README.md) · [Study report in Chinese](reports/spectroflow-id.md) · [Tables and definitions](evidence/spectroflow-id-20261221/tables/README.md) · [Offline verification](evidence/spectroflow-id-20261221/README.md) · [Study history](docs/progress.md)

**Which Raman peaks can we recover when an entire mineral species is missing from the training library?** We predict a relative Raman spectrum for the same specimen that supplied the infrared (IR) measurement. We assess how many true peaks survive, how many false peaks appear and whether a gain under noise reflects the recovery of an additional peak or another detection of a familiar one.

## Findings on 21 December 2026

The latest editor, **SpectroFlow-ID+**, met all three false-positive limits. Across 640 degraded inputs it produced 136 fewer false detections than the parent spectrum S and lost 49 true matches. Tracking the same peak through four perturbations revealed a loss of **24 distinct peaks**. Each identity is a specimen and a measured reference position. A peak found in all four views contributes one identity and three repeats.

| System | Clean F1 | Degraded F1 | Matches | False positives | Distinct peaks | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| Local SpectroGen reconstruction B_G | .0469 | .0397 | 79 | 474 | 53 | 26 |
| Parent S | .2302 | .1543 | 291 | 569 | 157 | 134 |
| Robust expert R2 | .2029 | .1579 | 299 | 603 | 145 | 154 |
| SpectroFlow-Δ | .2040 | .1577 | 293 | 535 | 142 | 151 |
| ID+ linear decision on the same menu | .2206 | .1464 | 244 | 426 | 129 | 115 |
| **SpectroFlow-ID+** | **.2206** | **.1443** | **242** | **433** | **133** | **109** |

All counts refer to the four degraded views. F1 gives species equal weight. S and R2 exceed at least one false-positive limit. Unlike B_G, the editors can consult training spectra at inference. The comparison with S measures the effect of editing. The linear model isolates the decision made on the same available alternatives. [All systems](evidence/spectroflow-id-20261221/tables/T1.csv) · [Paired intervals](evidence/spectroflow-id-20261221/tables/TS2.csv) · [Peak identities](evidence/spectroflow-id-20261221/tables/T3.csv)

**Decision.** ID+ met 13 of 46 primary requirements, 6 of 7 additional comparisons, none of 8 stretch goals and none of 4 further challenges. Neither tier passed. [PhysRoute-Former](reports/physroute-former.md) remains the earlier frozen research version. The English study draft is complete and unsubmitted. This release documents the results and analysis. [All 65 decisions](evidence/spectroflow-id-20261221/replay/all_gates.csv)

## How the study works

1. **Pair by specimen.** We match RRUFF identifiers across the IR and Raman files in the [SpectroGen supplements](https://doi.org/10.1016/j.matt.2025.102434). The archive establishes specimen identity but does not establish that the two beams sampled the same spot. The inputs cover 374–4000 cm⁻¹, the outputs 180–1428 cm⁻¹, both at 2 cm⁻¹ spacing.
2. **Hold out whole species.** Each of four outer groups contains 22 species and 40 specimens. The remaining 66 species support three rotations of 44 for fitting and 22 for validation. Each specimen contributes its measured IR, two missing-band variants and two noisy variants. These stay together. Development has repeatedly used these 88 species.
3. **Build and edit a physical prediction.** Aligned training spectra, expert predictions and consensus repairs form S. The network uses visible IR segments to weight donors, match lines and rank physically admissible alternatives. ID+ can retain S, substitute a whole spectrum, attenuate one weak component by 75% or add one of three candidate lines. It sees no query Raman, species name, evaluation gallery, degradation label or outcome from another view.
4. **Lock before scoring.** Each outer group used five training-side trials. The selected recipes were A4_NOISE, A3, A1 and A2. The four-way tie selected A1 for deployment by the specified lexical rule. Neural components use seeds 2026, 2027 and 2028. After freezing the generators, a separate model learned which simulated full IR acquisitions might help. [Selection data](evidence/spectroflow-id-20261221/tables/TS32.csv) · [Locks](evidence/spectroflow-id-20261221/locks/)
5. **Detect again on the issued spectrum.** We use prominence 0.10, spacing 8 cm⁻¹ and one-to-one matching within ±8 cm⁻¹ on contiguous reference support. Within a species and condition we pool true matches T, predicted peaks N and reference peaks H, then compute 2T/(H+N). Intervals use 10,000 paired species resamples, stratified by outer fold internally. They are descriptive, conditional on the fitted systems and unadjusted for multiple comparisons.

![Held-out species, physical prediction, editing and acquisition stages](evidence/spectroflow-id-20261221/figures/F1.svg)

## What explains the outcome?

- **A local gain under severe noise.** Δ improved SNR10 F1 over S by .04292 [.01541, .07237]. Of 24 gained matches, 19 had already appeared in another S view. Against a deterministic rule over the same initial pool the difference was .00372 [−.02261, .03512]. Removing SNR10 changed the Δ versus S average to −.00982. [Paired results](evidence/spectroflow-id-20261221/scores/paired_f1.csv) · [Noise sensitivity](evidence/spectroflow-id-20261221/scores/without_strong_noise.csv)
- **Candidate discrimination and the first decision diverged.** On 536 informative Δ lists, adding neural evidence to a physical score increased mean within-view AUC by .02961 and reduced the safe first-choice rate by .03281. A safe insertion adds a match, preserves existing matches and adds no false peak. The broader ID+ pool offered safe additions for 762 identities. The three slots retained 171 identities. Four actual additions yielded zero extra matches and three false positives. [Ranking](evidence/spectroflow-id-20261221/scores/history_common_ranking.csv) · [Funnel](evidence/spectroflow-id-20261221/tables/TS14.csv)
- **Attenuation accounts for the largest loss.** Of 184 attenuations, 128 helped, 52 harmed and four were neutral. The system accepted all 52 harmful offers. Removing suppression and refitting improved degraded F1 to .1621 but raised clean mean FP to 1.306, beyond the 1.171 limit. [Actions](evidence/spectroflow-id-20261221/tables/TS17.csv) · [Interventions](evidence/spectroflow-id-20261221/tables/TS13.csv)
- **Transfer remains unresolved.** The 303- and 305-species groups overlap and were previously opened. Both retrospective comparisons lost 61 matches versus S. The earlier 8-species panel evaluated Δ only. No independent validation of ID+ was performed on that panel. Simulated reacquisition of 25% of complete IR traces improved F1 over random by .00381 [−.00933, .01809] and increased FP by 7.25 on average. [Transfer](evidence/spectroflow-id-20261221/tables/T4.csv) · [Acquisition](evidence/spectroflow-id-20261221/tables/T5.csv)

![Distinct reference peaks and repeated matches across the four degraded inputs](evidence/spectroflow-id-20261221/figures/F3.svg)

Each matrix covers 794 measured reference peaks. Its top row beyond the origin shows acquired identities. Its first column below the origin shows complete losses. [Figure data](evidence/spectroflow-id-20261221/figures/F3.csv)

## Verify the findings

From the repository root, run the following with Python 3.10 or newer.

```bash
python -m pip install -r evidence/spectroflow-id-20261221/requirements.txt
python -B evidence/spectroflow-id-20261221/verify.py
```

The [portable snapshot](evidence/spectroflow-id-20261221/README.md) includes six scoring ledgers and independent control records from [the preceding commit](https://github.com/ghy001122/Work-for-SCI/tree/abdaf1400abf6fcad22f5a0b6ee2b8534e559a3f). It checks 55 metrics, 65 decisions, the selected recipes, peak identities and action counts. It requires neither a GPU nor access to the original spectra. Retraining and redetection from full spectral arrays require additional assets. [Source map](evidence/spectroflow-id-20261221/README.md) · [SHA-256 manifest](evidence/spectroflow-id-20261221/manifest.csv)

## Earlier research

The project moved from [SpectroGen reconstruction](reports/spectrogen-v32.md) and [the first external comparison](reports/table4-external.md) to [registration](reports/logphymoe-sprint.md), [whole-spectrum routing](reports/physroute-former.md), [local peak repair](reports/spectroflow-repair.md) and [the Ω and Δ studies](evidence/spectroflow-omega-delta-20261218/README.md). The earlier [Δ draft](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) and [post-lock analysis](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) retain their original scope. Use within-study comparisons when scoring or calibration changed across versions.

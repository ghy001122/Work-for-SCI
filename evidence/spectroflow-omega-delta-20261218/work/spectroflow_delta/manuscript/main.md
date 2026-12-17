# Why better ranking can recover fewer distinct Raman peaks from mineral infrared spectra

## Abstract

A neural editor for infrared-to-Raman prediction must decide which line to add and which existing detection to put at risk. We tested both decisions using a smooth physical predictor, a constrained neural editor and two controls with matched candidate information. In a species-grouped development study, the neural score improved within-spectrum pairwise discrimination by +0.029612 yet changed the safe first-choice rate by -0.032813 on the same 536 informative degraded views. The editor gained 42 matches and lost 40 across 640 degraded views. The change in distinct specimen–peak identities was -15, while repeated matches increased by 17. Species-macro peak F1 changed by +0.003361 [-0.012136, +0.018164] under degradation and -0.026123 [-0.062727, +0.007223] on clean spectra. Under severe noise the change was +0.042916 [+0.016059, +0.072838]. A separate prediction-first test on 8 additional species from the same archive yielded a difference of -0.019444. The results isolate a failure of first-choice selection and show why a small gain in pooled hits cannot establish broader coverage of mineral Raman features.

**Keywords**  infrared spectroscopy · Raman spectra · mineral identification · species holdout · peak matching · constrained decision making

## 1. Introduction

An IR spectrum can narrow the range of plausible Raman lines without uniquely specifying their positions or relative heights. IR activity depends on changes in dipole moment, whereas Raman activity depends on changes in polarizability. Calculations based on atomic structure and response tensors supply information unavailable in an IR-only query [3, 4]. A line at a similar wavenumber in the two modalities therefore supplies a hypothesis that must be tested against paired measurements.

SpectroGen studied cross-modal prediction in mineral characterization [1]. Related studies use serum spectra or near-infrared measurements for Raman generation [5, 6], multimodal retrieval [7] and molecular graphs for prediction [8]. Our question concerns the decision to modify a measured-donor prediction when the query mineral species is excluded from fitting. This comparison keeps the observation, candidate library, detector and matching tolerance fixed. Different collection and query designs preclude a numerical ranking across those studies.

We asked three questions. Does a learned score improve the first admissible line that an editor can emit? Which pre-existing matches are lost in paying for the added detections? Does a gain survive a change in mineral species and excitation wavelength? We distinguish identification of possible lines from release of a spectrum, and an extra match under another perturbation from recovery of a previously uncovered reference identity.

## 2. Materials and methods

### 2.1. Specimens and isolation

The paired development records originated from the SpectroGen supplementary data [1] and the RRUFF archive [2]. At nominal 514 nm excitation, 160 specimens representing 88 species supplied 794 reference detections. The input and output grids covered 374–4000 and 180–1428 cm⁻¹ respectively in steps of 2 cm⁻¹. Frozen preprocessing retained contiguous support, scaled spectra individually and supplied an explicit IR validity mask. Each specimen contributed one clean view, two low-frequency gaps (Mask10 and Mask25) and Gaussian noise at 20 and 10 dB (SNR20 and SNR10). Noise levels denote simulations.

Each of four groups contained 22 species and 40 specimens. All views of a specimen stayed together. For each outer group, three inner groups supplied 66 training species. Rotating the inner validation group produced scores from a network fitted on 44 species. Within those 44, each half supplied a donor library for the other half. Refitting on 66 used the three 44-to-22 cross-fits. The deployment model used four 66-to-22 cross-fits covering all 88 development species. We used nested selection [12] on the training side. Earlier studies had examined the development and stress species. Their scores therefore measure development performance.

We excluded species names, specimen identifiers, condition and fold labels, query Raman values and query Raman masks from forward features. The training and scoring functions had separate access to supervision. The selection records, predictions, calibration and reacquisition priorities were sealed before scoring. The two archival external panels had been scored in earlier work. A separate same-archive test used previously unscored targets after a single recorded opening, with no external calibration. Its IR records had been inventoried but excluded from fitting.

### 2.2. Candidate construction and physical constraints

The aligned donor expert D and its retrieval and amplitude variants R1 and R2 generated a common basis. The frozen parent S mixes a rule-based route, an agreement-based repair and R2 using observed quality and donor distance. W uses a hard route and can add a weak consensus line. B and B_G are local SpectroGen reconstructions with historical readouts. Their comparison measures the whole pipeline. We retained the earlier neural editor Omega without retraining. The [parent protocol](../../spectroflow_omega/manuscript/main.md) documents its frozen operators and the low-pass background for reduced libraries.

We preserved up to 24 aligned donor families. A complementary library ranked distinct training species by a weighted sum of correlations on visible IR support. We combined Gaussian-smoothed, broad band-pass and fine band-pass responses with weights 0.32, 0.53 and 0.15. The 12 highest-ranked species contributed lines weighted by a softmax with inverse temperature 16. Peaks of their smoothed Raman density supplied extra candidates. A view held at most 48 tokens including existing detections. These operations use empirical support and line shape. They do not infer polarizability or enforce crystal selection rules.

At each candidate, the training library supplies presence within 8 cm⁻¹, observed absence, or missing support. For two line neighborhoods, we computed the log odds ratio of co-occurrence with a half-count in every cell, multiplied by m/(m+10) for m jointly observed species. We disabled edges at separations of 16 cm⁻¹ or less. Positive and negative messages were normalized separately. A two-layer convolution processed the local IR and a smooth residual in a 17-point window. Incomplete windows contributed a zero patch and a validity indicator. A feedforward branch encoded prominence, expert support, donor disagreement and input quality. Attention used the signed edges as a bias. The network compared each message with the attention-weighted context to estimate retention, residual peak presence, wider reach and displacement.

The renderer mixed a Lorentzian and a Gaussian in proportions 0.4 and 0.6, applied a cosine taper and scaled to one of two admissible relative heights (0.12 and 0.18). The first legal height was used. A new nonnegative component had to preserve the previous detection coordinates and yield exactly one additional full-axis detection within 8 cm⁻¹ of its proposed center. Displacements were bounded to ±8 cm⁻¹. The three-seed mean displacement was divided by one plus the between-seed standard deviation divided by three. An invalid shift reverted to its template. Suppression lowered one connected lobe with prominence below 0.25 to a residual prominence of 0.086. An isolated suppression could never empty the spectrum.

### 2.3. Supervision and release

Existing detections received one-to-one assignment labels. The positive labels for additions were unmatched reference peaks within 8 cm⁻¹ of the trial detection. A second head estimated reach within 14 cm⁻¹ of the center. We used Huber regression when the center had exactly one unmatched target within 8 cm⁻¹. The training loss summed retention cross-entropy, 1.6 times insertion cross-entropy, 0.20 times reach loss, 0.16 times scaled regression loss, listwise cross-entropy and a probability consistency term under small feature perturbations. Species weights were inverse to frequency. The listwise term gives credit to all positive proposals. The emitted spectrum depends disproportionately on the highest-ranked proposal.

Three recipes used widths 24, 40 and 48, AdamW learning rates 0.003, 0.002 and 0.0017, and 36, 52 and 60 full-batch updates. Listwise weights were 0.07, 0.25 and 0.35. Perturbation weights were 0, 0.30 and 0.60. All used seeds 2026–2028. We combined the mean predicted insertion probability and wider reach in proportions 0.88 and 0.12. The neural contribution to the final score was 0.75, 0.55 or 0.85 by recipe. The remainder was a fixed score of donor density, training frequency, expert support and prominence. This mixed score is a decision variable with no assumed probability calibration [13].

Each view offered up to five actions. These retained S, attenuated one old peak, added one line, exchanged an old peak for a new line, or added two separated lines. Let p and q denote the two leading admissible scores, r the weakest suppressible score and a, b, s the insertion, suppression and exchange prices. Utilities were 0, b−r, p−a, p−r−s and p+q−2a−0.04, respectively. We adjusted a by −0.026 for empty parents, +0.045 at two or more peaks and another +0.025 at three or more. Invalid actions were masked. Alternative-specific utilities [9] and direct optimization of an F measure [10] motivated this construction.

For a species and condition with R reference peaks, the dynamic program propagated the probability of each total predicted count n and the probability-weighted true matches t(n). The expected F1 was the sum of 2t(n)/(R+n), with the probability of an empty prediction added when R was zero. This calculation is exact for independent categorical draws from fixed menus. We differentiated the expectation with respect to the decision parameters. Peak rendering and assignment remained discrete. Projected dual updates [11] addressed three false-positive (FP) constraints. The clean and degraded species-macro ceilings were 1.171 and 0.960 per view. The degraded pooled ceiling was 550 per 640 views, scaled to inner sample size.

The hard policy competed at 126 fixed price vectors and one optimized vector per recipe. We minimized positive relative cap excess before maximizing 0.30 clean F1 + 0.50 degraded F1 + 0.10 Mask25 F1 + 0.10 SNR10 F1. Ties used degraded hits then prescribed order. Rule used the deterministic score on the same pool. Simple was an affine chooser fitted to the same realized five choices as the selected neural recipe. It evaluated 127 offsets including a duplicate zero offset. Readout counts per recipe were matched. Total training effort and realized false-peak expenditure differed. NoShift replayed the chosen actions at unshifted centers.

### 2.4. Measurements and decision diagnostics

We detected peaks on continuous Raman support with prominence 0.10 and minimum separation of four grid cells. One-to-one assignment maximized the number of pairs within ±8 cm⁻¹ and then minimized distance. We pooled counts within species and condition, scored 2TP/(2TP+FP+FN) with two empty sets scoring one, and equally weighted species and conditions. We also measured supported root mean squared error (RMSE), recall, false detections and cosine retrieval against the prespecified held-out gallery. Clean retrieval used 72 queries from 38 species having another gallery specimen. No independent external gallery was available.

A safe template added a match, preserved existing matches and did not increase false detections. We evaluated each admissible template individually after release. In a separate diagnostic we crossed the frozen proposal pipelines and the two inner-selected price vectors. Further interventions swapped jointly supported local IR windows between different species of the same fold and condition, or zeroed signed graph edges. They retained the parent, physical candidates, weights and prices. A fixed specimen permutation was shared across views. These post-release interventions test sensitivity and cannot be selected for deployment.

We used 10,000 paired bootstrap resamples of species, stratified by fold internally. Intervals are descriptive 95% percentile intervals conditional on the fitted models, with no multiplicity adjustment. Stress evaluation averaged four classes equally, covering low-end masks, displaced masks, noise, and combined mask and noise. External scoring pooled counts per species and wavelength, then averaged available wavelengths within each species. The primary contrast on new species was the paired macro F1 difference against S, with an exact two-sided sign-flip test under sign exchangeability.

For localization uncertainty [14, 15], empirical intervals conditioned on a proposal–reference association within 24 cm⁻¹. A separate fixed-policy split used 44 fitting, 22 calibration and 22 test species per rotation. Matched-only maxima and joint maxima treating missing references as infinite were kept separate. We also simulated access to a clean IR observation at fixed budgets [16]. Three seeded tree ensembles modeled transitions between detection outcomes and estimated the change in false-peak count from the restored count, support correction, current detections and predicted change in true matches. The scoring denominator included every unselected view. Random allocation and ties used exact finite-population expectations.

![Candidate generation, constrained editing and the observed score profile. Physical features require only the query IR and the permitted training library.](../figures/Fig1_method.png)

**Figure 1.** Candidate generation, constrained editing and the observed score profile. Physical features require only the query IR and the permitted training library. [Vector PDF](../figures/Fig1_method.pdf) · [SVG](../figures/Fig1_method.svg)

## 3. Results

### 3.1. Constrained prediction

**Table 1.** Clean and degraded performance. The final column marks joint compliance with the three ceilings. Recall, RMSE and the final count columns refer to degraded views. [Source](../tables/core.csv) · [Paired contrasts](../tables/core_paired.csv)

| Model | Clean F1 | Top-1 | Clean FP/view | Degraded F1 | Recall | RMSE | FP/view | TP | FP | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 0.045491 | 0.052632 | 1.017992 | 0.033580 | 0.023525 | 0.133106 | 0.755824 | 60 | 464 | 1 |
| B_G | 0.046852 | 0.052632 | 1.163068 | 0.039671 | 0.027811 | 0.134277 | 0.786316 | 79 | 474 | 1 |
| D | 0.221304 | 0.469298 | 1.046402 | 0.091879 | 0.089550 | 0.144696 | 1.485275 | 214 | 919 | 0 |
| R1 | 0.219081 | 0.456140 | 1.107765 | 0.153967 | 0.123907 | 0.128079 | 1.021402 | 304 | 633 | 0 |
| R2 | 0.202879 | 0.429825 | 1.008333 | 0.157903 | 0.125959 | 0.127981 | 1.009896 | 299 | 603 | 0 |
| Repair | 0.230152 | 0.482456 | 1.306250 | 0.153926 | 0.124702 | 0.127978 | 0.920455 | 291 | 575 | 0 |
| S | 0.230152 | 0.482456 | 1.306250 | 0.154303 | 0.124702 | 0.127958 | 0.912642 | 291 | 569 | 0 |
| W | 0.230839 | 0.482456 | 1.331250 | 0.155194 | 0.126833 | 0.128067 | 0.995549 | 304 | 629 | 0 |
| Omega | 0.223947 | 0.469298 | 1.177841 | 0.151021 | 0.120937 | 0.128015 | 0.884943 | 280 | 550 | 0 |
| Rule | 0.211591 | 0.429825 | 1.070076 | 0.153188 | 0.122031 | 0.127686 | 0.766288 | 285 | 484 | 1 |
| Simple | 0.215799 | 0.456140 | 1.039962 | 0.140576 | 0.110933 | 0.128023 | 0.736458 | 234 | 450 | 1 |
| NoShift | 0.203341 | 0.403509 | 1.145644 | 0.159180 | 0.131505 | 0.127632 | 0.849574 | 295 | 533 | 1 |
| Delta | 0.204029 | 0.403509 | 1.141856 | 0.157664 | 0.130183 | 0.127637 | 0.851326 | 293 | 535 | 1 |

The four inner selections chose recipes 2, 2, 2, 3 in fold order. Deployment selected recipe 2 with the optimized price vector. All locked choices were reproduced from the [inner records](../tables/selection_feasibility.csv). Delta met all three caps. Its degraded F1 difference was +0.002470 [-0.013074, +0.017420] against W, +0.006643 [-0.009418, +0.022184] against Omega and +0.004476 [-0.008117, +0.018677] against Rule. Against the same-menu affine chooser the contrast was +0.017089 [+0.000972, +0.032166]. Delta spent 535 false detections, compared with 450 for Simple and 484 for Rule. The comparison with Simple therefore includes differences in action frequency.

Relative to S, 24 species improved, 21 declined and 43 tied under degradation. The change in RMSE was -0.000321 [-0.000483, -0.000174]. The change in clean retrieval was -0.078947. In a fold omission analysis, removing fold 1 changed the degraded F1 advantage to -0.000054. The sign of the overall gain depended on the species composition.

![Paired differences by model and operating condition. Intervals retain the species clusters within each development fold.](../figures/Fig2_paired.png)

**Figure 2.** Paired differences by model and operating condition. Intervals retain the species clusters within each development fold. [Vector PDF](../figures/Fig2_paired.pdf) · [SVG](../figures/Fig2_paired.svg)

### 3.2. Stress and peak recovery

**Table 2.** Stress performance across 1760 observations. The first two columns use two different weighting schemes. Empty and false-only rates include every view. [Source](../tables/stress.csv) · [Individual stress units](../tables/stress_paired.csv)

| Model | Four classes | Seven units | Recall | Empty | False only | RMSE | TP | FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 0.031073 | 0.027989 | 0.021643 | 0.501089 | 0.408807 | 0.130762 | 138 | 1096 |
| B_G | 0.033244 | 0.030423 | 0.022978 | 0.478172 | 0.419366 | 0.130786 | 175 | 1173 |
| S | 0.174610 | 0.178343 | 0.138731 | 0.142811 | 0.468474 | 0.126779 | 904 | 1659 |
| W | 0.179270 | 0.181576 | 0.144866 | 0.114386 | 0.481589 | 0.127168 | 940 | 1845 |
| R1 | 0.175320 | 0.178330 | 0.140188 | 0.091351 | 0.511987 | 0.127106 | 926 | 1834 |
| R2 | 0.181649 | 0.179937 | 0.143736 | 0.105074 | 0.486166 | 0.127173 | 912 | 1752 |
| Repair | 0.177120 | 0.181117 | 0.141216 | 0.135377 | 0.471173 | 0.126772 | 911 | 1689 |
| Omega | 0.166221 | 0.168104 | 0.131479 | 0.132110 | 0.490570 | 0.127204 | 868 | 1641 |
| Rule | 0.162060 | 0.165935 | 0.122980 | 0.118679 | 0.499384 | 0.126647 | 843 | 1420 |
| Simple | 0.163259 | 0.166480 | 0.126047 | 0.142811 | 0.488502 | 0.126829 | 754 | 1303 |
| NoShift | 0.172693 | 0.173773 | 0.136338 | 0.112318 | 0.490720 | 0.126557 | 888 | 1512 |
| Delta | 0.172144 | 0.173893 | 0.135644 | 0.112318 | 0.492235 | 0.126568 | 885 | 1514 |

The F1 difference against R2, the strongest single expert, was -0.009505. Delta produced fewer false peaks, yet more views with detections and no true match. The noise-only development advantage did not extend to the full stress panel.

**Table 3.** Changes against S. Gains and losses count reference matches in each view. The final row gives equal weight to the four degraded conditions. [Source](../tables/core.csv) · [Per-species results](../tables/degraded_species.csv) · [Peak provenance](../scores/peak_paths.csv)

| View | S F1 | Delta F1 | Difference [95% interval] | Gain | Loss | FP difference | Edited |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 0.230152 | 0.204029 | -0.026123 [-0.062727, +0.007223] | 8 | 27 | -20 | 88 |
| mask10 | 0.202934 | 0.189669 | -0.013265 [-0.045425, +0.013377] | 4 | 11 | -16 | 72 |
| mask25 | 0.136748 | 0.139552 | +0.002804 [-0.008143, +0.013115] | 7 | 4 | -7 | 57 |
| snr20 | 0.202206 | 0.183195 | -0.019011 [-0.044335, +0.005754] | 7 | 18 | +0 | 75 |
| snr10 | 0.075324 | 0.118239 | +0.042916 [+0.016059, +0.072838] | 24 | 7 | -11 | 77 |
| degraded | 0.154303 | 0.157664 | +0.003361 [-0.012136, +0.018164] | 42 | 40 | -34 | 281 |

The SNR10 contrast was positive in all four folds (+0.043509, +0.070631, +0.034269, +0.023253). Against Rule it was +0.003724 [-0.022797, +0.036023], and against R2 it was -0.010114 [-0.039565, +0.018656]. Clean F1 fell in every fold. Siderite gained 2 matches and lost 0. Fluorapatite lost 5 and gained 0. We report these examples to illustrate the distribution of outcomes.

The editor exposed 19914 unshifted proposals. At least one safe choice existed in 536 degraded views, compared with 492 in the earlier pool using the same template definition. The first template was safe in 128 views and its refined version in 125. The released actions made a safe gain in 39. These counts can overlap without forming a nested sequence because release can move, suppress or combine lines.

On the [same informative views](../tables/common_ranking.csv), the mixed score improved mean within-view ROC AUC from 0.616206 to 0.645819. The safe first-choice rate fell from 0.263163 to 0.230350. Both methods succeeded on 107 first choices. Only the neural score succeeded on 21, and only the fixed rule on 36. Among 78 clean parent peaks selected for removal, 27 had a true match. Their mean retention score was 0.112554, against an observed matched fraction of 0.346154. Under degradation the corresponding values were 0.119766 and 0.196078.

The raw FP count alone obscured the failure to improve precision where it mattered for macro F1. Across 352 degraded species–condition cells, 179 had zero true matches for both methods. The FP change in those cells was -26. Every cell contained at least one reference, so removing false detections in these cells made no difference to F1. We substituted the two observed TP and FP counts one at a time in each cell, averaged over the two substitution orders and then averaged cells. The [algebraic contributions](../tables/count_decomposition.csv) were +0.004843 from TP and -0.001482 from FP. This decomposition describes the metric and carries no causal interpretation.

A [factorial replay](../tables/exchange_effects.csv) decomposed Delta minus Rule into a mean proposal effect of -0.014429 and a mean price effect of +0.018904. The proposal intervention includes ordering, suppression and displacement. Applying the Delta prices to Rule yielded F1 0.175531 at 677 false detections, beyond the permitted budget. Swapping local IR changed 163 degraded spectra. The released-minus-swapped F1 difference was -0.002584. Zeroing signed edges changed 189 spectra with a difference of -0.001264. These are [frozen-input sensitivity tests](../tables/interventions.csv).

Distinct peak coverage fell from 157 to 142 of 794 specimen–coordinate identities. The signed change was -15 [-31, 0]. Repeat hits increased by 17 [1, 34]. Of the 537 historical expert misses, Delta reached 13. Among the 541 current three-expert misses, Delta and Rule each recovered 7, with 3 shared. All new Delta recoveries in this latter set originated in the aligned donor families. The [source ledger](../scores/donor_paths.csv) records each contributing specimen.

![Peak-level recovery and changes after bounded displacement. Repeated views of one reference identity can move the raw hit count in either direction.](../figures/Fig3_recovery.png)

**Figure 3.** Peak-level recovery and changes after bounded displacement. Repeated views of one reference identity can move the raw hit count in either direction. [Vector PDF](../figures/Fig3_recovery.pdf) · [SVG](../figures/Fig3_recovery.svg)

### 3.3. Position estimates and missing peaks

For 193 first proposals with one unmatched reference within 16 cm⁻¹, displacement changed mean absolute error by +0.238270 cm⁻¹. Replacing the unshifted first line across views changed true matches by -3. In the released action comparison, 2 identities favored displacement and 4 favored the template. [Localization audit](../tables/shift.csv) · [Fixed-action comparison](../tables/g3_swap.csv)

The empirical matched-peak coverage at nominal 80% and 90% was 0.867238 and 0.937901 on 467 associated degraded references. Counting all reference opportunities reduced detected coverage to 0.127519 and 0.137909. The separate species-split analysis covered 0.957746 and 1.000000 of 71 species with usable matches. Both joint calibrations required an infinite radius. A finite unconditional location guarantee was unavailable. [Calibration tables](../tables/uq.csv)

### 3.4. Excitation transfer and additional species

**Table 4.** Direct prediction on overlapping retrospective cohorts and the distinct test. The larger cohort includes two previously repaired inputs. Rates weight species equally. Gains, losses and FP differences use S as reference. [Archive](../tables/external.csv) · [Additional species](../independent/summary.csv)

| Cohort | nm | Species | Specimens | Spectra | S F1 | Delta F1 | RMSE | Gain | Loss | FP difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 303 | 532 | 293 | 379 | 379 | 0.122723 | 0.123065 | 0.140286 | 10 | 19 | -20 |
| 303 | 780 | 202 | 245 | 245 | 0.101555 | 0.101193 | 0.149416 | 6 | 11 | -14 |
| 303 | 785 | 92 | 110 | 110 | 0.119346 | 0.111736 | 0.135554 | 0 | 5 | -5 |
| 303 | union | 303 | 392 | 734 | 0.115610 | 0.114309 | 0.143856 | 16 | 35 | -39 |
| 305 | 532 | 295 | 381 | 381 | 0.125451 | 0.125790 | 0.140112 | 10 | 19 | -20 |
| 305 | 780 | 202 | 245 | 245 | 0.101555 | 0.101193 | 0.149416 | 6 | 11 | -14 |
| 305 | 785 | 92 | 110 | 110 | 0.119346 | 0.111736 | 0.135554 | 0 | 5 | -5 |
| 305 | union | 305 | 394 | 736 | 0.118295 | 0.117002 | 0.143664 | 16 | 35 | -39 |
| New | pooled | 8 | 9 | 9 | 0.160029 | 0.140584 | 0.187717 | 0 | 1 | -1 |

Delta changed 113 predictions in the common cohort. Its F1 difference was -0.001301 and the sensitivity estimate was -0.001293. On common spectral support, applying the same prediction at 780 versus 532 nm gave a paired change of -0.020541 in 238 specimens. The corresponding change at 785 nm was +0.002590 in 104. The pairs differ between wavelength comparisons. These [within-specimen estimates](../tables/paired_wave.csv) do not isolate an excitation effect from measurement quality.

All 9 extra observations were evaluable. They covered nominal excitations of 514, 515, 632 and 633 nm. The primary estimate was -0.019444 [-0.083333, +0.025000], with 1 improvement, 6 ties and 1 decline. The exact two-sided sign-flip probability was 1.000. Suppression lost a match on Plumbophyllite and removed a false detection on Marsaalamite-(Y). [Locked test and both cases](../independent/RESULTS.md)

![Direct transfer and paired excitation comparisons. The sensitivity set contains the common cohort. The separate test is reported in Table 4.](../figures/Fig4_transfer.png)

**Figure 4.** Direct transfer and paired excitation comparisons. The sensitivity set contains the common cohort. The separate test is reported in Table 4. [Vector PDF](../figures/Fig4_transfer.pdf) · [SVG](../figures/Fig4_transfer.svg)

### 3.5. Value of restoring the IR input

**Table 5.** Simulated restoration of the complete IR observation. Differences refer to random selection at the same budget, with expectations over ties and random allocation. [Source](../tables/voi.csv) · [Cost decomposition](../tables/voi_note.md)

| Budget | Priority | Random | Distance | Few peaks | ΔF1 [95% interval] | ΔTP | ΔFP [95% interval] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | 0.165077 | 0.162522 | 0.163734 | 0.167788 | +0.002555 [-0.006806, +0.012920] | +2.10 | +10.50 [-6.78, +28.88] |
| 25% | 0.166720 | 0.169709 | 0.169520 | 0.177479 | -0.002989 [-0.013207, +0.008512] | -10.75 | +29.75 [+5.25, +53.36] |
| 50% | 0.174870 | 0.181434 | 0.180288 | 0.191677 | -0.006563 [-0.016806, +0.003540] | -18.50 | +19.50 [-9.59, +50.00] |

At 25% the training proxy forecast -52.67 additional false detections relative to random allocation. The fitted outer models forecast -4.82 and realized +29.75. The corresponding outer prediction for true matches was +30.15 against -10.75 observed. Previous trajectories, training library size and the population all differed across stages. This simulation cannot quantify laboratory cost or real remeasurement variability.

![Budget curves and transitions from the degraded to the original input. The denominator includes unselected specimens.](../figures/Fig5_voi.png)

**Figure 5.** Budget curves and transitions from the degraded to the original input. The denominator includes unselected specimens. [Vector PDF](../figures/Fig5_voi.pdf) · [SVG](../figures/Fig5_voi.svg)

## 4. Discussion

The most informative disagreement arose within individual spectra. A score can correctly order many weak negative candidates below a plausible positive and still place one misleading candidate first. The listwise loss rewards all nearby positives, whereas a physical edit succeeds only after re-detection and assignment. The difference persisted when both ranking measures used exactly the same views. Training frequency, IR neighborhood agreement and expert support can therefore produce useful ordering without resolving the last choice among competing lines.

A second failure arose when paying for insertions by suppressing existing detections. On clean inputs, a weak lobe was often the only matched feature of a difficult spectrum. A low decision score provided limited protection. The combination of small improvements in the waveform error, lower clean retrieval and fewer distinct reference identities shows why the evaluation must include both gained and lost matches. Candidate expansion contributed only 2 degraded gains directly through the added unwarped branch. Shared features can still affect which original family wins.

The severe-noise result warrants a narrower interpretation. Under high noise, S frequently returned little usable structure. A conservative edit could then recover a supported line at limited risk to previous matches. The gap against a rule using the same candidates was much smaller than the gap against S. The crossed-price comparison and input interventions provide no consistent evidence of an independent advantage for the learned proposal machinery. They are post-release diagnostics and involve changes in the distribution of evidence supplied to a fixed predictor.

The development species had influenced previous studies. The transfer panels come from a common archive and share measurement conventions. The additional cohort excludes known prior species contacts but includes related minerals and very few informative contrasts. Its interval is wide. The evidence supports neither equivalence nor a reliable benefit on new species. Conditional localization accuracy also omits undetected references. Any practical use would require direct Raman confirmation.

## 5. Conclusion

The constrained editor improved strong-noise recovery relative to its parent and satisfied the false-peak limits. It failed to preserve clean identification and distinct reference coverage. Peak-level decisions should be evaluated through the first emitted proposal, the cost of deleting previous matches and the identities recovered across perturbations. The current evidence does not support replacing the frozen method.

## Data and code availability

The [reproduction guide](../evidence/README.md) links local inputs, frozen selections, training logs, the [source index](../evidence/claims.csv) and the [endpoint reconstruction](../tables/replay46.csv). The paired specimens derive from the collections in [1, 2]. This manuscript is a local research draft. Author, funding and repository declarations remain with the investigators.

## References

1. Zhu and Tadesse (2026). [SpectroGen: A physically informed generative artificial intelligence for accelerated cross-modality spectroscopic materials characterization](https://doi.org/10.1016/j.matt.2025.102434). *Matter*, 9, 102434.
2. Lafuente et al. (2016). [The power of databases: The RRUFF project](https://doi.org/10.1515/9783110417104-003). *Highlights in Mineralogical Crystallography*, 1–30.
3. Bagheri and Komsa (2023). [High-throughput computation of Raman spectra from first principles](https://doi.org/10.1038/s41597-023-01988-5). *Scientific Data*, 10, 80.
4. Xu et al. (2024). [Tensorial Properties via the Neuroevolution Potential Framework: Fast Simulation of Infrared and Raman Spectra](https://doi.org/10.1021/acs.jctc.3c01343). *Journal of Chemical Theory and Computation*, 20, 3273–3284.
5. Chang et al. (2027). [PI-AttnGAN: Physics-informed attention generative modeling for cross-modal FT-IR-to-Raman serum spectral reconstruction](https://doi.org/10.1016/j.saa.2026.128744). *Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy*, 365, 128744. Available online 7 September 2026.
6. Yang et al. (2026). [GAN-driven NIR-to-Raman spectral generation and multispectral fusion for geographical origin traceability of goji berry](https://doi.org/10.1016/j.measurement.2026.122815). *Measurement*, 290, 122815.
7. Rocabert-Oriols et al. (2025). [Multi-modal contrastive learning for chemical structure elucidation with VibraCLIP](https://doi.org/10.1039/D5DD00269A). *Digital Discovery*, 4, 3818–3827.
8. Sorrentino et al. (2026). [Mol2Raman: a graph neural network model for predicting Raman spectra from SMILES representations](https://doi.org/10.1039/D5DD00210A). *Digital Discovery*, 5, 161–176.
9. Wang et al. (2020). [Deep neural networks for choice analysis: Architecture design with alternative-specific utility functions](https://doi.org/10.1016/j.trc.2020.01.012). *Transportation Research Part C: Emerging Technologies*, 112, 234–251.
10. Waegeman et al. (2014). [On the Bayes-Optimality of F-Measure Maximizers](https://www.jmlr.org/papers/v15/waegeman14a.html). *Journal of Machine Learning Research*, 15, 3513–3568.
11. Cotter et al. (2019). [Two-Player Games for Efficient Non-Convex Constrained Optimization](https://proceedings.mlr.press/v98/cotter19a.html). *Proceedings of the 30th International Conference on Algorithmic Learning Theory*, 98, 300–332.
12. Varma and Simon (2006). [Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91). *BMC Bioinformatics*, 7, 91.
13. Guo et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *Proceedings of the 34th International Conference on Machine Learning*, 70, 1321–1330.
14. Lei et al. (2018). [Distribution-Free Predictive Inference for Regression](https://doi.org/10.1080/01621459.2017.1307116). *Journal of the American Statistical Association*, 113, 1094–1111.
15. Lee et al. (2026). [Distribution-free inference with hierarchical data](https://doi.org/10.1145/3786352). *ACM Journal of Data Science*.
16. Valancius et al. (2024). [Acquisition Conditioned Oracle for Nongreedy Active Feature Acquisition](https://proceedings.mlr.press/v235/valancius24a.html). *Proceedings of the 41st International Conference on Machine Learning*, 235, 48957–48975.

# From plausible lines to recovered peaks in infrared-to-Raman prediction for unseen mineral species

## Abstract

A mineral spectrum generator can offer a plausible Raman line at the correct frequency and still discard it when deciding which spectrum to return. We measured that gap under a false-peak budget. SpectroFlow-Ω uses observable infrared evidence and a training-library co-occurrence graph to propose whole-spectrum replacements and nonnegative local edits. A neural decision model learns from the exact expected species-level peak F1 of a finite menu. In a grouped development study of 88 species and 160 specimens, a retrospective search found a safe local addition in 517 of 640 degraded views. The model released 11 additions, of which 2 produced a safe gain. Relative to a smooth physical parent, the complete system gained 4 matches, lost 15 and reduced false detections from 569 to 550. Degraded macro F1 was 0.151021 versus 0.154303 (paired difference -0.003282, 95% interval [-0.007648, +0.000880]). Clean macro F1 was 0.223947 versus 0.230152. In a previously examined external cohort of 303 species, edits changed 373 predictions and yielded 0 additional matches. At a quarter-budget simulated IR reacquisition, priority ranking increased false detections by 54.5 relative to random allocation. The main obstacle was deciding which reference matches an edit would preserve. The data support evaluating this decision separately from candidate availability, center accuracy and waveform error.

**Keywords** · infrared spectroscopy · Raman scattering · mineral spectra · peak assignment · constrained learning · selective measurement

## 1. Introduction

A missing line and a spurious line have different consequences when a synthetic Raman spectrum guides mineral identification. Missing a discriminating feature can leave related minerals indistinguishable. A plausible extra peak may suggest an unsupported identification. A smooth prediction may score well under a pointwise error and still make either mistake. We therefore ask whether a neural editor can improve the set of recovered reference peaks while limiting the number of false detections.

SpectroGen studied prediction across vibrational and diffraction modalities, including minerals [1]. Other work has used paired serum spectra and near-infrared measurements of agricultural samples for cross-modal generation [5, 6]. Contrastive identification and molecular-string prediction address related tasks with different information at inference [7, 8]. Our query contains a measured IR spectrum and its support. We withhold every specimen of the query species from its fitting library. A numerical ranking across these studies would confound differences in material, available inputs and readout.

Both measurements depend on vibrational modes. Their intensities depend on different response derivatives, involving dipole moment for IR and polarizability for Raman scattering [4, 3]. A Raman feature may have little local IR evidence. This makes an IR peak list an unreliable template and leaves open a narrower opportunity. A training mineral may supply a candidate frequency, other modes may support it, and observable IR quality may indicate when to trust the transfer.

We separate four questions. Does specialized scoring allow useful local additions to survive competition with whole spectra? Do normalized donor statistics remain informative as libraries grow? When does continuous displacement actually change a discrete match? Can a model distinguish failures that improve after a new measurement from successful predictions that would deteriorate? We trace these questions from candidate families through the final spectra and through a simulated decision to reacquire an input.

## 2. Materials and methods

### 2.1. Observations and partitioning

The development pairs came from the SpectroGen supplementary collection [1], whose measurements originate from RRUFF [2]. The development panel contained 794 reference peaks under nominal 514 nm excitation. The archived angular setting alone cannot resolve crystal orientation. The IR grid contained 1,814 points from 374 to 4,000 cm⁻¹ and the Raman grid 625 points from 180 to 1,428 cm⁻¹, both at 2 cm⁻¹ spacing. We retained contiguous measurement support, interpolated within it, and used relative, individually scaled intensities. Masked bins carried an explicit indicator. Each specimen supplied its original IR, low-end gaps covering 10% and 25% of the nominal IR span (Mask10 and Mask25), and simulated Gaussian noise at 20 and 10 dB (SNR20 and SNR10). All variants stayed together.

Four disjoint groups each contained 22 species and 40 specimens. Each held-out group was predicted from the remaining 66 species. We applied nested selection [12] within the latter. For a set of groups T and one group q in T, the physical library used to construct training inputs for q excluded q. Training the second stage on q used first-stage models fitted on T excluding q. We repeated this construction within smaller sets, splitting single groups in halves of 11 species when required. We used these cross-fits to select the release policy and then applied the corresponding fits on all eligible training species. Stored target supports, peak identities, degradation labels and restored inputs were unavailable to the generator and the acquisition policy. The released spectra and priorities were locked before comparative scoring. These species had informed previous development.

### 2.2. Generating an editable parent

The expert D transfers an aligned donor spectrum. R1 and R2 change retrieval and amplitude estimation. For libraries of 11, 22 and 44 species, the background was a support-normalized Gaussian smooth of species-balanced training Raman spectra with a standard deviation of 12 grid cells. For 66 species we used the archived fold-specific low-pass prior. The background weight was 0.1. Internal routing took the first available R1, R2 or D at gain 0.675 and alignment threshold 0.03. A separate G7 rule used roughness and amplitude adjustment. A physical repair P uses agreement of the two unselected expert predictions at close retrieval distances and can attenuate unsupported responses at large distances. The parent S mixes G7, P and R2 smoothly according to measured coverage, roughness and distance. The weak-consensus control W uses a hard route and may add a supported weak line. We reconstructed these controls with the same permitted libraries as Ω. Older opposite-half calibrations remain separate. B and B_G are local reconstructions of the SpectroGen approach with their archived readouts.

For local editing we combined the first eight global retrievals with up to four per band, limiting the union to 12 donor species and 24 peak families. A species contributes one of three states for each family, observed with a peak, observed without a peak, or unknown. We normalized positive counts by observed species and support by eligible species, with an explicit missing-support flag. For families j and k, only the m jointly observed species contributed to the four presence–absence counts. The signed graph weight was

$$
w_{jk}=\frac{m}{m+\lambda}\log\frac{(n_{11}+0.5)(n_{00}+0.5)}{(n_{01}+0.5)(n_{10}+0.5)} .
$$

We connected only distinct families more than 16 cm⁻¹ apart, distinguished unknown support and aggregated positive and negative messages separately. The graph describes association within a training collection. It cannot establish vibrational coupling.

### 2.3. Alternative-specific generation and arbitration

Inspired by alternative-specific utility networks [9], PhysASU-Net shares observed context and learns separate heads for parent risk, replacement outcomes and local families. The separation refers to features and tasks. No orthogonality constraint is imposed on learned vectors. Families attend to masked 32-point IR patches using four attention heads. Adjacent differences use valid contiguous points. The model suppresses local evidence outside IR support while retaining distant context and graph features.

Each query offers up to five mutually exclusive spectra. K preserves S. One T slot is contested by T0 replacements that keep all detected parent coordinates and T1 replacements that may omit one weak coordinate with prominence in [0.10, 0.18). In the selected recipe their score is predicted gains minus 1.5 times losses minus 0.35 times the signed change in false detections. A tie favors T0. The other slots offer up to three single additions from families separated by more than 16 cm⁻¹. Each is rendered on K with a compact nonnegative pseudo-Voigt profile, Lorentz fraction 0.4, donor width and library-bounded amplitude. Full-axis redetection must retain all parent coordinates and yield exactly one extra detection within 8 cm⁻¹ of its center.

Each family competes through an unshifted template, half and full physical steps from weak expert evidence, and a one-step neural displacement bounded by the axis and ±8 cm⁻¹. Training the displacement requires an unambiguous unmatched reference that survives exact rerendering. Other legal proposals can still provide reachability labels. We average displacements across seeds, rerender, average scores on identical alternatives, and send each family's winning rendering to the family ranking. The first-stage loss combines risk classification, replacement events and counts, family success and ranking, reachability, Huber displacement error and rendering success. Consistency training compares aligned predictions under small IR perturbations.

![Observed inputs, candidate spectra and release](../figures/Fig1_method.png)

**Figure 1. Observed inputs, candidate spectra and release.** An eligible Mask25 record illustrates the actions. The outline identifies the decision after offsets. Shading separates supervision from quantities available at inference. Each local trace represents a complete alternative. [Vector graphic](../figures/Fig1_method.svg) · [PDF](../figures/Fig1_method.pdf)

### 2.4. Optimizing a species-level decision

We adapted the project's earlier count recursion to the new menu. Expected F-measure and constrained learning motivate the objective [10, 11]. For one specimen, let p(j) sum action probabilities yielding j predicted detections and u(j) sum the same probabilities times their respective true-positive counts. Within a species and condition, initialize z(0) = 1 and m(0) = 0 with other entries zero. For each specimen update the count distribution z and its true-positive moment m simultaneously using discrete convolution. With N reference peaks,

$$
z'=z*p,\qquad m'=m*p+z*u,\qquad
\mathbb{E}[F_1]=\sum_k\frac{2m(k)}{N+k}.
$$

For N = 0 the score is z(0). The recursion is exact for independent categorical draws from fixed menus. Gradients reach action probabilities. Detection, rendering and matching remain discrete. The loss weights clean and degraded expected F1 by 0.30 and 0.70. It also penalizes lost matches, newly empty predictions, detections with no match and false peaks, with a small training-gallery reward. Projected dual updates target clean macro false detections ≤1.171, degraded macro ≤0.960 and degraded raw total ≤550 per 640 views. These targets require a separate check on hard predictions.

We used seeds 2026–2028 in every ensemble and tested three training recipes and six fixed offsets per recipe. We ranked policies by feasibility, summed relative excess, an internal F1 composite and degraded true positives. Fold-specific selection used no outer score. We also fitted a linear arbiter (Simple) on the same menus and retained the earlier Repair policy, individual expert controls and restricted editing policies. The [supplement](supplement.md) details the selection path.

### 2.5. Endpoints, external transfer and simulated reacquisition

We detected peaks separately on continuous target support with prominence 0.10 and separation of at least four bins. Within ±8 cm⁻¹ one-to-one assignment maximized match count and then minimized absolute distance. We pooled counts within each species and condition before computing twice the true positives divided by the sum of predicted and reference counts. Two empty sets scored one. We averaged species and then conditions equally. We also report raw counts and species averages of supported per-spectrum root mean squared error (RMSE), false detections and failure rates. Clean retrieval uses cosine similarity to the prespecified non-query gallery within each held-out fold on the intersection of gallery masks. Only queries with a same-species gallery counterpart qualify. Zero predictions fail retrieval.

We retained the entire specimen cluster in each of 10,000 paired species bootstrap samples, stratified by fold internally. Intervals are descriptive 95% percentile intervals conditional on fitted predictors. The prespecified stress panel assigns equal weight to four groups of conditions. These comprise three low-end masks, two masks at other locations, noise alone and a combined mask and noise. Repeated noise realizations are shared across methods. The panel was reserved from this round's training and had informed earlier design.

For external transfer we froze one prediction per specimen from the full development library. This path uses the archived 88-species B background and neural router, with the modal setting across fold locks as the G7 proxy. We pooled counts within species and excitation, averaged available excitations within species and then averaged species equally. The primary cohort had been examined in previous work. A nested sensitivity cohort restored two records by sorting each IR axis with its intensities and mask. We also compared measured spectra of the same specimen on common support across excitation wavelengths. No external observation informed a new weight, threshold or donor.

We simulated full IR reacquisition by substituting the locked clean prediction of each selected specimen for its degraded prediction. Following the decision perspective of active feature acquisition [16], VOI-Triage estimated transitions in match count, including the loss of a last hit. Training associated each transition with the marginal species F1 change obtained by restoring one input. At inference we used predicted transitions and counts from the current observation. Each budget was applied separately to each condition. We integrated random selection and cutoff ties over equally probable subsets and reranked each bootstrap queue.

## 3. Results

### 3.1. Fewer false detections came with fewer matches

**Table 1. Species-level performance and raw degraded counts.** Top-1 covers 72 queries in 38 species. The B_G row combines the original clean archive with a separate post-lock replay of the frozen Gaussian model on the degraded views. [Source](../tables/core.csv) · [Contrasts](../tables/core_paired.csv) · [B_G supplement](../tables/bg_replay.csv)

| Model | Clean F1 | Top-1 | FP/view | Recall | RMSE | Degraded F1 | TP | FP | FP/view | Recall | RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 0.045491 | 0.052632 | 1.017992 | 0.030824 | 0.127113 | 0.033580 | 60 | 464 | 0.755824 | 0.023525 | 0.133106 |
| B_G | 0.046852 | 0.052632 | 1.163068 | 0.031958 | 0.126310 | 0.039671 | 79 | 474 | 0.786316 | 0.027811 | 0.134277 |
| D | 0.221304 | 0.469298 | 1.046402 | 0.179036 | 0.123753 | 0.091879 | 214 | 919 | 1.485275 | 0.089550 | 0.144696 |
| R1 | 0.219081 | 0.456140 | 1.107765 | 0.175726 | 0.123610 | 0.153967 | 304 | 633 | 1.021402 | 0.123907 | 0.128079 |
| R2 | 0.202879 | 0.429825 | 1.008333 | 0.154739 | 0.124930 | 0.157903 | 299 | 603 | 1.009896 | 0.125959 | 0.127981 |
| S | 0.230152 | 0.482456 | 1.306250 | 0.188679 | 0.122421 | 0.154303 | 291 | 569 | 0.912642 | 0.124702 | 0.127958 |
| W | 0.230839 | 0.482456 | 1.331250 | 0.189311 | 0.122338 | 0.155194 | 304 | 629 | 0.995549 | 0.126833 | 0.128067 |
| Wbudget | 0.230152 | 0.482456 | 1.306250 | 0.188679 | 0.122421 | 0.154303 | 291 | 569 | 0.912642 | 0.124702 | 0.127958 |
| Repair | 0.230152 | 0.482456 | 1.306250 | 0.188679 | 0.122436 | 0.153926 | 291 | 575 | 0.920455 | 0.124702 | 0.127978 |
| Simple | 0.223947 | 0.469298 | 1.177841 | 0.180290 | 0.122855 | 0.159865 | 316 | 749 | 1.194413 | 0.132339 | 0.127987 |
| Ω | 0.223947 | 0.469298 | 1.177841 | 0.180290 | 0.122855 | 0.151021 | 280 | 550 | 0.884943 | 0.120937 | 0.128015 |

Compared with the local SpectroGen reconstructions, Ω gained +0.117442 in degraded F1 over B and +0.111350 over B_G [+0.072561, +0.151981]. The latter comparison involved 550 versus 474 false detections. Under SNR10 the difference from B_G narrowed to +0.011110 [-0.032554, +0.057586]. These contrasts include the entire donor and editing pipeline. To assess the incremental value of editing, we compared the released predictions with their parent.

Under clean input, Ω reduced the macro false-peak rate from 1.306250 to 1.177841, still above the limit of 1.171. Its F1 difference from S was -0.006206 [-0.014434, +0.000725]. Under degradation, Ω met both false-peak limits, with the total exactly at the cap. The change in matches was -11 [-23, -1]. F1 improved in 11 species, declined in 13 and tied in 64. Its difference from S remained negative after each fold deletion. The comparison with Simple gave a difference of -0.008844 [-0.015748, -0.002611], with 749 false detections for Simple. Neither Simple nor S met the raw degraded budget. These comparisons describe realized policies at different error costs.

The edit mechanism was active. It changed 479 degraded spectra, of which 72 changed the detected peak set. Mask25 and SNR10 yielded F1 of 0.135330 and 0.074749. The difference between the two conditions illustrates why an aggregate score alone can obscure performance under severe noise.

### 3.2. Performance under reserved perturbations

**Table 2. Stress panel.** The middle columns give macro F1. The last four summarize Ω. False-only views have detections and zero matches, with all views in the denominator. [Source](../tables/stress.csv) · [Transitions](../tables/stress_transitions.csv)

| Cell | Views | S | W | R2 | Simple | Ω | Ω TP | Ω FP | Empty | False only |
|---|---|---|---|---|---|---|---|---|---|---|
| Low05 | 160 | 0.187142 | 0.184101 | 0.188598 | 0.187233 | 0.173606 | 92 | 176 | 0.051515 | 0.564773 |
| Low15 | 160 | 0.175948 | 0.176681 | 0.174441 | 0.178401 | 0.178386 | 80 | 185 | 0.072727 | 0.514394 |
| Low20 | 160 | 0.132122 | 0.144521 | 0.127769 | 0.146324 | 0.120065 | 53 | 132 | 0.208144 | 0.493182 |
| Mid10 | 160 | 0.219536 | 0.216269 | 0.206919 | 0.215152 | 0.198271 | 102 | 129 | 0.149432 | 0.401136 |
| High10 | 160 | 0.220101 | 0.217899 | 0.204600 | 0.217468 | 0.196005 | 98 | 136 | 0.155682 | 0.400568 |
| SNR15 | 480 | 0.142749 | 0.145385 | 0.186962 | 0.150916 | 0.140013 | 208 | 396 | 0.165846 | 0.525884 |
| Mask10+20 | 480 | 0.170804 | 0.186175 | 0.170273 | 0.173098 | 0.170380 | 235 | 487 | 0.099242 | 0.511427 |
| Four categories | 1760 | 0.174610 | 0.179270 | 0.181649 | 0.177744 | 0.166221 | 868 | 1641 | 0.132110 | 0.490570 |

Across 1760 stress views, Ω gained 10 matches and lost 46 against S. Its F1 difference was -0.008390 [-0.018286, -0.001017] against S and -0.015428 [-0.037362, +0.006135] against R2. The latter single expert had the highest four-category F1 of the listed policies. Of 251 views where S produced no detection, Ω converted 14 to false-only spectra and 0 to hits. A reduction in empty predictions alone would misrepresent these transitions.

![Performance relative to matched controls](../figures/Fig2_paired.png)

**Figure 2. Performance relative to matched controls.** Differences use Ω minus the labeled comparator. Intervals resample whole species within folds. Fold-specific effects show heterogeneity. The stress contrasts retain equal category weights. [Vector graphic](../figures/Fig2_paired.svg) · [PDF](../figures/Fig2_paired.pdf)

### 3.3. Which edits reached a reference peak?

**Table 3. Released identities, fixed-family displacements and localization coverage.** Changes are relative to S in the first panel and to the fixed template in the second. ¹Numbers of views that changed. Errors and widths are in cm⁻¹. Empirical units are wide matches. Split units are species. The empirical detected-and-covered denominator includes all reference instances. [Actions](../tables/recovery.csv) · [Displacements](../tables/shift.csv) · [Coverage](../tables/uq.csv)

| Released action | Views | Gained | Lost | Kept | ΔTP | ΔFP |
|---|---|---|---|---|---|---|
| K | 161 | 0 | 0 | 20 | +0 | +0 |
| T0 | 405 | 0 | 0 | 223 | +0 | +0 |
| T1 | 63 | 2 | 15 | 30 | -13 | -28 |
| template | 3 | 1 | 0 | 1 | +1 | +2 |
| half | 3 | 0 | 0 | 1 | +0 | +3 |
| full | 3 | 1 | 0 | 1 | +1 | +2 |
| reg | 2 | 0 | 0 | 0 | +0 | +2 |
| all | 640 | 4 | 15 | 276 | -11 | -19 |

| Fixed family | Invalid | Center MAE | Detected MAE | TP | FP | ΔTP | Δ detections¹ | Δ graph¹ | Δ F1¹ |
|---|---|---|---|---|---|---|---|---|---|
| template | 0 | 7.652695 | 7.664671 | 403 | 1092 | +0 | 0 | 0 | 0 |
| half | 2 | 7.751006 | 7.688623 | 401 | 1092 | -2 | 299 | 18 | 17 |
| full | 3 | 7.885246 | 7.844311 | 406 | 1086 | +3 | 351 | 30 | 28 |
| reg | 10 | 8.022296 | 7.832335 | 395 | 1091 | -8 | 421 | 36 | 33 |

| Localization | Nominal | Units | Coverage | Detected & covered | Vacuous | Mean width |
|---|---|---|---|---|---|---|
| empirical | 80% | 443 | 0.841986 | 0.117443 | 0.000000 | 30.01 |
| empirical | 90% | 443 | 0.939052 | 0.130982 | 0.000000 | 40.00 |
| split matched | 80% | 73 | 0.890411 | 0.890411 | 0.000000 | 44.88 |
| split matched | 90% | 73 | 0.958904 | 0.958904 | 0.000000 | 46.96 |
| split joint | 80% | 88 | 1.000000 | 0.011364 | 1.000000 | ∞ |
| split joint | 90% | 88 | 1.000000 | 0.011364 | 1.000000 | ∞ |

A safe addition gained a supported match without losing a match or increasing false detections. Using references after release, we found such a rendering somewhere in the menu for 517 views. Restricting attention to the leading family retained 133 opportunities. Forcing the leading addition across the panel gained 116 matches at a cost of +519 false peaks. The released additions gained 2 at a cost of +9. All 15 losses occurred on T1 replacements, which changed false detections by -28. The safe-opportunity counts use target information and cannot be deployed.

T1 recovered reference peaks in Beryl (686 cm⁻¹) and Clinochlore (552 cm⁻¹) under SNR20. A full physical step recovered a Laumontite line at 218 cm⁻¹ under Mask25, and the unshifted template recovered a Clinozoisite line at 920 cm⁻¹ under SNR10. Collapsing repeated reference identities across conditions left 3 exclusive to Ω and 6 exclusive to S. Both recovered the same 9 of 537 identities missed by all three historical experts. Reconstructing the misses using the current upstream libraries gave 541 identities and 0 recoveries by Ω.

Holding the leading family fixed, regression changed 640 spectra and 421 detected coordinate sets. The admissible assignment graph changed on 36 views. For the 167 views with exactly one unclaimed reference within 16 cm⁻¹ of the template, regression increased mean absolute center error by +0.369602 cm⁻¹ [-0.274819, +1.009930]. Replacing the template mechanically across all views changed true positives by -8 [-20, +5]. In the actual output, reverting the 2 regression additions to their corresponding templates removed 0 unique hits.

![Where physically admissible additions were lost](../figures/Fig3_recovery.png)

**Figure 3. Where physically admissible additions were lost.** The first bars condition on family rank. The final bar covers all released additions and can include lower ranks. The spectral examples use median absolute count change within their event class and stable specimen order. The shaded windows show the scoring tolerance. [Vector graphic](../figures/Fig3_recovery.svg) · [PDF](../figures/Fig3_recovery.pdf)

### 3.4. A narrow population for localization uncertainty

With wide matching at ±24 cm⁻¹, 443 of 3176 reference instances had an association. At nominal 90%, empirical coverage was 0.939052 among associations and 0.130982 with unmatched references counted as failures. A separate species-split experiment used a fixed first-recipe generator without utility offsets trained on 44 species, 22 calibration species and 22 evaluation species per rotation. We calibrated the maximum localization error within each species using split conformal ranks [14, 15]. Conditioning on at least one association retained 73 species. Assigning infinite error to each missed reference yielded a vacuous joint set at both levels. High conditional coverage therefore provides little evidence that an entire Raman spectrum is reliable.

### 3.5. Transfer across excitation conditions

**Table 4. Retrospective prediction and measured cross-excitation agreement.** The two cohorts overlap. ¹Changed detection sets count observations. Edits and gains are relative to S. The lower panel pairs measured spectra with 532 nm, with position error in cm⁻¹ and normalized height shares for at least two common positive peaks. [Prediction](../tables/external.csv) · [Measurements](../tables/paired_wave.csv) · [Denominators](../tables/paired_wave_audit.csv)

| Species | Method | F1 | RMSE | TP | FP | Edited specimens | Δ peak sets¹ | Gains | Losses | Net TP |
|---|---|---|---|---|---|---|---|---|---|---|
| 303 | S | 0.115610 | 0.143903 | 395 | 1084 | 0 | 0 | 0 | 0 | +0 |
| 303 | W | 0.115424 | 0.144116 | 388 | 1062 | 392 | 59 | 3 | 10 | -7 |
| 303 | R2 | 0.094565 | 0.144905 | 305 | 845 | 392 | 480 | 113 | 203 | -90 |
| 303 | Repair | 0.115610 | 0.143903 | 395 | 1084 | 0 | 0 | 0 | 0 | +0 |
| 303 | Simple | 0.114497 | 0.144330 | 380 | 1043 | 381 | 90 | 3 | 18 | -15 |
| 303 | Ω | 0.112674 | 0.144311 | 377 | 1029 | 373 | 73 | 0 | 18 | -18 |
| 305 | S | 0.118295 | 0.143712 | 400 | 1086 | 0 | 0 | 0 | 0 | +0 |
| 305 | W | 0.117871 | 0.144145 | 393 | 1065 | 393 | 60 | 3 | 10 | -7 |
| 305 | R2 | 0.096131 | 0.144620 | 307 | 845 | 394 | 482 | 113 | 206 | -93 |
| 305 | Repair | 0.118295 | 0.143712 | 400 | 1086 | 0 | 0 | 0 | 0 | +0 |
| 305 | Simple | 0.116859 | 0.144148 | 385 | 1047 | 383 | 92 | 3 | 18 | -15 |
| 305 | Ω | 0.115378 | 0.144116 | 382 | 1031 | 373 | 73 | 0 | 18 | -18 |

| Other nm | Pairs | Species | Matches | Unpaired 532 | Unpaired other | Dice | Position MAE | Share MAE | Share pairs | Share species |
|---|---|---|---|---|---|---|---|---|---|---|
| 780 | 238 | 197 | 1057 | 583 | 684 | 0.694150 | 1.891 | 0.069136 | 197 | 165 |
| 785 | 104 | 86 | 469 | 227 | 236 | 0.739261 | 1.379 | 0.048232 | 88 | 75 |

The primary analysis included 392 specimens and 734 observations. Only 39 specimens changed detected peak sets despite edits to 373 spectra. The change in F1 relative to S was -0.002936 [-0.006146, -0.000463], with 18 lost matches and a false-peak change of -55. The expanded cohort of 394 specimens and 736 observations yielded a difference of -0.002917 [-0.006077, -0.000490]. External retrieval was unavailable.

The two excitation comparisons shared 2 specimens, leaving 340 distinct paired specimens. Measured positions agreed closely conditional on the ±8 cm⁻¹ tolerance. The numbers of unmatched peaks show how strongly this conditioning restricts the comparison. A common predicted peak matched both measurements for 84 peak pairs at 532/780 nm and 49 at 532/785 nm.

![Within-specimen variation across excitations](../figures/Fig4_transfer.png)

**Figure 4. Within-specimen variation across excitations.** Each specimen has one IR-derived prediction. Examples are nearest the median share change within each wavelength pair. Position histograms include only matched peaks. Height shares are normalized within the matched subset. [Vector graphic](../figures/Fig4_transfer.svg) · [PDF](../figures/Fig4_transfer.pdf)

### 3.6. Value of restoring a degraded input

**Table 5. Simulated full reacquisition.** F1 and total false detections refer to the entire panel, including unselected cases. Counts can be fractional under tied or randomized allocation. The fixed order uses a separate archived predictor. [Queues](../tables/voi.csv) · [Directional events](../tables/events.csv)

| Order | Queue | F1 10% | FP | F1 25% | FP | F1 50% | FP | First hits at 25% | Last hits lost at 25% |
|---|---|---|---|---|---|---|---|---|---|
| none | global | 0.151021 | 550.00 | 0.151021 | 550.00 | 0.151021 | 550.00 | 0.00 | 0.00 |
| random | global | 0.158604 | 565.40 | 0.169833 | 588.50 | 0.188207 | 627.00 | 35.00 | 9.50 |
| random | within fold | 0.158611 | 565.40 | 0.169846 | 588.50 | 0.188221 | 627.00 | 35.00 | 9.50 |
| distance | global | 0.155747 | 595.00 | 0.163651 | 647.67 | 0.189132 | 684.50 | 29.33 | 10.00 |
| current | global | 0.160326 | 601.00 | 0.170785 | 667.00 | 0.196360 | 714.00 | 38.00 | 5.00 |
| few | global | 0.159772 | 615.44 | 0.172247 | 666.63 | 0.192509 | 718.73 | 39.57 | 4.49 |
| fixed | global | 0.157881 | 567.00 | 0.173580 | 590.00 | 0.192195 | 665.00 | 37.00 | 13.00 |
| triage | global | 0.154928 | 600.00 | 0.161799 | 643.00 | 0.190671 | 703.00 | 27.00 | 11.00 |
| triage | within fold | 0.159044 | 605.00 | 0.170298 | 649.00 | 0.195368 | 704.00 | 40.00 | 6.00 |

At 25%, the directed policy restored 160 views and gained 48 matches while losing 13. The corresponding F1 difference from random was -0.008035 [-0.016375, +0.005642]. False detections increased by +54.5 [+19.60, +94.12]. Global ranking allocated 16, 82, 60, 2 actions to successive folds. Fixed fold quotas brought the difference in F1 to +0.000452, with +60.5 additional false peaks. At 50%, global ranking exceeded random by +0.002464 but trailed ranking by fewest predicted peaks. These results do not justify preferential reacquisition from this score.

![Effect of simulated complete IR restoration](../figures/Fig5_voi.png)

**Figure 5. Effect of simulated complete IR restoration.** Curves distinguish global queues from fixed fold quotas. Matrices show transitions among empty, false-only and matched predictions for the selected quarter. The simulation assumes complete restoration without laboratory cost or repeat-measurement error. [Vector graphic](../figures/Fig5_voi.svg) · [PDF](../figures/Fig5_voi.pdf)

## 4. Discussion

### 4.1. The cost of choosing a spectrum

A useful local edit existed on most degraded views under a reference-informed search. Ranking families removed many opportunities. Accepting the leading addition indiscriminately nearly doubled the permitted raw false count. The learned arbiter rarely released an addition. T1 protected high-prominence coordinates, yet a weak parent detection could be the only representative of a real line.

A [post hoc cross-tabulation](../tables/t1_tradeoff.csv) shows why the aggregate error trade-off needs care. Among the 15 T1 views losing a match, 12 had unchanged false counts and 3 incurred more false detections. None saved a false peak. In contrast, 34 other T1 views reduced false detections while retaining every matched reference. The benefits and harms arose on different specimens or conditions. The action class can remove false peaks safely in some cases. Predicting which cases belong to that subset remains unresolved. Choosing them after observing outcomes would yield a biased estimate of benefit.

The exact expected-score recursion made the trade-off differentiable given the menu. It could neither identify a correct family that the upstream ranking discarded nor guarantee the realized budget after choosing one spectrum. The linear control released more additions at greater false-positive cost. The comparison supplies no evidence of neural dominance at equal realized cost. The joint-ranking archive also used a different proposal set. These results constrain claims about the complete pipeline more strongly than claims about any individual attention layer.

### 4.2. Center accuracy, confidence and acquisition

At fixed predicted and reference counts, an unchanged admissible bipartite graph fixes the size of a maximum matching. Minimizing distance within that graph may still move the assigned reference identity. Thus a visible change in a rendered line, an improvement in continuous position and recovery of an additional reference are separate events. Here the independent localization test did not establish a benefit even before the final release decision. This result applies to the present family ranking, profiles and tolerance.

Donor coverage and neural confidence also convey different information. Library normalization kept support features largely within training scale across bank sizes, while predicted family success remained dependent on the evaluated population (Supplementary Table S3). Empirical reliability requires checking outcomes [13]. A location interval computed only among detected peaks says little about the many missing modes. The same distinction matters for acquisition. A currently unsuccessful specimen can remain difficult with complete IR, and a successful transfer can lose a match. Unequal fold allocations suggest sensitivity to the comparability of scores across fitted models or to case mix. The quota analysis cannot separate those explanations.

### 4.3. Limitations

The internal results describe repeated methodological development on a small collection. Reserved perturbations represent simulated instrument failures. Historical baselines differ in calibration, and restricted internal proxies differ from the deployed background and routing. The external cohorts were previously examined and share nearly all observations. Their measured differences can reflect sample geometry, preprocessing, response and excitation. A common prediction cannot resolve wavelength-specific effects. Relative intensities carry no absolute cross-section interpretation. Our constraints operate on observed support, line shapes and bounded shifts, without a governing-equation residual. We did not test prospective acquisition, laboratory cost or the consequences of using a synthetic spectrum for an identification decision.

## 5. Conclusion

The editor changed most spectra and met the degraded false-peak budget. It lost more reference matches than it gained, missed the clean budget and failed to improve the smooth parent on either external cohort. Its value in this experiment is a traceable separation of available edits, predicted actions and verified matches. The results support retaining the parent as a comparator and withholding claims of improved recovery, calibrated whole-spectrum confidence or savings in real acquisitions.

## Data and code availability

The [reproduction guide](../evidence/README.md) describes the paired records, required project assets and executable reconstruction from frozen predictions. [Source tables](../tables/endpoints.csv), the [claim index](../evidence/claims.csv), [supplement](supplement.md) and [bibliography](references.bib) accompany this local research record. The RRUFF source collection is described in [2]. No public release of the working collection or fitted models is implied.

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

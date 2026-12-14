# Peak-set training, controls and intervention contract

## Boundary between inputs and labels

The new branch starts from a frozen 625-point spectrum. The validation role uses its historical 44-species router; in fitting and refitting we instead use the first legal R1, R2, D output from the corresponding leave-species-out LP sublibrary. The formal anchor is always the original half-calibrated neural release. The existing 0.1 background is already part of the anchor. A neural outcome from the full 66-species router does not supervise its own fitting samples.

The input whitelist is `net.FEATURES`. Direct IR consists of the measured 1,814-bin grid and support. Experts contribute their operator state and full spectra. Anchor-centred and family-centred ±16 cm⁻¹ spectral samples include their differences to the anchor and support. Candidate tokens also carry measured member evidence, fixed physical scales and missingness. The head receives no class label, condition, specimen ID, gold peak list, target mask or target waveform. Donor identity enters as binary incidence only. The stage-B exception adds the **prediction-side** measured local parts for differentiable subtraction. Each fitting package stores supervisory arrays separately; they are only consumed by assignment and loss functions.

| Intervention | Fixed | Replaced |
|---|---|---|
| Swap0, Swap1, Swap2 | anchor, experts, physical operator and retrieval summaries, donor family members, evidence and ranking, calibrated thresholds and rejection | direct IR, support and all directly derived local tokens, visibility and global patches |

The heterospecific permutation leaves indirect IR information in the physical summaries. The comparison cannot attribute a difference to attention alone. A null perturbation result in a fallback or no-release setting is uninformative about the direct path.

## Incremental operator

Two learnable systems use the same 24 proposal slots, up to 32 old context peaks, measured donor membership and fixed width renderer. A lightweight IR stem uses actual cm⁻¹ coordinates, within-segment derivatives, 114 patch summaries over the native grid and a ±24 cm⁻¹ local window. Local IR is gated by contiguous support containing the center (minimum eight bins), with global context filling the complement. New and old queries are conditioned on the expert state. The frozen original mapping, including OSA-Conformer, PO-FiLM, SA-Delta and HBEGA, is not refitted or passed off as new.

* PSG: 48 channels; donor-first cross-attention with three learned, linearly interpolated samples initialized at −4/0/+4 cm⁻¹ relative to each family center. Both adjacent samples must be measured; invalid samples are masked before normalization. One four-head interaction layer uses distances, normalized pseudo-Voigt overlap and shared-donor indicators, followed by a 96-unit feed-forward block.
* Matched MLP: the same ±4/0 samples remain fixed. Mean, maximum and dispersion pooling replace learned donor attention, IR attention and relation attention. Both systems use a separate ±12 cm⁻¹ generation offset, bounded nonnegative area, sigmoid release rank and an identical taper. The released area retains the sigmoid factor.
* In the optional B branch a shared-context old-peak head estimates a suppression score. A weighted local subtraction of at most 20% of the separable measured part is allowed before additions. The supervised old-peak mask includes existing matched peaks and unambiguous false peaks with complete local support. Stage B starts from scratch, not from a second seed. Neither triggered fold selected this branch.

## Supervision and observed selection

Fit-only Hungarian matching excludes old true identities and disallows crossing target gaps. The static feasible graph spans ±20 cm⁻¹ (12 movement + 8 tolerance); missing peaks at the edge regress to the closest feasible center. Epochs 1–2 use the initial family center and median area; thereafter previous-epoch output updates assignment by distance / 8, 0.25 log-area discrepancy and −0.25 log-score. All matching is detached. The existence term uses positive weight clipped to [1,8] and double weight for up to three multi-donor negatives, first by evidence, later by the previous prediction. The other equally weighted terms are center and reliable log-area Huber, masked waveform MSE with 2×/4× support-preserving pooling, and matched-anchor contrast and window protection. In B a supervised suppression BCE is part of existence loss. All five views of each specimen are kept together; species are balanced, and view weights are 0.5/0.125/0.125/0.125/0.125.

| Fold | Fit views | Missing target peaks | Missing with no feasible edge | Matched positives | In-budget PSG gain at selection | Locked PSG / MLP |
|---|---:|---:|---:|---:|---|---|
| 0 | 425 | 1,550 | 381 | 1,156 | 0 | anchor / anchor |
| 1 | 405 | 1,940 | 419 | 1,461 | 0 | anchor / anchor |
| 2 | 395 | 1,993 | 559 | 1,373 | +1 TP, +0 FP | A epoch 8 / A epoch 2 |
| 3 | 395 | 1,701 | 496 | 1,165 | +1 TP, +0 FP | A epoch 2 / anchor |

These are fitting or selection counts, not formal results; folds reuse species. Both accepted PSG selections obtained one outside-three match in their separate validation folds. Among positive-net-TP pure-addition PSG settings satisfying normal protection, the lowest extra macro FP per spectrum in folds 0 and 1 was +0.66288 and +0.26705. The conditional B runs in folds 2 and 3 required at least +0.51799 and +0.20208 respectively for positive net TP under normal protection. These grid-dependent observations do not rule out other operating points. The deterministic policy selected the anchor in all four folds.

Actual trainable parameters: 58,866 PSG vs 66,395 MLP in A, and 61,267 vs 68,796 in B. The Tesla V100 training records include the nonzero spectrum-loss gradients into existence, center and area, and per-epoch loss, seed, and elapsed time. Runtime per prediction is measured separately, and is not obtained from the epoch durations.

Evidence: `logs/{train,refit}*_supervision.json`, `logs/*_fit.json`, `tables/epochs*.csv`, `configs/inner*.json`, `configs/lock*.json`, `src/inputs.py`, `src/net.py`, `src/fit.py`. The 66-species materialization uses 600 views in each enabled fold (2,186 and 2,085 matched positives separately); these are not new independent specimens.

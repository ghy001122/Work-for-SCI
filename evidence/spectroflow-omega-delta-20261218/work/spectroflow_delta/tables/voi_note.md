# VOI-Delta and simulated complete IR restoration

For each training panel the selected generator provided paired degraded and clean predictions. Three multi-output extra-trees regressors used observed degradation, donor disagreement, peak presence and local IR evidence. The fit weighted each species equally within a condition. The outcome classes included first hits, persistent zero hits, losses of all hits and three net count directions among persistent hits. The predicted marginal effect combined a direct within-species F1 change with the directional event expectation. The cost model predicted the restored detection count and corrected for the expected difference between full-axis and supported counts. It subtracted the current full-axis detection count and predicted net true hits to estimate the change in false detections. A constant cost term for the expected restored burden can otherwise give zero-peak predictions too high a priority.

The 11-species proxy regressors used only opposite training halves within a held-out inner group. The provisional prices were calibrated using predicted costs and then frozen. The paired upstream trajectories could influence generator selection, so these predictions do not constitute independent validation. Each final set of trees used 480 paired observations from 66 training species. No target, species ID, intervention outcome, condition or target mask was available to the priority model at inference. Computational costs exclude physical measurements and use cached input spectra. The archived ranking also requires its own generator.

The fold-specific costs per predicted additional false peak were 0.030, 0.020, 0.015, 0.015. The predeclared calibration target of 0.30 fewer predicted false detections per action concerned each training panel. It did not guarantee a realized reduction after transfer.

| Queue | Budget | F1 | Difference from random [95%] | FP difference [95%] | TP difference | F1 difference from distance | F1 difference from few peaks |
|---|---|---|---|---|---|---|---|
| global | 10% | 0.165077 | +0.002555 [-0.006806, +0.012920] | +10.50 [-6.78, +28.88] | +2.10 | +0.001343 | -0.002710 |
| global | 25% | 0.166720 | -0.002989 [-0.013207, +0.008512] | +29.75 [+5.25, +53.36] | -10.75 | -0.002799 | -0.010759 |
| global | 50% | 0.174870 | -0.006563 [-0.016806, +0.003540] | +19.50 [-9.59, +50.00] | -18.50 | -0.005417 | -0.016806 |
| within_fold | 10% | 0.171688 | +0.009161 [-0.002807, +0.016533] | +11.50 [-4.43, +29.97] | +9.10 | +0.007951 | +0.004266 |
| within_fold | 25% | 0.172210 | +0.002492 [-0.006637, +0.014252] | +16.75 [-4.59, +45.59] | +1.25 | +0.001200 | -0.003815 |
| within_fold | 50% | 0.179137 | -0.002308 [-0.011704, +0.008189] | +25.50 [-0.74, +56.27] | -6.50 | -0.000319 | -0.010871 |

The primary queue contains 160 specimens per degradation. The secondary queues contain 40 within each fold. At 25% the four conditions collectively require 160 full simulated restorations of 1,814 nominal points. All unselected predictions remain in the score. Random and tied allocations use exact finite-population expectations. Each of 10,000 resamples repeats ranking and allocation within a fold-stratified species bootstrap. The comparison describes simulated restoration of historical measurements. It gives no prospective evidence of laboratory efficiency.

[Allocation results](voi.csv) · [Pairwise differences](voi_paired.csv) · [Observed transitions](events.csv) · [Cost calibration](voi_selection.csv) · [Cost errors](voi_cost_errors.csv) · [Priority inference](voi_timing.csv) · [Per-species records](../scores/voi_species.csv) · [Point reconstruction](../scores/voi_check.json) · [Independent FP intervals](../scores/voi_interval_check.json) · [Frozen protocol](../locks/voi/protocol.json)

## Where the cost forecast failed

The proxy forecast for a 25% budget, scaled to 40 actions per fold, was -52.67 false detections relative to random. On the held-out inputs, the fitted models forecast -0.88 false detections under within-fold allocation and -4.82 under global allocation. The realized differences were +16.75 and +29.75, respectively. The global forecast for true matches was +30.15, whereas the realized difference was -10.75. The training forecast used provisional heads and a different upstream library size. Its discrepancy with the outer forecast combines changes in the generator, the fitted ranker and the population. It cannot identify a single cause.

In the global queue, the 74 initially empty full-axis predictions accounted for +9.25 false detections and +5.00 true hits relative to random. The 395 single-peak predictions accounted for -14.00 true hits, compared with +10.61 forecast. The 171 multi-peak predictions contributed +15.00 false detections, compared with -4.81 forecast. Thus the loss of true matches was concentrated in the single-peak stratum. Empty spectra accounted for only part of the false-positive excess.

At 25%, holding the new generator fixed, the VOI-Delta contrast against the same score with its explicit false-peak penalty removed was -0.005013 [-0.008247, +0.001295] for F1 and -15.00 [-35.02, +3.00] for false detections. Both paired 95% intervals included zero.

At 25%, holding the new generator fixed, the VOI-Delta contrast against the archived Ω ranking was +0.001379 [-0.011729, +0.013018] for F1 and +5.00 [-30.00, +42.00] for false detections. Both paired 95% intervals included zero.

[Training and transfer forecasts](voi_transfer.csv) · [Full-axis count strata](voi_strata.csv) · [Locked contrasts](voi_mechanism.csv) · [Endpoint replay](voi_replay.csv)

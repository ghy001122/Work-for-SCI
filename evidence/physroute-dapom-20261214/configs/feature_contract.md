## DAPOM input contract

The ordered column list is `features.NAMES` and is embedded as `stats.q_order` in
every checkpoint. Both routing models consume the same cached arrays. The
seven slots are D0, R10, R1−, R1+, R20, R2−, R2+. The three experts retain
their original zero-action convolution, operator and six-node edge channels.
Anchor-dependent signal, shape and log-norm contrasts all use the first
available R1, R2, D, in that order. The safety reference (Rule*) is separate.

| q columns, zero based | Definition |
|---|---|
| 0–8 | zero/scalar/relative indicators, sign, natural log of donor multiplier, signed m/A and m/B, clipping flag and action validity |
| 9–23 | Original counts, modified counts, count differences, L1 change, signed change, each in blind, low, high order. Single full-axis detector at 0.10; bands split at 374 and 850 cm⁻¹. Areas use sample sums on the uniform grid. |
| 24–28 | Failure to match all original peaks within ±4 bins, two emptiness flags, and closest retained prominence above the detection threshold minus 0.10 (original, action). Empty sets have no such margin. |
| 29–33 | Total signed change; SAM in radians; L2 residual to the nearest nonnegative rescaling divided by action norm; missing-angle flag for zero norms; reproducible by some positive threshold on this expert. |
| 34–43 | Measured donor coverage, overlap with native valid IR as fraction of the 625-point axis, observable fraction of L1 change and its missing flag; maximum absolute and mean signed alignment shift from the two original bands, low/high amplitude clipping flags, absent match in both bands, effective fallback. |
| 44–55 | P then Q: area-weighted agreement on covered components, covered area fraction, count of valid component–witness pairs, area-weighted support n/3, vote missing. Signed boost minus suppression difference for relative actions only, and missing flag. A missing vote is not a negative vote. |
| 56–64 | Native IR valid coverage, shared-domain coverage, longest segment fraction, observed roughness, segment count, no visibility and missing roughness flags; MAD of valid-segment Savitzky–Golay residuals divided by P95−P5 plus epsilon, and missing flag. |

Weak peaks are detected at 0.04 within contiguous measured donor segments.
The other three distinct species are taken in original pool order; their
full ±4-bin windows must be measured. The actual aligned component centre
is used without inverting the transport. The graph weights are the normalized
low/high L1 changes, or one half each when neither band changes.

Training statistics use finite, evidenced, legal values only. Continuous
response variables pool legal action entries. Operator and auxiliary variables
retain the original position-specific normalization. The variance floor is
1e−6, with unit standard deviation below it. Unsupported/missing numerical
inputs are zero after clipping to ±4 SD; flags retain their native values.
The 44-species trajectory and 66-species refit use separate normalizers and
utility scales. Both models train jointly from scratch within their own
trajectory, using no previously selected router parameters or rule bonus.

The query permutation moves the whole x/glob block and q columns 56–64.
The witness permutation moves blocks 44–55 within condition, expert, and
branch, using one source for the expert's three slots. Directional differences
are recomputed; sites with no eligible opposite species remain in place.
The raw conditional vote count for Q may exceed three because multiple
components can be measured by the same witness.

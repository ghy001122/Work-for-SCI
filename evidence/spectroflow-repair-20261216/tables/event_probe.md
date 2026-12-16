# What happened in the five changed reference matches?

This post hoc check covers the five views with changed reference identities between the sealed Repair output and S. It does not measure all issued actions. Run `python -B src/event_probe.py` from the [evidence directory](../README.md). The script retrieves each selected spectrum from its original menu and verifies exact equality with the sealed output. It restores S and repeats the frozen segmented assignment. For each ADD it also rerenders the two alternative shifts in the same family, holding the height, width, donor evidence and parent fixed. No model or threshold changes.

| Specimen and condition | Reference, cm⁻¹ | Observed mechanism |
|---|---:|---|
| Kyanite R050450, SNR10 | 326 | The template detected 316 and introduced one FP. The half and full shifts detected 318 and 320, respectively, both within the inclusive ±8 cm⁻¹ tolerance. The published full shift retained the existing 360→358 match. |
| Dravite R050059, SNR20 | 244 | The template detected 248, the released half shift detected 250 and the full shift also detected 250. All three retained three previous hits and added one hit without a false positive. This reference was missed by all three experts across the four degradations. Its recovery depended on adding the line, while the unshifted template already sufficed. |
| Fluorite R050046, SNR20 | 928 | The R1 substitution detected 932. The spectrum retained one false positive, changing its location from 462 to 292. |
| Columbite-(Fe) R060001, SNR10 | 876 | S matched at 870 with full-axis prominence 0.148528. G7 yielded one detection at 634 and lost the match. |
| Baddeleyite R060016, SNR10 | 330 | S matched at 322 with full-axis prominence 0.178408. G7 yielded one detection at 634 and lost the match. |

Both lost detections passed the 0.10 detector threshold but fell below the 0.18 protection threshold. Full-axis and segmented prominences agreed. Both G7 outputs lacked any detected peak within the matching tolerance, ruling out reassignment of the original peak as an explanation for these losses. Restoring S removed all three gains and reinstated both lost matches. Among the two successful line additions, only Kyanite needed a shift for this assignment. Half and full shifts both worked for that view. The five observations do not establish a population-level effect of physical projection.

The 14 records in `event_probe.csv` comprise five restored parents, five actual publications and four alternative legal variants. `coord` denotes the detection in the changed match, before withdrawal for gains or in S for losses. Prominence columns refer to that fixed coordinate. `detected` and `separation` refer to each particular ADD variant. In `assignments`, the reference wavenumber precedes the predicted wavenumber.

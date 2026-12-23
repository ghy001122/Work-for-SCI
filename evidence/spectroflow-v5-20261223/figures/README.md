# Five aggregate views of SpectroFlow-V5

[Report](../../../reports/spectroflow-v5.md) · [Table guide](../tables/README.md) · [Replotting code](plot.py)

These public figures draw from summary tables. F1 and F5 omit the individual spectral examples in the local manuscript. Each CSV groups its inputs using `section`. Empty fields in the combined file may belong to other sections. The script reads the CSVs next to itself. From this directory after installing the [scoring requirements](../requirements.txt), run

```bash
python -m pip install matplotlib==3.8.4
python -B plot.py
```

This writes SVG and PNG copies to `replayed_spectroflow_v5` under the current working directory. Font and renderer versions can affect text layout. The checked-in SVGs retain editable text. To redraw a subset, pass its numbers, for example `python -B plot.py 2 3`.

## F1 · Design and held-out accuracy

![Four modules, species split, clean and degraded F1](F1.svg)

[Inputs](F1.csv) · [T1](../tables/T1.csv) · [Marginal intervals](../tables/core_overall.csv). The upper row shows a single inner rotation. The vertical dashed lines mark L. Use [paired differences](../tables/contrast.csv) to compare methods.

## F2 · Missing bands, noise and costs

![Core and stress conditions, noise correlation, actual cost sweep](F2.svg)

[Inputs](F2.csv) · [T2](../tables/T2.csv) · [Noise transfer](../tables/noise_transfer.csv) · [Price sweep](../tables/equal_fp.csv). In panel c the first number is V5 minus L and the number in parentheses is V5 F1. In panel d the selected rule overlaps the original point. The horizontal axis shows only one of three FP costs.

## F3 · Counting identities and shifts

![Distinct and repeated detections, candidate unions and shift effects](F3.svg)

[Inputs](F3.csv) · [T3](../tables/T3.csv) · [Frequency](../tables/identity_frequency.csv) · [Unions](../tables/path_union_summary.csv) · [Shifts](../tables/motion_effects.csv). Panel b cross-tabulates hits per reference identity over the four degraded views. The historical set in c is a subset of the full bar. A union across candidates is an opportunity set. It cannot be issued as a single spectrum.

## F4 · Controls, retrieval, transfer and uncertainty

![Differences from controls, retrieval flips, wavelength pairs and uncertainty](F4.svg)

[Inputs](F4.csv) · [T4](../tables/T4.csv) · [Retrieval](../tables/retrieval_contrast.csv) · [Whole-species bands](../tables/band_summary.csv). The first two external rows compare V5 with S. The next two subtract the V5-minus-S effect at 532 nm from the corresponding longer-wavelength effect on paired specimens. Whole-species band widths use untruncated relative intensity units.

## F5 · Simulated reacquisition and latency

![Allocation by fold, changes in false detections and single-item CPU timing](F5.svg)

[Inputs](F5.csv) · [T5](../tables/T5.csv) · [Quotas](../tables/voi_quota.csv) · [Latency](../tables/efficiency.csv). The middle budget restores 40 IR inputs in each condition. Blocks A through D correspond to outer folds 0 through 3. The log scale spans median to 95th percentile, computed for each stage separately.

# Does seed disagreement explain the first-choice deficit?

All three neural scores selected a safe first line less often than the fixed physical rule. Explicit blending with that rule raised first-choice safety for each seed. Every blended score still had lower first-choice safety and higher pairwise discrimination than the physical rule. The rule reached an AUC of 0.616206 and a safe first-choice rate of 0.263163.

| Seed | Neural AUC | Neural safe first | Blended AUC | Blended safe first |
|---|---:|---:|---:|---:|
| 2026 | 0.627026 | 0.163210 | 0.641059 | 0.239205 |
| 2027 | 0.616482 | 0.204261 | 0.638162 | 0.214725 |
| 2028 | 0.619591 | 0.195928 | 0.639792 | 0.233902 |
| ensemble | 0.626283 | 0.179830 | 0.645819 | 0.230350 |

The three first choices agreed on 119 of 536 views (22.20%) before explicit blending and 293 (54.66%) afterward. We grouped views by agreement **after** blending. The contribution to the ensemble minus rule difference in first-choice safety was -0.007576 [-0.024621, +0.008996] for the unanimous group and -0.025237 [-0.050758, -0.002036] for the 243 views with disagreement. The unrounded contributions sum to -0.032813. The latter group carried 46.25% of the analysis weight. In the 62 views with three different first choices, only the rule succeeded on 7 views and only the ensemble succeeded on 0. These groups share species. Their differences describe association with disagreement and cannot establish that changing agreement would improve accuracy.

The original editor removed 204 parent detections across all degraded views, of which 40 had a reference match. Mean retention scores on this fixed set were 0.063002 before explicit blending and 0.119766 afterward. These are scores on selected cases. They do not estimate calibration across the parent population.

## Methods

We replayed the locked fold-specific weights for the three seeds on internal strict inputs. Neural scores combined occupancy and reach with weights 0.88 and 0.12 for additions and used occupancy alone for parent detections. Blending used the original fold-specific coefficient. The ensemble averaged the three sigmoid outputs before blending. We reproduced every recorded candidate and retention score to absolute tolerance 1e-7 and reproduced the ensemble's first candidate in every degraded view. We performed no fit, new action selection or spectrum generation.

Analysis used the 536 degraded views with both positive and negative supported additions across 88 species. A safe unshifted addition gained a match, preserved all existing matches and did not increase false positives. The first candidate was ranked without the target support mask, with ties resolved by original candidate order. Within-view AUC used supported candidates and half credit for ties. We averaged within species and condition, then across available conditions within each species, then over species. Each contribution retains these exact weights and assigns zero to views outside its group. Brackets give descriptive 95% paired percentile intervals from 10,000 species bootstrap draws stratified by fold, conditional on the trained models and without multiplicity adjustment. The same species and candidates were shared across seeds. The original ensemble remains fixed throughout.

## Reproduction

In the [public snapshot](../../../../README.md), run `python -B -I -X utf8 review.py --models` from the evidence root. [The seed check](../review_tools/seed_check.py) writes a fresh receipt and compares all four tables with the originals.

[Seed estimates](scores.csv) · [Species-level scores](species.csv) · [Agreement and contributions](agreement.csv) · [Parent detections](retention.csv)

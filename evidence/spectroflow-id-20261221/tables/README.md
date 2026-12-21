# Table index · 五张主表与五十三张补表

[Return to the evidence guide](../README.md) · [中文结果解读](../../../reports/spectroflow-id.md) · [Unrounded performance](../scores/metrics.csv) · [Paired F1 intervals](../scores/paired_f1.csv) · [All decisions](../replay/all_gates.csv)

The five main and 53 supporting tables below contain 722 data rows. The files preserve the study numbering and display precision. Use the unrounded records for decisions. In the ledgers IDPlus means ID+, Delta means Δ, Simple means ID+ linear and DeltaSimple refers to the separate affine decision on the Δ menu. T, U and R refer to total hits, unique specimen–position identities and repeats, respectively. In the intervention tables T denotes the whole-spectrum action. The primary and expanded external populations overlap. The eight-species archive is historical and covers Δ and S only.

## Main results · 主结果

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [1](T1.csv) | Clean prediction, retrieval and performance under degradation | 17 | Species receive equal weight. Clean retrieval includes 72 eligible specimens from 38 species. Hits are correct queries. The last three numeric columns count matched and unmatched events under degradation and give species-mean false positives per view. Limits require clean and degraded mean false positives at most 1.171 and 0.960 and at most 550 total degraded false positives. Each simple or linear comparator uses the indicated editor's menu. |
| [2](T2.csv) | Condition-specific peak performance and stress tests | 13 | Entries under systems are macro F1. Totals count raw false positives across 640 degraded and 1760 stress views. Stress averages replicates, then cells within a class, then the four classes. Low denotes a low-frequency gap. Mid and High denote the other gap locations. The last two cells use repeated noise alone or combined with missing input. |
| [3](T3.csv) | Distinct reference peaks and repeated matches across degraded views | 14 | Each of 794 specimen–position identities can be hit in several views. Shared, gained and lost compare unions with S. Counts in the historical subset (537) and its complement (257) are distinct identities. Rows following ID+ are its paired refits. The last two columns are separate forced experiments on the same first proposal before and after displacement, measuring mean absolute error change in cm⁻¹ and net matches. Dashes indicate comparisons outside this analysis. |
| [4](T4.csv) | Transfer across excitation wavelengths and a separate archived species check | 18 | Net counts and changed spectra refer to S. For multiwavelength specimens the generated spectrum is reused. The first two cohorts overlap. The final two rows come from a separate previously unblinded experiment. Only its archived summary is used here. No ID+ result is available for that panel. |
| [5](T5.csv) | Simulated restoration at a fixed number of full IR measurements | 6 | Slots are assigned independently within each degradation across all outer folds. Scores are post-restoration macro F1. Both contrasts subtract the same generator's random expectation. The latter contrast uses total false positives. Brackets give paired 95% species bootstrap intervals after queue reconstruction. Fractional counts reflect tied priorities and randomization. |

## Performance, paired intervals and controls · 主指标与对照

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S1](TS1.csv) | Peak, intensity and abstention measurements | 42 | Precision is zero for a species–condition cell with no predicted peaks. Empty and FP only are separate rates with all views in the denominator. Changed counts prediction vectors that differ from S, including changes too small to alter peak calls. |
| [S2](TS2.csv) | Paired internal effects against fixed comparators | 14 | Entries are differences in species F1 and paired 95% percentile intervals from this replay. The references use the same inputs as the editor. Earlier archived intervals are retained separately. |
| [S3](TS3.csv) | Paired external effects in overlapping cohorts | 12 | Both arms are evaluated on identical observations. Intervals are conditional on the deployed generators. |
| [S4](TS4.csv) | Sensitivity to held-out species and input quality | 14 | Counts are unweighted differences in events. Each fold entry is its own species-mean contrast. |
| [S5](TS5.csv) | Archived Δ intervals and a fresh bootstrap of the same observations | 9 | Both calculations move species together within folds. Different implementations of random sampling alter the simulated endpoints. They provide one comparison per row, with no independent replication. |
| [S6](TS6.csv) | Stress performance, abstentions and false-only predictions | 13 | False-only and empty are separate fractions of all views. |

## Peak identities and counts · 峰身份与损益

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S7](TS7.csv) | Three-state transitions in the strongest noise condition | 12 | Each row partitions all specimens in one initial state. A hit can coexist with false positives. |
| [S8](TS8.csv) | Identity coverage stratified by the historical miss definition | 16 | Shared, gained and lost use S as the comparator within each subset. |
| [S9](TS9.csv) | Historical identities recovered by baselines and editors | 8 | Exclusive refers to the systems listed here. The historical subset was constructed from failures of earlier experts. |
| [S10](TS10.csv) | Attribution of gains and losses to other degraded views | 8 | The same peak can enter several rows. A loss outside the output union is a complete loss of coverage for that identity. |
| [S11](TS11.csv) | Differences in counts with paired species intervals | 9 | Lost singletons are identities with exactly one detection in the reference method and none in the editor. The interval uses whole-species resampling. ID+ uses the supplied identity audit. The additional Δ contrasts use multinomial resampling. |
| [S12](TS12.csv) | Symmetric attribution of the change in macro peak score | 12 | Each component averages the two possible orders of replacing TP and FP. Both zero denotes no match by either method in a species–condition cell. The FP column gives a signed count difference in that subset. |

## Interventions, filtering and displacement · 消融与位移

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S13](TS13.csv) | Retrained interventions and frozen counterfactuals | 12 | The first three rows after ID+ are refits. Other changes reuse weights. Identity counts compare the variant with S. The final column is a paired contrast in degraded peak score against the variant. |
| [S14](TS14.csv) | Reachable and issued safe peak identities by candidate stage | 8 | A safe addition gains a reference without sacrificing a hit, adding a false positive or breaking an eligible retrieval. Candidate counts are alternative actions. Each subsequent count is a union of safe identities. The floor uses per-view oracle minimization of false positives. |
| [S15](TS15.csv) | Clean retrieval corrections through the addition pipeline | 4 | Columns through Issued require a safe correction over S. The final columns count actual query reversals across all actions. |
| [S16](TS16.csv) | Releases, harmful actions and attainable safe recall | 8 | Excludes retention. The last column sweeps observed decision margins on eligible proposals without splitting ties and allows at most 5% of all harmful proposals. This retrospective diagnostic does not alter any prediction. |
| [S17](TS17.csv) | Action-specific consequences of ID+ relative to S | 6 | Last hit lost counts views that went from a hit to none. The three consequence categories partition issued actions. |
| [S18](TS18.csv) | Safe third-slot opportunities absent from the ordinary menu | 3 | The comparator includes every ordinary legal slot. The first number counts candidate actions. All following counts use views, before deduplication. Retrieval rescue uses clean queries only. |
| [S19](TS19.csv) | Outside-window probability in the ID+ displacement gate | 9 | The probability sums mass farther than the matching tolerance on both sides. The pooled row shows the smallest gate. A proposal must also meet direction and geometry criteria. |
| [S20](TS20.csv) | Position error and peaks attributable to displacement | 2 | Continuous mean absolute errors are in cm⁻¹ for uniquely assignable targets. Event counts use the entire fixed-family panel. Only the final column uses the actual decisions and counts distinct identities missing from the same-action fixed-centre union. |

## Calibration and specificity · 校准与配对特异性

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S21](TS21.csv) | Conditional and unconditional positional coverage under degradation | 12 | Units are linked targets for empirical calibration and species for split calibration. Finite success counts missed targets as failures for empirical calibration. In the all-peak split experiment it requires every target to have a finite association and to fall in the interval. The matched split experiment conditions on a finite match in the species and ignores its unmatched targets. |
| [S22](TS22.csv) | ID+ calibration samples, ranks and radii by fold | 24 | Radius is a half-width in cm⁻¹. Empirical calibration pools held-out associations from clean and degraded training views. The strict experiments use a separate fixed recipe. Infinity gives no finite guarantee. |
| [S23](TS23.csv) | Presence reliability of released ID+ lines | 21 | Bins increase by one tenth in forecast probability. The constant score uses the observed frequency in that row and is descriptive. Unknown gives exclusions from the input stratum, repeated for each bin. These lines do not enter the Brier score. |
| [S24](TS24.csv) | Confidence filtering of degraded ID+ predictions | 10 | This diagnostic retains the most confident lines with ties. Coverage measures the fraction retained among predicted lines. The official scores always use the entire release. |
| [S25](TS25.csv) | Correct-pair advantage over mismatched species | 6 | Within each fold and input condition, each target receives all other-species predictions. Averages give equal weight to alternative species and then to target species. The final columns compare advantages, with the entire mismatch matrix held fixed. |
| [S26](TS26.csv) | Held-out fold variation in pairing advantage | 24 | The unit of the split is the mineral species. |

## Transfer and simulated reacquisition · 迁移与补测

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S27](TS27.csv) | Shared-reference changes across excitation wavelengths relative to S | 4 | Single-wavelength columns count changes at only that wavelength. The common band is 532 nm. The same pairs occur in both nested cohorts and are listed only once. |
| [S28](TS28.csv) | Paired-wavelength performance with one fixed output per specimen | 6 | Reference Dice measures overlap between the two observed peak lists. Same-line recall requires a common target matched by the same predicted peak in both lists. These estimates are species means on paired specimens. |
| [S29](TS29.csv) | Effects of full IR replacement against alternative queues | 6 | Gained and lost count matched events relative to keeping degraded input. The last two contrasts subtract post-restoration scores at the same budget from the learned queue. |
| [S30](TS30.csv) | ID+ restoration slots by fold and consequences by condition | 12 | The unit of allocation is a specimen within an input condition. The same model supplies clean replacement and degraded prediction. Net counts compare with no restoration. |
| [S31](TS31.csv) | Conditional ability to rank actual gains and losses on repeat measurement | 10 | Each estimable fold–condition cell has at least one positive and one negative view. Pooled Brier scores apply only to the corresponding probability head. |

## Inner selection, computation and action mechanisms · 内选、计算与动作

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S32](TS32.csv) | Complete within-training comparisons before selection | 20 | Recipes appear in evaluation order. Each outer training split supplies three validation blocks. The inner total FP ceiling is 412 and the target net TP over S is 15. Worst bound is the smallest of the simultaneous lower bounds against the four paired comparators across clean and degraded inputs. |
| [S33](TS33.csv) | Training signal and use of the conditional branches | 4 | Epochs are per seed for the proposal network. A probe measures the unweighted profile gradient on displacement logits on the first supervised batch per epoch. The last four columns refer to degraded inputs. Donors gives the median effective donor count. |
| [S34](TS34.csv) | Single-input CPU cost and reproducibility in the timing sample | 17 | Net counts neural parameters across the ensemble. Learned also includes fitted editor coefficients where applicable. Front gives separately counted upstream coefficient slots. Shared stages appear in each timing. The final columns compare timed single-row inference with the official saved vector when that check was run. |
| [S35](TS35.csv) | Δ from rendered templates to actual decisions | 6 | Any safe, First and Displaced are counts of views with a safe option anywhere, at first position and after positional adjustment. The first-stage scores do not force the editor to issue an addition. |
| [S36](TS36.csv) | Sequential decomposition of Δ actions under degradation | 7 | Compound actions contribute two steps on the same views. A first addition precedes suppression in a replacement. Counts from the individual steps telescope to the released minus parent totals. |
| [S37](TS37.csv) | Actual use of each ID+ alternative | 3 | Core includes clean and degraded views. External counts the expanded cohort and one output per specimen. Changed compares complete vectors with S. Last columns are mutually exclusive decisions. |
| [S38](TS38.csv) | Support for unique third-slot opportunities and suppression stages | 38 | Opportunity is assessed against the entire physically available ordinary menu. An unnominated view has a candidate but no offered suppression. Gated out and not selected occur later. Dashes denote stages without a separate alternative count. |
| [S39](TS39.csv) | Differences between frozen decisions and interventions | 16 | The first four counts describe affected views. The last two columns subtract the reference from ID+. An intensity difference need not change a peak call. |
| [S40](TS40.csv) | Consequence prediction for offered actions under degradation | 12 | T includes all whole-spectrum alternatives. The event loses last refers to the loss of every match in one view. AUC requires both classes. |
| [S41](TS41.csv) | Risk forecasts for the strong-noise exception before and after selection | 14 | The issued rows describe a selected subset. AUC is unreported when all outcomes agree. |
| [S42](TS42.csv) | Strong-noise exception relative to the parent spectrum | 6 | The first block evaluates every offered exception as though chosen. The second describes the actual releases. The route depends on observed roughness, with no knowledge of the simulated condition. |

## Sensitivity and independent checks · 敏感性与复核

| Table | Question or measurement | Rows | Reading note |
|---|---|---:|---|
| [S43](TS43.csv) | Simultaneous lower bounds and feasibility for every inner configuration | 20 | The lower bounds serve only to allocate additional training rounds. The last two columns concern joint attainability on each realized training menu, before and after eligibility. They make no claim about a different candidate generator. |
| [S44](TS44.csv) | Paired peak-score differences by stress cell | 14 | The seven cells have unequal numbers of replicates. See the four-class aggregate in Table 2. |
| [S45](TS45.csv) | Retrieval contrasts with eligible species as the sampling unit | 14 | Species directions use mean query accuracy within each eligible species. Intervals resample only eligible species inside each fold. |
| [S46](TS46.csv) | Presence calibration and position coverage for each editor | 8 | The presence columns evaluate assessed predictions and repeat across position interval levels. Missed counts targets outside the association window or unmatched by assignment. |
| [S47](TS47.csv) | Presence reliability for Δ | 18 | Rows are occupied probability deciles. The constant uses the frequency observed within each bin. |
| [S48](TS48.csv) | Excitation-specific external performance | 12 | These wavelength subsets are unpaired across rows. The paired analysis above excludes specimens with a single wavelength. |
| [S49](TS49.csv) | Sensitivity of simulated ID+ acquisition to the ranking and the queue | 15 | Only triage with a global queue was prespecified for the final comparison. The other rows reuse the frozen scores. Each row reconstructs a random control at its own quota, accounting for boundary ties. Intervals are paired by species and input condition. |
| [S50](TS50.csv) | Risk at the actual decision and in a low-harm prefix | 6 | FPR refers to the fraction of harmful proposals selected among all harmful proposals of that type. It differs from the fraction of issued actions that are harmful. The retrospective prefix orders eligible actions within type and retains ties as blocks. |
| [S51](TS51.csv) | Expected and hard decisions on the final training panels | 12 | E denotes the soft expectation at the last epoch and H the hard decision for that seed. The last pair uses total degraded FP per degraded view. None is an outer test estimate. The released model averages seeds before the hard decision. |
| [S52](TS52.csv) | Post-acquisition gains and losses under all primary ID+ queues | 12 | Counts cover all four conditions. Net counts compare with no restoration. The final two columns compare queues on the same sampled species. A restoration can simultaneously gain and lose different matches. |
| [S53](TS53.csv) | Reconciliation of the two ID+ identity interval implementations | 24 | The first column of estimates uses the original identity audit throughout. Both methods use 10000 draws with seed 2026, independently resampling species inside each fold. Sampling explicit species indices and sampling multinomial weights consume the random stream differently. The point estimates agree. Endpoint variability is Monte Carlo error on the same sample. |

## Identity and pairing audits

[Counts](identity_counts.csv) · [Paired intervals](identity_paired.csv) · [Hit multiplicity](identity_frequency.csv) · [Condition overlap](identity_condition_overlap.csv) · [Input specificity](specificity.csv)

# Code map · 模型、选择和评分

[Study overview](../../../README.en.md) · [Selection records](../tables/inner_screen.csv) · [Scientific decisions](../replay/tiers.json) · [Standalone verifier](../verify.py)

## Scoring entry point

Run [verify.py](../verify.py) using the [instructions](../README.md). It imports the archived scoring functions and works in a temporary folder. Several historical source files also have command-line entry points that write into a study directory. Those commands belong to the original research environment. They are unnecessary for public verification.

| Question | Source | What to inspect |
|---|---|---|
| How were search branches and deployment chosen? | [study_v5](study_v5.py) · [recipes](recipes.json) | Maximum relative budget excess, performance floors, branch decision, utility and vote |
| Which numbers count? | [ledger_rules](ledger_rules.py) · [reproduce](reproduce.py) | Species pooling, repeated views, external weighting, tied quotas, fixed-path shifts |
| Where do the 70 decisions come from? | [criteria](criteria.json) · [check_goal](check_goal.py) | Full-precision comparisons, tiers and the additional three targets |
| How were reference lines defined? | [redetect](redetect.py) · [historical identities](history537.csv) | Peak spacing and assignment, post-lock reference subset |
| How were differences estimated? | [diagnostics](diagnostics.py) | Paired resampling and excitation contrasts |

## Model source for inspection

The primary training environment used PyTorch 2.4.1 with CUDA 11.8 on a 32 GB V100. Training data, role-specific parent spectra, donor libraries, original project adapters’ inputs and weights are outside this release. The model files document the computation. The public scoring requirements do not install the neural training environment.

| Stage | Source and role |
|---|---|
| Data separation | [project_io](project_io.py) validates training scope, donor row order and masks. [inner_controls](inner_controls.py) fits the inner linear control and checks the scopes of other supplied controls. |
| Reliability | [lg_rel_router](lg_rel_router.py) encodes blind neighborhoods, autocorrelation and masks. [route_supervision](route_supervision.py) computes local targets from re-detected training-side predictions. |
| Spectral field | [field_data](field_data.py) builds the donor features and fitted linear anchor. [donor_field_conformer](donor_field_conformer.py) models differences, local structure and long-range context. |
| Waveform construction | [warp_dp_synth](warp_dp_synth.py) handles ordered shifts, variable-count decoding, nonnegative line profiles, protected amplitude changes and blending. |
| Selection | [spec_arbiter_v5](spec_arbiter_v5.py) scores complete spectra, computes expected F1 over count distributions and penalizes false calls. |
| Fitting | [start](start.py), [engine](engine.py) and [cuda_loop](cuda_loop.py) implement nested scopes, field averaging, arbiter training and hard selection. |
| Uncertainty | [uq](uq.py) separates empirical calibration from fixed-recipe species splits. |
| Subsequent acquisition | [stage_seals](stage_seals.py) checks frozen assets. [phase_b](phase_b.py) and [voi_poisson_v5](voi_poisson_v5.py) fit the separate fixed-budget ranking policy. |

**中文说明。** 复算入口只读取公开记录。模型文件供审阅架构与信息边界，保留原项目内的相对依赖关系。局部供体库和原始谱缺失时无法重训。早期源文件中的旧项目版本号表示其输入接口的历史来源。对照本轮实际采用的 [配方](recipes.json)、[四个折锁](../locks/)和[内层表](../tables/inner_screen.csv)阅读。

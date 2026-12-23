# 数据与证据

## 数据来源与入组

科学数据源为 Zhu 与 Tadesse 的 SpectroGen 补充数据 S1–S4。S1、S2 为 Raman 与 IR 数值谱，S3、S4 为文件名。两份清单各有 319 项，逐行比较只有 105 行的 RRUFFID 相同，本项目据标本号重建配对。复核得到 224 件合格同标本双模态观测，覆盖 126 个归档矿物种。配对能确认到标本，仪器照射位置缺少跨模态对应标签。原始 IR 纵轴物理单位不能从文件名普遍确定，预处理保留源信号约定。 [SpectroGen 论文及补充材料入口](https://doi.org/10.1016/j.matt.2025.102434) · [RRUFF 项目](https://www.rruff.net/about/)

历史 19 个测试种已有揭盲记录。2026-12-09 的 V2 预筛中，19 件／18 个归档种的严格独立准入为 0。后续 PhySpec-Bridge 开发快照登记 274 件外部候选，当时两层合格新种也均为 0。以下 Table 4 来自新一轮本地档案登记及揭盲前修订。[V2 回执](../evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/cohort/DONE.json) · [12 月 9 日盲态记录](../evidence/physpec-bridge-20261209/result/deployment/external_state.json)

## 2026-12-23 · SpectroFlow-V5 的统计单位与可复算范围

| 数据 | 用途与分母 |
|---|---|
| 88 种，160 件 | 开发面板内按整种留出。实测参考含 794 个标本和波数组成的身份。正常 160 条、固定退化 640 条，退化共 3,176 次参考峰事件。 |
| 38 种，72 个查询 | 各折每个物种指定一件入测试图库，其他件作查询。图库用于评分。逐件正确率和物种平均 Top-1 分母不同。 |
| 同一批标本的额外扰动 | 固定压力 7 个单元共 1,760 次。另以三档信噪比、白噪及两种平滑噪声分别重复五次，共 7,200 次。重复不增加独立物种数。 |
| 外部回顾 | 同一档案的 303 种、392 件、734 条波长观测来自历史共同可评分集合。计入原先发生部署失败的 R250003、R250132 后为 305 种、394 件、736 条。两组嵌套且已揭盲。532/780 nm 和 532/785 nm 同件配对分别为 238、104 对。 |

[评分来源表](../evidence/spectroflow-v5-20261223/ledger_sources.csv)逐项列出六份评分记录与两份候选记录。逐个文件摘要见[公开清单](../evidence/spectroflow-v5-20261223/manifest.csv)。[复算程序](../evidence/spectroflow-v5-20261223/README.md)从已检峰记录重算指标、判据及部分机制诊断。[74 张结果表](../evidence/spectroflow-v5-20261223/tables/README.md)中还有仅能核验文件一致性的补充分析。[五幅图](../evidence/spectroflow-v5-20261223/figures/README.md)使用汇总数据重绘。

本次仅新增 V5 的公开证据子集。连续实测谱、完整训练库、权重和未投稿全文均未随本轮提交。历史文件保留各自的授权和复核范围。外部队列的首次登记和揭盲经过见[原始 Table 4 报告](../reports/table4-external.md)。[范围清单](../evidence/spectroflow-v5-20261223/PUBLICATION_SCOPE.json)区分本地完整检查和访客可运行的复算。

## 2026-12-21 · ID+ 的公开证据

- [轻量版复核入口](../evidence/spectroflow-id-20261221/README.md)列明六张评分账本、从上轮固定提交提取的五份对照和复算命令。各文件的保留字段、行数、原始来源和摘要见[来源表](../evidence/spectroflow-id-20261221/ledger_sources.csv)。只使用训练和评估完成后的记录，历史难峰标签限于事后分析。
- [公开结果表](../evidence/spectroflow-id-20261221/tables/README.md)包括 5 张主表、53 张补表。表内数字用于阅读，门槛由[未舍入主评分](../evidence/spectroflow-id-20261221/scores/primary.json)和[独立计数](../evidence/spectroflow-id-20261221/replay/independent.json)共同核对。58 张表共 722 条数据记录，表号仅在本轮内有效。
- 本次公开文件支持从逐视图和逐参考峰计数重算 55 个数值及 65 项判定，并核对保存的选择结果、独立身份与动作净损益。权重回放、完整谱重检和逐图重绘有各自的资产要求。随附的[重检回执](../evidence/spectroflow-id-20261221/replay/redetection.json)与[重载记录](../evidence/spectroflow-id-20261221/replay/reload.json)是原实验记录，轻量版不包含全部模型和谱阵列。
- 303 种主队列与 305 种扩展队列重叠。532/780 nm 和 532/785 nm 的同标本比较各有 238 件及 104 件。不要将它们求和当作独立样本，或将此前已揭盲的队列再次称为新盲测。[波长分析](../evidence/spectroflow-id-20261221/tables/TS27.csv) · [外部队列](../evidence/spectroflow-id-20261221/tables/T4.csv)

## 2026-12-18 · Ω 与 Δ 的公开复算范围

[评审导航](../evidence/spectroflow-omega-delta-20261218/README.md) · [发布范围](../evidence/spectroflow-omega-delta-20261218/PUBLICATION_SCOPE.json) · [逐文件清单](../evidence/spectroflow-omega-delta-20261218/manifest.csv) · [完整报告](../reports/spectroflow-omega-delta.md)

1. 主判按各自封存的预测谱和最小评分输入重建。最终版本包括 Ω 的 53 份和 Δ 的 37 份预测目录 NPZ，另列新种封存。Ω 保留原范围记录，Δ 保留 47 项来源哈希，新种封存另核 10 项绑定。这些集合有重叠。公开文件清单用于检查下载完整性。
2. 权重复算从候选缓存开始。公开 339 个 Ω 和 99 个 Δ 的 PT 文件。包含 Ω 内选、Δ 四折前向和提案与代价交叉重放所需材料。保留原训练与评分逻辑供检查，部分原工程入口依赖未发布资产。公开复算命令见[说明](../evidence/spectroflow-omega-delta-20261218/README.md)。
3. 303 种／392 件／734 条观测与 305 种／394 件／736 条观测来自[已有档案](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/external.csv)。独立登记的 8 种 9 件另列，[45 个参考身份](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/identities.csv)和[63 条模型观测](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/observations.csv)可复算原结果。未打包新种隔离原谱、原始整包、凭据、调度环境或全部上游代理拟合资产。
4. [Ω 初稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md)、[Δ 初稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md)与两份补充文本保留冻结原文。[13 个分表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/panels.csv)配有[925 个源值定位](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv)。两轮与补充共 2,933 个索引引用包含重复值，覆盖范围以[复算记录](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/receipts/20261217T160623775988Z/verification.json)为准。

## 2026-12-16 SpectroFlow-Repair 公开证据

[本轮快照](../evidence/spectroflow-repair-20261216/README.md)复用 [SpectroFlow 基线](../evidence/spectroflow-20261216/README.md)的供体输入、旧预测和历史门槛，内部重检另使用 RPA 阶段的两份缓存。保留相对目录即可复算。公开的 37 份预测中 5 份为原件，32 份按相对 Smooth 的差异行无损存储，包含内选重复记录。还原后可核对[原始封存摘要](../evidence/spectroflow-repair-20261216/SEALED.json)与[数组索引](../evidence/spectroflow-repair-20261216/archive_index.json)。

[七张结果表与五图源表](../evidence/spectroflow-repair-20261216/README.md)提供阅读入口。[逐项主张](../evidence/spectroflow-repair-20261216/claims.csv)对应原始计数、权重、候选及局部谱点。新增公开版本提供内部重新检峰、权重重放及 45,399 条合法动作的逐条复核。G3 从已记录的提案和概率重算，外部从匹配账目重算。没有新增外部揭盲。原始仪器压缩包、私人通信、论文草稿与完整上游训练环境不在此次提交范围内。

[文件哈希](../evidence/spectroflow-repair-20261216/tables/manifest.csv) · [发布边界](../evidence/spectroflow-repair-20261216/PUBLICATION_SCOPE.json) · [完整结果](../evidence/spectroflow-repair-20261216/RESULTS.md)

## 2026-12-16 SpectroFlow 公开证据

[快照与命令](../evidence/spectroflow-20261216/README.md)包括 5 张主表、2 张补表、5 幅图、正式与诊断源表、4 个常规折、4 个压力折和 1 个外部预测包。常规及外部封存文件逐字节保留。压力包与推理输入按字段保留，投影前后的哈希和包含字段见[投影清单](../evidence/spectroflow-20261216/projections.csv)。已发布的 [RPA 开发缓存](../evidence/rpa-former-20261212/cache/inputs2026.npz)为内部重检提供同一份分段参考。

35 份 PyTorch 权重用于重放新增选择器、对照和第二阶段，另有 4 份 NumPy 补测头。提供从冻结候选到最终谱的推理、原检峰器重检、配对区间和模拟补测队列复算。外部从[逐条匹配计数](../evidence/spectroflow-20261216/tables/external_observations.csv)重算，未重新发布原始外部档案。完整重训和原始仪器数据采集超出快照范围。[公开边界](../evidence/spectroflow-20261216/PUBLICATION_SCOPE.json) · [文件校验](../evidence/spectroflow-20261216/tables/manifest.csv)

## 2026-12-16 物理响应修复与神经补线

[PhyEx-Former v2](../reports/phyex-former-v2.md)复用 88 种、160 件的开发队列。以同一参考波数对齐三专家、原版、固定修复、按锁定回退保留一级和完整策略。主档 10 次新增命中对应 9 个不同标本–波数身份。新记录仅补充内部开发证据，不改变既有外部档案的揭盲状态。

[公开快照](../evidence/phyex-former-v2-20261216/README.md)保留 8 个封存文件、两份入选和两份重拟权重、逐峰与逐视图账本、四表四图及论文方法和结果。复算复用历史快照已公开的参考谱、专家输出与统一匹配器；原始仪器包、全部训练缓存与未入选权重不重复发布。[依赖](../evidence/phyex-former-v2-20261216/inherited_inputs.csv) · [公开范围](../evidence/phyex-former-v2-20261216/PUBLICATION_SCOPE.json) · [封存清单](../evidence/phyex-former-v2-20261216/SEALS.json) · [复算回执](../evidence/phyex-former-v2-20261216/validation/)

## 2026-12-14 跨供体峰集合生成与漏峰追踪

[PSG 研究报告](../reports/physroute-psg.md)把原三专家逐峰记录和该轮峰集合结果关联到同件、同工况、同参考波数。每件标本的四种退化共用同一参考谱。3,176 个峰次对应 794 个不同参考峰，不能把多个工况作为独立标本。八份封存覆盖两个工作点。近预算和严格预算在同一文件中分别保留实际输出、门限与动作。

[复核入口](../evidence/physroute-psg-20261214/README.md)提供三份入选及三份重拟权重、供体记录、训练与标定明细、内部评分和图源。查询实测 Raman 仅用于合法监督或评分。外部表沿用原版回顾结果。输入来自同一仓库的 RPA、原版与七动作快照。[跨目录文件清单](../evidence/physroute-psg-20261214/inherited_inputs.csv) · [公开范围](../evidence/physroute-psg-20261214/PUBLICATION_SCOPE.json)

## 2026-12-14 七动作补强的复核范围

[研究报告](../reports/physroute-dapom.md)汇总原版与扩展。新增的[公开快照](../evidence/physroute-dapom-20261214/README.md)包含四折准入、内选与回退、四份选中重拟权重、8 份封存、逐件计数和峰身份、四步分解及图源。两工作点共覆盖 1,600 个标本与工况视图，样本仍为 88 种、160 件。表 4 保留原版的历史结果，新增策略未接触外部评分。

可以[独立汇总](../evidence/physroute-dapom-20261214/check_core.py)、[从内部封存谱重检](../evidence/physroute-dapom-20261214/src/rescore_public.py)或[从重拟权重重放](../evidence/physroute-dapom-20261214/src/replay_weights.py)。后两种依赖相邻冻结快照，具体文件见[依赖清单](../evidence/physroute-dapom-20261214/inherited_inputs.csv)。[公开范围](../evidence/physroute-dapom-20261214/PUBLICATION_SCOPE.json)标注未包含的训练资产和复算边界。

## PhysRoute-Former 的复算层级

[本轮证据](../evidence/physroute-former-20261213/README.md)保留正式及标定面板、物理算子、34 份神经与 MLP 检查点、配置、实际训练轨迹、四表四图和未筛选的逐件记录。[清单](../evidence/physroute-former-20261213/artifact_manifest.csv)标记原样文件与公开适配；[继承输入](../evidence/physroute-former-20261213/inherited_inputs.csv)定位同一仓库中复用的 RPA 预测、实测目标及匹配代码。外部观测编号按字符串读取，避免丢失前导零。公开内容不要求另取原始 RRUFF ZIP。

仅用标准库可从计数和误差[独立汇总](../evidence/physroute-former-20261213/check_core.py)。完整 CPU 评分从候选谱、掩码及归档目标核验 35 张表。安装 CPU PyTorch 后可用 10 份实际重拟权重，在已有候选上重放两个工作点的 4,776 次神经与 MLP 决策。以上均不重训旧模型，也不重测原生 GPU 时延。[评分回执](../evidence/physroute-former-20261213/validation/public_replay.json) · [权重回执](../evidence/physroute-former-20261213/validation/weights_cpu.json)

## RPA-Former 的证据快照

内部沿用 88 种、160 件、794 个实测参考峰及原检索图库的 72 个查询。公开快照含两工作点、五工况的发布谱和逐标本／逐物种／逐峰评分，以及幅度、扰动、排序、物理输运和资源消耗的来源。新增 RPA-Former 和匹配 MLP 权重与对应候选随快照提供。独立评分从冻结预测、实测谱和连续有效掩码复算，不依赖冻结 B 的大权重。[复算入口和文件范围](../evidence/rpa-former-20261212/README.md) · [逐文件来源](../evidence/rpa-former-20261212/artifact_manifest.csv)

外部使用原 Table 4 的已揭盲档案。主分析取 303 种／392 件／734 条，其中 532、780、785 nm 各为 379、245、110 条观测。R250003 和 R250132 的降序坐标修复作为敏感性分析，注册总数 305 种／394 件／736 条。种×波长内汇总峰计数，同种各可用波长等权，最后物种等权。缺少独立外部检索库，Top-1 记 NA。[逐观测外部结果](../evidence/rpa-former-20261212/tables/external_observations.csv) · [原观测名册](../evidence/physpec-table4-20261211/external_observations_metadata.csv)

## LogPhyMoE-Sprint 的证据快照

本轮继续使用原内部 160 件／88 种，四折每折 66 种训练、22 种适配与评分。新增网络只完成 Seed 2026，冻结 B/B_G、S4_B10 和历史 27 候选的三种子记录独立列出。用于复算的原测量谱、连续有效掩码及 72 个检索查询标本均随新快照公开。[公开数据范围与成员](../evidence/logphymoe-sprint-20261212/README.md) · [逐文件来源](../evidence/logphymoe-sprint-20261212/artifact_manifest.csv)

同一已揭盲外部档案用于锁定后的回顾。原共同队列仍为 303 种／392 件／734 条，其中 532、780、785 nm 为 379、245、110 条。R250003、R250132 仅对降序坐标的 B 输入编码排序，原 392 件预测已通过一致性核对，扩展后的 305 种／394 件／736 条单列。物种内各可用波长等权，最后物种等权。外部 Top-1 缺独立图库，记 NA。[逐观测](../evidence/logphymoe-sprint-20261212/tables/retrospective_observations.csv) · [旧逐成员身份](../evidence/logphymoe-sprint-20261212/configs/frozen_provenance/historical_target_manifest.csv)

新公开快照保留四表四图、全部 25 个新检查点、发布谱、评分输入、合法训练张量、候选元数据、配置和日志。逐候选的重复谱缓存与 610,706,201 字节完整复核 ZIP 留在本地归档，五份既有大型 B 权重通过索引追溯。[发布范围](../evidence/logphymoe-sprint-20261212/PUBLICATION_SCOPE.json) · [原完整包验收](../evidence/logphymoe-sprint-20261212/reports/PACKAGE_VERIFICATION.json)

## Table 4 新种队列与证据

12 月 10 日按 RRUFF 批量档案重新登记 IR 830 件、候选 Raman 2,937 条。身份判定保留原始标本号和采集后缀。同件、同波长、同方向的重复先取 Processed，再按有证据的名义覆盖和稳定文件名裁定。去重保留 1,476 条。已知历史接触、缺目标波长的同标本记录及接触或命名待核者均未入组。

| 标本筛选 | 件数 | 依据 |
|---|---:|---|
| 已有历史标本或规范物种接触 | 343 | 原 224 件／126 种、训练与供体、历史模型及选模接触记录 |
| 缺登记波长的同标本 Raman | 49 | 同矿物种的其他标本无法补配 |
| 除 IR 证据外仍有接触、CRD 或命名疑点 | 44 | 按标本 ID 取疑点并集，多种原因可重叠 |
| 仅有五项 IR 证据缺失 | 394 | 按修订后的历史 IR 审计判定能否启用 |
| 合计 | 830 | [逐件筛选依据](../evidence/physpec-table4-20261211/screening.csv) |

外部 IR 和原开发 IR 的谱头都缺少若干采集模式及单位字段。先以 160 对历史训练 IR 定量检验冻结输入表示，达到 A 档后，外部队列按锁定名册进入预测。历史配对的原生数值一致，物理单位与模式的证明范围仍取决于来源文档。这次验证使用单一档案中的未见矿种，采集条件和波长同时变化。[预登记的 A/B/C 判据](study-protocol.md) · [历史 IR 逐件结果](../evidence/physpec-table4-20261211/historical_ir_audit.csv)

- **注册**　305 种／394 件／736 条未取向观测。按质量分为 excellent 600 条、fair 136 条，按处理状态有 733 条 Processed。激发波长为 532、780 和 785 nm。[IR 名册](../evidence/physpec-table4-20261211/external_ir_roster.csv) · [观测名册](../evidence/physpec-table4-20261211/external_observations_metadata.csv)
- **预测**　B 及其四个依赖角色覆盖 392 件，B_G 和四个经典对照覆盖 394 件。两件降序 IR 的两个源端特征无法取得，均登记为部署失败，保留在原注册分母。[逐件覆盖](../evidence/physpec-table4-20261211/prediction_coverage_392.csv) · [冻结读出](../evidence/physpec-table4-20261211/predictions/index.json)
- **评分**　736 条真值均可作整谱评分。两项主要比较的交集为 303 种／392 件／734 条。每项结果均报告其可评分母。全量复算可在本地提供对应版本的 RRUFF 档案后从实测成员重建，公开快照可独立从评分记录重建三张结果表。[Table 4 证据与复算](../evidence/physpec-table4-20261211/README.md)

## 仓库里的证据

| 文件 | 内容 |
| --- | --- |
| [旗舰汇总](../evidence/sprint1-flagships.csv) | 四旗舰三个工作点的原始精度汇总，含困难峰命中、检索和换 IR 差 |
| [逐项裁决](../evidence/sprint1-verdict.csv) · [晋级结果](../evidence/sprint1-winners.json) | 主预算资格、同 FP 对照、目标差距和帕累托前沿 |
| [物种配对汇总](../evidence/sprint1-paired-summary.csv) | 相对冻结基线和检索对照的物种配对区间，行粒度为方法、工作点和参照 |
| [检索强对照](../evidence/sprint1-strong-controls.csv) | 历史检索和四组同检索对照的模型级原始精度汇总 |
| [实测补窗配对](../evidence/sprint1-window-paired.csv) · [教师同预算诊断](../evidence/sprint1-teacher-fp.csv) | 选窗配对区间，以及 B 线固定谱评分的假峰和召回 |
| [S0 配置](../configs/spectrogen_s0_v32.yaml) · [Sprint 1 配置](../configs/specbridgex_s1.yaml) | 训练预算、随机种子、模型接线、阈值规则和工作点 |

CSV 中 `fp_per_spectrum` 为实际假峰数，`top1` 为 0–1 比例，`delta_peak_f1` 在旗舰汇总中指正确查询减固定草图换 IR 后的值。配对汇总中的差值按列出的参照计算。B 线同预算诊断在冻结谱上扫检峰阈值，旗舰工作点改变的是峰发布阈值。两者各自保留适用口径。

Sprint 1的公开表保留其原评估口径。[Sprint 1 完整汇总](../reports/specbridgex-sprint1.md)

## SpecBridge-V2 公开证据

本轮在原四折160件／88种上训练，当前结果属于开发后配置锁定与三种子稳定性复核。历史v2.0原型与本轮SpecBridge-V2是不同阶段，数据协议和预算以对应报告为准。

[V2核心快照](../evidence/specbridge-v2-20261209/README.md)包含两张主表、逐标本谱、三种子冻结B/B_G预测、逐峰变动及未匹配预测峰中心、11/11阈值、教师/补窗/风险、消融、少配对、图源和必要评分输入。CPU确认区间复算可以直接使用仓库中的发布谱和原评分器。每个复制文件的原归档条目列于[来源清单](../evidence/specbridge-v2-20261209/artifact_manifest.csv)。完整权重与全部运行日志位于按轮次保存的研究工作区归档。

V2机器可读规则为[原配置](../configs/specbridge_v2_next.yaml)与[增量覆盖配置](../configs/specbridge_v2_overrides.yaml)，执行原规格与裁定见[规格入口](specbridge-v2/README.md)。结果适用边界及当前缺项在[本轮报告](../reports/specbridge-v2.md)逐项说明。

## PhySpec-Bridge 公开证据

[本轮公开快照](../evidence/physpec-bridge-20261209/README.md)提供 113 个方法、种子和工作点的主表、164 项配对比较、逐物种评分、主/换 IR/双无动作参照的 625 点谱、432 个标定方向、形状/SI、两类 FROC、机制回放、效率、图源及实际项目源码。评分输入和历史冻结谱复用已有 V2 快照，补充历史换 IR 谱保存在本轮 archive 目录。数组保留范围和复制来源逐项登记。[产物清单](../evidence/physpec-bridge-20261209/artifact_manifest.csv) · [CPU 复算](../tools/replay_physpec.py)

为控制公开快照体量，事件重渲染、K1/K2、Gaussian 和 rawU0 的诊断谱数组随完整评审包保管，公开其源表与原解压核验收据。完整训练权重、部署库和运行日志在维护者保存的本轮评审归档中。公开数值复算覆盖主谱、配对统计、合法标定、固定谱 FROC 和形状/SI。

上述开发快照中的 274 件外部候选保留当时的筛选状态。完整外部实验的结果和解释见 12 月 11 日的 Table 4。[12 月 9 日名册](../evidence/physpec-bridge-20261209/result/external_registry.csv) · [Table 4 最终报告](../reports/table4-external.md)

## 来源与代码归属

科学数据来源为Zhu与Tadesse的SpectroGen补充材料和其中引用的RRUFF谱库。本仓库的160件评分输入是按已说明配对、划分与有效域规则生成的研究输入，标本身份、原始波数及掩码随文件保存。上游模型参照为`allthingsraman/Raman-generation`的固定版本`74869bf8c0db0a0178c769650efff4640b17b198`，上游声明MIT许可。V2代码与评分适配的实际版本随本轮证据保留。[SpectroGen论文](https://doi.org/10.1016/j.matt.2025.102434) · [上游固定版本](https://github.com/allthingsraman/Raman-generation/tree/74869bf8c0db0a0178c769650efff4640b17b198) · [RRUFF](https://www.rruff.net/about/)

物理教师的CRD分析在本轮发布实际分组、教师结果及归一化核验表，结构映射尚有限，理论留出只有两个体系组。每种证据的可复算范围在快照入口中标注。[教师完整配对](../evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/paired-teachers-final/README.md)

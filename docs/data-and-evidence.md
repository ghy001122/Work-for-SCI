# 数据与证据

> 本页说明完整公开仓库的证据范围。轻量分支内的材料见[来源索引](../SOURCES.md)。

## 数据来源与入组

科学数据源为 Zhu 与 Tadesse 的 SpectroGen 补充数据 S1–S4。S1、S2 为 Raman 与 IR 数值谱，S3、S4 为文件名。两份清单各有 319 项，逐行比较只有 105 行的 RRUFFID 相同，本项目据标本号重建配对。复核得到 224 件合格同标本双模态观测，覆盖 126 个归档矿物种。配对能确认到标本，仪器照射位置缺少跨模态对应标签。原始 IR 纵轴物理单位不能从文件名普遍确定，预处理保留源信号约定。 [SpectroGen 论文及补充材料入口](https://doi.org/10.1016/j.matt.2025.102434) · [RRUFF 项目](https://www.rruff.net/about/)

历史 19 个测试种已有揭盲记录。2026-12-09 的 V2 预筛中，19 件／18 个归档种的严格独立准入为 0。后续 PhySpec-Bridge 开发快照登记 274 件外部候选，当时两层合格新种也均为 0。以下 Table 4 来自新一轮本地档案登记及揭盲前修订。[V2 回执](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/cohort/DONE.json) · [12 月 9 日盲态记录](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/deployment/external_state.json)

## Table 4 新种队列与证据

12 月 10 日按 RRUFF 批量档案重新登记 IR 830 件、候选 Raman 2,937 条。身份判定保留原始标本号和采集后缀。同件、同波长、同方向的重复先取 Processed，再按有证据的名义覆盖和稳定文件名裁定。去重保留 1,476 条。已知历史接触、缺目标波长的同标本记录及接触或命名待核者均未入组。

| 标本筛选 | 件数 | 依据 |
|---|---:|---|
| 已有历史标本或规范物种接触 | 343 | 原 224 件／126 种、训练与供体、历史模型及选模接触记录 |
| 缺登记波长的同标本 Raman | 49 | 同矿物种的其他标本无法补配 |
| 除 IR 证据外仍有接触、CRD 或命名疑点 | 44 | 按标本 ID 取疑点并集，多种原因可重叠 |
| 仅有五项 IR 证据缺失 | 394 | 按修订后的历史 IR 审计判定能否启用 |
| 合计 | 830 | [逐件筛选依据](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/screening.csv) |

外部 IR 和原开发 IR 的谱头都缺少若干采集模式及单位字段。先以 160 对历史训练 IR 定量检验冻结输入表示，达到 A 档后，外部队列按锁定名册进入预测。历史配对的原生数值一致，物理单位与模式的证明范围仍取决于来源文档。这次验证使用单一档案中的未见矿种，采集条件和波长同时变化。[预登记的 A/B/C 判据](study-protocol.md) · [历史 IR 逐件结果](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/historical_ir_audit.csv)

- **注册**　305 种／394 件／736 条未取向观测。按质量分为 excellent 600 条、fair 136 条，按处理状态有 733 条 Processed。激发波长为 532、780 和 785 nm。[IR 名册](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/external_ir_roster.csv) · [观测名册](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/external_observations_metadata.csv)
- **预测**　B 及其四个依赖角色覆盖 392 件，B_G 和四个经典对照覆盖 394 件。两件降序 IR 的两个源端特征无法取得，均登记为部署失败，保留在原注册分母。[逐件覆盖](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/prediction_coverage_392.csv) · [冻结读出](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/predictions/index.json)
- **评分**　736 条真值均可作整谱评分。两项主要比较的交集为 303 种／392 件／734 条。每项结果均报告其可评分母。全量复算可在本地提供对应版本的 RRUFF 档案后从实测成员重建，公开快照可独立从评分记录重建三张结果表。[Table 4 证据与复算](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/README.md)

## 仓库里的证据

| 文件 | 内容 |
| --- | --- |
| [旗舰汇总](../results/development/sprint1-flagships.csv) | 四旗舰三个工作点的原始精度汇总，含困难峰命中、检索和换 IR 差 |
| [逐项裁决](../results/development/sprint1-verdict.csv) · [晋级结果](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-winners.json) | 主预算资格、同 FP 对照、目标差距和帕累托前沿 |
| [物种配对汇总](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-paired-summary.csv) | 相对冻结基线和检索对照的物种配对区间，行粒度为方法、工作点和参照 |
| [检索强对照](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-strong-controls.csv) | 历史检索和四组同检索对照的模型级原始精度汇总 |
| [实测补窗配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-window-paired.csv) · [教师同预算诊断](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-teacher-fp.csv) | 选窗配对区间，以及 B 线固定谱评分的假峰和召回 |
| [S0 配置](../configs/spectrogen_s0_v32.yaml) · [Sprint 1 配置](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/specbridgex_s1.yaml) | 训练预算、随机种子、模型接线、阈值规则和工作点 |

CSV 中 `fp_per_spectrum` 为实际假峰数，`top1` 为 0–1 比例，`delta_peak_f1` 在旗舰汇总中指正确查询减固定草图换 IR 后的值。配对汇总中的差值按列出的参照计算。B 线同预算诊断在冻结谱上扫检峰阈值，旗舰工作点改变的是峰发布阈值。两者各自保留适用口径。

Sprint 1的公开表保留其原评估口径。[Sprint 1 完整汇总](../reports/specbridgex-sprint1.md)

## SpecBridge-V2 公开证据

本轮在原四折160件／88种上训练，当前结果属于开发后配置锁定与三种子稳定性复核。历史v2.0原型与本轮SpecBridge-V2是不同阶段，数据协议和预算以对应报告为准。

[V2核心快照](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/README.md)包含两张主表、逐标本谱、三种子冻结B/B_G预测、逐峰变动及未匹配预测峰中心、11/11阈值、教师/补窗/风险、消融、少配对、图源和必要评分输入。CPU确认区间复算可以直接使用仓库中的发布谱和原评分器。每个复制文件的原归档条目列于[来源清单](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/artifact_manifest.csv)。完整权重与全部运行日志位于按轮次保存的研究工作区归档。

V2机器可读规则为[原配置](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/specbridge_v2_next.yaml)与[增量覆盖配置](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/specbridge_v2_overrides.yaml)，执行原规格与裁定见[规格入口](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/specbridge-v2/README.md)。结果适用边界及当前缺项在[本轮报告](../reports/specbridge-v2.md)逐项说明。

## PhySpec-Bridge 公开证据

[本轮公开快照](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/README.md)提供 113 个方法、种子和工作点的主表、164 项配对比较、逐物种评分、主/换 IR/双无动作参照的 625 点谱、432 个标定方向、形状/SI、两类 FROC、机制回放、效率、图源及实际项目源码。评分输入和历史冻结谱复用已有 V2 快照，补充历史换 IR 谱保存在本轮 archive 目录。数组保留范围和复制来源逐项登记。[产物清单](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/artifact_manifest.csv) · [CPU 复算](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/tools/replay_physpec.py)

为控制公开快照体量，事件重渲染、K1/K2、Gaussian 和 rawU0 的诊断谱数组随完整评审包保管，公开其源表与原解压核验收据。完整训练权重、部署库和运行日志在维护者保存的本轮评审归档中。公开数值复算覆盖主谱、配对统计、合法标定、固定谱 FROC 和形状/SI。

上述开发快照中的 274 件外部候选保留当时的筛选状态。完整外部实验的结果和解释见 12 月 11 日的 Table 4。[12 月 9 日名册](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/external_registry.csv) · [Table 4 最终报告](../reports/table4-external.md)

## 来源与代码归属

科学数据来源为Zhu与Tadesse的SpectroGen补充材料和其中引用的RRUFF谱库。本仓库的160件评分输入是按已说明配对、划分与有效域规则生成的研究输入，标本身份、原始波数及掩码随文件保存。上游模型参照为`allthingsraman/Raman-generation`的固定版本`74869bf8c0db0a0178c769650efff4640b17b198`，上游声明MIT许可。V2代码与评分适配的实际版本随本轮证据保留。[SpectroGen论文](https://doi.org/10.1016/j.matt.2025.102434) · [上游固定版本](https://github.com/allthingsraman/Raman-generation/tree/74869bf8c0db0a0178c769650efff4640b17b198) · [RRUFF](https://www.rruff.net/about/)

物理教师的CRD分析在本轮发布实际分组、教师结果及归一化核验表，结构映射尚有限，理论留出只有两个体系组。每种证据的可复算范围在快照入口中标注。[教师完整配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/paired-teachers-final/README.md)

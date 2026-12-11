# SpecBridge-V2 研究结果

> 历史阶段 · SpecBridge-V2 的代表选择与对照。下文的待办、封存和准入状态仅对应当时。后续已有[外部验证结果](table4-external.md)和[完整进程](../docs/progress.md)。

本页保存 PhySpec-Bridge 之前的 V2 阶段结果。接续的局部动作、双代表三种子和外部预检见 [PhySpec-Bridge 报告](physpec-bridge.md)，跨阶段状态见[研究进程](../docs/progress.md)。

2026-12-09，运行 `sbv2-next-20261209`。正式实验已在单张 Tesla V100 上完成，CPU 同时完成评分、同检索强对照、CRD、补窗、风险和元数据审查。任务停止于可复算研究结果。原工作区归档为 `sbv2-next-20261209-evaluation-r2.zip`，本仓库发布其中的核心结果、逐标本预测及评分代码。[任务与裁定](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/specbridge-v2/README.md) · [产物范围](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/README.md)

## 研究问题与判据

由实测 IR 生成相对 Raman，在同一条发布谱上对冻结 B、B_G 同时降低 RMSE、提高整体峰 F1。160件、88种沿用原四折，每折66种训练，其余22种按11/11双向适配评分。主点为 `fp130`，次点 `fp100`，`raw050` 审计。检峰突出度固定.10，一对一匹配容差8 cm⁻¹。RMSE、F1、召回和FP均按种等权，Top-1使用72查询、38种。[协议](../docs/study-protocol.md)

## 第一张主表及主线开发结果

下表来自种子2026的实际 `fp130` 发布谱。前四行是供体与 M2 的2×2主表，S1b在读取本轮效果前已指定为后续公共底图。

| 2026 发布臂 | 宏 RMSE | 宏峰 F1 | 实际 FP/谱 | 宏召回 | 困难峰命中 | Top-1 |
|---|---|---|---|---|---|---|
| S0 | 0.127271 | 0.167681 | 1.065909 | 0.125354 | 0/341 | 36.84% |
| S0p | 0.126661 | 0.175614 | 1.212311 | 0.132370 | 4/341 | 42.11% |
| S1a | 0.126875 | 0.124570 | 0.849432 | 0.090588 | 0/341 | 37.72% |
| S1b | 0.127744 | 0.093112 | 0.647159 | 0.065332 | 5/341 | 39.47% |
| S2 | 0.127028 | 0.080916 | 0.607955 | 0.057428 | 5/341 | 35.53% |
| birth-off | 0.127004 | 0.081042 | 0.615909 | 0.060915 | 6/341 | 35.53% |
| S3a | 0.126947 | 0.098263 | 0.582197 | 0.072281 | 6/341 | 37.72% |
| S3b | 0.126951 | 0.098263 | 0.582197 | 0.072281 | 6/341 | 37.72% |
| S4 | 0.127116 | 0.092675 | 0.606629 | 0.065441 | 0/341 | 40.79% |

两种供体加入M2后都减少假峰，也降低F1。S0′→S1b 的ΔRMSE为+.001083、ΔF1为−.082503、ΔFP为−.565152/谱。S1a固定幅度换IR时，正确IR新增30、丢失25个真峰；S1b新增22、丢失21。等总峰面积、零移位对照和共同命中峰心误差均另存，移动量与是否改对分别记录。[完整四格含次点与审计](../results/development/v2_matrix_2x2.csv) · [逐峰配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/seed-2026/matrix_2x2_paired.csv) · [M2活动](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/m2_activity.csv)

## 第二张主表与新生峰代价

等步数无新生、Birth-NMF和Birth-LISTA分别对应 `birth-off`、`S3a`、`S3b`。三者从同一S1b起步，联合阶段各400次更新，NMF和LISTA共用字典与候选。S2默认5%同折B。

NMF与LISTA的整体F1均为.098263，高于独立训练的birth-off .081042。但各自同权关闭新生后，两个主工作点的真峰命中和FP均完全相同。341个困难真峰中172个邻近字典候选、129个邻近合法发布波段候选，两个臂实际放行新生事件均为0，最终各命中6个困难峰。这组差异无法归因于已发布的新生事件。

相对独立训练的birth-off，两臂全谱均新增12、丢失4个真峰，原始FP由92降至84。`[800,1200)` 内各新增2、丢失2个，FP由29降至27，但物种等权的带内FP/谱增加.001705。所有160件均进入分母，341只对真峰清单计数，FP按未匹配预测峰中心归带。[新生完整配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/birth_paired.csv) · [未匹配预测中心](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/seed-2026/unmatched_predictions.csv) · [候选流向](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/review/birth_flow.csv)

## 同检索强对照与底座

S4在160件中改变了8件密度校正供体。`fp130`的RMSE/F1/实际FP为.127116/.092675/.606629。相同检索下，正幅度供体为.126647/.176183/1.194508，重新标定的10%B混合为.124358/.182876/1.188447、Top-1为43.42%。后者相对神经S4每谱多.581818个FP，应同时评价检峰收益与误报代价。[同检索对照](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/seed-2026/controls/S4/summary.csv)

Pure-1D-Phys与B-PhysEvo-V2各四折、每折750步，原谱RMSE/F1/实际FP为.130141/.055185/1.382197和.127137/.065478/1.141856。Pure的原谱实际FP超过1.3。两臂均未相对B/B_G实现双胜，保留事前共同底图。[底座端点](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/surgery-points/surgery_endpoint_table.csv) · [物种配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/paired-teachers-final/surgery_paired.csv)

## 物理教师、缺带与风险

九教师设置各四折，从同一折S1b检查点和相同优化器起态各执行400次实测更新。Raw、Schur各配三组秩与方向范数匹配的伪教师。两种真教师相对无教师各新增3、丢失6个真峰，F1 .100989→.096219。固定其余读出，仅替换真教师位移核，均新增0、丢失3峰，共同峰中心MAE 4.794→4.930 cm⁻¹。真教师对匹配伪教师均值未显示稳定实测纠偏优势。[逐项真伪配对结论](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/paired-teachers-final/README.md)

43条历史CRD中26条原条件亏秩，按广义化学、近结构和接触风险筛查后准入34条，18条训练、16条留出。留出仅2个联合体系组，理论区间的解释范围受此限制。五种单窗策略共用冻结实测模型，0%缺带无窗可补，10%/25%/40%下联合相对固定与随机的F1区间均跨零。三特征风险代理对旧代理的各档AURC差区间均跨零。[CRD分组](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/theory/crd_groups.csv) · [补窗配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/observations/window_paired.csv) · [风险源表](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/risk-refresh/risk_aurc.csv)

## 代表锁定、三种子与消融

训练侧规则锁定神经代表S1a、强简单代表S0及唯一部署S0@fp130。S0内层实际FP为1.251768/谱，S0′为1.357639/谱，后者超预算。按外折0三组留种记录检查的一次科学修复未触发。全88种部署的发布增益为.75，开发折外标定实际FP为1.182955/谱。[训练侧选择](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/representative_selection.csv) · [锁定](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/lock.json) · [修复决定](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/repair.json)

| 种子 | 代表 | 宏 RMSE | 宏峰 F1 | 实际 FP/谱 | Top-1 |
|---|---|---|---|---|---|
| 2026 | S1a | 0.126875 | 0.124570 | 0.849432 | 37.72% |
| 2026 | S0 | 0.127271 | 0.167681 | 1.065909 | 36.84% |
| 2027 | S1a | 0.127040 | 0.129327 | 0.832008 | 36.84% |
| 2027 | S0 | 0.127271 | 0.167681 | 1.065909 | 36.84% |
| 2028 | S1a | 0.127787 | 0.099539 | 0.803977 | 34.65% |
| 2028 | S0 | 0.127271 | 0.167681 | 1.065909 | 36.84% |

种内跨种子平均配对差后，物种为统计单位。主点神经对B/B_G的四项98.75%区间，与神经对简单的两项Holm比较分别结算。

| 对照 | 终点 | 神经减对照 | 配对区间 | Holm p |
|---|---|---|---|---|
| B | rmse | +0.000598 | 98.75% [-0.003549, +0.004708] | NA |
| B | macro_f1 | +0.066844 | 98.75% [+0.029400, +0.109356] | NA |
| B_G | rmse | +0.000567 | 98.75% [-0.003616, +0.004812] | NA |
| B_G | macro_f1 | +0.060205 | 98.75% [+0.018359, +0.105739] | NA |
| S0 | rmse | -0.000037 | 95% [-0.000979, +0.000979] | 0.942406 |
| S0 | macro_f1 | -0.049869 | 95% [-0.071198, -0.030343] | 0.000200 |

F1改善通过了对两条冻结基线的确认检验，RMSE双胜未通过。相对S0，S1a的F1较低。三种子共用同一开发物种，结论属于开发后锁定配置的稳定性复核。[确认原值](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/confirmation_scores.csv) · [逐种配对](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/confirmation_species.csv) · [区间](../results/development/v2_confirmation_contrasts.csv)

S1a的去位移消融在fp130得到.127083/.115521/.779545，去增益为.127190/.125271/1.040152。去增益略提高F1并多.190720个FP/谱。14/40/80/120对训练规模均满足四折可估条件，S1a的F1为.060213/.053616/.139776/.124570，均低于同规模S0，实际FP也均较低。[单开关配对](../results/development/v2_ablation_paired.csv) · [少配对源表](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/paired_data_curve.csv)

固定谱FROC只扫描检峰突出度，事件重渲染FROC按事前规定的一维双阈路径扫描，两者分别标实际冻结点，并保留全预算donor-only。主点评分使用实际发布谱。[FROC图源](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/froc_source.csv)

## 尚缺的证据

19件／18个归档种完成独立元数据预筛，当前合格独立种为0，Raman保持封存。至少10个独立新种且所有方法纯IR预测封存后才可一次性确认。2027/2028缺同种子B200+50，额外预算比较记为不可估计。[队列回执](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/auxiliary/seed-2026/cohort/DONE.json)

下一轮需要在训练种内解释误删真峰与候选未发布的原因，并补齐独立数据的别名、结构与接触史证据。当前论文主张应保留这些限制。[后续决策所需证据](../docs/progress.md)

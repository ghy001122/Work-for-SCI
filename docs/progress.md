# 研究进程与主张状态

**2026-12-23 · SpectroFlow-DHO 已冻结。** 先看[研究报告](../reports/spectroflow-dho.md)和[本轮汇总证据](../evidence/spectroflow-dho-20261223/README.md)。四退化峰 F1 为 0.170963，较 V5 提高 0.021059，较预设强对照 L 低 0.013651，四折均为负。相对 L 少 14 次命中、多 39 个误报。L+ 底谱与后续神经编辑均有损失。两个已揭盲外部队列达到绝对 F1 线，全部 394 件均未执行编辑。G1 至 G5 都有未达主项，独立新种未测。英文初稿完成数字核查，尚未投稿。

[32 个核心方法与对照](../evidence/spectroflow-dho-20261223/tables/systems.csv) · [动作与独立峰](../evidence/spectroflow-dho-20261223/tables/identities.csv) · [外部](../evidence/spectroflow-dho-20261223/tables/external.csv) · [换谱](../evidence/spectroflow-dho-20261223/tables/swaps.csv) · [全部判据](../evidence/spectroflow-dho-20261223/tables/goals.csv)

**2026-12-23 · SpectroFlow-V5 已完成。** 四折各五轮内选、三种子集成、三组重训消融、88 种部署重拟、冻结评估和英文研究稿均已完成，尚未投稿。正常和四退化 F1 分别为 0.20018 和 0.14990。相对起始谱 S，退化面板少报 9 个假峰，也少命中 9 次、少覆盖 9 个独立峰。三项误报约束仅通过一项。必达 14/58，合计 14/70，另列目标 1/3。Tier-1 和 Tier-2 都未通过，继续保留原版 PhysRoute-Former。

[研究问题与归因](../reports/spectroflow-v5.md) · [候选为何落选](../evidence/spectroflow-v5-20261223/tables/oracle_summary.csv) · [70 项及额外目标](../evidence/spectroflow-v5-20261223/tables/scientific_targets.csv) · [公开复算](../evidence/spectroflow-v5-20261223/README.md)

**2026-12-21 · SpectroFlow-ID+ 已完成。** 20 轮训练侧选择、四折重拟、三组消融、冻结评分和英文研究稿已完成，尚未投稿。主判 13/46，严格附加 6/7，冲刺 0/8，新增挑战 0/4。Tier-1 和 Tier-2 均未通过。保留此前冻结的 PhysRoute-Former。当时的研究重点是测定神经编辑在何时增加新的真实峰、何时只提高重复检出、何时损害已有命中。

[ID+ 报告与归因](../reports/spectroflow-id.md) · [五张主表和全部补表](../evidence/spectroflow-id-20261221/tables/README.md) · [复算 ID+ 结果](../evidence/spectroflow-id-20261221/README.md) · [历代方法](background-and-methods.md)

**截至 2026-12-18 的记录。** **Ω、Δ 和锁定后的诊断均已结束。保留原版 PhysRoute-Former。** 两轮各有 46 个主判，Ω 通过 7 个，Δ 通过 12 个。Δ 四退化对父谱 S 净增 2 次真匹配，按标本与参考波数去重后少覆盖 15 个峰。排序、首选和实收的差距是目前论文证据最完整的部分。新种试验已完成一次，所有已评分队列之后只能用于回顾。

[综合评审与写作边界](../reports/spectroflow-omega-delta.md) · [逐项判断](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/comparison.csv) · [英文主稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) · [英文补充](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) · [表图和复算](../evidence/spectroflow-omega-delta-20261218/README.md) · [上一次 Repair](../reports/spectroflow-repair.md) · [首次外部 Table 4](../reports/table4-external.md)

## 阶段演进

| 阶段 | 已完成的工作及得到的证据 | 入口 |
|---|---|---|
| v2.0 数据与早期原型 | 建立同标本配对、物种隔离与统一数值评估。小样本峰监督能拟合训练材料，旧开发代表谱没有恢复可检出的峰。 | [数据与证据](data-and-evidence.md) |
| v2.0 缺带对照 | 历史 19 测试种的低端 25% 遮挡下，训练侧连续遮挡使 RMSE 从 .11907 降至 .10883，峰 F1 从 .09998 降至 .08581，联合目标未过。 | [任务与评估协议](study-protocol.md) |
| SpectroGen v3.2 | 冻结 B、B_G 与真实漏峰。B 与异种供体共同漏 599/794 个真峰，扩展供体后仍有 341 个真峰无邻近候选。TG+G 和仅输运的三种子峰 F1 改善，RMSE 同时区间覆盖零。 | [v3.2 实测复核](../reports/spectrogen-v32.md) |
| v3.2 等预算续训 | B 追加 50 轮后 RMSE/F1 为 .12567/.09729。TG+G 相对 B200+50 的 RMSE 配对差 −.00344，95% 区间［−.00674, −.00028］，F1 差 +.05565，区间［−.00159, +.11549］。 | [预算对照](../reports/spectrogen-v32.md) |
| SpecBridge-X Sprint 1 | 单 V100 六项冒烟、四旗舰、两套检索对照、七格教师、理论与实测补窗、三项底座及四个 F3 机制旁支完成，Pure-1D 续训到 200/250 轮。 | [Sprint 1 报告](../reports/specbridgex-sprint1.md) |
| SpecBridge-V2 开发 | 完成供体×M2 四格、S2、等步数关闭/NMF/LISTA 新生、S4 重排、两种底座手术、九教师×四折、五策略补窗、风险和队列审查。 | [V2 结果](../reports/specbridge-v2.md) |
| V2 锁定与复核 | 神经代表 S1a、简单代表及部署 S0 完成 2026/2027/2028 复核，必要消融和 14/40/80/120 对曲线齐备。F1 对 B/B_G 的区间为正，RMSE 跨零。 | [确认](../evidence/specbridge-v2-20261209/execution/reports/confirmation_contrasts.csv) · [V2 锁](../evidence/specbridge-v2-20261209/execution/lock.json) |
| PhySpec-Bridge 动作建模 | S0′、S4 两底图完整/无查询 PhyPeak-Net，S0′ 上 PeakAct-Attn，先验/线性、PLS2 与三个经典 1D 网络完成。按实际谱结算双无动作参照和换 IR。 | [实际工作点](../evidence/physpec-bridge-20261209/tables/workpoints.csv) · [逐峰账](../evidence/physpec-bridge-20261209/result/action_paired.csv) |
| PhySpec-Bridge 锁定和确认 | 神经/简单/无查询三种子、等步数去谐波、K 与线型同权回放、真实 B 背景、物理侧表和效率实测完成。唯一修复门控保留原版。 | [配对确认](../evidence/physpec-bridge-20261209/tables/paired_contrasts.csv) · [本轮锁](../evidence/physpec-bridge-20261209/result/lock_physpec.json) |
| PhySpec-Bridge 可复算交付 | 完整评审包解压核对 113 个工作点、432 个标定方向、四项主区间和四项机制 Holm。公开快照提供主谱、代码、统计与 CPU 复算入口，十角色部署拟合完成。 | [归档核验](../evidence/physpec-bridge-20261209/result/replay/evaluation_zip_verification.json) · [公开复算](../evidence/physpec-bridge-20261209/README.md) |
| 外部协议修订与封存 | 在读取历史数值前锁定分档、名单与主比较。历史 160 对 IR 全部通过，判为 A 档。原注册 305 种／394 件／736 条。两件降序 IR 导致 B 及四个依赖角色缺失，揭盲前批准保留原规则和原始分母。 | [协议](../evidence/physpec-table4-20261211/protocol.json) · [封存回执](../evidence/physpec-table4-20261211/predictions/PARTIAL_SEALS.json) |
| 外部评分与复算 | 复用十角色，零重训、零外部适配。一次揭盲后 736 条实测目标均可评分，主比较取 734 条共同观测。两条复算路径均重建 240 行绝对指标、16 行配对比较和 120 行波长校正结果。 | [评分后状态](../evidence/physpec-table4-20261211/external/registration_status.json) · [原始成员复算](../evidence/physpec-table4-20261211/verification/original_members.json) |
| 历史 27 候选回放 | 重建三个种子 480 条 S4_B10 恒等谱，最大逐点差 6.66×10⁻¹⁶。历史确定性配准三种子 F1 为 0.20651，TP 107/106/106。 | [历史逐种子](../evidence/logphymoe-sprint-20261212/tables/frozen_three_seed_history.csv) |
| LogPhyMoE 训练侧诊断 | Fold-0 的 66 种／120 件按三组留出，2×3 候选诊断、三组置换与候选效用事后最优。各折独立选择相同框架的合法候选分支。 | [六格与源表](../evidence/logphymoe-sprint-20261212/reports/STEP1_DIAGNOSTIC.md) |
| LogPhyMoE 神经与轻量四折 | Seed 2026 完成 Transformer、等信息 MLP、Lite 和两档发布。Transformer F1 为 0.18426，MLP 为 0.18822，预选确定性对照为 0.20578。Lite 的 FP 与 Top-1 未通过替代门槛。 | [主表](../evidence/logphymoe-sprint-20261212/tables/table1_main_comparison.csv) · [模型选择](../evidence/logphymoe-sprint-20261212/reports/MODEL_SELECTION.md) |
| 锁定后压力与外部回顾 | 五种输入条件×三方法×两工作点。旧共同队列新模型 F1 为 0.11450，另列两件坐标修复。全部外部结果属于已揭盲档案的回顾。 | [源表与分母](../evidence/logphymoe-sprint-20261212/tables/table3_stress_and_retrospective.csv) |
| LogPhyMoE-Sprint 论文资产与复算 | 四表四图、25 检查点、4,073 项数值核对、20,952 物理映射重建、2,560 个权重发布决定重放。 | [研究裁决](../reports/logphymoe-sprint.md) · [复算入口](../evidence/logphymoe-sprint-20261212/README.md) |
| RPA-Former 幅度与观测一致检索 | 沿用冻结供体身份的幅度修复在 Mask10 改善了检峰。Mask25 触界从 157 降到 1，零检出从 80 增到 103。共同域检索在四折中的一折入选。 | [幅度诊断](../evidence/rpa-former-20261212/reports/STEP1_DIAGNOSTIC.md) |
| RPA-Former 四折与部署 | 两个工作点、五工况和匹配 MLP 齐备。完整模型与所选锚点的正常 F1 持平，神经增量未过晋级线。全 88 种部署再次实例化强确定性对照，并在 303 种共同外部队列上回顾评分。 | [主表](../evidence/rpa-former-20261212/tables/table1_main_comparison.csv) · [外部源表](../evidence/rpa-former-20261212/tables/table4_retrospective_risk.csv) |
| PhysRoute-Former | 检索与幅度联合修复后，Mask25 交叉回放由 9 个真峰提升到 67 个。三专家整谱选择优于原配准的四退化均值；内部神经增量集中在少数物种，外部部署没有改变规则决策。 | [机制](../evidence/physroute-former-20261213/reports/MECHANISM_REPORT.md) · [选择记录](../evidence/physroute-former-20261213/reports/MODEL_SELECTION.md) · [权重重放](../evidence/physroute-former-20261213/validation/weights_cpu.json) |
| 2026-12-14 · 物理动作与强规则 | 逐折内选 H7/H7/G7/G7。四折分别完成图模型与同信息 MLP 各一条六轮轨迹，0、3 折未过正常保护，回退原版。1、2 折重拟后完成双向标定。 | [菜单判定](../evidence/physroute-dapom-20261214/tables/inner_menu_gate.csv) · [检查点与阈值](../evidence/physroute-dapom-20261214/tables/train_trials.csv) |
| 2026-12-14 · 七动作结果 | 主点退化宏峰 F1 为 0.14462，原版为 0.15175。相对动作未发布。A/B/S 全部未过，无新增外部模型。 | [四步分解](../evidence/physroute-dapom-20261214/reports/FOURSTEP.md) · [配对表](../evidence/physroute-dapom-20261214/tables/official_paired.csv) · [谱级复核](../evidence/physroute-dapom-20261214/validation/from_spectra.json) |
| 2026-12-14 · PSG 跨供体峰生成 | 四折完成 8 条基础轨迹、4 条局部抑制对照和 3 次重拟。PSG 在折 2、3 启用，匹配 MLP 仅折 2 启用。 | [选择记录](../evidence/physroute-psg-20261214/reports/MODEL_SELECTION.md) · [核验](../evidence/physroute-psg-20261214/validation/selection.json) |
| 2026-12-14 · PSG 正式检验 | 四退化保留 291 个真峰，新增 0，FP 550。两条替代路径均未通过。两档工作点各有两种预算，八个封存文件全部核对。 | [逐半折门限](../evidence/physroute-psg-20261214/tables/release_counts.csv) · [谱级复核](../evidence/physroute-psg-20261214/validation/from_spectra.json) · [权重复核](../evidence/physroute-psg-20261214/validation/weights_cpu.json) |
| 2026-12-16 · PhyEx-Former v2 选择 | 16 条训练轨迹，64 个检查点。折 0 留原版，折 1、2 重拟，折 3 仅一级；按 11/11 种交叉标定，再封存两个工作点。 | [内选比较](../evidence/phyex-former-v2-20261216/tables/inner_funnel.csv) · [标定复算](../evidence/phyex-former-v2-20261216/validation/selection.json) · [权重重放](../evidence/phyex-former-v2-20261216/validation/weights_cpu.json) |
| 2026-12-16 · 响应修复与实际发布 | F 相对原版净增 9 次真命中，保留 290/291，唯一三专家外恢复来自抑制显峰。两种同池简单排序的 F1 点估计均高于 F。 | [增失清单](../evidence/phyex-former-v2-20261216/tables/primary_peak_changes.csv) · [配对表](../evidence/phyex-former-v2-20261216/tables/table2_paired.csv) · [从封存谱重检](../evidence/phyex-former-v2-20261216/validation/from_spectra.json) |
| 2026-12-16 · SpectroFlow 模型和对照 | 四折 44/22 轮换内选，三种子概率平均，原版 R 与固定 P、W、Smooth、MLP 同表。A/A/D/E 配置进入四折，未选神经形变。 | [选型](../evidence/spectroflow-20261216/tables/paper_S2.csv) · [逐观测](../evidence/spectroflow-20261216/tables/views.csv) |
| 2026-12-16 · SpectroFlow 核心与压力 | 退化 F1 为 0.152820，四类压力 F1 为 0.141441。末折相对 W 的 41 次净损失中，40 次集中在与单供体 D 相同的底谱。 | [判据](../evidence/spectroflow-20261216/tables/targets.csv) · [失败定位](../evidence/spectroflow-20261216/tables/fold3_notes.md) |
| 2026-12-16 · 固定候选与正式恢复 | 两种条件流在固定提案中各净增 8 次匹配。正式输出在三专家四工况全漏的 537 个身份中恢复 7 个。 | [固定候选](../evidence/spectroflow-20261216/results/g3/fixed_summary.csv) · [正式实例](../evidence/spectroflow-20261216/tables/recovered.csv) |
| 2026-12-16 · 外部回顾与补测模拟 | 303/305 种 F1 为 0.103859/0.106183。每工况模拟完整恢复 25% 标本相对随机提高 0.013518，区间跨零。 | [迁移](../evidence/spectroflow-20261216/tables/paper_4.csv) · [补测](../evidence/spectroflow-20261216/tables/paper_5.csv) |
| 2026-12-16 · SpectroFlow-Repair 核心 | Smooth 上的受保护编辑与同输入 MLP 分别为 0.162501 与 0.164438。Smooth 为 0.164440。注意力未超过这两个对照。 | [全精度成绩](../evidence/spectroflow-repair-20261216/tables/performance.csv) · [配对](../evidence/spectroflow-repair-20261216/tables/paired.csv) |
| 2026-12-16 · 峰恢复机制 | 三专家全漏 537 个身份中，403 个可达、5 个排第一、1 个最终恢复。两次损失都来自低于保护线的匹配。 | [五事件](../evidence/spectroflow-repair-20261216/tables/event_probe.md) · [候选](../evidence/spectroflow-repair-20261216/tables/menu.csv) |
| 2026-12-16 · 尺度与条件生成 | 7,169 个有支持候选的平均原始成功概率从 72.33% 调整到 10.61%，实测 11.20%。固定 208 提案两种流各净增 3，回归净增 9。 | [校准与固定提案](../evidence/spectroflow-repair-20261216/tables/g3_notes.md) |
| 2026-12-16 · 压力、外部与补测 | 四类压力 0.172317。外部 303/305 种均为 Smooth 输出。恢复四分之一完整 IR 时新排序相对随机 −0.004397。 | [压力与外部](../evidence/spectroflow-repair-20261216/tables/paper_S3.csv) · [补测](../evidence/spectroflow-repair-20261216/tables/voi_note.md) |
| 2026-12-17 · SpectroFlow-Ω | 三轮内选、四折、部署和三个种子完成。相对同轨 S 新增 4、丢失 15、FP 减少 19。主判 7/46。 | [Ω 原判](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/FINAL.md) · [选择](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/selection_feasibility.csv) · [原稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) |
| 2026-12-17 · SpectroFlow-Δ | 三配方共 99 次神经拟合，3,175 条内选记录。正常 0.204029，四退化 0.157664，主判 12/46。对 Rule 多 8 TP、51 FP。 | [Δ 原判](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/FINAL.md) · [源表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core.csv) · [配对](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_paired.csv) |
| 2026-12-17 · 同档案新种 | 与旧的 303/305 种嵌套回顾分开。8 种 9 件、45 个峰按原协议评分一次。Δ 对 S 的 F1 差 −0.019444，1 种提高、6 种持平、1 种下降。 | [登记](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/PROTOCOL.md) · [事件](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/UNBLIND_EVENT.json) · [实测](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/RESULTS.md) |
| 2026-12-17 · 锁后机制分解 | 536 条可判别视图上，混合相对物理分 AUC +0.029612，首选安全率 −0.032813。固定五动作检索宏上限 50.8772%，低于预定 51.5%。 | [解释](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/README.md) · [分段](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/ranking_depth.csv) · [检索](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/gallery_check/check.csv) |
| 2026-12-18 · 冻结交付 | 复算两轮 92 个主判值，最大绝对差不超过 1.57×10⁻¹³。两个算法未过验收，停止扩网。 | [交付](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/DELIVERY.md) · [复算回执](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/receipts/20261217T160623775988Z/verification.json) · [表内数值](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv) |
| 2026-12-21 · ID+ 内选与重拟 | 四折各跑 A1、A2、A3 和两条定向追加，按本折留块指标锁定 A4_NOISE、A3、A1、A2。四票均分，88 种部署取 A1。神经组件采用 2026、2027、2028 三种子。 | [20 轮记录](../evidence/spectroflow-id-20261221/scores/inner_trials.csv) · [锁定配方](../evidence/spectroflow-id-20261221/locks/) · [选择代码](../evidence/spectroflow-id-20261221/src/study.py) |
| 2026-12-21 · ID+ 主评估 | 正常 F1 0.22055，四退化 0.14433，四类压力 0.16646。四退化对 S 少 49 次命中、136 个假峰，丢失 27 个独立身份、新增 3 个。 | [同轨比较](../evidence/spectroflow-id-20261221/tables/T1.csv) · [逐项验收](../evidence/spectroflow-id-20261221/replay/all_gates.csv) · [配对区间](../evidence/spectroflow-id-20261221/scores/paired_f1.csv) |
| 2026-12-21 · 失败分析 | 弱峰衰减净损失 52 次匹配，整谱替换净增 3 次，加峰 0 次。移除衰减并重拟后退化 F1 提高到 0.16211，正常误报超线。 | [动作](../evidence/spectroflow-id-20261221/tables/TS17.csv) · [消融](../evidence/spectroflow-id-20261221/tables/TS13.csv) · [峰身份](../evidence/spectroflow-id-20261221/tables/T3.csv) |
| 2026-12-21 · 外部与补测 | 两个嵌套回顾队列均少 61 次匹配。25% 补测相对随机提高 0.00381，区间跨零。没有新盲测。 | [跨波长](../evidence/spectroflow-id-20261221/tables/TS27.csv) · [补测](../evidence/spectroflow-id-20261221/tables/T5.csv) · [复算](../evidence/spectroflow-id-20261221/README.md) |
| 2026-12-23 · V5 全频生成 | 四折依次选择 E_SCALE_UP、D_MASK_STRESS、C、C。部署票决为 C。退化 F1 较 L 低 0.03471，10 dB 白噪贡献差距的 83.97%。 | [选择记录](../evidence/spectroflow-v5-20261223/tables/inner_screen.csv) · [同面板对照](../evidence/spectroflow-v5-20261223/tables/T1.csv) · [噪声](../evidence/spectroflow-v5-20261223/tables/T2.csv) |
| 2026-12-23 · 从候选到最终发布 | 候选覆盖 65 个旧菜单以外的独立峰，最终仅保留 2 个。640 个视图中有 87 次机会可在不丢 S 命中、不增误报下多找回真峰，实际选中 0 次。 | [候选增量](../evidence/spectroflow-v5-20261223/tables/beyond_menu.csv) · [最终身份](../evidence/spectroflow-v5-20261223/tables/T3.csv) |
| 2026-12-23 · 外推与补测 | 303/305 种回顾队列相对 S 分别少命中 49/51 次。全局 25% 模拟补测低于随机，同时增加 23.3 个预期误报。 | [外推](../evidence/spectroflow-v5-20261223/tables/external_summary.csv) · [补测](../evidence/spectroflow-v5-20261223/tables/T5.csv) |
| 2026-12-23 · DHO 内选与单峰编辑 | 将旧六槽与 V5 五路提议交给 BiMode-TransportFormer。四折选择 R1、R3、R1、R2，部署 R1_BASE。三种子含对照共 423 次拟合。 | [训练统计](../evidence/spectroflow-dho-20261223/study.json) · [内选](../evidence/spectroflow-dho-20261223/tables/folds.csv) |
| 2026-12-23 · DHO 归因 | 168 条退化输入有增益机会，30 条排首位，最终选中 13 条。对 L+，115 次编辑净少 5 TP、多 10 FP。线性头逐条保留 L+。 | [机会](../evidence/spectroflow-dho-20261223/tables/opportunities.csv) · [配对比较](../evidence/spectroflow-dho-20261223/tables/contrasts.csv) |
| 2026-12-23 · DHO 压力与迁移 | 7,200 次噪声输入中九格仅一格点差优于 L。外部两队列均少 3 TP。340 件双波长复核和等数换谱完成，新增合格物种为零。 | [噪声](../evidence/spectroflow-dho-20261223/tables/noise.csv) · [双波长](../evidence/spectroflow-dho-20261223/tables/wavelengths.csv) · [登记](../evidence/spectroflow-dho-20261223/study.json) |

## 后续扩展如何影响论文结论

- DHO 区分底谱选择、候选可达性和真实编辑收益。非唯一性构造给出引入先验的理由。对照没有证实神经网络或阻尼线形的稳定增量。外部指标归于 L+ 的路由，不能作神经编辑跨域成功的证据。[结论与边界](../reports/spectroflow-dho.md)

- V5 把“候选是否包含真峰”和“最终是否选中”落实到逐输入的匹配集合。候选并集、借助答案的最优选择和正式模型在三个层面给出不同数字。由此可以分析候选供给和选择损失。现有对照无法支持同误报成本的全面优势，也未证实序列上下文在退化条件下的独立收益。[V5 结果与限制](../reports/spectroflow-v5.md) · [配对差](../evidence/spectroflow-v5-20261223/tables/contrast.csv)

- 研究版本与文章重点分开。保留原三专家系统，Δ 稿可直接承载误报预算下的峰恢复分析。Δ 相对 S 在 SNR10 提高 0.042916，相对 Rule 提高 0.003724，后者区间跨零。不能把指定条件的系统改善全归给神经排序。历史 537 个全漏身份与本轮同轨 541 个身份分列。[逐峰证据](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/evidence/MECHANISM.md) · [各条件与种子](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/seed_evidence/README.md)
- SpectroFlow-Repair 相对旧系统的退化 F1 差为 +0.009681，删去折 3 后为 −0.010485。相对 Smooth 为 −0.001939，去掉折 2 后为 +0.000173。保留全部折和内选后的真实回退，不以固定探针、种子或已披露外部成绩换主方法。[29 项判定](../evidence/spectroflow-repair-20261216/tables/targets.csv) · [完整数字](../evidence/spectroflow-repair-20261216/RESULTS.md)

- SpectroFlow 的生成器在相同提案上有局部修复能力。诊断回放产生 728 个假峰，超过 560 个上限。内选实际采用物理投影或模板。保留所有失败折和已选动作，补测主点估计仅支持限定预算下的软件模拟。[完整数字](../evidence/spectroflow-20261216/RESULTS.md)
- PhyEx v2 的一级固定修复对照提高 .009643，锁定回退抵消 .006569，二级实际贡献为零。全部真峰增失集中于折 3。可报告响应修复、候选排序和有限复核模拟，不能把一级变化归给二级或宣称稳定跨工况领先。[分解](../evidence/phyex-former-v2-20261216/tables/decomposition.csv) · [各折与工况](../evidence/phyex-former-v2-20261216/figures/fig2_effects.png) · [英文结论](../evidence/phyex-former-v2-20261216/reports/RESULTS.md)

- PSG 从合法训练库提取峰族，对每条新增线约束中心、宽度、面积与原峰保留。两次内选恢复发生在不同物种和工况。锁定后，400 个视图直接回退，另 400 个没有提案过门限。[内选与正式案例](../evidence/physroute-psg-20261214/figures/Fig3.png)
- 逐峰关联显示三专家共同漏掉 2,705 个峰次，其中 2,100 个有几何候选。该统计使用正式评分后的参考位置，支持分析漏峰来源，不能记为新增检出。[关联表](../evidence/physroute-psg-20261214/tables/miss_crosswalk.csv)

- 原版的 12 月 13 日 A 档描述其达到当轮工程条件。对旧 Rule 的内部改进仍成立，四退化 F1 低于 R1（0.15397）、R2（0.15832），也低于后来实测的加强规则 Rule*（0.15330）。原版相较 R2 同时少报 73 个假峰、少找回 25 个真峰。[同口径源表](../evidence/physroute-dapom-20261214/tables/official_summary.csv)
- 七动作图模型的两个启用折在 fp130 的 400 个视图全部用了 Rule* 的输出。两折回退使四折总分与全折 Rule* 不同。相对调制能改变部分可达峰集，两个工作点都没有实际发布病例，形态改善无可评分分母。[逐件表](../evidence/physroute-dapom-20261214/tables/official_samples.csv) · [权重重放](../evidence/physroute-dapom-20261214/validation/weights_cpu.json)
- 最有力的机制证据来自原版检索与幅度交叉回放。后续七动作实验限定了对神经调制增益的主张。独立外部峰 F1 结果仍归于 S4_B10，原版 PhysRoute 的 Table 4 只描述历史回顾。[结论边界](../evidence/physroute-dapom-20261214/LIMITATIONS.md)

## 2026-12-13 原版 PhysRoute-Former 的证据

在同一四折、同一 fp130 上，正常 F1 为 0.21397，四退化平均 0.15175；D、旧 RPA、简单规则、同信息 MLP、固定 R1、R2 的四退化 F1 分别为 0.09140、0.09882、0.13924、0.12848、0.15397、0.15832。相对规则多检出的真峰伴随更多假峰。第 0 折无完全合格配置，按最小违反量锁定；只报告 Seed 2026。按物种配对的结果来自开发评价。[内部源表](../evidence/physroute-former-20261213/tables/Table2_robustness.csv) · [配对差](../evidence/physroute-former-20261213/tables/paired.csv)

外部 303 种共同队列 F1 为 0.11227，与规则逐种全平。开发侧距离阈值保留 164/392 件时为 0.16225，实际 FP/谱从 1.499 升至 1.620，不能把子集结果当作全队列表现。新独立泛化、固定专家全面落后、网络跨种子稳定均无证据。[外部与风险](../evidence/physroute-former-20261213/tables/Table4_transfer.csv) · [英文数字出处](../evidence/physroute-former-20261213/reports/FINAL_PAPER_NUMBERS.md)

## RPA-Former 的历史证据

fp130 下完整模型 F 的正常宏峰 F1 为 0.21609，锚点 A 为 0.21609，single_log D 为 0.21679。F 的四退化平均 F1 相对 D 高 0.00742，95% 描述性区间 [−0.00161, +0.01665]。相对 A 的差为 −0.00035。正常时只编辑 3/160 件，相对 A 净增真峰为零。匹配 MLP 的四退化平均 F1 为 0.10161，完整模型为 0.09882。固定背景交换未通过轻量晋级，主方法继续使用冻结 B。[稳健性源表](../evidence/rpa-former-20261212/tables/table2_robustness.csv) · [配对对照与成本](../evidence/rpa-former-20261212/tables/table3_physics_ablation_efficiency.csv)

全 88 种部署按原选择规则确定的 C 与 D 同为单供体分带对数配准，A 也选出相同谱。在 303 种／392 件／734 条原共同外部队列上，完整模型的并集 F1 为 0.10581，D 为 0.11217。差值的描述性区间跨零。两例坐标修复另报 305 种／394 件／736 条。单一 IR 距离的外部风险排序优于融合分。新预测与风险分封存后才读取本轮评分所用的历史外部测量，证据属已揭盲档案的回顾。[外部配对和覆盖分母](../evidence/rpa-former-20261212/tables/table4_retrospective_risk.csv) · [访问记录](../evidence/rpa-former-20261212/configs/RETROSPECTIVE_ACCESS.json)

## LogPhyMoE-Sprint 的历史证据

相对 S4_B10，Transformer 宏峰 F1 差 +0.00203，描述性 95% 物种配对区间 [−0.03506,+0.03783]，新增／丢失真峰为 12／6，Top-1 高 3.95 个百分点。相对预选确定性对照，F1 差 −0.02152，区间 [−0.06985,+0.02141]。同候选池 Transformer 相对 MLP 的 F1 差为 −0.00396。真实 IR 置换和几何匹配结果支持条件信息与约束候选的作用，对数、跨供体和注意力各自的稳定增益仍待证据。[配对差及胜平负](../evidence/logphymoe-sprint-20261212/tables/table2_core_ablation.csv)

本轮仅新增训练 Seed 2026。未通过晋级和 Lite 替代门槛后按原指令收口，下一步可组织基准重审、受约束候选选择、真峰得失和部署代价的论文主张。外部回顾显示 F1 小幅增加，同时 RMSE 与实际误报增加。旧目标的格式访问和两件降序坐标修复均留有记录。[执行与偏差](../evidence/logphymoe-sprint-20261212/reports/EXECUTION_SUMMARY.md)

该轮外部表比较 B、S4_B10 与锁定的神经模型。后续 RPA-Former 按冻结规则在全开发库上实例化强确定性对照，并为新模型提供同一外部队列的配对差。[Sprint 外部回顾](../evidence/logphymoe-sprint-20261212/tables/retrospective.csv) · [RPA-Former 全量强对照](../evidence/rpa-former-20261212/configs/full_controls.json)

## 旧 Table 4 与 PhySpec 阶段的证据

| 问题 | 最新证据和边界 |
|---|---|
| 开发期神经代表能否同时改善 RMSE 和 F1 | 神经代表对 B/B_G 的 F1 差为 +.100610/+.093971，两项 98.75% 区间均正。RMSE 差为 −.001792/−.001823，两项区间均跨零，联合目标未过。 |
| 开发期动作是否优于同供体底图 | 相对同 c/g 无动作，F1 下降 .029732（Holm p=.011999），FP 减少 .085480/谱。相对强简单代表，RMSE 高 .000443、F1 低 .029382。 |
| 当前 IR 是否支撑困难峰恢复 | 神经代表固定底图换 IR 的 ΔF1 为 −.010729/+.006169/+.002918，困难峰命中为 2/1/4 个，尚无稳定增益。V2 新生未放行的结果按原阶段保留。 |
| 谐波和背景有什么作用 | 去谐波消融的 F1 区间跨零。真实 B 相对等面积低通使 S4 主点 F1 高 .003437、Top-1 高 5.26 个百分点，困难峰均为 2/341。 |
| 教师、补窗与底座手术 | V2 真教师未显示稳定实测纠偏，联合补窗相对固定/随机的 F1 区间跨零，无供体底座未对 B/B_G 双胜。本轮冻结复用这些结果。 |
| 外部未见矿种上的峰检出 | 主点 S4_B10 的宏峰 F1 为 0.10935，对 B、B_G 的配对差分别为 +0.05248、+0.06856。两项 97.5% 区间下限均为正。F1 优势伴随 8.72% 召回和每谱 1.497 个假峰。 |
| 整谱与神经编辑增量 | S4_B10 的外部 RMSE 对 B、B_G 分别高 0.00223、0.00122。完整神经编辑相对简单代表、同 c/g 无动作底图的 F1 差均为零。 |
| 相对峰高与波长 | S4_B10 的校正减直接误差在 780、785 nm 分别为 +0.00520、+0.00953。两项描述性区间均跨零，主指标分别仅有 21 种／24 件、13 种／15 件可评。 |

## 早期 Table 4 可支持的结论

正文以同一 RRUFF 档案中未见物种的宏峰 F1 为核心，同时给出基线、误报、召回、RMSE 和两个激发条件下的相对峰高误差。补充材料保留全角色结果、逐物种配对值、质量敏感性、失败分母和不可估计项。历史输入 A 档用于解释冻结输入的经验可比性。新档案或新实验室泛化、同等误报下的优势及困难峰归因仍有待独立证据。

原 Table 4 的 736 条目标均已揭盲。后续任何使用这些结果调整模型或阈值的分析，都应标明其开发用途。开发期的 2027、2028 同种子 B200+50 预算对照仍按原缺项记录。[开发证据](../reports/physpec-bridge.md) · [外部登记、配对与结论](../reports/table4-external.md)

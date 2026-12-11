# 研究进程与主张状态

更新于 2026-12-11。**Table 4 的一次性外部验证和两条 CPU 复算已完成。** S4_B10 在 303 个共同物种上达到对 B、B_G 的峰 F1 优效判据。整谱 RMSE 未取得共同改善，实际假峰高于开发标定目标。评审建议冻结本轮实验，转入英文论文写作。[Table 4 报告](../reports/table4-external.md) · [复算入口](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/README.md)

## 阶段演进

| 阶段 | 已完成的工作及得到的证据 | 入口 |
|---|---|---|
| v2.0 数据与早期原型 | 建立同标本配对、物种隔离与统一数值评估。小样本峰监督能拟合训练材料，旧开发代表谱没有恢复可检出的峰。 | [数据与证据](data-and-evidence.md) |
| v2.0 缺带对照 | 历史 19 测试种的低端 25% 遮挡下，训练侧连续遮挡使 RMSE 从 .11907 降至 .10883，峰 F1 从 .09998 降至 .08581，联合目标未过。 | [任务与评估协议](study-protocol.md) |
| SpectroGen v3.2 | 冻结 B、B_G 与真实漏峰。B 与异种供体共同漏 599/794 个真峰，扩展供体后仍有 341 个真峰无邻近候选。TG+G 和仅输运的三种子峰 F1 改善，RMSE 同时区间覆盖零。 | [v3.2 实测复核](../reports/spectrogen-v32.md) |
| v3.2 等预算续训 | B 追加 50 轮后 RMSE/F1 为 .12567/.09729。TG+G 相对 B200+50 的 RMSE 配对差 −.00344，95% 区间［−.00674, −.00028］，F1 差 +.05565，区间［−.00159, +.11549］。 | [预算对照](../reports/spectrogen-v32.md) |
| SpecBridge-X Sprint 1 | 单 V100 六项冒烟、四旗舰、两套检索对照、七格教师、理论与实测补窗、三项底座及四个 F3 机制旁支完成，Pure-1D 续训到 200/250 轮。 | [Sprint 1 报告](../reports/specbridgex-sprint1.md) |
| SpecBridge-V2 开发 | 完成供体×M2 四格、S2、等步数关闭/NMF/LISTA 新生、S4 重排、两种底座手术、九教师×四折、五策略补窗、风险和队列审查。 | [V2 结果](../reports/specbridge-v2.md) |
| V2 锁定与复核 | 神经代表 S1a、简单代表及部署 S0 完成 2026/2027/2028 复核，必要消融和 14/40/80/120 对曲线齐备。F1 对 B/B_G 的区间为正，RMSE 跨零。 | [确认](../results/development/v2_confirmation_contrasts.csv) · [V2 锁](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/lock.json) |
| PhySpec-Bridge 动作建模 | S0′、S4 两底图完整/无查询 PhyPeak-Net，S0′ 上 PeakAct-Attn，先验/线性、PLS2 与三个经典 1D 网络完成。按实际谱结算双无动作参照和换 IR。 | [实际工作点](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/tables/workpoints.csv) · [逐峰账](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/action_paired.csv) |
| PhySpec-Bridge 锁定和确认 | 神经/简单/无查询三种子、等步数去谐波、K 与线型同权回放、真实 B 背景、物理侧表和效率实测完成。唯一修复门控保留原版。 | [配对确认](../results/development/paired_contrasts.csv) · [本轮锁](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/lock_physpec.json) |
| PhySpec-Bridge 可复算交付 | 完整评审包解压核对 113 个工作点、432 个标定方向、四项主区间和四项机制 Holm。公开快照提供主谱、代码、统计与 CPU 复算入口，十角色部署拟合完成。 | [归档核验](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/replay/evaluation_zip_verification.json) · [公开复算](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/README.md) |
| 外部协议修订与封存 | 在读取历史数值前锁定分档、名单与主比较。历史 160 对 IR 全部通过，判为 A 档。原注册 305 种／394 件／736 条。两件降序 IR 导致 B 及四个依赖角色缺失，揭盲前批准保留原规则和原始分母。 | [协议](../results/table4/protocol.json) · [封存回执](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/predictions/PARTIAL_SEALS.json) |
| 外部评分与复算 | 复用十角色，零重训、零外部适配。一次揭盲后 736 条实测目标均可评分，主比较取 734 条共同观测。两条复算路径均重建 240 行绝对指标、16 行配对比较和 120 行波长校正结果。 | [评分后状态](../results/table4/registration_status.json) · [原始成员复算](../results/table4/original_members.json) |

## 当前证据支持到哪里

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

## 论文可支持的结论

正文以同一 RRUFF 档案中未见物种的宏峰 F1 为核心，同时给出基线、误报、召回、RMSE 和两个激发条件下的相对峰高误差。补充材料保留全角色结果、逐物种配对值、质量敏感性、失败分母和不可估计项。历史输入 A 档用于解释冻结输入的经验可比性。新档案或新实验室泛化、同等误报下的优势及困难峰归因仍有待独立证据。

本轮 736 条目标均已揭盲。后续任何使用这些结果调整模型或阈值的分析，都应标明其开发用途。开发期的 2027、2028 同种子 B200+50 预算对照仍按原缺项记录。[开发证据](../reports/physpec-bridge.md) · [外部登记、配对与结论](../reports/table4-external.md)

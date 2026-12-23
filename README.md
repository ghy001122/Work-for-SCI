# 从一条红外谱预测未见矿物种的 Raman 谱

[English](README.en.md) · [本轮研究报告](reports/spectroflow-dho.md) · [历次研究进程](docs/progress.md) · [方法与对照](docs/background-and-methods.md) · [20 张汇总表](evidence/spectroflow-dho-20261223/README.md) · [汇总核验](evidence/spectroflow-dho-20261223/verify.py)

**仅给一件矿物的实测红外谱，能找回同一标本的哪些 Raman 峰，又会凭空多报多少峰？** 我们将整个矿物种留出，用训练库和可见的 IR 预测相对强度谱。评估时重新检测输出谱上的峰，同时追踪同一条实测峰在多次扰动下的去向。读者可以沿着 [数据配对](docs/data-and-evidence.md) → [物种隔离与评分](docs/study-protocol.md) → [方法与对照](docs/background-and-methods.md) → [汇总证据](evidence/spectroflow-dho-20261223/README.md) 核对结论。

## 最新结果 · SpectroFlow-DHO · 2026 年 12 月 23 日

**在四种退化输入上，DHO 的物种宏 F1 为 0.17096，低于预设强对照 L 的 0.18461。** DHO 少命中 14 次，多报 39 个假峰。差值为 −0.01365，整种配对 95% 区间为 [−0.02529, −0.00275]，四个外折方向一致。DHO 高于 V5 和两种本地 SpectroGen 基线，但超过了历史误报上限。现有证据不支持用 DHO 替换 L。

| 同一开发面板 | 正常 F1 | 四退化 F1 | 压力 F1 | 命中 / 误报 | 独立峰 / 重复命中 | 历史三项误报均合规 |
|---|---:|---:|---:|---:|---:|:---:|
| B | 0.04549 | 0.03358 | 0.03107 | 60 / 464 | 37 / 23 | 是 |
| B_G | 0.04685 | 0.03967 | 0.03324 | 79 / 474 | 53 / 26 | 是 |
| S | 0.23015 | 0.15430 | 0.17461 | 291 / 569 | 157 / 134 | 否 |
| Δ | 0.20403 | 0.15766 | 0.17214 | 293 / 535 | 142 / 151 | 是 |
| ID+ | 0.22055 | 0.14433 | 0.16646 | 242 / 433 | 133 / 109 | 是 |
| V5 | 0.20018 | 0.14990 | 0.17194 | 282 / 560 | 148 / 134 | 否 |
| L | 0.23712 | 0.18461 | 0.18162 | 346 / 540 | 180 / 166 | 否 |
| L+ | 0.23712 | 0.17756 | 0.18382 | 337 / 569 | 176 / 161 | 否 |
| **DHO** | 0.20771 | 0.17096 | 0.17407 | 332 / 579 | 175 / 157 | 否 |

计数只覆盖四退化。每种工况先在物种内汇总 TP、FP 和参考峰数，再等权平均 F1。计数总和与物种宏 F1 可能给出不同排序。历史上限为正常宏 FP ≤ 1.171、退化宏 FP ≤ 0.960、退化总 FP ≤ 550。L 自身超过第一项。DHO 本轮另有更严格的退化要求。[系统全表](evidence/spectroflow-dho-20261223/tables/systems.csv) · [配对区间](evidence/spectroflow-dho-20261223/tables/contrasts.csv)

![四退化物种宏 F1、命中与误报、独立峰及 DHO 差值](evidence/spectroflow-dho-20261223/comparison.svg)

[图表与统计口径](evidence/spectroflow-dho-20261223/README.md) · [分折差值](evidence/spectroflow-dho-20261223/tables/folds.csv) · [分工况结果](evidence/spectroflow-dho-20261223/tables/conditions.csv)

## 从候选峰到最终谱，损失发生在哪里？

1. **起始谱的选择。** S 来自训练库供体。L 用 IR 质量判据在投票微移和重构之间切换。新的 L+ 加入缺带与多滞后信息，四退化 F1 降到 0.17756。10 dB 白噪是 DHO 相对 L 差距最大的工况，其中一折 40 次全部走投票分支，编辑器没有改动。[路由分解](evidence/spectroflow-dho-20261223/tables/folds.csv)
2. **单峰编辑。** 上一轮 [V5](reports/spectroflow-v5.md) 在五条整谱间选择。DHO 汇集旧六槽和 V5 五路提名，让 BiMode-TransportFormer 选择保留、等面积换一峰，或仅在空谱上加一峰。640 条退化输入中有 168 条存在能保住原命中并增加真峰的合格动作，30 条把这类动作排在首位，最终选中 13 条。相对 L+，115 次实际编辑净少 5 次命中、多 10 个误报。机会数来自评分后的真值分析。[动作得失](evidence/spectroflow-dho-20261223/tables/actions.csv) · [机会统计](evidence/spectroflow-dho-20261223/tables/opportunities.csv)
3. **神经网络的增量。** 同动作线性头在内部全部保留 L+。DHO 相对它的退化 F1 差为 −0.00660，95% 区间 [−0.01520, 0.00116]。配对高斯重绘只比 DHO 少 1 次命中。没有证据表明网络或阻尼线形带来稳定优势。[归因表](evidence/spectroflow-dho-20261223/tables/contrasts.csv) · [决策汇总](evidence/spectroflow-dho-20261223/tables/decisions.csv)
4. **外部部署。** 已揭盲、相互嵌套的 303 / 305 种队列上，F1 为 0.12552 / 0.12814。两项绝对目标均达到，两组均比 L 少 3 次命中。394 件的最佳编辑分数全部低于部署阈值，DHO 与 L+ 逐点相同。340 件双波长复核和等报峰数换谱支持一定物种相关性，同种不同标本之间尚无明确优势。独立新种入组为零。[外部结果](evidence/spectroflow-dho-20261223/tables/external.csv) · [部署评分](evidence/spectroflow-dho-20261223/study.json)

## 研究进度和证据边界

- **已完成**　四外折、三种子、四配方及消融共 423 次拟合。完成 88 种部署重拟、1,760 条压力输入、7,200 条噪声输入、外部回顾和英文初稿数字核对。科学结果已冻结，尚未投稿。
- **科学结论**　[五组主项](evidence/spectroflow-dho-20261223/tables/groups.csv)均有未达项。本文可量化误报代价、独立峰覆盖及编辑损失。历史面板曾多次用于开发，区间未包含从头重训的不确定性。实际应用仍需 Raman 实测确认。[全部 76 条判据](evidence/spectroflow-dho-20261223/tables/goals.csv)
- **数据来源**　从 [SpectroGen 补充材料](https://doi.org/10.1016/j.matt.2025.102434) 按 [RRUFF](https://www.rruff.net/about/) 标本号重建配对。内部 88 种、160 件、794 个独立参考峰。正常与四种扰动共用同一标本的 Raman 参考。外部数据来自同一档案，不能把两个队列相加。[样本与分母](evidence/spectroflow-dho-20261223/tables/cohorts.csv)

## 核对汇总数字

只需 Python 3.10 或更高版本。按[轻量下载说明](evidence/spectroflow-dho-20261223/README.md)获取本轮目录，在仓库根目录执行。

```bash
python -B evidence/spectroflow-dho-20261223/verify.py
```

程序核对 20 张汇总表的文件摘要，检查各方法的四工况均值、峰身份分解、误报预算、配对点差和 76 项门槛判定。公开材料只给出组级结果，无法从中重建个体记录、重抽配对区间或重新训练模型。`SUMMARY CHECKS PASSED` 表示汇总数字一致，科学目标仍为 `NOT_MET`，独立新种为 `UNTESTED`。

## 项目是怎样走到这一步的

| 研究问题 | 代表工作 |
|---|---|
| 实测配对和物种隔离下，原有方法能恢复多少峰？ | [SpectroGen 复现](reports/spectrogen-v32.md) · [SpecBridge-X](reports/specbridgex-sprint1.md) · [V2](reports/specbridge-v2.md) |
| 训练库检索与配准能带来什么？ | [PhySpec-Bridge](reports/physpec-bridge.md) · [首次外部验证](reports/table4-external.md) · [LogPhyMoE](reports/logphymoe-sprint.md) |
| 网络能否选好一条完整光谱？ | [RPA-Former](reports/rpa-former.md) · [PhysRoute-Former](reports/physroute-former.md) · [七动作](reports/physroute-dapom.md) |
| 只改少量峰能否保护已有命中？ | [PSG](reports/physroute-psg.md) · [PhyEx v2](reports/phyex-former-v2.md) · [SpectroFlow](reports/spectroflow.md) · [Repair](reports/spectroflow-repair.md) |
| 候选排序、首选和实际峰恢复之间发生了什么？ | [Ω 与 Δ](reports/spectroflow-omega-delta.md) · [ID+](reports/spectroflow-id.md) · [历次证据索引](docs/progress.md) |
| 放开候选峰位后，模型能否选到更好的谱？ | [SpectroFlow-V5](reports/spectroflow-v5.md) · [代码与证据](evidence/spectroflow-v5-20261223/README.md) |
| 单峰换位能否保住已有真峰并控制误报？ | [SpectroFlow-DHO](reports/spectroflow-dho.md) · [本轮复核材料](evidence/spectroflow-dho-20261223/README.md) |

[上一版 V5 快照](https://github.com/ghy001122/Work-for-SCI/tree/27a44a30f2bea53f6f93ea7a7f98d1dbb5cfefd2)保留了当时的主张与复算入口。各轮的可用输入、标定与样本接触史有差异。跨轮比较请优先使用同一评估面板。

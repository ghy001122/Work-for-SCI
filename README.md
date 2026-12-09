# Work-for-SCI · NN for Opt

## 从实测 IR 生成未见矿物种的 Raman 光谱

本研究给模型一条实测红外光谱（IR），预测同标本在规定采集条件下的相对 Raman 谱。目标是在训练未见的矿物种上，同时降低整谱 RMSE、提高峰匹配 F1，并量化找回真峰所需付出的假峰代价。模型推理只使用 IR 强度、观测掩码和波数坐标，物种、标本和晶体结构用于配对、分组与统计。

**截至 2026-12-09，SpecBridge-V2 的开发实验、三种子复核、物理教师、补窗、消融和少配对实验已完成。神经代表 S1a 提高了相对冻结 B、B_G 的峰 F1，整谱 RMSE 的确认区间覆盖零，联合目标尚未达到。** 训练侧规则选择 S0 作为当前部署方案。合格独立新种为 0，后续独立确认等待队列准入。

| 阅读目的 | 入口 |
|---|---|
| 理解研究背景、数据来源和方法演进 | [背景与方法名称](docs/background-and-methods.md) |
| 理解任务、物种隔离、标定和评分 | [任务与评估协议](docs/study-protocol.md) |
| 了解对照、数据隔离和结论的研究规则 | [研究规则](docs/research-rules.md) |
| 看清完成了什么、证据支持到哪里 | [研究进程与待解决问题](docs/progress.md) |
| 阅读本轮两张主表、三种子结果与机制结论 | [SpecBridge-V2 结果报告](reports/specbridge-v2.md) |
| 阅读本轮原任务与增量裁定 | [V2 执行规格与裁定](docs/specbridge-v2/README.md) |
| 查精度表、逐标本预测、图源和复算方法 | [本轮证据与重放入口](evidence/specbridge-v2-20261209/README.md) |
| 查历史对照及数据适用边界 | [SpectroGen v3.2](reports/spectrogen-v32.md) · [Sprint 1](reports/specbridgex-sprint1.md) · [数据与证据](docs/data-and-evidence.md) |

## 当前结果

本轮使用 160 件／88 个物种的四折开发数据。每折在 66 个种上训练，22 个种按固定 11/11 名册双向适配与评分。主工作点 `fp130` 的名义预算为每谱 1.3 个假峰，`fp100` 同报，`raw050` 用于审计。实际 FP、RMSE 和 F1 来自同一条发布谱。

| 三种子 `fp130` 配对 | Δ 宏 RMSE［98.75% 区间］ | Δ 宏峰 F1［98.75% 区间］ |
|---|---:|---:|
| S1a − B | +0.000598［−0.003549, +0.004708］ | +0.06684［+0.02940, +0.10936］ |
| S1a − B_G | +0.000567［−0.003616, +0.004812］ | +0.06020［+0.01836, +0.10574］ |

RMSE 越低越好，F1 越高越好。每个物种先跨种子平均配对差，再按物种重抽样。S1a 相对强简单代表 S0 的 F1 低 0.04987，预列两项比较族的 Holm 校正 p 为 0.00020。S0 部署方案使用全部 88 种拟合，发布增益冻结为 0.75。跨种子结果的解释范围为这组开发物种。[原始配对表](evidence/specbridge-v2-20261209/execution/reports/confirmation_contrasts.csv) · [锁定记录](evidence/specbridge-v2-20261209/execution/lock.json)

在密度校正供体 S0′ 上开启 M2 后，假峰从 1.21231 降到 0.64716/谱，F1 同时从 0.17561 降到 0.09311。Birth-NMF 与 Birth-LISTA 在正式主工作点均未放行新生事件，物理教师也未显示实测峰心改善。相同检索下的简单混合保留为强对照，各项真实收益和代价见本轮报告。

![供体与编辑器的实际工作点](evidence/specbridge-v2-20261209/execution/reports/figures/donor_editor_fp130.svg)

## 从已发布预测复算

安装 CPU 评分依赖后，在仓库根目录运行即可复算四项确认区间。输入、原始评分器、三种子预测和冻结基线均在本仓库快照中。

```bash
python -m pip install -r requirements-replay.txt
python tools/replay_v2_confirmation.py --out replayed_confirmation.csv
```

本轮离线复算的点估计与区间上下限均与原归档一致，最大绝对差为 0。两张主表、逐峰变动、未匹配预测峰、三种子评分、教师对照、少配对、消融与 FROC 源数据均可从证据入口浏览。[复算说明与产物范围](evidence/specbridge-v2-20261209/README.md)

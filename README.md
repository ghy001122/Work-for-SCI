# 从一条红外谱预测未见矿物种的 Raman 谱

[English](README.en.md) · [V5 研究报告](reports/spectroflow-v5.md) · [方法与对照](docs/background-and-methods.md) · [研究沿革](docs/progress.md) · [74 张结果表](evidence/spectroflow-v5-20261223/tables/README.md) · [CPU 复算](evidence/spectroflow-v5-20261223/README.md)

**给定一件矿物的实测红外谱，模型能找回同一标本的哪些 Raman 峰？** 我们把整个物种留出，要求模型只凭可见的 IR 信息和训练库预测一条相对强度谱。最终交到使用者手里的谱决定成绩。模型提过多少真峰、在不同噪声下重复检出多少次、最终覆盖了多少个不同的峰，是三个不同的问题。

## 最新结论 · 2026 年 12 月 23 日

**SpectroFlow-V5 打开了全频候选空间，但没有提升相同误报成本下的峰恢复。** SpectroField-Former 在 625 个波数位置预测峰事件，再从五条完整候选谱中选一条。在四种退化下，V5 相对强线性对照 L 少命中 64 次、多报 20 个假峰，物种宏 F1 低 0.03471，配对 95% 区间为 [−0.05980, −0.00970]。四个外折的方向一致。

| 同一评估面板 | 正常 F1 | 四退化 F1 | 压力 F1 | 命中 / 误报 | 独立峰 / 重复命中 | 三项误报均合规 |
|---|---:|---:|---:|---:|---:|:---:|
| B_G | 0.04685 | 0.03967 | 0.03324 | 79 / 474 | 53 / 26 | 是 |
| S | 0.23015 | 0.15430 | 0.17461 | 291 / 569 | 157 / 134 | 否 |
| R2 | 0.20288 | 0.15790 | 0.18165 | 299 / 603 | 145 / 154 | 否 |
| Δ | 0.20403 | 0.15766 | 0.17214 | 293 / 535 | 142 / 151 | 是 |
| ID+ | 0.22055 | 0.14433 | 0.16646 | 242 / 433 | 133 / 109 | 是 |
| L | 0.23712 | 0.18461 | 0.18162 | 346 / 540 | 180 / 166 | 否 |
| **V5** | 0.20018 | 0.14990 | 0.17194 | 282 / 560 | 148 / 134 | 否 |

计数仅指四退化。F1 先在物种和工况内汇总计数，再等权平均。S 是从训练供体得到的起始谱，L 是带输入质量规则的线性基准。L 自身也超过正常误报上限。Δ 和 ID+ 是前两轮神经编辑方法，均满足三项上限。B_G 为本地统一协议重建结果。各方法使用的信息不同，网络本身的贡献另看[同折重训消融](evidence/spectroflow-v5-20261223/tables/T4.csv)。[完整对照表](evidence/spectroflow-v5-20261223/tables/T1.csv) · [配对区间](evidence/spectroflow-v5-20261223/tables/contrast.csv) · [实际误报曲线](evidence/spectroflow-v5-20261223/tables/equal_fp.csv)

### 真峰在哪里丢失了？

- **候选生成。** 上一轮 ID+ 的六个候选位置合计触及 299 个不同的参考峰。V5 所有可选谱合计触及 255 个，其中 65 个在旧菜单之外。最终输出只找回了这 65 个中的 2 个。[峰集合对照](evidence/spectroflow-v5-20261223/tables/beyond_menu.csv)
- **候选选择。** 640 次退化输入中，87 次有候选能完整保留 S 的真命中、不增误报且多找回至少一个真峰。仅 1 次这种候选得分超过 S，最终选中 0 次。这个判断用到了实测 Raman，只能在事后作诊断。[机会与实际选择](evidence/spectroflow-v5-20261223/tables/oracle_summary.csv)
- **最终交付谱。** 相对 S，V5 新找回 2 个独立峰、丢失 11 个，重复命中数仍为 134。低信噪比白噪是另一处瓶颈。10 dB 工况贡献了 V5 相对 L 四退化 F1 差距的 83.97%。[身份增损](evidence/spectroflow-v5-20261223/tables/T3.csv) · [工况分解](evidence/spectroflow-v5-20261223/tables/T2.csv)

![V5 四模块、训练物种与留出物种的关系，以及 12 种方法在正常和退化输入下的峰 F1](evidence/spectroflow-v5-20261223/figures/F1.svg)

图中横线为各方法自身的 95% 区间，虚线标出 L。判断方法间差异使用同一物种上的配对区间。[图源](evidence/spectroflow-v5-20261223/figures/F1.csv) · [全部图与重绘](evidence/spectroflow-v5-20261223/figures/README.md)

## 如何读这项研究

1. **配对与分组。** 按 RRUFF 标本号对齐 [SpectroGen 补充数据](https://doi.org/10.1016/j.matt.2025.102434)。开发面板 88 种、160 件，四折每折留出 22 种。每折其余 66 种内部轮换训练与选型。每个标本有正常、两种缺带和两种噪声输入。[样本来源](docs/data-and-evidence.md) · [评估协议](docs/study-protocol.md)
2. **生成与重检。** 模型估计可见 IR 的可靠性，检索训练供体，预测峰位置与形状，比较保留、微移、柔抑、新生和融合。锁定后在输出谱重检，以 ±8 cm⁻¹ 做一对一匹配。按标本及参考波数跨工况去重。[算法和物理边界](docs/background-and-methods.md)
3. **迁移与补测。** 外部 303 种和 305 种来自同一档案，已揭盲且相互嵌套。两组 V5 相对 S 均少命中。25% 预算模拟恢复完整 IR 的结果也低于等额随机。尚无 V5 的独立新盲验或现场补测证据。[研究报告](reports/spectroflow-v5.md) · [补测](evidence/spectroflow-v5-20261223/tables/T5.csv)

**进度。** 四折各五轮、三个种子、三组重训消融、全训练集部署重拟、冻结后补测、分析及英文研究稿已完成。本轮必达 14/58，全部目标 14/70，额外冲顶 1/3。两个晋级等级均未通过，未替换此前冻结的 [PhysRoute-Former](reports/physroute-former.md)。尚未投稿。可支持的结论集中在峰恢复的代价、噪声依赖和候选选择失效。[逐项判定](evidence/spectroflow-v5-20261223/tables/scientific_targets.csv) · [证据及限制](evidence/spectroflow-v5-20261223/README.md)

## 复核最新结果

已有本仓库副本时，在根目录运行以下命令。只需 CPU。仓库保留历代快照，新访客可按[轻量下载说明](evidence/spectroflow-v5-20261223/README.md)仅获取 V5。

```bash
python -m pip install -r evidence/spectroflow-v5-20261223/requirements.txt
python -B evidence/spectroflow-v5-20261223/verify.py
```

程序从评分记录重算 95 个指标，校验 70 个目标和 3 项额外目标、内层选择、92 行物种配对比较、342 行同件跨波长比较以及两代候选的真峰去向。`REPLAY PASSED` 表示记录一致，`NOT_MET` 表示科学目标未达。公开版不支持从头训练或从实测连续谱重新检峰。[范围清单](evidence/spectroflow-v5-20261223/PUBLICATION_SCOPE.json)

## 项目是怎样走到这一步的

| 研究问题 | 代表工作 |
|---|---|
| 实测配对和物种隔离下，原有方法能恢复多少峰？ | [SpectroGen 复现](reports/spectrogen-v32.md) · [SpecBridge-X](reports/specbridgex-sprint1.md) · [V2](reports/specbridge-v2.md) |
| 训练库检索与配准能带来什么？ | [PhySpec-Bridge](reports/physpec-bridge.md) · [首次外部验证](reports/table4-external.md) · [LogPhyMoE](reports/logphymoe-sprint.md) |
| 网络能否选好一条完整光谱？ | [RPA-Former](reports/rpa-former.md) · [PhysRoute-Former](reports/physroute-former.md) · [七动作](reports/physroute-dapom.md) |
| 只改少量峰能否保护已有命中？ | [PSG](reports/physroute-psg.md) · [PhyEx v2](reports/phyex-former-v2.md) · [SpectroFlow](reports/spectroflow.md) · [Repair](reports/spectroflow-repair.md) |
| 候选排序、首选和实际峰恢复之间发生了什么？ | [Ω 与 Δ](reports/spectroflow-omega-delta.md) · [ID+](reports/spectroflow-id.md) · [历次证据索引](docs/progress.md) |
| 放开候选峰位后，模型能否选到更好的谱？ | [SpectroFlow-V5](reports/spectroflow-v5.md) · [代码与证据](evidence/spectroflow-v5-20261223/README.md) |

[上一版 ID+ 快照](https://github.com/ghy001122/Work-for-SCI/tree/eacd9ebf596b3dc328fb0137c634b9b89ab591a4)保留了当时的报告、表格和复算入口。各轮上游标定、样本接触史及工作点可能不同，比较时请优先使用同一评估表。

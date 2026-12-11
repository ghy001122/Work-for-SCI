# NN for Opt · 怎样用实测 IR 预测未见矿物种的 Raman 谱？

**截至 2026-12-11，外部验证与独立复算已完成。** 在同一 RRUFF 档案内 303 个共同可评分的未见矿物种上，检索融合方案 **S4_B10** 的宏峰 F1 为 **0.10935**，超过两套本机复现的 SpectroGen 基线。找回真峰的同时，假峰也增加。整谱误差、神经编辑增益和激发波长校正各有独立结论。当前评审建议冻结本轮实验，开始英文论文写作。

这个分支面向第一次参与研究的合作者。每篇报告都保留了当时的条件与失败结果。**先读本页和 [论文评审笔记](PAPER.md)，再按问题查表。** 即使只能读取 Markdown，也能从这两页和[外部验证报告](reports/table4-external.md)了解关键结果。

## 从研究问题到主结果

同一种矿物可能有多件标本，同一件又可能在多种激发条件下测量。我们以 **RRUFF 标本号配对，按矿物种隔离与统计**。新标本只提供实测红外谱、有效掩码和波数坐标。供体方法还使用训练库内已有的 IR–Raman 配对。预测对象是相对 Raman 谱，评价同时覆盖整谱误差与一对一匹配的实测峰。

| 研究阶段 | 哪项证据改变了下一步 | 追溯 |
|---|---|---|
| SpectroGen 复现 | 两份 319 行作者清单中只有 105 行标本号原位相同。重建出 224 件、126 种。训练侧 160 件、88 种用于物种隔离的四折开发。B 和最近异种供体共漏 599/794 个真峰。 | [数据](docs/data-and-evidence.md) · [复现与漏峰](reports/spectrogen-v32.md) |
| SpecBridge-X | 四种候选在两个假峰预算下均未通过全部晋级条件。检索本身已有贡献，需要将供体选择与后续峰编辑分开比较。 | [Sprint 1](reports/specbridgex-sprint1.md) |
| SpecBridge-V2 | S1a 的峰 F1 高于 B、B_G，却比简单供体 S0 低 0.04987。适配、编辑与供体选择的作用需要同底图对照。 | [V2 实验](reports/specbridge-v2.md) |
| PhySpec-Bridge | 开发三种子下，简单代表 S4_B10 的 F1 为 0.18096，神经代表为 0.15158。编辑减少了假峰，也误删了真峰。后续外部协议预先指定 S4_B10 为主比较候选。 | [开发结果](reports/physpec-bridge.md) · [三种子表](results/development/representatives_seed_mean.csv) |
| Table 4 | 固定十角色和两工作点，零重训、零外部适配。一次揭盲检验训练未见矿种上的峰 F1 及近红外峰高校正。 | [协议修订](results/table4/protocol.json) · [最终报告](reports/table4-external.md) |

## Table 4 的四项重点比较

工作点为 `fp130`。两项 F1 比较在三个波长的并集内按物种配对。峰高比较按波长分别在同条观测上配对，须共同匹配至少两个真峰。所有差值均为左项减右项。

| 指标及方向 | 比较 | 有效种／件 | 差值 | 物种配对区间 |
|---|---|---:|---:|---|
| 宏峰 F1，越高越好 | S4_B10 − B | 303／392 | **+0.05248** | 97.5% [0.02863, 0.07606] |
| 宏峰 F1，越高越好 | S4_B10 − B_G | 303／392 | **+0.06856** | 97.5% [0.04520, 0.09326] |
| 相对峰高误差，越低越好 | 780 nm 校正 − 直接 | 21／24 | +0.00520 | 描述性 95% [−0.01414, 0.02211] |
| 相对峰高误差，越低越好 | 785 nm 校正 − 直接 | 13／15 | +0.00953 | 描述性 95% [−0.01170, 0.03044] |

- **分母。** 注册 305 种／394 件／736 条未取向观测。两件 532 nm 标本因原生 IR 降序而无法提取 B 所需特征。保留原注册分母，两项 F1 主比较均使用 734 条共同可评分观测。B_G 的全覆盖 F1 为 0.04052，配对交集内为 0.04079。
- **代价。** 相对 B，召回从 3.93% 增至 8.72%，假峰从 0.794 增至 1.497 个／谱，超过 1.30 的开发标定目标。S4_B10 的 RMSE 为 0.14518，相对 B、B_G 分别高 0.00223、0.00122。
- **归因。** 外部神经编辑相对 S4_B10 和同供体同标定无动作对照，宏峰 F1 增量均为零。两个波长的 Placzek 校正均未显示明确的相对峰高改善。

## 证据入口

| 需要回答的问题 | 从这里开始 |
|---|---|
| 如何评价论文创新、方法贡献与审稿风险 | [论文评审笔记](PAPER.md) · [全程进展与阴性结果](docs/progress.md) |
| S4_B10、B、B_G、PhyPeak-Net 和十个角色各指什么 | [方法词典](docs/background-and-methods.md) · [任务与评估](docs/study-protocol.md) · [研究规则](docs/research-rules.md) |
| 结果能否逐项核实 | [Table 4A 绝对指标](results/table4/Table4A.csv) · [4A 配对差](results/table4/Table4A_paired.csv) · [4B 校正](results/table4/Table4B.csv) |
| 为什么历史文件写着“尚未揭盲” | [时间线](docs/progress.md) · [历史 IR 审计](results/table4/historical_ir_summary.json) · [两件部署失败](results/table4/deployment_failures.csv) · [最终状态](results/table4/registration_status.json) |
| 如何找到原始报告与更大规模的复算材料 | [文件来源与范围](SOURCES.md) · [固定的完整公开版本](https://github.com/ghy001122/Work-for-SCI/tree/36f5673e35fdb1362a87ae687919dbf24bda91a3) |

可在本分支根目录运行 `python check_pairs.py`。只需要 Python 和 NumPy，使用[640 行逐种配对值](results/table4/key_species.csv)重算上表四项均值差和区间。完整的 376 行复算另见[逐观测记录回执](results/table4/observation_ledger.json)和[原始成员回执](results/table4/original_members.json)。

本分支是独立的研究阅读快照。历史报告中提到的外部候选为零、等待揭盲等状态均有日期范围。当前 736 条目标已揭盲，后续基于这些结果选模型或改阈值的分析须标明探索性质。

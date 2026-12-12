# RPA-Former 结果与研究裁决

RPA-Former（Robust Physics-Anchored Transformer）承接 SpectroGen 同标本配对、S4_B10 单供体和 LogPhyMoE-Sprint 的物理候选。该轮直接检验三个问题。原 S4 幅度在缺带时能否恢复到合理范围，供体匹配能否用共同实测区段改善退化输出，神经网络能否在强物理锚点上选出更有用的编辑。[方法与协议](../evidence/rpa-former-20261212/PROTOCOL.md) · [上轮结果](logphymoe-sprint.md)

**完整模型未达到神经增量晋级线，新增网络止于 Seed 2026。** 主要结果是幅度外推在轻度缺带下的可修复性、重度缺带下数值稳定与检峰的脱钩，以及强物理锚点限制下的神经编辑实测。[选型与分岔](../evidence/rpa-former-20261212/reports/MODEL_SELECTION.md)

## 内部四折

主工作点 fp130 覆盖 88 种、160 件与 794 个实测参考峰。检索分母为 38 种、72 个查询。退化均值对 Mask10、Mask25、SNR20 和 SNR10 等权。F 是完整模型，A 是所选物理锚点，D 是冻结的 single_log，C 是按原规则在各折预选的强对照。

| 方法 | 正常宏峰 F1 | 正常宏 RMSE | 正常 FP/谱 | 正常 TP | 四退化平均宏峰 F1 |
|---|---:|---:|---:|---:|---:|
| 本机 SpectroGen B | 0.04549 | 0.12711 | 1.018 | 23 | 0.03358 |
| S4_B10 | 0.18223 | 0.12437 | 1.174 | 108 | 0.08939 |
| 原预选强对照 C | 0.20578 | 0.12413 | 1.176 | 107 | 0.08918 |
| 原 single_log D | 0.21679 | 0.12418 | 1.119 | 117 | 0.09140 |
| 本轮物理锚点 A | 0.21609 | 0.12420 | 1.084 | 118 | 0.09916 |
| 完整 Transformer F | 0.21609 | 0.12423 | 1.095 | 118 | 0.09882 |
| 匹配 MLP | 0.21609 | 0.12418 | 1.084 | 118 | 0.10161 |
| 同菜单确定性排序 | 0.22000 | 0.12421 | 1.101 | 117 | 0.10044 |

F 相对 D 的正常配对 ΔF1 为 −0.00071，四退化平均差为 +0.00742，95% 描述性物种配对区间为 [−0.00161, +0.01665]。F 相对 A 的四退化差为 −0.00035，区间为 [−0.00178, +0.00058]。F 的正常谱只编辑了 3/160 件，两次编辑的物种局部效用为正，一次为负，相对 A 的净增真峰为 0。完整模型和匹配 MLP 的正常检索 Top-1 均为 50.88%。[表 1 正常条件](../evidence/rpa-former-20261212/tables/table1_main_comparison.csv) · [表 2 五工况](../evidence/rpa-former-20261212/tables/table2_robustness.csv) · [物种配对区间](../evidence/rpa-former-20261212/tables/paired_contrasts.csv)

## 幅度、共同域与网络增量

原幅度审计逐点重建了 800 条冻结 S4_B10 压力谱，最大误差为 6.66×10⁻¹⁶。R0a 的固定供体诊断保持供体、配准动作和融合系数，仅换幅度回归。Mask10 的宏峰 F1 由 0.08804 升至 0.15903，TP 由 65 升至 81，FP 由 269 降至 174。Mask25 的触界由 157/160 降至 1/160，零检出由 80 件增至 103 件，F1 由 0.05506 降至 0.03741。[幅度机制与逐件出处](../evidence/rpa-former-20261212/reports/STEP1_DIAGNOSTIC.md)

共同域检索 R1 在一折的训练侧入选，另外三折保留 R0。四折都主动使用 R1 的固定诊断在 Mask25 得到 F1 0.14165，作为机制对照单列。抗噪 R2、展开净化 R3 和 CombFreq 均未进入最终部署。完整模型包含 67,442 个新增参数，固定 10% 的背景仍来自冻结 B。原生 IR 到发布谱的 V100、batch=1、40 件计时中，F 的 p50/p95 为 54.55/59.99 ms，D 的 p50 为 21.29 ms。[表 3 物理、消融和效率](../evidence/rpa-former-20261212/tables/table3_physics_ablation_efficiency.csv)

![幅度修复在相同供体和配准下的四折结果，展示覆盖项、触界件数、零检出和宏峰 F1](../evidence/rpa-former-20261212/figures/fig2_amplitude_failure_and_repair.png)

## 已揭盲外部队列的回顾

全 88 种部署按原规则重新实例化强对照，A、C 和 D 发布相同谱。在原共同队列 303 种、392 件、734 条观测上，fp130 的并集宏峰 F1 为 F 0.10581、D 0.11217、S4_B10 0.10935。F 减 D 的 95% 描述性物种配对区间为 [−0.01337, +0.00041]。两例降序 IR 坐标修复形成单列的 305 种、394 件、736 条敏感性结果，F 的并集 F1 为 0.10750。

融合风险、单一 IR 距离、随机期望的归一化 pAURC 分别为 0.87717、0.86269、0.89352，数值越低越好。冻结的 50% 目标阈值实际保留 209/392 件。外部预测和风险在这一轮评分访问前封存。队列沿用既有揭盲，原 Table 4 的预登记比较仍按其中规定的队列与分母解释。[表 4 外部与风险](../evidence/rpa-former-20261212/tables/table4_retrospective_risk.csv) · [评分访问记录](../evidence/rpa-former-20261212/configs/RETROSPECTIVE_ACCESS.json) · [原 Table 4](table4-external.md)

## 图源和复算

| 图 | SVG | 300 DPI PNG |
|---|---|---|
| 1 实际架构 | [SVG](../evidence/rpa-former-20261212/figures/fig1_architecture.svg) | [PNG](../evidence/rpa-former-20261212/figures/fig1_architecture.png) |
| 2 幅度失效与修复 | [SVG](../evidence/rpa-former-20261212/figures/fig2_amplitude_failure_and_repair.svg) | [PNG](../evidence/rpa-former-20261212/figures/fig2_amplitude_failure_and_repair.png) |
| 3 逐种配对与谱例 | [SVG](../evidence/rpa-former-20261212/figures/fig3_spectral_cases.svg) | [PNG](../evidence/rpa-former-20261212/figures/fig3_spectral_cases.png) |
| 4 稳健性、风险和延迟 | [SVG](../evidence/rpa-former-20261212/figures/fig4_robustness_risk_cost.svg) | [PNG](../evidence/rpa-former-20261212/figures/fig4_robustness_risk_cost.png) |

完整结果保留两个工作点、各折方向、逐件／逐种／逐峰结果、失败例和描述性区间。源谱评分与新权重决策均可在 CPU 复核。[论文核心数字](../evidence/rpa-former-20261212/reports/FINAL_PAPER_NUMBERS.md) · [图源](../evidence/rpa-former-20261212/figures/source_data/) · [复算命令](../evidence/rpa-former-20261212/README.md)

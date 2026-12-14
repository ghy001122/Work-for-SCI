# PhysRoute-Former 七动作对照实验与版本决定

[项目首页](../README.md) · [English overview](../README.en.md) · [原版实验](physroute-former.md) · [本轮方法、损失和判据](../evidence/physroute-dapom-20261214/PROTOCOL.md) · [复算与下载](../evidence/physroute-dapom-20261214/README.md)

同日后续实验见[跨供体峰集合生成与逐峰核对](physroute-psg.md)。

**2026-12-14，七动作实验结论。** 保留三专家整谱选择的原版 PhysRoute-Former。本轮 DAPOM（检出感知物理算子调制）给出了哪些候选峰集超出单纯调阈、网络在何处放弃改谱的证据。它没有改善最终预测。原版曾满足 12 月 13 日的工程 A 档，本轮对扩展另设的 A、B、S 三项均未通过。[原版方案和锁定](../evidence/physroute-former-20261213/reports/MODEL_SELECTION.md) · [本轮逐项裁决](../evidence/physroute-dapom-20261214/configs/verdict.json)

## 1　从实测问题到受约束的预测

给定同标本实测 IR，预测 514 nm 条件下的相对 Raman 谱。两种测量对振动的可见性不同，跨测点、方向和仪器也有不确定性。早期[基线复现](spectrogen-v32.md)发现大量实测峰在生成谱与最近供体中均无邻近候选。[峰编辑](physpec-bridge.md)和[残差网络](rpa-former.md)暴露出另一种损失，即已有真峰可能因修改而消失。降低回归误差、减少触界、检出更多真峰需要分别核对。

原版用 D 的分带对数配准、R1 的共同有效域检索、R2 的稳健检索产生三条候选，保留冻结 B 的背景。网络根据可见 IR、物理算子状态、候选信号及差分，在三个专家与两个频带形成的六个节点间传递信息，最后按锁定阈值输出一条完整谱。扩展在 R1 和 R2 上各加入两种幅度动作，用附加的低秩交互头估计改动的增量效用。图中实线对应保留方法，虚线部分仅受检。[原版实现](../evidence/physroute-former-20261213/src/core.py) · [扩展实现](../evidence/physroute-dapom-20261214/src/learn.py) · [图源](../evidence/physroute-dapom-20261214/figures/source_data/Final1_architecture.csv)

![图 1　保留的三专家与实验扩展](../evidence/physroute-dapom-20261214/figures/Fig1.png)

## 2　正常输入与退化下，谁找到了更多真峰

[表 1 · 正常输入](../evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [表 2 · 退化、逐折与配对](../evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [逐种结果](../evidence/physroute-dapom-20261214/tables/official_species.csv)

开发四折均以 Seed 2026、fp130 为主。正常列为正常 IR 的宏峰 F1。其后四项质量指标均是 Mask10、Mask25、SNR20 和 SNR10 的等权均值，先在种内合并计峰，再对 88 种等权。末列是 160 件 × 4 种退化的总计。每个工况有 794 个参考峰。FP/谱按种等权，直接用总 FP 除以 640 会得到不同的值。

| CSV 角色 | 正常 F1 | 退化 F1 | 退化 RMSE | 退化召回 | 退化 FP/谱 | 总 TP / FP |
|---|---:|---:|---:|---:|---:|---:|
| D | 0.21679 | 0.09140 | 0.14505 | 0.08747 | 1.550 | 221 / 954 |
| R1 | 0.21939 | 0.15397 | 0.12861 | 0.11929 | 1.073 | 318 / 652 |
| R2 | 0.19779 | 0.15832 | 0.12865 | 0.12476 | 1.074 | 316 / 623 |
| Rule | 0.21579 | 0.13924 | 0.12894 | 0.10742 | 0.915 | 273 / 517 |
| MatchedMLP | 0.20958 | 0.12848 | 0.12935 | 0.09819 | 0.834 | 245 / 484 |
| **PhysRoute** | **0.21397** | **0.15175** | **0.12868** | **0.11822** | **0.969** | **291 / 550** |
| Rule* | 0.22051 | 0.15330 | 0.12853 | 0.11867 | 1.133 | 321 / 664 |
| G7-simple | 0.22563 | 0.15558 | 0.12856 | 0.12080 | 1.188 | 331 / 705 |
| H7-simple | 0.22563 | 0.15529 | 0.12856 | 0.12048 | 1.179 | 329 / 699 |
| MatchedSimple | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 0.980 | 284 / 569 |
| MLP | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 0.965 | 284 / 564 |
| Graph | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 0.980 | 284 / 569 |

**原版神经增量。** 原版对旧配准 D 的四退化差为 +0.06035。将比较限制在同一候选库，对旧 Rule 的差为 +0.01251 [0.00329, 0.02396]，共 10 胜、76 平、2 负。Mask10 单项 +0.04990，SNR10 为 −0.00995。原版相对 R2 少 25 个真峰，也少 73 个假峰。对旧 MatchedMLP 的差为 +0.02327，但旧版搜索预算不完全匹配。原版没有在这些比较中普遍领先。[原版逐工况配对](../evidence/physroute-dapom-20261214/tables/legacy/paired.csv) · [逐件改谱](../evidence/physroute-dapom-20261214/tables/legacy/route_decisions.csv)

**扩展的净变化。** 下表均为 Graph 减参照。四退化差在种内合并，再按折内物种配对抽样 10,000 次。区间描述重复开发集的不确定性。Rule* 用训练侧粗糙度分位调节 R1/R2 的选择，区别于原版覆盖率与默认专家规则。MatchedSimple 和 MLP 与 Graph 共用折级回退。两种 simple 固定规则另在全部折报告。

| 参照 | Δ 宏峰 F1 | 描述性 95% 区间 | 胜 / 平 / 负（种） | ΔTP / ΔFP |
|---|---:|---:|---:|---:|
| 原版 PhysRoute | −0.00713 | [−0.01658, −0.00007] | 6 / 70 / 12 | −7 / +19 |
| R1 | −0.00935 | [−0.02125, +0.00139] | 11 / 58 / 19 | −34 / −83 |
| R2 | −0.01370 | [−0.03358, +0.00485] | 19 / 40 / 29 | −32 / −54 |
| Rule* | −0.00868 | [−0.01822, −0.00017] | 7 / 69 / 12 | −37 / −95 |
| MatchedSimple | 0 | [0, 0] | 0 / 88 / 0 | 0 / 0 |
| MLP | −0.00113 | [−0.00631, +0.00291] | 2 / 84 / 2 | 0 / +5 |

两模型共同启用的 44 种，Graph 减 MLP 为 −0.00225 [−0.01210, +0.00608]。fp100 辅点的四折差为 +0.00584 [+0.00081, +0.01240]，但该点 Graph 对原版仍为 −0.00858。主工作点保持 fp130。主点相对原版的四项工况差均为负，最大降幅在 SNR10（−0.01699，净 −4 TP、+22 FP）。[配对源表](../evidence/physroute-dapom-20261214/tables/official_paired.csv) · [逐种差](../evidence/physroute-dapom-20261214/tables/official_paired_species.csv)

![图 2　新策略减参照的逐工况、逐折差、区间与动作](../evidence/physroute-dapom-20261214/figures/Fig2.png)

## 3　从候选到最终输出，收益在哪里消失

[表 3 · 机制证据](../evidence/physroute-dapom-20261214/tables/Table3_mechanisms.csv) · [原版交叉干预](../evidence/physroute-former-20261213/reports/MECHANISM_REPORT.md) · [扩展内选](../evidence/physroute-dapom-20261214/reports/INNER_MECHANISMS.md)

**检索和幅度。** 固定标本、形变、背景和评分，在 Mask25 下交叉回放 R0a 与 R1 的检索和幅度。X00 是修复幅度外推后的 R0a，D 另列。第一位改变供体检索，第二位改变在该供体上使用的幅度模型。

| 组合 | 宏峰 F1 | 宏 FP/谱 | TP / FP |
|---|---:|---:|---:|
| X00 | 0.03741 | 0.49148 | 9 / 70 |
| X01 | 0.03822 | 0.49053 | 9 / 79 |
| X10 | 0.05842 | 0.17348 | 21 / 30 |
| X11 | 0.14165 | 0.99640 | 67 / 144 |

按 X11 − X10 − X01 + X00，F1 交互为 +0.08242，宏 FP/谱交互为 +0.82386。原版三专家候选并集也只覆盖 118/794 个实测峰，路由最终命中 66 个。候选可达性限制了路由选择能实现的召回。[交叉源表](../evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv) · [逐峰可达性](../evidence/physroute-dapom-20261214/tables/legacy/truth_reachability.csv)

**受约束内选。** 使用真实参考谱的组合最优值只用于训练侧判断。各折 22 种，跨折重复后合计 88 个物种角色，实际为 61 个不同种、110 件。内选退化平均上界为 A3 0.08973、G7 0.10310、H7 0.10626。把 H7 中实际选到的相对调制还原为同专家未调制谱，F1 降至 0.10277。这一差值没有在正式发布谱上重现。

| 外折 | 内选通过 | 训练后使用 | Graph / MLP 重拟轮数 | fp130 图头相对 Rule* 改谱 |
|---|---|---|---|---|
| [0](../evidence/physroute-dapom-20261214/configs/lock0.json) | H7 | 原版 | 未重拟 | 未启用 |
| [1](../evidence/physroute-dapom-20261214/configs/lock1.json) | H7 | H7 | 1 / 2 | 0 / 200 |
| [2](../evidence/physroute-dapom-20261214/configs/lock2.json) | G7 | G7 | 5 / 4 | 0 / 200 |
| [3](../evidence/physroute-dapom-20261214/configs/lock3.json) | G7 | 原版 | 未重拟 | 未启用 |

折 0 和 3 的候选检查点未通过正常 F1 保护。折 1 和 2 的四个 fp130 标定方向中，三个没有合格阈值，一个选中正无穷，图头均保留 Rule*。所以在启用折两者同谱，而全四折差异来自回退折。对启用折分别置换查询和邻域旁证三次，fp130 每次覆盖 320 个退化视图，输出均未变。不能据此单独判断网络内部没有利用输入。[全部阈值和检查点](../evidence/physroute-dapom-20261214/tables/train_trials.csv) · [标定回执](../evidence/physroute-dapom-20261214/reports/CPU_REPLAY.json) · [置换表](../evidence/physroute-dapom-20261214/tables/official_permutation.csv)

**四步重放。** 在同一个锁定模型中依次只允许未调制动作、取最终专家的未调制谱、取原谱最接近发布谱的纯尺度投影、取实际发布谱。fp130 四者退化 F1 都是 0.14462。即使全部开放 H7 有 90/640 个超出原三专家任意正阈值的视图，实际只有 21 个符合启用范围，最终采用 0 个。fp100 的 22 个机会中，4 个成为首选，全部被阈值拒绝。该辅点改动的 15 个输出中 14 个来自退化视图，退化中 10 个采用标量动作，合计对同专家未调制谱净 TP 0、FP +1。两点都没有相对调制的正式发布病例，形态改善无可评估分母。[动作和阈值](../evidence/physroute-dapom-20261214/tables/fourstep_actions.csv) · [四步源表](../evidence/physroute-dapom-20261214/tables/fourstep_summary.csv) · [阈值扫描](../evidence/physroute-dapom-20261214/tables/fourstep_froc.csv)

**一个可核对的平局。** 在[逐件表](../evidence/physroute-dapom-20261214/tables/official_samples.csv)筛 `fp130 / pair-R050305 / snr10`。Graph 和 Rule* 取槽 4，MatchedSimple 取槽 6。三者均为 0 TP、2 FP、4 FN，前两者 RMSE 0.138501，后者 0.138433。它是 Graph 与 MatchedSimple 在主点唯一不同的输出。两者宏峰 F1 相同，谱并非逐点相同。

![图 3　检索与幅度交叉、内选机会和最终发布](../evidence/physroute-dapom-20261214/figures/Fig3.png)

## 4　外部回顾与应用代价

[表 4 · 原版外部回顾](../evidence/physroute-dapom-20261214/tables/Table4_transfer.csv) · [305 种修复敏感性](../evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) · [计算代价](../evidence/physroute-dapom-20261214/reports/COST.md)

研究曾在同一 RRUFF 档案上对 [S4_B10 做首次预定比较](table4-external.md)。下表沿用已经揭盲的外部目标，只报告 **12 月 13 日原版 PhysRoute**。一件只有一条预测，多波长观测先在种与波长内汇总，再按种内可用波长、物种依次等权。新策略未通过 A 或 B，同一扩展菜单最多启用一折，也不满足至少三折的统一部署要求。

| 原版 fp130 | 种 / 件 / 条 | 宏峰 F1 | RMSE | FP/谱 |
|---|---:|---:|---:|---:|
| 532 nm | 293 / 379 / 379 | 0.11747 | 0.14139 | 1.506 |
| 780 nm | 202 / 245 / 245 | 0.10537 | 0.15053 | 1.381 |
| 785 nm | 92 / 110 / 110 | 0.10558 | 0.13673 | 1.730 |
| 共同并集 | 303 / 392 / 734 | 0.11227 | 0.14516 | 1.499 |
| 仅修复两件降序 IR 坐标的敏感性并集 | 305 / 394 / 736 | 0.11473 | 0.14518 | 1.499 |

共同并集上，原版网络与旧 Rule 同谱，固定 R1 的 F1 为 0.11435。共同队列按开发侧距离阈值保留 164/392 件，覆盖 127 种、300 条观测，F1 升到 0.16225，FP/谱也升到 1.620。保留子集的指标不能外推至全体。R050650 的 780 nm 观测无参考峰，召回的共同分母为 733 条。外部无独立检索图库。[原始回顾关联](../evidence/physroute-former-20261213/configs/retrospective_access.json) · [逐观测依据](../evidence/physroute-dapom-20261214/tables/legacy/external_observations.csv)

原版单 V100、40 件正常 IR、batch 1 的中位端到端时延为 259.40 ms，D 为 21.08 ms，旧 Rule 为 258.39 ms。新图路由器含 105,611 个参数，含冻结 B 和物理头的完整路径有 405,372,854 个参数。新增计时只测 CPU 缓存特征前向，不能同 GPU 端到端耗时作比。

![图 4　原版外部回顾、覆盖率与端到端成本](../evidence/physroute-dapom-20261214/figures/Fig4.png)

## 可以支持的结论

受观测支持约束的检索与幅度计算会共同改变可检出的峰集。原版神经选择在部分缺带条件下相对旧规则有增益，也付出额外误报代价。固定专家、更强规则和外部同谱结果限制了对网络增量的解释。相对峰强重分配扩大了候选范围，尚无实际发布获益证据。当前结果限于相对谱、同档案、单种子开发与历史回顾，不支持跨仪器验证、普适物理定律或替代实测的结论。[数值索引](../evidence/physroute-dapom-20261214/FINAL_PAPER_NUMBERS.md) · [限制](../evidence/physroute-dapom-20261214/LIMITATIONS.md)

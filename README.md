# PhysRoute-Former · 从红外谱预测未见矿物种的 Raman 谱

[English overview](README.en.md) · [最新研究报告与四表四图](reports/phyex-former-v2.md) · [各轮进展](docs/progress.md) · [数据来源](docs/data-and-evidence.md) · [CPU 复算](evidence/phyex-former-v2-20261216/README.md)

给定一件矿物的实测红外谱（IR），能找回同一标本的哪些 Raman 峰？如果 IR 缺失一段或混入噪声，哪些峰还找得到，代价是多少假峰？本项目从 [SpectroGen 复现](reports/spectrogen-v32.md)出发，用按物种隔离的实测数据检验这些问题。预测目标是**相对强度谱**，模型可使用查询 IR、有效掩码、坐标和相应训练库，不能用查询 Raman 或矿物名称选谱。

**2026 年 12 月 16 日 · 完成 PhyEx-Former v2，保留三专家 PhysRoute-Former 作为论文主方法。** 在 88 种、160 件的四折开发评价中，最新策略把四种退化条件下的宏峰 F1 从 0.151748 提高到 0.154822。相对原版多命中 10 个参考峰次，丢失 1 个，少报 7 个假峰。改动全部来自一级修复。新增神经头在主档没有发布补线，峰恢复和误报控制两项晋级标准均未通过。[研究裁决](reports/phyex-former-v2.md) · [逐项判定](evidence/phyex-former-v2-20261216/tables/verdict.json)

## 找回的峰来自哪里？

原版从三条物理候选中选择一条整谱。PhyEx v2 先利用另外两条谱的一致性修复响应，再让双轴差分 Transformer 对最多 12 个供体的试加谱线排序，标定后可以拒绝编辑。主档 `fp130 / near` 的结果可拆成三步：

| 相对前一步 | 退化宏 F1 变化 | 真峰命中变化 | 假峰变化 |
|---|---:|---:|---:|
| 固定一级修复 | +0.009643 | +17 | −11 |
| 内选和标定决定的回退 | −0.006569 | −8 | +4 |
| 二级网络实际发布 | 0 | 0 | 0 |

完整策略改变了 36/640 个退化视图。Baryte、Epidote 和 Pectolite 找回了峰，Thomsonite-Ca 因少报假峰而改善。共 4 种提高、81 种持平、3 种下降；F1 差的描述性 95% 区间为 [−0.000963, +0.009491]。唯一在同一视图被三个专家共同漏掉又找回的峰，是 Baryte 在 25% 遮挡下的 988 cm⁻¹ 响应。它在减弱邻峰后显现。[峰得失清单](evidence/phyex-former-v2-20261216/tables/primary_peak_changes.csv) · [物种变化](evidence/phyex-former-v2-20261216/tables/primary_species_changes.csv) · [半折回退](evidence/phyex-former-v2-20261216/tables/primary_paths.csv)

![四折和四种退化条件下，PhyEx v2 相对原版的峰 F1 和误报变化](evidence/phyex-former-v2-20261216/figures/fig2_effects.png)

**应用模拟。** 每折每种退化从 40 张预测中安排 10 个复核名额。先排除全轴空谱，再按检索距离排序，预计能捕获 117.07 个“有假峰却无真命中”的视图，同池随机为 90.85。结果反映优先级排序，尚未测试真实人工纠错。[复核模拟](evidence/phyex-former-v2-20261216/tables/table4_review.csv)

## 从整谱选择到逐峰修复

[原版](reports/physroute-former.md)在四种退化下相对原配准 D 多命中 70 个真峰、少报 404 个假峰。固定 R2 的 F1 更高，代价是比原版多报 73 个假峰。

1. **供体选择与幅度估计要一起看。** 在低波数端遮挡 25% 的同一批 160 件标本上，以修复幅度外推的 R0a 为起点，原先命中 9 个真峰。只换幅度仍命中 **9** 个，只换检索为 **21** 个，两者都换为 **67** 个。联合更换也让假峰从 70 增至 144。[同件交叉回放](evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv)
2. **神经路由的收益取决于对照。** 原版从三条物理候选中选一条完整谱。相对旧规则，四退化下改变了 123/640 个输出，新增 29、丢失 11 个真峰，同时多报 33 个假峰。宏峰 F1 差为 **+0.01251**，物种配对描述性 95% 区间 [0.00329, 0.02396]。88 种中 10 种改善、76 种持平、2 种下降，主要收益来自轻度缺带。[逐件决策](evidence/physroute-dapom-20261214/tables/legacy/route_decisions.csv) · [配对区间](evidence/physroute-dapom-20261214/tables/legacy/paired.csv)
3. **七动作 DAPOM 检验了相对强度调制。** 主工作点下，若四折都开放相对调制，90/640 个退化视图可得到原三条谱任意调阈都无法复现的峰集。实际启用策略中有 21 个这样的机会，最终采用 0 个。新策略相对原版少命中 7 个真峰、多报 19 个假峰。[四步分解](evidence/physroute-dapom-20261214/reports/FOURSTEP.md) · [折内选择与回退](evidence/physroute-dapom-20261214/PROTOCOL.md)
4. **跨供体峰集合生成（PSG）**在内选找回 Heulandite-Ca 和 Arsenopyrite 各一峰，但四折正式评价与原版逐点同谱。三专家共同漏掉的 2,705 个峰次中，2,100 个附近有供体峰族。PhyEx 随后检验了试谱能否将候选变成实际检出。[PSG 报告](reports/physroute-psg.md) · [跨版本漏峰关联](evidence/physroute-psg-20261214/tables/miss_crosswalk.csv)

## 同一开发队列上的取舍

88 种、160 件，按物种隔离四折，划分种子 2026，主工作点 `fp130`。每件有正常、遮挡 10% 和 25%、信噪比 20 和 10 dB 五种视图。第一列 F1 来自正常 IR，其余指标均为**四种退化等权均值**。FP/谱是物种等权的实测假峰数。反复使用的开发队列仅支持开发期比较。

| 方法 | 正常 F1 ↑ | 退化 F1 ↑ | RMSE ↓ | 召回 ↑ | FP/谱 ↓ |
|---|---:|---:|---:|---:|---:|
| D · 单供体配准 | 0.21679 | 0.09140 | 0.14505 | 0.08747 | 1.550 |
| R1 · 共同有效域检索 | 0.21939 | 0.15397 | 0.12861 | 0.11929 | 1.073 |
| R2 · 稳健检索 | 0.19779 | 0.15832 | 0.12865 | 0.12476 | 1.074 |
| Rule · 原版规则 | 0.21579 | 0.13924 | 0.12894 | 0.10742 | 0.915 |
| **PhysRoute · 保留版本** | **0.21397** | **0.15175** | **0.12868** | **0.11822** | **0.969** |
| Rule* · 加强规则 | 0.22051 | 0.15330 | 0.12853 | 0.11867 | 1.133 |
| MLP · DAPOM 匹配对照，含回退 | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 0.965 |
| Graph · DAPOM 七动作，含回退 | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 0.980 |
| PSG、其匹配 MLP 和确定性 Det（各自） | 0.21397 | 0.15175 | 0.12868 | 0.11822 | 0.969 |
| P · 仅固定一级修复，机制对照 | 0.21499 | 0.16139 | 0.12857 | 0.12744 | 0.951 |
| Vote · 同池票数 | 0.21217 | 0.15678 | 0.12858 | 0.12293 | 0.982 |
| Prior · 同池先验 | 0.21835 | 0.15732 | 0.12857 | 0.12336 | 0.977 |
| PhyEx-Former v2 · 完整策略 | 0.21397 | 0.15482 | 0.12866 | 0.12045 | 0.962 |

[PhyEx 主档速查](evidence/phyex-former-v2-20261216/tables/primary_summary.csv) · [四表四图与结论](reports/phyex-former-v2.md) · [方法与引用](evidence/phyex-former-v2-20261216/reports/METHODS.md) · [英文结果与局限](evidence/phyex-former-v2-20261216/reports/RESULTS.md)

[PSG 正常与成本](evidence/physroute-psg-20261214/tables/Table1_clean.csv) · [退化、配对和逐折结果](evidence/physroute-psg-20261214/tables/Table2_degraded.csv) · [机制](evidence/physroute-psg-20261214/tables/Table3_mechanism.csv) · [覆盖与原版回顾](evidence/physroute-psg-20261214/tables/Table4_coverage.csv)

DAPOM 的[正常源表](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [退化与逐折源表](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [扩展减各参照](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [各角色定义及全部简单规则](reports/physroute-dapom.md)

![保留的三专家合成与整谱选择路径，虚线标示七动作扩展](evidence/physroute-dapom-20261214/figures/Fig1.png)

## 外部证据分两次读

| 研究问题 | 共同队列结果 | 支持范围 |
|---|---|---|
| [首次外部验证](reports/table4-external.md) | 预先指定的 S4_B10 并集 F1 为 0.10935，相对复现的 B、B_G 分别高 0.05248、0.06856。两项 97.5% 配对区间下限均为正。 | 同一 RRUFF 档案的 303 个未见种、392 件、734 条观测。峰 F1 获支持，整谱 RMSE 未同时改善。 |
| [原版 PhysRoute 回顾](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv) | 同一共同队列并集 F1 为 0.11227，RMSE 0.14516，FP/谱 1.499。原版与旧规则同谱。 | 目标已揭盲。修复两件降序坐标后的 [305 种敏感性分析](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) 为 0.11473。DAPOM、PSG、PhyEx v2 均未进行新的外部评价。 |

## 从哪里开始

| 我想了解 | 建议入口 |
|---|---|
| 数据从何而来，何谓“未见种” | [224 件／126 种的配对与分折](docs/data-and-evidence.md) · [评价协议与统计单位](docs/study-protocol.md) |
| 研究如何从基线走到当前方法 | [背景与方法](docs/background-and-methods.md) · [分阶段结果](docs/progress.md) · [历史首页与原复算命令](HISTORY.md) |
| 物理限制、神经网络和强规则分别起什么作用 | [原版三专家实验](reports/physroute-former.md) · [七动作检验](reports/physroute-dapom.md) · [跨供体峰集合生成](reports/physroute-psg.md) |
| 最新四折证据 | [PhyEx 复算入口](evidence/phyex-former-v2-20261216/README.md) · [发布范围](evidence/phyex-former-v2-20261216/PUBLICATION_SCOPE.json) · [真实谱例](evidence/phyex-former-v2-20261216/figures/fig3_spectra.png) |
| 复核历次实验 | [PSG 复算入口](evidence/physroute-psg-20261214/README.md) · [PSG 发布范围](evidence/physroute-psg-20261214/PUBLICATION_SCOPE.json) · [七动作复算](evidence/physroute-dapom-20261214/README.md) · [原版权重与回顾复算](evidence/physroute-former-20261213/README.md) |

从仓库根目录运行，建议 Python 3.12。第一条命令只需标准库。安装依赖后可重放内选与对侧标定、从原版输出重建固定修复，并从封存谱复算 23 张 CSV。权重重放、重绘和复算边界见[详细说明](evidence/phyex-former-v2-20261216/README.md)。

```bash
python -I -B evidence/phyex-former-v2-20261216/score_replay.py
python -m pip install -r requirements-replay.txt
python -B evidence/phyex-former-v2-20261216/check_selection.py
python -B evidence/phyex-former-v2-20261216/replay.py spectra
```

仓库提供按阶段固定的研究证据、分析代码和派生输入。完整仪器档案、旧基线训练权重和全套训练环境留在原工作区。数据与代码来源见[归属说明](docs/data-and-evidence.md)。

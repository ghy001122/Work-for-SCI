# 从红外谱预测未见矿物种的 Raman 谱

[English overview](README.en.md) · [最新图文评审](reports/spectroflow-omega-delta.md) · [研究沿革](docs/progress.md) · [英文初稿](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) · [表图、代码与复算](evidence/spectroflow-omega-delta-20261218/README.md)

一件矿物只有红外谱（IR），能预测同一标本的哪些 Raman 峰？当这件矿物所属的物种从未出现在训练库中，算法每找回一个峰，又要付出多少假峰？本项目从 [SpectroGen 复现](reports/spectrogen-v32.md)出发，用同标本实测配对回答这些问题。预测对象是相对强度谱，查询 Raman 和物种名称不参与推理。

## 2026 年 12 月 18 日 · SpectroFlow Ω 与 Δ 已冻结

**候选排序提高了，排第一的线却更容易选错。** 在 536 条同时有安全与不安全候选的退化视图中，将神经分数与物理分混合，视图内 AUC 由 0.6162 升到 0.6458，首选安全率从 26.32% 降到 23.04%。安全加线要求新增真实匹配、保住全部原命中且不增加假峰。按标本与波数去重后，Δ 比父谱 S **少覆盖 15 个真峰**，重复命中多 17 次，累计仅净增 2 次。

[Ω](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/FINAL.md) 与 [Δ](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/FINAL.md) 分别通过 7/46、12/46 项主判，冲刺均为 0/8。保留原版 [PhysRoute-Former](reports/physroute-former.md) 的冻结版本。**论文建议聚焦在误报预算下，神经网络的候选排序如何转化为实际峰恢复。** 现有结果能解释收益和失败发生在哪些环节，尚不足以主张新网络全面优于强物理规则。

| 同轨四折开发比较 | 正常宏 F1 | 退化宏 F1 | 退化 TP / FP | 三项误报上限 |
|---|---:|---:|---:|:---:|
| 平滑父谱 S | 0.230152 | 0.154303 | 291 / 569 | 未全过 |
| 稳健专家 R2 | 0.202879 | 0.157903 | 299 / 603 | 未全过 |
| 前轮神经编辑 Ω | 0.223947 | 0.151021 | 280 / 550 | 未全过 |
| 同初始候选物理规则 Rule | 0.211591 | 0.153188 | 285 / 484 | 通过 |
| 同动作谱仿射对照 Simple | 0.215799 | 0.140576 | 234 / 450 | 通过 |
| **神经峰编辑 Δ** | **0.204029** | **0.157664** | **293 / 535** | **通过** |

88 种、160 件、每件四种模拟退化，共 640 条视图。正常和退化宏假峰上限分别为 1.171、0.960，退化总假峰上限为 550。Ω、Δ 共用重建的供体和父谱。旧 Repair 的 Smooth 使用不同上游标定，比较请按轮次分开。[全精度主表](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core.csv) · [物种配对区间](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_paired.csv) · [逐项判定](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/comparison.csv)

- **收益归属**　Δ 比 S 新命中 42 次、丢失 40 次，少报 34 个假峰。相对 Rule，Δ 多 8 次真命中、多 51 个假峰，宏 F1 差 +0.004476，描述性 95% 区间 [−0.008117, +0.018677]。强噪声 SNR10 对 S 的增幅为 0.042916，对 Rule 仅 0.003724。
- **为什么会失效**　大部分 AUC 提升来自排在第 11 位及以后的错误候选。正常谱被移除的 78 个检出中，27 个原本能匹配真峰。固定五动作，即使逐件知道检索答案，宏 Top-1 上限也只有 50.88%，低于 51.5% 门槛。[机制分析](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/README.md) · [逐峰核对](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/evidence/MECHANISM.md)
- **外部证据**　303 种和 305 种是[嵌套回顾](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/external.csv)。[另登记的同档案 8 种 9 件](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/RESULTS.md)已按锁定协议评分一次，Δ 相对 S 为 −0.019444，只有两个物种的差值非零。无法据此证明跨站点泛化或等效。

![混合排序、固定动作检索上限、训练侧可达性与补测上限](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/figures/preview.png)

图 A 是混合分与物理分的实际配对差。图 B、C 中的空心点和图 D 的曲线用已知结果求上限，不能作为模型成绩。[英文解读与图源](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md)

## 评审阅读路线

| 目的 | 建议阅读 |
|---|---|
| 理解问题和历次攻坚 | [研究背景](docs/background-and-methods.md) · [分阶段证据](docs/progress.md) · [数据来源](docs/data-and-evidence.md) · [物种隔离与评估](docs/study-protocol.md) |
| 判断论文主张 | [最新综合报告](reports/spectroflow-omega-delta.md) · [Ω 英文稿](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) · [Ω 补充](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/supplement.md) · [Δ 英文稿](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) · [锁后英文补充](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) |
| 找源表和原图 | [十张主表、13 个分表](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/panels.csv) · [925 个数值位置](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv) · [Ω 图源](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/figures/) · [Δ 图源](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/figures/) · [补图](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/figures/) |
| 对照实际算法 | [Ω 代码与锁](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/evidence/README.md) · [Δ 代码与锁](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/evidence/README.md) · [2×2 交叉回放](evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/exchange.csv) · [原生耗时](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/native/README.md) |
| 快速复算 | [公开复算指南](evidence/spectroflow-omega-delta-20261218/README.md) · [原复算回执](evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/receipts/20261217T160623775988Z/verification.json) · [公开范围](evidence/spectroflow-omega-delta-20261218/PUBLICATION_SCOPE.json) · [文件清单](evidence/spectroflow-omega-delta-20261218/manifest.csv) |

从仓库根目录运行。第一条只需 Python 3.12 标准库。完整检查使用 CPU，从已有特征、权重、封存谱和逐峰账开始。原性能验收器返回 1 表示未达标，复算驱动返回 0 表示结果可重现。

~~~sh
python -B -I -X utf8 evidence/spectroflow-omega-delta-20261218/check.py
python -m pip install -r evidence/spectroflow-omega-delta-20261218/requirements-extra.txt
python -B -I -X utf8 evidence/spectroflow-omega-delta-20261218/review.py --all
~~~

仅下载本轮目录的方法和不安装 PyTorch 的复算方案见[离线指南](evidence/spectroflow-omega-delta-20261218/README.md)。两份初稿共享数据，均为研究记录。公开快照未包含完整重训环境、隔离原始目标或未使用的新盲测集。

## 此前工作与历史复算

[基线](reports/spectrogen-v32.md) · [SpecBridge-X](reports/specbridgex-sprint1.md) · [V2](reports/specbridge-v2.md) · [PhySpec](reports/physpec-bridge.md) · [首次外部 Table 4](reports/table4-external.md) · [LogPhyMoE](reports/logphymoe-sprint.md) · [RPA](reports/rpa-former.md) · [三专家路由](reports/physroute-former.md) · [七动作](reports/physroute-dapom.md) · [PSG](reports/physroute-psg.md) · [PhyEx v2](reports/phyex-former-v2.md) · [SpectroFlow](reports/spectroflow.md) · [Repair](reports/spectroflow-repair.md)

<details>
<summary>展开截至 12 月 16 日的实验对照、原图与历史复算命令</summary>

## 2026 年 12 月 16 日 · SpectroFlow-Repair 已冻结

**更换预测起点后，零检出谱减少。新增神经编辑相对自己的起点只净增 1 次真峰匹配，多报 20 个假峰。** 目前保留 Smooth 和强规则作为论文关键对照，未将 Repair 升级为更优主模型。

| 88 种、160 件的分组开发比较 | 退化宏 F1 | 命中 / 假峰 | 如何理解 |
|---|---:|---:|---|
| 原 SpectroFlow | 0.152820 | 292 / 481 | 640 条退化视图里有 148 条零检出 |
| Smooth 底谱 | 0.164440 | 309 / 530 | 满足正常与退化的三条误报约束 |
| 同输入 MLP | 0.164438 | 311 / 545 | 与注意力模型共用候选和选择预算 |
| **SpectroFlow-Repair** | **0.162501** | **310 / 550** | 106 条零检出，较旧系统少 42 条。相对 Smooth 新增 3、丢失 2 |

**最有解释力的结果来自逐峰重放。** 网络用候选查询 IR 分块，在保留、加一条非负谱线和受保护的整谱替换之间决策。三专家四退化均漏掉的 537 个峰中，403 个能在候选里找到，5 个排到首位，最终找回 Dravite 的 1 个。两次原有匹配损失均落在 0.10 检测线与 0.18 保护线之间。[五个标本逐例查看](evidence/spectroflow-repair-20261216/tables/event_probe.md) · [全部候选](evidence/spectroflow-repair-20261216/tables/menu.csv)

**应用边界**　394 件外部标本的内选结果全部保留 Smooth。303 种与 305 种嵌套回顾的宏 F1 分别为 0.115610 和 0.118295，均不能归给新增编辑器。每工况补回四分之一完整 IR，新排序比同预算随机低 0.004397。主门槛通过 7/20，冲刺门槛通过 1/9。[全部判定](evidence/spectroflow-repair-20261216/tables/targets.csv) · [方法与边界](evidence/spectroflow-repair-20261216/METHODS.md) · [CPU 复算](evidence/spectroflow-repair-20261216/README.md)

![SpectroFlow-Repair 三个新增和两个丢失匹配的局部谱](evidence/spectroflow-repair-20261216/figures/Fig2.png)

[图文报告](reports/spectroflow-repair.md)按系统替换、神经增量和匹配 MLP 分开归因，列出压力测试、条件流、外部回顾与补测模拟。复核时可从[主张与源表索引](evidence/spectroflow-repair-20261216/claims.csv)开始。

## 上一轮 · SpectroFlow

**相对原版 PhysRoute-Former，假峰少了 69 个，真峰净命中只多了 1 次。** 在 88 个矿物种、160 件实测标本的四折开发评价中，640 个退化视图新增 38 次匹配，丢失 37 次，保留 254 次。宏峰 F1 从 0.151748 到 0.152820，配对差的 95% 描述区间为 [−0.009878, +0.011990]。宏零检出率却从 16.09% 升至 22.49%。原版仍是历史神经路由参照，本轮没有证明新系统优于强规则。初稿已完成，以下是可独立核对的研究证据。

| 评审问题 | 结果与边界 | 直接证据 |
|---|---|---|
| 网络在真实输出中做了什么？ | 先在受物理约束的完整谱和单峰编辑之间选择，再校准修复机会。第二阶段改变 47 条退化谱，新增 14 次匹配，多报 33 个假峰。各折实际采用模板或物理投影。 | [逐件动作](evidence/spectroflow-20261216/tables/actions.csv) · [锁定策略](evidence/spectroflow-20261216/tables/paper_S2.csv) |
| 误报控制是否带来整体优势？ | 同时满足三项误报上限的 Smooth 取得 0.164440。SpectroFlow 在核心、压力和外部回顾中均未达主要目标。末折大量选中低幅度底谱，真峰随假峰一起减少。 | [配对差](evidence/spectroflow-20261216/tables/paired.csv) · [末折失效](evidence/spectroflow-20261216/tables/fold3_notes.md) |
| 哪些峰被恢复？ | 三专家在四种退化下均漏掉的 537 个不同参考峰中，正式输出找回 7 个，分布在 4 个矿物种。固定提案中条件流净增 8 次匹配，属于另一项诊断。 | [7 例明细](evidence/spectroflow-20261216/tables/recovered.csv) · [固定候选对照](evidence/spectroflow-20261216/results/g3/fixed_summary.csv) |
| 如何理解应用收益？ | 每个工况模拟恢复 25% 的完整 IR，较随机恢复提高 0.013518，95% 描述区间跨零。只恢复 182 点窗口的差为 +0.000150。 | [预算与区间](evidence/spectroflow-20261216/tables/voi.csv) · [软件模拟](evidence/spectroflow-20261216/tables/paper_5.csv) |

![SpectroFlow 分工况峰恢复、假峰预算与物种配对差](evidence/spectroflow-20261216/figures/fig2_performance.png)

**评审入口**　按[图文报告](reports/spectroflow.md)了解研究动机和五项判定，按[逐项门槛](evidence/spectroflow-20261216/tables/targets.csv)和[完整结果](evidence/spectroflow-20261216/RESULTS.md)核对数字。仓库根目录运行 `python -I -B evidence/spectroflow-20261216/review.py` 即可用标准库复核目标。[完整复算说明](evidence/spectroflow-20261216/README.md)还包括预测谱重检、物种区间、补测队列和冻结权重推理。

## 更早的研究 · PhyEx-Former v2

在 88 种、160 件的四折开发评价中，PhyEx v2把四种退化条件下的宏峰 F1 从 0.151748 提高到 0.154822。相对原版多命中 10 个参考峰次，丢失 1 个，少报 7 个假峰。改动全部来自一级修复。新增神经头在主档没有发布补线，峰恢复和误报控制两项晋级标准均未通过。[研究裁决](reports/phyex-former-v2.md) · [逐项判定](evidence/phyex-former-v2-20261216/tables/verdict.json)

### PhyEx v2 找回的峰来自哪里？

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
| **PhysRoute · 原版参照** | **0.21397** | **0.15175** | **0.12868** | **0.11822** | **0.969** |
| Rule* · 加强规则 | 0.22051 | 0.15330 | 0.12853 | 0.11867 | 1.133 |
| MLP · DAPOM 匹配对照，含回退 | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 0.965 |
| Graph · DAPOM 七动作，含回退 | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 0.980 |
| PSG、其匹配 MLP 和确定性 Det（各自） | 0.21397 | 0.15175 | 0.12868 | 0.11822 | 0.969 |
| P · 仅固定一级修复，机制对照 | 0.21499 | 0.16139 | 0.12857 | 0.12744 | 0.951 |
| Vote · 同池票数 | 0.21217 | 0.15678 | 0.12858 | 0.12293 | 0.982 |
| Prior · 同池先验 | 0.21835 | 0.15732 | 0.12857 | 0.12336 | 0.977 |
| PhyEx-Former v2 · 完整策略 | 0.21397 | 0.15482 | 0.12866 | 0.12045 | 0.962 |
| SpectroFlow 对照 · W | 0.22563 | 0.17011 | 0.12857 | 0.13646 | 1.013 |
| SpectroFlow 对照 · Smooth | 0.22569 | 0.16444 | 0.12850 | 0.12926 | 0.928 |
| **SpectroFlow · 全折锁定** | **0.20081** | **0.15282** | **0.12883** | **0.11982** | **0.836** |
| **SpectroFlow-Repair · 全折锁定** | **0.22569** | **0.16250** | **0.12849** | **0.12901** | **0.951** |

[Repair 全精度源表](evidence/spectroflow-repair-20261216/tables/performance.csv) · [配对与删折](evidence/spectroflow-repair-20261216/tables/paired.csv) · [SpectroFlow 全精度源表](evidence/spectroflow-20261216/tables/performance.csv) · [误报上限与判定](evidence/spectroflow-20261216/tables/targets.csv) · [强规则与失效分析](reports/spectroflow.md)

[PhyEx 主档速查](evidence/phyex-former-v2-20261216/tables/primary_summary.csv) · [四表四图与结论](reports/phyex-former-v2.md) · [方法与引用](evidence/phyex-former-v2-20261216/reports/METHODS.md) · [英文结果与局限](evidence/phyex-former-v2-20261216/reports/RESULTS.md)

[PSG 正常与成本](evidence/physroute-psg-20261214/tables/Table1_clean.csv) · [退化、配对和逐折结果](evidence/physroute-psg-20261214/tables/Table2_degraded.csv) · [机制](evidence/physroute-psg-20261214/tables/Table3_mechanism.csv) · [覆盖与原版回顾](evidence/physroute-psg-20261214/tables/Table4_coverage.csv)

DAPOM 的[正常源表](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [退化与逐折源表](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [扩展减各参照](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [各角色定义及全部简单规则](reports/physroute-dapom.md)

![保留的三专家合成与整谱选择路径，虚线标示七动作扩展](evidence/physroute-dapom-20261214/figures/Fig1.png)

## 哪一次外部评价仍属首次验证？

| 研究问题 | 共同队列结果 | 支持范围 |
|---|---|---|
| [首次外部验证](reports/table4-external.md) | 预先指定的 S4_B10 并集 F1 为 0.10935，相对复现的 B、B_G 分别高 0.05248、0.06856。两项 97.5% 配对区间下限均为正。 | 同一 RRUFF 档案的 303 个未见种、392 件、734 条观测。峰 F1 获支持，整谱 RMSE 未同时改善。 |
| [原版 PhysRoute 回顾](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv) | 同一共同队列并集 F1 为 0.11227，RMSE 0.14516，FP/谱 1.499。原版与旧规则同谱。 | 目标已揭盲。修复两件降序坐标后的 [305 种敏感性分析](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) 为 0.11473。DAPOM、PSG、PhyEx v2 均未进行新的外部评价。 |
| [SpectroFlow 回顾](evidence/spectroflow-20261216/tables/external_scores.csv) | 303 个种的并集 F1 为 0.103859，低于 LogPhyMoE 的 0.114495。305 种敏感性结果为 0.106183，低于 R1 的 0.116607。 | 先冻结 394 件预测，再关联历史已揭盲目标。两个分母重叠，未新增独立验证。 |
| [SpectroFlow-Repair 回顾](evidence/spectroflow-repair-20261216/tables/external_summary.md) | 两个嵌套队列为 0.115610 与 0.118295。全量选择 KEEP，所有预测均等于 Smooth。 | 同一档案回顾，不能把该结果归给编辑器。 |

## 从哪里开始

| 我想了解 | 建议入口 |
|---|---|
| 数据从何而来，何谓“未见种” | [224 件／126 种的配对与分折](docs/data-and-evidence.md) · [评价协议与统计单位](docs/study-protocol.md) |
| 研究如何从基线走到当前方法 | [背景与方法](docs/background-and-methods.md) · [分阶段结果](docs/progress.md) · [历史首页与原复算命令](HISTORY.md) |
| 物理限制、神经网络和强规则分别起什么作用 | [原版三专家实验](reports/physroute-former.md) · [七动作检验](reports/physroute-dapom.md) · [跨供体峰集合生成](reports/physroute-psg.md) |
| SpectroFlow-Repair | [数值摘要](evidence/spectroflow-repair-20261216/RESULTS.md) · [图表和复算](evidence/spectroflow-repair-20261216/README.md) · [发布范围](evidence/spectroflow-repair-20261216/PUBLICATION_SCOPE.json) |
| SpectroFlow 证据 | [复算入口](evidence/spectroflow-20261216/README.md) · [冻结索引](evidence/spectroflow-20261216/FROZEN.json) · [发布范围](evidence/spectroflow-20261216/PUBLICATION_SCOPE.json) |
| PhyEx v2 四折证据 | [PhyEx 复算入口](evidence/phyex-former-v2-20261216/README.md) · [发布范围](evidence/phyex-former-v2-20261216/PUBLICATION_SCOPE.json) · [真实谱例](evidence/phyex-former-v2-20261216/figures/fig3_spectra.png) |
| 复核历次实验 | [PSG 复算入口](evidence/physroute-psg-20261214/README.md) · [PSG 发布范围](evidence/physroute-psg-20261214/PUBLICATION_SCOPE.json) · [七动作复算](evidence/physroute-dapom-20261214/README.md) · [原版权重与回顾复算](evidence/physroute-former-20261213/README.md) |

### 复核 SpectroFlow-Repair

从仓库根目录运行下列命令。第一步只需 Python 标准库。后续使用数值依赖核对历史封存、内部逐峰评分和候选动作。另有五事件、补测队列及权重重放，见[分步复算与历史依赖](evidence/spectroflow-repair-20261216/README.md)。

```bash
python -I -B evidence/spectroflow-repair-20261216/review.py
python -m pip install -r requirements-replay.txt
python -B evidence/spectroflow-repair-20261216/src/replay.py
python -B evidence/spectroflow-repair-20261216/src/rescore.py
python -B evidence/spectroflow-repair-20261216/src/replay_menu.py
```

### 复核 SpectroFlow

在仓库根目录使用 Python 3.12。第一条命令只依赖标准库，核对公开文件、五项裁决及补测主点估计。安装下列数值依赖后可重检内部峰、复核物种区间与补测模拟。冻结权重重放另需 CPU 版 PyTorch，详见[分步指南](evidence/spectroflow-20261216/README.md)。

```bash
python -I -B evidence/spectroflow-20261216/review.py
python -m pip install -r requirements-replay.txt
python -B evidence/spectroflow-20261216/src/rescore.py
python -B evidence/spectroflow-20261216/src/intervals.py
python -B evidence/spectroflow-20261216/src/replay_voi.py
```

前一轮 PhyEx v2 的内选、标定和固定修复重建仍可按[原复算说明](evidence/phyex-former-v2-20261216/README.md)单独核对。

仓库提供按阶段固定的研究证据、分析代码和派生输入。完整仪器档案、旧基线训练权重和全套训练环境留在原工作区。数据与代码来源见[归属说明](docs/data-and-evidence.md)。

</details>

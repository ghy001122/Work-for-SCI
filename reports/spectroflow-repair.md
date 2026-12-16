# SpectroFlow-Repair 评审报告

**2026 年 12 月 16 日 · SF-Repair-01 · 已冻结**

[评审包与复算](../evidence/spectroflow-repair-20261216/README.md) · [完整数字](../evidence/spectroflow-repair-20261216/RESULTS.md) · [29 项判定](../evidence/spectroflow-repair-20261216/tables/targets.csv) · [主张和证据](../evidence/spectroflow-repair-20261216/claims.csv) · [上一轮 SpectroFlow](spectroflow.md)

**论文应保留 Smooth 和强规则作为关键对照。当前证据不支持将 Repair 升级为更优主模型。** 更换预测起点后，旧系统的 148 条零检出退化谱减至 106 条。但与新方法实际使用的 Smooth 底谱相比，网络在 640 条退化谱中改了 38 条，新增 3 次真峰匹配、损失 2 次、多报 20 个假峰。描述这一差异需要区分底谱、可选动作和最终放行。

## 研究问题与比较对象

同一矿物的 IR 与 Raman 谱都受振动模式影响，峰的可见性和强度却不同。这里要从一件标本的实测 IR 预测其相对 Raman 谱，检验在训练库没有同种矿物、IR 缺带或含噪时，哪些参考峰仍能被找回。此前的 [SpectroGen 复现](spectrogen-v32.md)提供共同背景，[PhysRoute-Former](physroute-former.md)在三种供体检索与幅度方案之间选谱。[原 SpectroFlow](https://github.com/ghy001122/Work-for-SCI/tree/bc5a4c949e2b21f015e556a6738bce20442e8a37/evidence/spectroflow-20261216)相对冻结路由少报 69 个假峰，但仅净增一次匹配，部分输出整条谱都达不到检峰线。Repair 检验能否减少这种失败，同时保留已有真峰。

| 评审问题 | 对照 | 四退化宏 F1 配对差与描述性 95% 区间 | 原始峰计数变化 |
|---|---|---:|---:|
| 整套系统替换有何收益 | Repair − 旧 SpectroFlow | +0.009681 [−0.000099, +0.019997] | 新增 43，丢失 25，假峰 +69 |
| 网络编辑给自己的起点带来什么 | Repair − Smooth | −0.001939 [−0.004208, −0.000025] | 新增 3，丢失 2，假峰 +20 |
| 注意力是否优于同输入的小网络 | Repair − 匹配 MLP | −0.001937 [−0.004393, +0.000120] | 新增 4，丢失 5，假峰 +5 |

相对旧系统，低端缺带 10% 和 25% 的 F1 分别提高 0.036355 和 0.022632，20 dB 和 10 dB 噪声下分别降低 0.012377 和 0.007888。去掉折 3，整体差变为 −0.010485。相对 Smooth，88 个物种中 2 胜、76 平、10 负，去掉折 2 后差变为 +0.000173。**增益依赖工况和折，两个比较均不足以外推到全新队列。**

![图 1 各方法的实际效果与配对差](../evidence/spectroflow-repair-20261216/figures/Fig1.png)

[主表 1](../evidence/spectroflow-repair-20261216/tables/paper_1.csv) · [主表 2](../evidence/spectroflow-repair-20261216/tables/paper_2.csv) · [工况与种子](../evidence/spectroflow-repair-20261216/tables/paper_S1.csv) · [完整配对数据](../evidence/spectroflow-repair-20261216/tables/paired.csv) · [误报预算](../evidence/spectroflow-repair-20261216/tables/budgets.csv)

## 方法贡献与约束

1. **可直接检验的物理约束。** 先按 IR 覆盖率、粗糙度和检索距离分位连续混合 G7、R2 与 P，得到已有底谱 Smooth。最多 12 个异种供体形成最多 24 个峰族。每族可渲染非负、有限支撑的伪 Voigt 线，并按三个专家的弱峰做半步或全步投影。加线必须保留所有旧检测坐标，且只允许在中心附近多检出一个峰。整谱替换必须非空并保留显著度至少 0.18 的峰。两者都只能约束预测谱上的结构。
2. **将候选排序和放行分开实测。** 对每条谱最多 80 个去重动作，49 维候选特征查询按 32 点分块的 IR。四头交叉注意力读取有效观测，集合自注意力比较候选。排序头选第一名，放行头只判断这一个，失败则保留 Smooth。对照 MLP 共用特征、候选和内选机会。模型不读取矿种名称、查询 Raman、目标掩码或人为退化标签。
3. **把供体库大小与命中证据分开。** 用有效供体数除以适格供体数，在有支持的供体中计算命中率，并标识空支持。用相同候选检验概率尺度，再另看重新排序及真实渲染结果。避免把候选概率更准直接写成最终峰恢复更好。

[方法与变量定义](../evidence/spectroflow-repair-20261216/METHODS.md) · [Smooth 与线形](../evidence/spectroflow-repair-20261216/src/anchor/anchor.py) · [候选生成](../evidence/spectroflow-repair-20261216/src/menu.py) · [注意力与 MLP](../evidence/spectroflow-repair-20261216/src/repair_net.py) · [放行规则](../evidence/spectroflow-repair-20261216/src/selection.py) · [内选记录](../evidence/spectroflow-repair-20261216/tables/selection.csv)

## 五次改变参考峰匹配的编辑

| 标本 | 输入 | 参考峰 → 检测位置，cm⁻¹ | 撤销或重渲染证据 |
|---|---|---|---|
| Dravite · R050059 | 20 dB | 244 → 250 | 半步加线找回三专家全漏峰，模板 248 也能命中 |
| Fluorite · R050046 | 20 dB | 928 → 932 | 替换为 R1 后新增匹配，仍有一个假峰 |
| Kyanite · R050450 | 10 dB | 326 → 320 | 模板 316 超出容差，半步 318 与全步 320 均命中 |
| Columbite-(Fe) · R060001 | 10 dB | 876 → 原 870 | 换成 G7 后丢失，原显著度 0.148528 |
| Baddeleyite · R060016 | 10 dB | 330 → 原 322 | 换成 G7 后丢失，原显著度 0.178408 |

15 次加线贡献 2 个新匹配和 13 个额外假峰。23 次整谱替换增加 1 个匹配，丢失 2 个，额外假峰 7 个。三次新增均来自折 1，两次丢失均来自折 2。后两处旧峰通过 0.10 检测线，却都低于 0.18 保护线。撤销后旧匹配恢复，分段重配不能解释这两例。五例只解释本轮发生过的变化，不能估计降低保护线后会有多少收益。

![图 2 三处新增与两处丢失的局部光谱](../evidence/spectroflow-repair-20261216/figures/Fig2.png)

[五事件原表](../evidence/spectroflow-repair-20261216/tables/five_events.csv) · [14 条撤销及投影记录](../evidence/spectroflow-repair-20261216/tables/event_probe.csv) · [画图谱点](../evidence/spectroflow-repair-20261216/figures/Fig2_spectra.csv) · [逐例重放](../evidence/spectroflow-repair-20261216/src/event_probe.py)

## 候选在哪一步流失

核心 800 条视图共形成 **45,399 个合法动作**。评分时把保住全部原匹配且新增匹配不多报假峰，或保住全部原匹配且减少假峰的整谱替换，记作成功。加线还要求新检出位置落在实测支持域内。该标签仅用于训练和事后评价。

| 范围 | 至少有一个成功动作 | 首选成功 | 最终改谱 | 已改谱中成功 |
|---|---:|---:|---:|---:|
| 全部四折退化视图 | 516 / 640 | 32 / 640 | 38 | 3 |
| 内选允许编辑的三折 | 380 / 480 | 23 / 480 | 38 | 3 |

全四折首选包括 KEEP 折的诊断排序。首选成功和最终改谱是两类分母，不能把 38 当作 23 的子集。在允许编辑的折，有成功选项的 380 条中只有 23 条排在首位，最后只放行了其中 3 条。按“标本 × 参考峰位置”去重，D、R1、R2 在四退化全部漏掉的 537 个身份中，403 个在至少一个候选中能命中，5 个能到诊断首位，正式输出仅恢复 Dravite 的 1 个。可达统计允许事后遍历动作，也可能伴随其他损失。

在另一项固定候选诊断中，同一批 7,169 个有支持候选的平均原始成功概率从 72.33% 降至 10.61%，实测 11.20%。校准后 Brier 从 0.099841 降至 0.098301，同面板常数为 0.099464。固定 208 个宽松提案后，CFM 和 OT-CFM 各增 9、失 6，回归增 13、失 4。两种流均多达 734 个总假峰，超出 560 上限，均未进入最终预测。候选校准改善与神经生成优势要分别评价。

![图 3 候选筛选、供体尺度和固定提案实验](../evidence/spectroflow-repair-20261216/figures/Fig3.png)

[候选逐条记录](../evidence/spectroflow-repair-20261216/tables/menu.csv) · [决策与拒绝原因](../evidence/spectroflow-repair-20261216/tables/actions.csv) · [全漏身份](../evidence/spectroflow-repair-20261216/tables/hard_menu.csv) · [主表 3](../evidence/spectroflow-repair-20261216/tables/paper_3.csv) · [校准与固定提案说明](../evidence/spectroflow-repair-20261216/tables/g3_notes.md)

## 预算、压力与应用

**无补测主结果**。正常宏 FP ≤ 1.171、退化宏 FP ≤ 0.970 和退化总 FP ≤ 560 三项共同约束下，Repair 的正常与退化宏 F1 为 0.225694 和 0.162501，均低于 0.232 和 0.178 目标。Smooth 为 0.225694 和 0.164440，也同时遵守三个上限。只在旧输出等于未经编辑且峰高不足 0.10 的 D 时回退 Smooth，D-guard 已能让 50 条空谱重新检出，退化 F1 达 0.169024，但正常宏 FP 为 1.208144。W 退化 F1 为 0.170105，总假峰 585。不能只按最高 F1 选方案。Repair 的退化宏零检出率 15.60%，零真峰命中率仍有 63.55%。

**压力测试**。七工况、三次共享噪声实现构成 1,760 条主视图。四类等权的 Repair 宏 F1 为 0.172317，较 Smooth、W 和 W+ 分别为 −0.000651、−0.003744 和 −0.002243。对两条 W 规则均未达到 +0.008。按宏 FP 0.97 插值的诊断值为 0.159276，D-guard 为 0.168992。插值结果与实际采用的工作点分开报告。

![图 4 受控压力测试与等误报比较](../evidence/spectroflow-repair-20261216/figures/Fig4_stress.png)

**外部回顾**。全量内选锁定 KEEP，394 件均逐点等于 Smooth。已披露的共同队列 303 种、392 件、734 条观测得到 0.115610，较 LogPhyMoE 高 0.001115，区间跨零。加回两件修复降序 IR 坐标的标本后，305 种、394 件、736 条为 0.118295，较 R1 高 0.001688。均未达绝对目标，两队列嵌套，每件对所有波长只使用同一条预测。外部没有新增网络改谱，也没有新的独立盲测。[首次外部验证](table4-external.md)的结论只归属于当时锁定的方法。

**补测模拟**。每个退化工况恢复 40/160 件完整 IR，Repair 的新排序得到 0.174494，相对不补测提高 0.011993。但同预算随机期望为 0.178891，差 −0.004397 [−0.014441, +0.008965]，平均少 12.5 次命中、多 19.5 个假峰。恢复一个 182 点窗口相对随机差为 −0.003354。沿用旧排序时 Smooth 为 0.191660，Repair 为 0.189845，代价是还要运行旧预测器。随机期望及同分配额可产生小数。模拟获得更多输入的收益不计入无补测成绩。

![图 5 已披露外部队列与补测排序](../evidence/spectroflow-repair-20261216/figures/Fig5_transfer.png)

[补表 S3](../evidence/spectroflow-repair-20261216/tables/paper_S3.csv) · [压力](../evidence/spectroflow-repair-20261216/tables/stress_summary.md) · [外部](../evidence/spectroflow-repair-20261216/tables/external_summary.md) · [主表 4](../evidence/spectroflow-repair-20261216/tables/paper_4.csv) · [补测口径](../evidence/spectroflow-repair-20261216/tables/voi_note.md)

## 证据等级与研究状态

- 160 件、88 种重复用于方法开发。四折按物种分组，每折 22 种，内层 44 种拟合、22 种选择，66 种重拟。历史上游保留对侧 11 种标定，内层使用代理，三种子仅属于本轮新头。95% 区间按物种成组重抽 10,000 次，反映描述性波动。72 个合格检索查询只覆盖 38 种。
- 每架构 11 个训练范围、3 个种子，两架构共 66 次拟合。注意力头每种子 12,706 个参数，对照 MLP 13,602 个。累计拟合分别约 132.43 秒与 91.52 秒。四折 800 条视图、两架构三种子的 CPU 网络前向合计约 4.06 秒，不含供体检索、渲染、评分和传输。[补表 S2](../evidence/spectroflow-repair-20261216/tables/paper_S2.csv) · [训练记录](../evidence/spectroflow-repair-20261216/tables/training.csv)
- 20 项主门槛通过 7 项，9 项冲刺门槛通过 1 项。通过项来自三条误报约束、两个固定提案新增数、两个外部点估计和 80 个补测名额的排序差。**没有证明注意力优于匹配 MLP、条件流优于回归，或新排序优于随机补测。** 实证贡献集中在可重放的峰保护、候选排序损耗、库尺度修正及对照归因。旧版本和未过门槛结果一并保留。

[英文方法](../evidence/spectroflow-repair-20261216/METHODS.md) · [核验范围](../evidence/spectroflow-repair-20261216/PUBLICATION_SCOPE.json) · [代码及数据来源](../docs/data-and-evidence.md) · [研究沿革](../docs/progress.md)

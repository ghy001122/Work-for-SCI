# 研究背景与方法名称

## 为什么研究 IR→Raman

IR 和 Raman 都观察晶格或分子的振动响应，峰的可见性和强度随测量机制与条件改变。本项目考察在规定采集条件下，实测 IR 能否约束一条相对 Raman 谱。整谱误差下降可能伴随弱峰消失，因此研究同时追踪整谱 RMSE、峰 F1、召回、假峰和峰中心误差。

研究参照为 Zhu 与 Tadesse 的 SpectroGen。原工作提供 IR–Raman 数据和生成模型。本项目先重建同标本配对与物种隔离协议，完成本机对照，再从真实共同漏峰出发检验检索、逐峰编辑与新生。原论文的图像指标与本项目的数值谱指标各有评估条件。[SpectroGen 论文](https://doi.org/10.1016/j.matt.2025.102434) · [基线复核](../reports/spectrogen-v32.md)

## SpectroFlow-DHO 如何检验一次编辑的价值

[研究报告](../reports/spectroflow-dho.md) · [结果表说明](../evidence/spectroflow-dho-20261223/README.md) · [系统对照图](../evidence/spectroflow-dho-20261223/comparison.svg)

单条 IR 对 Raman 的约束可能不足。约化 A–B–A 系统只改变外原子间弹簧，就能得到相同 IR 和八种 Raman 响应。该构造只说明非唯一性。实矿实验通过训练侧供体和带宽先验约束候选，再用真实留出物种检验选择是否可靠。

| 记号 | 在这次比较中回答的问题 |
|---|---|
| L、L fit、L gap | 冻结的投票微移与重构对照、新嵌套扰动下的同类重拟、受既往数据启发的低端缺带诊断。主对照固定为 L。 |
| L+ | 可见缺带和多滞后证据能否帮助在 S、投票微移和重构间选路？它也是神经编辑的起点。 |
| DHO | 用全带 IR、源峰风险、保留峰和供体信息比较候选，最多一次换峰或空谱成核。只有符合重检约束的编辑才能与保留竞争。 |
| linear、mlp、no_graph、no_set | 让线性头和 MLP 面对相同可行动作，另行去除图或集合层以分离网络增量。 |
| Gaussian | 在已选位置用相同质量和标称宽度改为高斯，重绘失败就回退。另列两种核各自可行的动作。 |

DHO 配方 R1_BASE 到 R4_HIGH_PRECISION 与历史检索方法 R1、R2 使用不同命名空间。图、输运和成核依赖配方，部署投票选出 R1_BASE。[部署配方](../evidence/spectroflow-dho-20261223/study.json) · [同动作与重训对照](../evidence/spectroflow-dho-20261223/tables/contrasts.csv)

## SpectroFlow-V5 如何检验全频生成与整谱选择

[问题、方法与结果](../reports/spectroflow-v5.md) · [源码导读](../evidence/spectroflow-v5-20261223/src/README.md) · [同面板指标](../evidence/spectroflow-v5-20261223/tables/T1.csv)

V5 希望摆脱上一轮固定候选动作对新峰位置的限制。用同一条退化 IR，先构造训练供体给出的起始谱 S，再估计各波数的可靠性、峰事件概率与线形参数。解码器允许可变峰数，最小峰距为 8 cm⁻¹。仲裁器在同一次输入的五条完整谱中硬选一条。只有最终谱重检出的峰参与正式评分。对各候选单独匹配实测峰，可追溯候选、得分、选择与实收之间的差距。

| 表中记号 | 方法与所用信息 |
|---|---|
| B、B_G、CNN1D | 前两项为同协议下本地重建 SpectroGen 的两种训练安排，原论文的图像指标另有定义。CNN1D 为直接卷积预测。 |
| D、R1、R2 | D 从训练库选择并配准供体，R1 改变检索策略，R2 加入幅度处理。 |
| S、W | S 随 IR 覆盖、粗糙度和检索风险平滑组合规则路由、共识修复和幅度处理。W 用离散选择及弱线处理。 |
| Δ、ID+ | 早期神经编辑方法，主表保留各自已冻结的外折输出。ID+ 六个动作是本轮对照候选覆盖的起点。 |
| L | 用逐位置逻辑回归和固定 IR 质量判据在位移 S 与重新合成之间选路。与 ID+ 使用同一候选集的简单线性排序器另有定义。V5 使用训练内拟合的线性锚，路由由网络学习。 |
| V5 | LG-RelRouter 估计可靠性，DonorField-Conformer 预测全频事件场，WarpDP-Synth 产生保留、微移、柔抑、新生和融合，SpecArbiter-V5 结合观测质量及候选比较结果选谱。 |

固定已选路径后将位移归零的 NoShift 用于隔离一次操作对峰位和命中的影响。去微移、去新生和融合、逐点网络三组对照均重新训练，候选及其排序都可变化。比较完整系统时应同时报告假峰成本、独立峰覆盖和配对区间。[位移审计](../evidence/spectroflow-v5-20261223/tables/motion_effects.csv) · [重训消融](../evidence/spectroflow-v5-20261223/tables/T4.csv)

## ID+ 如何检验“有候选，却没有恢复”的原因

[完整流程图](../evidence/spectroflow-id-20261221/figures/F1.svg) · [终局实测](../reports/spectroflow-id.md) · [代码和数据入口](../evidence/spectroflow-id-20261221/README.md)

一次预测先从训练库选择供体，形成平滑起始谱 S。网络把可见 IR 区间编码成局部表征，根据完整 IR 为供体赋权，并允许候选线找不到对应。候选包含起始峰、弱专家峰和训练库实测线。候选间的共现仅来自训练物种。局部匹配与精排在缩减候选前执行。[供体权重](../evidence/spectroflow-id-20261221/src/donor_condition.py) · [候选池](../evidence/spectroflow-id-20261221/src/wide_pool.py) · [匹配](../evidence/spectroflow-id-20261221/src/lightglue_spec.py)

对一个拟加入的峰，模型预测有符号位移和空状态的分布。非负伪 Voigt 轮廓与训练侧观测残差对齐，门控再检验方向、概率和几何条件。实际退化输出中没有位移通过。核验梯度只能说明训练时损失与参数相连，最终峰位和命中仍需独立检验。[位移](../evidence/spectroflow-id-20261221/src/dfine_shift.py) · [训练信号](../evidence/spectroflow-id-20261221/tables/TS33.csv) · [实际位移](../evidence/spectroflow-id-20261221/tables/TS20.csv)

每个动作都生成一条完整谱。最终可保留 S、用 T 整谱替换、以 SUP 衰减单个弱分量，或从三个 ADD 方案中选择一个。第三槽可以根据前两槽的遗漏再提名。模型在离散动作上训练，计算整种期望 F1，并计入首位错误、跨工况并集和末次命中损失。独立的补测模块在生成器封存后学习完整 IR 替换的预期后果。[决策层](../evidence/spectroflow-id-20261221/src/toppush_union_dp.py) · [第三槽](../evidence/spectroflow-id-20261221/src/marginal.py) · [补测](../evidence/spectroflow-id-20261221/src/voi_poisson.py)

术语对照见[主表](../evidence/spectroflow-id-20261221/tables/T1.csv)。IDPlus 对应 ID+，Simple 对应 ID+ linear，DeltaSimple 是 Δ 的线性对照。Rule 使用 Δ 的初始候选。NoShift 锁定 ID+ 的实际动作和提案，只把位移退回零。NoSUP、Legacy24、NoFirstUnion 分别是去衰减、窄池和去首位及并集项的重拟干预。不同代的同名简单模型使用各自的菜单。

## SpectroFlow Ω 与 Δ 如何检验真实峰恢复

**S 的含义按轮次限定。** 在 Ω 与 Δ 中，平滑父谱根据 IR 覆盖、粗糙度及供体距离，混合硬规则 G7、专家一致性修复 P 与稳健专家 R2。小训练库使用按支持归一、物种平衡的低通背景，66 种使用对应折先验，88 种部署使用既有背景和路由。旧 Repair 的内部标定和同名 Smooth 结果单列。[上游计算](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/src/omega_upstream.py) · [Ω 方法](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md)

**Ω** 用 PhysASU-Net 结合 IR 分块与供体家族证据，保留父谱，在保护式替换与容许漏掉一个弱检出的替换之间竞争，并可提供三个单线选择。训练时在固定动作集上用动态规划计算物种级期望峰 F1，模型输出实际可重检的谱。容许弱峰删除导致 15 个旧命中丢失。[动作统计](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/t1_tradeoff.csv)

**Δ** 把决定细化到已有峰与新增峰。物种库按出现、有效域内未出现、缺支持三态计算有正负方向的共现关系。局部 IR 卷积、专家特征和跨峰注意力共同估计保留、新增、可达和中心位移。混合物理分后，受保护的线形渲染提供保留、抑制、加一、交换、加二五种操作。完整峰表须通过几何检验。[特征](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/delta_inputs.py) · [网络](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/peaknet.py) · [动作与物理约束](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/delta_menu.py)

**归因**　Rule 自行排序同一候选池，Simple 重用 Δ 的完整动作谱，NoShift 固定动作并取消中心位移。对比 S、Rule、Simple 的结果分别反映全部编辑、与物理规则的差异及相同动作下的读出差异。正负候选对的 AUC、首位安全率、逐谱 TP 和去重身份覆盖是不同终点。[对照定义](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/protocol/CONTROL.md) · [英文机制补充](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md)

## SpectroFlow-Repair 如何区分底谱与编辑贡献

此前的 SpectroFlow 偶尔选择整条谱都达不到检峰线的输出。保留原系统，并加入一个仅在 D 未经编辑且峰高不足时回退的对照，可以估计简单规则能解决多少空谱问题。新方法直接从已有的 Smooth 底谱出发。它按 IR 覆盖率、粗糙度和检索分位连续混合 G7、R2 与 P，使用弱峰一致性来限定线位。P 可能已含冻结神经路由的贡献。将 Repair 与 Smooth 配对，才能隔离本轮新增网络的作用。

候选包含一条非负谱线的添加和受保护的整谱替换。新增谱线必须保住全部旧检出，替换只保护显著度至少 0.18 的峰。先检查预测侧的约束，再将合法动作交给网络。候选通过交叉注意力查询 IR 分块，通过集合自注意力与其他候选比较，只有首选能接受放行检验。去重和供体比例修正减少重复动作与不同库规模对证据的影响。最终是否命中实测峰由独立评分确定。

[计算定义](../evidence/spectroflow-repair-20261216/METHODS.md) · [候选代码](../evidence/spectroflow-repair-20261216/src/menu.py) · [新增与丢失案例](../evidence/spectroflow-repair-20261216/tables/event_probe.md) · [对照结果](../reports/spectroflow-repair.md)

## SpectroFlow 如何把检峰结果用于训练

原版在三个物理专家间选择整条谱。SpectroFlow 将原版、固定修复及质量规则等八种底谱按实际数值去重，每条底谱可保持原样或加入一条训练供体支持的非负谱线。输入的 IR 掩码决定哪些局部差分可用。供体共现图区分未测与实测缺峰。多尺度编码、图上的有界投影和分层概率共同决定底谱及编辑。候选必须经过完整重检，保留旧的全轴检出，在指定位置附近只新增一次检出。

训练先对固定候选逐一检峰。按物种和工况卷积预测峰数的概率分布及相应的命中一阶矩，可在离散检峰不变时对模型的期望 F1 求梯度。第二阶段学习区分直接有效、潜在可修和其余候选，比较固定投影、回归与条件流。物理保护约束作用在预测谱，实际增失另按实测参考段重新匹配。内选采用了模板和物理投影，条件流的局部增益仅见于固定提案回放。

补测部分用另一个预测头估计当前无命中风险及恢复 IR 后的边际收益，在固定件数下重排队列。[完整方法](../evidence/spectroflow-20261216/METHODS.md) · [技术评估](../reports/spectroflow.md) · [历史方法对照](../evidence/spectroflow-20261216/tables/performance.csv)

## PhysRoute-Former：把供体、幅度和选择分开检验

RPA 的重度遮挡实验显示，修复幅度触界不足以恢复检峰。本轮问：当 IR 不完整时，检索与幅度估计是否需要一起改变？在同一批物理候选上，网络能否比只看覆盖率和粗糙度的规则挑出更好的整条谱？

1. D 沿用原分带对数配准，R1 在查询与供体的共同实测域分别归一化并惩罚低支持，R2 使用稳健截尾和受条件约束的分段差分。三者共享冻结 B 背景。候选变换受单调、位移、非负和离散面积约束。Mask25 的检索 × 幅度交叉回放把两因素拆开；逐峰分析区分候选不可达、排序失败与切换门限损失。
2. 查询流用观测支持加权的 Conformer 编码，算子流通过 PO-FiLM 让覆盖、配准和幅度信息调制候选，SA-Delta 分离候选谱形和幅度差。六节点 HBEGA 交互后，局部效用和图残差共同参与决策。PCUD 使用训练侧反事实效用监督。Hard-MoPE 保留一条合法整谱，没有逐峰使用真值拼谱。
3. 实测支持的是该组合在四种退化均值上对规则的有限增量。两个固定专家均值更高，外部回顾时网络未改变规则选择。不能将物理专家的改进归因于单个网络子层，也不能把数值约束等同于真实振动定律。

[模块与论文出处](../evidence/physroute-former-20261213/PROTOCOL.md) · [实际架构](../evidence/physroute-former-20261213/figures/Fig1.svg) · [检索与幅度交互](../evidence/physroute-former-20261213/tables/cross_effects.csv) · [路由实测](../evidence/physroute-former-20261213/tables/routing_effects.csv)

## PhyEx-Former v2：能否在保留锚谱时恢复几条漏峰

原版选择一条完整谱。PSG 表明其他供体在目标位置附近有峰，不等于该峰能安全地加入预测。PhyEx 将这一过程拆成固定修复与神经选择两步。先按 D 的距离分位选择高一致性补线或孤立响应抑制，再给未被改动的谱生成非负试谱。先重检，只有全轴旧峰仍在且仅多一个合规峰的提案才能进入二级选择。

二级以“供体 × 峰族”为轴，在每个供体中编码相隔超过 16 cm⁻¹ 的伴随峰，再用不同供体的支持与可观测反例形成差分。背景先验比较候选供体与合法训练库的出现率。局部 IR 仅在有连续观测支持时提供信息，不能把 IR 缺测当作 Raman 峰不存在。网络对同一标本五视图进行分组监督，输出有益、有害与中性的排序分数。主档的正式增量只来自一级，二级的实验依据限于排序变化。

[整体架构](../evidence/phyex-former-v2-20261216/figures/fig1_architecture.png) · [方法、先验及迁移来源](../evidence/phyex-former-v2-20261216/reports/METHODS.md) · [网络源码](../evidence/phyex-former-v2-20261216/PhyExV2/kit/phyex.py) · [从候选到发布](../reports/phyex-former-v2.md)

## 跨供体峰集合生成怎样补充整谱选择

原版只能在 D、R1、R2 中选一整条谱。PSG 检验三者共同遗漏的峰是否能从其他训练种的实测谱线补回。它从共同可见 IR 区间选取全局和局部供体。峰集合注意力同时使用局部 IR 窗口、峰距、谱线重叠和共享供体。模型预测存在分数、受限峰位和非负面积，以固定宽度的伪 Voigt 核写回原谱，并对原有预测峰逐一检查。

两例内选新增检出和正式四折分别统计。正式查询中所有提案均在保护步骤之前停止。跨版本逐峰关联把原三谱共同漏峰、排序和切换门限三类损失分别与新候选的几何距离对齐。[方法与实测](../reports/physroute-psg.md) · [网络](../evidence/physroute-psg-20261214/src/net.py) · [逐线保护](../evidence/physroute-psg-20261214/src/render.py)

## 七动作扩展怎样检验相对峰强

在三专家未调制谱（A3）的基础上，G7 给 R1、R2 各增加两种受限的供体缩放。H7 在有实测支持的峰组间重分配离散面积，不能产生区别于本专家调阈结果时沿用标量动作。网络根据可见 IR 和 65 维响应为同一专家的改动打分，真实发布要超过以 Rule* 为参照的锁定阈值。[正式算子](../evidence/physroute-dapom-20261214/src/actions.py) · [输入列与缺失约定](../evidence/physroute-dapom-20261214/configs/feature_contract.md)

原版 Rule 依覆盖、粗糙度和默认专家选择。加强规则 Rule* 优先共同域 R1，粗糙度较高时可改用 R2。Graph、MLP、MatchedSimple 在 0、3 折都回退原版，故需同时比较四折策略和两折真正启用的模型。原版 MatchedMLP 与这轮 MLP 是不同模型。[对照和结论](../reports/physroute-dapom.md)

## RPA-Former 的观测一致物理锚点与残差编辑

这一轮从退化工况中检出的 S4 幅度触界出发。幅度头在训练供体固定的对照下重估缺带与共同支持的特征尺度。观测一致检索在查询与每件供体的共同实测区间比较形状。原单供体对数配准构成有界物理锚点，另对至多四件异种训练供体构造合法波段替换。

Anchor-Delta 读出共享卷积，输入锚点谱、候选相对锚点的增量、有效编辑窗和物理波数。候选排序可保留锚点、撤销一次配准或选择一次单带替换。对照包括同输入匹配 MLP、同菜单确定性排序和三组固定候选的异种 IR 置换。完整模型保留 10% 冻结 B 背景。[方法和对照](../reports/rpa-former.md) · [实际架构](../evidence/rpa-former-20261212/figures/fig1_architecture.svg) · [原谱与权重的 CPU 复核](../evidence/rpa-former-20261212/README.md)

## LogPhyMoE-Former 的物理候选选择

本轮用 IR 条件神经网络在受约束的 Raman 候选之间作稀疏选择。最多五件不同训练种供体共享原 S4 重排与幅度规则，冻结 B 提供 10% 背景。线性和比例频移候选经 24 cm⁻¹ 平滑限幅、单调检查及非负输运生成。IR 盲区 180–374 cm⁻¹ 保持原锚定谱，缺测连续段之间保留隔离。

网络通过多尺度 CNN、Patch-Conformer、一维局部相关和跨供体注意力给出候选增量效用，至多选一次单带替换或全谱配准，并保留弃权。Conformer、注意力及相关匹配分别引用既有来源。新增框架的实测证据包括当前 IR 置换、单/多供体、线性/对数、匹配 MLP、轻量背景及逐峰得失。[实际架构](../evidence/logphymoe-sprint-20261212/figures/fig1_architecture.svg) · [来源与选择](../evidence/logphymoe-sprint-20261212/reports/MODEL_SELECTION.md) · [结果报告](../reports/logphymoe-sprint.md)

## SpecBridge-V2 计算过程

```mermaid
flowchart LR
  Q[查询实测 IR 与观测掩码] --> R[同折训练库中检索异种供体]
  R --> D[供体相对 Raman 草图与正幅度]
  Q --> E[M2 条件逐峰编辑]
  D --> E
  E --> F[可选同折 B 微量融合]
  F --> N[可选字典新生头]
  N --> P[适配侧冻结事件发布阈值]
  P --> S[同条发布谱的整谱 检峰与检索评分]
```

供体库只包含当前折合法训练物种。查询 Raman 用于训练监督、合法适配或独立评分，各阶段身份隔离。固定草图干预中，供体、整体幅度、掩码、路由、拓扑和阈值保持固定，替换查询 IR 后重新计算可用条件读出。

## 名称对照

| 名称 | 本项目中的含义 |
|---|---|
| B | SpectroGen 源参数分支，同折 150 轮后严格加载权重，重置 Adam 继续 50 轮。 |
| B_G | Gaussian 分支，同协议连续训练 200 轮。 |
| B200+50 | 冻结 B 额外续训 50 轮的预算对照，首种子产物可用。 |
| S0 | 遗产规则选择的单一异种供体，加训练侧正幅度估计及合法发布标定。 |
| S0′ / S0p | 密度校正后的单一供体，文件和代码中使用 `S0p`。 |
| M2 | 从查询/供体 IR 与逐峰信息估计增益及 ±8 cm⁻¹ 位移的条件编辑器，保留未解释连续残差。 |
| S1a / S1b | S0+M2 / S0′+M2，两者形成本轮第一张 2×2 主表。 |
| S2 | 在事前指定的 S1b 上加入 5% 同折冻结 B。 |
| birth-off | 从同一底图出发再训练 400 步，关闭新生的等更新数对照。 |
| S3a / S3b | 同底图、同 16 因子字典、同候选与更新数的 Birth-NMF / 四层绑定 Birth-LISTA。另有各自同权关闭与全预算 donor-only 读数。 |
| S4 | 密度检索上增加有界残差重排，区分仅换检索和同预算重训的作用。 |
| M3 | 同检索身份下，对 B、供体与训练均谱拟合的简单融合参照。 |
| Pure-1D-Phys / B-PhysEvo-V2 | 两种无外部供体底座，分别独立初始化或在冻结 B 上训练有符号物理渲染残差。 |
| Raw / Schur | 理论投影教师的两种处理方式，各配三组投影秩和方向范数匹配的伪教师。 |
| 困难 341 峰 | 历史开发诊断中，扩展供体提议后仍无邻近候选的固定真峰集合。 |

S0 在某个训练外折检索时可取得另一物种的 Raman 谱，因此它使用的是训练库检索信息。全量部署方案、外折发布谱、神经代表和简单代表分别记录用途，后续的新物种验证见文末的 Table 4。[任务协议](study-protocol.md) · [本轮结果](../reports/specbridge-v2.md)

## PhySpec-Bridge 接续阶段

该阶段把连续编辑改成可逐个核账的局部动作。先在 S0′ 或 S4 供体与 10% 同折 B 的底图上生成候选，再估计单原子的 ΔTP、ΔFP、ΔMSE，最后在合法组合和弃权间按预算标定的效用选择，重绘一条 625 点发布谱。

```mermaid
flowchart LR
  Q[查询实测 IR 与掩码] --> D[合法训练种中检索供体]
  D --> F[供体底图与同折冻结 B]
  F --> A[Adjust Revive Insert 候选动作]
  Q --> N[PhyPeak-Net 或 PeakAct-Attn]
  A --> N
  N --> U[预期真峰 假峰和误差效用]
  U --> K[冻结阈值下选择至多三个相容动作]
  K --> P[重绘正式发布谱]
  P --> S[同谱六项与两种无动作配对差]
```

| 名称 | 本轮含义 |
|---|---|
| PhyPeak-Net | 基于 64 维动作特征与峰族信息的门控残差动作头，8643 个可训练参数。 |
| PeakAct-Attn | 编码完整 IR 并对候选动作作注意力读出的动作头。 |
| S4_B10 | 残差重排选取的单供体底图与 10% 同折 B，独立标定幅度及增益。 |
| 同 c/g 无动作 | 继承神经代表供体、c 和 g，关闭全部动作，测动作净收益。 |
| c=1、同 g 无动作 | 同供体同 g 下恢复原幅度，测包括留白在内的总收益。 |
| 无查询同容量 | 保留容量和拟合预算，以独立合法标定测当前 IR 条件的贡献。 |
| Adjust / Revive / Insert | 调整可分离已发布峰、增强有源弱峰、从候选中心注入新峰。 |

本轮未更改旧移位模块，动作中心固定。真实 B 背景、谐波窗、K 上限和插峰线型分别有配对回放或等步数消融。[PhySpec-Bridge 结果](../reports/physpec-bridge.md) · [执行规格](physpec-bridge/README.md)

## 从开发代表到外部验证

Table 4 的 `locked_simple` 对应 S4_B10。在训练库内按 IR 检索并残差重排选出单供体，以冻结增益和幅度标定其 Raman 谱，再与 B 按 90%／10% 融合。`locked_neural` 对应 PhyPeak-Net_S4_B10_full。配对的 `no_action_same_c_g` 继承同一供体和标定参数，用于隔离动作贡献。B 和 B_G 是本机复现基线，PLS2、1D-CNN-Bridge、1D-VAE、1D-ResUNet 是四个经典对照。

外部队列先比较直接迁移。780、785 nm 两层另将 514 nm 预测按 Stokes 四次方因子加权，在完整波数网格恢复原面积，比较同一实测观测上共同真峰的相对高度。此校正没有外部拟合参数。分层检验把激发条件对相对峰高的影响与直接预测的峰检出问题分开。[Table 4 报告](../reports/table4-external.md) · [协议](study-protocol.md)

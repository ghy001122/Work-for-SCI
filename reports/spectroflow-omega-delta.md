# 为什么候选排序变好，实际找回的不同 Raman 峰反而变少？

2026 年 12 月 18 日 · SpectroFlow-Ω、SpectroFlow-Δ 及锁定后机制复核

[项目入口](../README.md) · [English overview](../README.en.md) · [两轮原判对照](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/comparison.csv) · [英文初稿 Δ](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) · [英文机制补充](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) · [表图和离线复算](../evidence/spectroflow-omega-delta-20261218/README.md)

**结论先行。** 两轮都未通过工程验收。保留原版 [PhysRoute-Former](physroute-former.md) 的冻结版本。若现在选择一篇论文的主线，建议以 **误报预算下的真实峰恢复** 为问题，以 Δ 英文稿和补充分析为主体。最有解释力的发现是平均排序、首选质量和最终覆盖可以朝三个不同方向变化。Ω 提供前一阶段的失败对照，原版路由、平滑父谱 S、物理规则 Rule 和稳健专家 R2 都应保留。现有证据不足以把 Δ 定为新的最优预测器。

从 [d814c5b 的 Repair 版本](https://github.com/ghy001122/Work-for-SCI/commit/d814c5b3063e5f826e301c24eb5143366094cd92) 往后，新增了两轮实测、一次同档案新种检验、冻结后的机制分析与 12 月 18 日复算。最后两项没有增加任何训练、调参或揭盲。两个英文稿是同一研究的阶段性文本，共享数据，不能当成两次独立验证。

## 1　问题、样本与判分

给定一件矿物的实测红外谱（IR），预测同件的相对 Raman 强度谱。两种光谱对振动的响应不同。训练库中常一起出现的 Raman 线、观测 IR 的相似度和可渲染的线形都能限制猜测范围，仍不足以从 IR 唯一确定 Raman 峰位、强度或晶体选择定则。应用问题是**能多提供多少条正确的候选谱线，使用者又要核查多少个假峰**。

- **配对**　[SpectroGen 与 RRUFF 来源](../docs/data-and-evidence.md)的两份 319 项文件名清单仅 105 行同号。按标本号重建 224 件、126 种配对。开发比较固定在其中 88 种、160 件、794 个实测参考峰，标称激发为 514 nm。同号不能证明两次测量照射了同一微区。
- **输入与划分**　IR 网格覆盖 374–4000 cm⁻¹，Raman 为 180–1428 cm⁻¹，步长均为 2 cm⁻¹。各件有正常、低频端缺失 10% 与 25%、模拟高斯噪声 20 与 10 dB 五个视图，整件按物种分组。四折各留出 22 种 40 件，训练侧轮换 44 种拟合、22 种内选，按 66 种重拟。部署从覆盖 88 种的折外记录定参。预测时不用查询 Raman、目标有效域、身份、折号或工况标签。[训练与选择协议](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/protocol/PLAN.md)
- **判分**　只在实测连续有效段内重检，突出度 0.10，最小峰距 8 cm⁻¹。在 ±8 cm⁻¹ 内先最大化一对一匹配数，再最小化距离。按同种同工况汇总 TP、FP、FN，计算 `2TP/(2TP+FP+FN)`，双空记 1。物种等权，四退化等权。下文 TP、FP 是跨视图总次数，宏 FP 是种均每谱假峰数。两者不可直接互换。正常 Top-1 仅计有另一件可检索的 38 种、72 个查询。[重算实现](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/review_tools/spectra.py)
- **证据强度**　四折和压力物种已多次用于开发。除另注外，区间是已拟合模型条件下 10,000 次物种配对重抽的描述性 95% 区间，内部按折分层，未校正多重比较。种子 2026、2027、2028 共同集成。锁后干预与已知结果的理想上限只解释现象。

## 2　过去的攻坚改变了什么

每行使用当轮协议。工作点、供体、标定和误报约束曾改变，跨行相减不能分离组件作用。[全部阶段与来源](../docs/progress.md)

| 路线 | 实际检验 | 对本轮的意义 |
|---|---|---|
| [SpectroGen 复现](spectrogen-v32.md) | 本机实现 B、B_G。B 与异种供体同漏 599/794 个身份，扩展后仍有 341 个缺邻近候选 | 保留弱基线并查候选覆盖，不能把本机结果归给原作者权重 |
| [SpecBridge-X](specbridgex-sprint1.md) 与 [V2](specbridge-v2.md) | 从整谱回归转入供体、输运和峰生成。锁定代表对 B/B_G 的峰 F1 有改善，RMSE 区间跨零 | 整谱误差和识别必须分开报告 |
| [PhySpec-Bridge](physpec-bridge.md) 与 [首次外部 Table 4](table4-external.md) | 简单代表 S4_B10 在共同 303 种上 F1 为 0.10935，超过两个本机基线，假峰也更多。跨激发相对峰高收益未确认 | 此后使用相同档案队列均按回顾解释 |
| [LogPhyMoE](logphymoe-sprint.md) 与 [RPA](rpa-former.md) | 前者 Transformer、MLP、确定性配准分别为 0.18426、0.18822、0.20578。后者 Mask25 幅度触界由 157 降至 1，零检出由 80 增至 103 | 分离检索、幅度稳定和实际检峰 |
| [PhysRoute-Former](physroute-former.md) | 检索和幅度联合修复使 Mask25 回放的 TP 从 9 到 67。神经整谱路由的四退化 F1 高于固定路由 0.01251，低于两个稳健专家，外部与规则相同 | 物理修复贡献较明确。网络只在部分物种改变了结果 |
| [七动作](physroute-dapom.md) 与 [PSG](physroute-psg.md) | 七动作主点为 0.14462，原版 0.15175。PSG 保持 291 个命中，正式新增 0 | 能渲染和能通过最终门限相距很远 |
| [PhyEx v2](phyex-former-v2.md) | 四退化 +0.003074，净增 9 TP、减少 7 FP。所有变化来自固定一级修复 | 神经排序有变化，主档未发出二级补线 |
| [SpectroFlow](spectroflow.md) | 直接使用检峰结果监督，相对原版净增 1 TP、减少 69 FP，零检出率升 6.40 个百分点 | 单看假峰会奖励过度沉默 |
| [Repair](spectroflow-repair.md) | 比原 SpectroFlow 少 42 条零检出。编辑器相对自己的 Smooth 新增 3、丢失 2、多报 20 FP。历史 537 个全漏身份从 403 个可达缩到 5 个首选和 1 个实收 | 底谱和编辑器收益必须分账 |

**同名 S 的口径发生过变化。** Repair 上游保留原先对侧 11 种标定，Smooth 的正常和四退化 F1 为 0.225694、0.164440。Ω 与 Δ 在同一允许供体范围重建 S。小库用训练谱低通背景，66 种沿用对应折先验，内部有固定路由，88 种部署沿用已存 B 背景和路由。新 S 为 0.230152、0.154303。新三项 FP 上限也从 1.171、0.970、560 改为 1.171、0.960、550。后文只用新口径同行比较。[父谱计算](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) · [角色](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/protocol/scope.csv) · [对照一致性](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/control_agreement.csv)

## 3　从整谱替换到逐峰决策

**共同起点。** D 做供体对齐，R1、R2 改变检索与幅度估计。S 根据实际覆盖、粗糙度和供体距离平滑混合规则路由、专家一致性修复和 R2。W 走硬路由并可添加弱共识线。B、B_G 保留历史读出，衡量整个系统的变化。B_G 退化结果来自锁后补做的[冻结权重复演](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/bg_replay.csv)。

**Ω 问整谱替换会伤到什么。** PhysASU-Net 用可见 IR 分块、供体证据与图关系分别估计父谱风险、替换得失和候选线质量。在五个位置中保留父谱、竞争一个 T0/T1 替换位、最多容纳三个单线提案。动态规划在固定菜单、独立类别抽样假设下计算期望物种峰 F1，离散渲染和重检仍在外部完成。三轮内选都实际评估，四折和部署均选第一轮 precision。四个面板各 18 个主策略，同时符合三条误报约束的分别为 0、5、0、0 个，部署为 0 个。[内选](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/selection_feasibility.csv) · [动态规划](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/src/omega_kit/budget_dp.py) · [Ω 英文稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md)

T0 保留原检出坐标，405 次操作净 TP、FP 都不变。T1 容许移除一个突出度在 [0.10, 0.18) 的弱峰，63 次新增 2、丢失 15、少报 28 FP。**丢失真峰的 15 条里，没有一条同时减少假峰**。另外 11 次局部加峰增加 2 TP 和 9 FP。计入全部动作后净损失 11 次命中。[替换交叉表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/tables/t1_tradeoff.csv) · [逐视图](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/scores/g3_views.csv) · [Ω 裁决](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/FINAL.md)

**Δ 问能否单独决定保留哪一条线。** 先保留至多 24 个对齐峰族，再由可见 IR 多尺度相似度检索 12 个不同训练物种，加入补充候选，连同旧峰每条谱最多 48 个位置。训练库把出现、已观测未出现和缺支持区分开。局部 17 点 IR 卷积、带符号的共现信息、跨峰注意力共同预测保留、新增、可达和有限位移。三种子平均与固定物理分混合。候选位移限制在 ±8 cm⁻¹，渲染采用 0.4 Lorentzian 与 0.6 Gaussian 的非负线形。加线需保留旧检出坐标且只新增一次检出。保留、抑制、加一、交换、加二五种操作由冻结代价控制。[特征](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/delta_inputs.py) · [网络](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/peaknet.py) · [渲染与决策](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/src/delta_menu.py)

![Δ 从可见 IR 到五动作和最终检峰的计算路径](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/figures/Fig1_method.png)

Δ 完成 99 次神经拟合、20 组动态规划标定、45 次仿射对照拟合。五个内选面板各检验三配方 × 127 行读出、127 行 Rule 与 127 行 Simple（含一次重复零偏置）。3,175 行中 1,397 行同时满足三项误报约束。四折选择配方 2、2、2、3，采用网格读出。全量部署选配方 2 的动态规划读出。先压低相对超限，再用预定工况加权 F1 选择。各方法每配方的读出机会可比，总拟合成本不同。[选择记录](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/inner_search.csv) · [选择结果](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/selection_feasibility.csv) · [训练与耗时](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/run.csv)

**对照各回答一个问题。** Rule 与 Δ 共用初始候选和物理约束，规则自己排序，可形成不同动作。Simple 看到 Δ 实际生成的同一组可选谱及其后验分，用仿射读出。NoShift 固定已选动作，取消中心位移。R2 是单独的强专家。比较 Rule 检验整条决策路径，比较 Simple 更接近检验读出，比较 S 衡量整个编辑器。[对照锁定定义](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/protocol/CONTROL.md)

## 4　谁改善了哪个终点

下面全部来自[同轨主表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core.csv)。最后一列要求正常宏 FP ≤1.171、退化宏 FP ≤0.960、640 条退化总 FP ≤550 同时成立。单项达标不会自动改变版本。

| 方法 | 正常 F1 | 正常 Top-1 | 四退化 F1 | 召回 | RMSE | 宏 FP | TP / FP | 三上限 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| B | 0.045491 | 0.052632 | 0.033580 | 0.023525 | 0.133106 | 0.755824 | 60 / 464 | 是 |
| B_G | 0.046852 | 0.052632 | 0.039671 | 0.027811 | 0.134277 | 0.786316 | 79 / 474 | 是 |
| S | 0.230152 | 0.482456 | 0.154303 | 0.124702 | 0.127958 | 0.912642 | 291 / 569 | 否 |
| W | 0.230839 | 0.482456 | 0.155194 | 0.126833 | 0.128067 | 0.995549 | 304 / 629 | 否 |
| R2 | 0.202879 | 0.429825 | 0.157903 | 0.125959 | 0.127981 | 1.009896 | 299 / 603 | 否 |
| Ω | 0.223947 | 0.469298 | 0.151021 | 0.120937 | 0.128015 | 0.884943 | 280 / 550 | 否 |
| Rule | 0.211591 | 0.429825 | 0.153188 | 0.122031 | 0.127686 | 0.766288 | 285 / 484 | 是 |
| Simple | 0.215799 | 0.456140 | 0.140576 | 0.110933 | 0.128023 | 0.736458 | 234 / 450 | 是 |
| NoShift | 0.203341 | 0.403509 | 0.159180 | 0.131505 | 0.127632 | 0.849574 | 295 / 533 | 是 |
| **Δ** | 0.204029 | 0.403509 | 0.157664 | 0.130183 | 0.127637 | 0.851326 | 293 / 535 | 是 |

Δ 正常宏 FP 为 1.141856。S 的正常宏 FP 为 1.306250，退化总 FP 也超限。Rule 遵守三个上限，同时付出更少假峰。R2 在退化 F1 略高，但超过退化宏 FP 和总 FP 上限。只按单个数值排序会掩盖这些取舍。[物种数据](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_species.csv) · [分折数据](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_folds.csv)

| 同轨配对，均为 Δ 减参照 | 四退化 F1 差及区间 | ΔTP / ΔFP | 如何理解 |
|---|---:|---:|---|
| S | +0.003361 [−0.012136, +0.018164] | +2 / −34 | 24 种提高、21 种下降、43 种持平。RMSE 差 −0.000321 [−0.000483, −0.000174] |
| Rule | +0.004476 [−0.008117, +0.018677] | +8 / +51 | 两者均达误报上限要求，实际用量明显不同。正常 F1 差 −0.007562 |
| Simple | +0.017089 [+0.000972, +0.032166] | +59 / +85 | 支持在相同动作谱上的读出差异，对更强的规则不能照搬 |

**工况分开看。** Δ 正常谱相对 S 新增 8 次、损失 27 次，F1 差 −0.026123 [−0.062727, +0.007223]。四退化的净增全部倚重 SNR10。该工况相对 S 四折均提高，合计新增 24、丢失 7，另外三种退化合计净损失 15 次。[逐工况区间与各折](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/core_paired.csv)

| 条件 | Δ F1 | 对 S | 对 Rule | 对 R2 | 新增 / 丢失（对 S） |
|---|---:|---:|---:|---:|---:|
| Mask10 | 0.189669 | −0.013265 | +0.012316 | −0.013738 | 4 / 11 |
| Mask25 | 0.139552 | +0.002804 | +0.005413 | +0.022127 | 7 / 4 |
| SNR20 | 0.183195 | −0.019011 | −0.003550 | +0.000769 | 7 / 18 |
| SNR10 | 0.118239 | +0.042916 | +0.003724 | −0.010114 | 24 / 7 |

SNR10 相对 S 的区间为 [+0.016059, +0.072838]，相对 Rule 为 [−0.022797, +0.036023]。可以写强噪声下相对指定父谱有改善。把这项改善全部归给神经网络会忽略物理规则也能恢复的部分。

![Δ 与各对照的配对结果和压力测试](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/figures/Fig2_paired.png)

## 5　神经模型在哪些决策上输给物理规则

**候选覆盖扩大，瓶颈转到首选。** 用同一未位移单线定义，640 条退化视图中，Ω 有安全模板的视图为 492 条，首选安全 112 条。Δ 对应 536 和 128 条，位移后首选安全 125 条，最终安全获益 39 条。这里的安全要求新命中、旧命中全部保留且不增加假峰。位移、删峰与双线会改变可选输出，各步并非严格子集。Ω 原稿的 517 和 133 包含四种渲染方式，不能拿去比较单模板覆盖。[同定义重放](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/candidate_history.csv) · [实际阶段计数](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/candidate_funnel.csv)

**可以排除一种具体解释。** 19,914 条实际渲染模板中，19,771 条具备完整九点标签邻域。训练时的单线正负定义与锁后重检在这部分样本完全相符，1,809 个共同正例，17,962 个共同负例。这里排除了有支持区域内这项单线标签错位，仍不能保证模型学会正确权衡删除和组合。[标签核对](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/label_agreement.csv)

| 同时有安全与不安全模板的 536 条视图，按种等权 | 视图内 AUC | 第一条安全 | 前三含安全线 | 前十含安全线 |
|---|---:|---:|---:|---:|
| 物理分 | 0.616206 | 26.32% | 47.03% | 77.46% |
| 混合前神经分支 | 0.626283 | 17.98% | 40.95% | 75.66% |
| 锁定混合分 | 0.645819 | 23.04% | 45.26% | 79.76% |

1. **多数排序增益离首位很远。** 混合相对物理的 AUC 差 +0.029612 [+0.012458, +0.047097]，第一条安全率差 −0.032813 [−0.063920, −0.004214]。按各自负候选的名次分解，第 11 名及以后贡献 +0.022451。规则独赢首位的 36 条中，16 条反而是混合 AUC 更高。排序奖励许多正负对的改善，实际加线主要由排在最前的竞争者决定。[贡献分段](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/ranking_depth.csv) · [交叉表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/ranking_cross.csv)
2. **物理分本身补回了首位损失。** 混合前神经分支已接收物理特征。再显式混入固定分数，首选安全率回升 5.05 个百分点，仍落后物理分。三个固定种子分别看都如此。五个互相重叠的训练侧面板也都出现神经分支首选低于物理分。该现象不能单归于种子或训练损失，尚无相应的独立因果消融。[分支](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/branch.csv) · [种子](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/seed_evidence/README.md) · [内选](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/inner_ranks.csv)
3. **容易低估删峰的代价。** 正常谱删掉的 78 个检出中有 27 个能和真峰配对，平均保留分仅 0.112554。该分数没有校准为概率。局部抑制损失 18 个匹配，交换再损失 9 个。正常检索由 33 个正确查询降到 28 个，未新增正确查询。退化损失的 40 个中，25 个来自抑制，15 个来自交换中的抑制。[逐操作](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/candidate_decomposition.csv) · [检索变化](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/retrieval_slots.csv)
4. **精修可能把本来接近的线移走。** 在附近仅有一个剩余参考峰的 193 条固定首族样本上，定位 MAE 增加 0.238270 cm⁻¹，净损失 3 TP。初距 ≤8 cm⁻¹ 的 119 条净损失 7，较远的 74 条净增 4。固定其他输入，异种局部 IR 置换改变 163 条退化谱，去掉有符号图边改变 189 条。证明信息参与输出，两个干预均不足以证明稳定 F1 收益。[距离分层](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/shift_distance.csv) · [干预](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/interventions.csv)

**排序、位移与动作代价的 2×2 交叉回放。** 对角线为原输出，另外两格只在锁后交换预先确定的代价。下表两列分别给四退化 F1、TP 和 FP。[四格](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/exchange.csv) · [配对分解](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/exchange_effects.csv) · [3,200 行原记录](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/scores/exchange_views.csv)

| 提案来源 | 用 Δ 的代价 | 用 Rule 的代价 |
|---|---:|---:|
| Δ | **0.157664 · 293 / 535** | 0.142198 · 241 / 456 |
| Rule | 0.175531 · 357 / 677 | **0.153188 · 285 / 484** |

固定代价后平均，改用 Δ 提案对应 F1 −0.014429、FP −85。固定提案后平均，改用 Δ 代价对应 F1 +0.018904、FP +136。未舍入值合起来得到对角线的 +0.004476 和 +51 FP。最高一格超过全部三项误报上限。代价和分值尺度彼此相关，提案还含位移。这个分解解释了整套策略的得失，无法把分量当成网络的独立因果贡献。

## 6　净增两次，为何少覆盖十五个真实峰

Δ 改动了 640 条退化谱中的 281 条。与 S 相比，全部视图合计新增 42 次匹配、丢失 40 次、保持 251 次。对每个标本与参考波数建立身份，再把同一身份跨工况的首次命中和随后命中分开，就能核对两种看似矛盾的结果。

| 794 个参考身份 | 至少一次被覆盖 | 重复命中 | 合计 TP |
|---|---:|---:|---:|
| S | 157 | 134 | 291 |
| Δ | 142 | 151 | 293 |
| 变化 | −15 [−31, 0] | +17 [+1, +34] | +2 [−23, +27] |

两者都覆盖 130 个身份，S 独有 27，Δ 独有 12，均未覆盖 625。单独检查历史 D/R1/R2 均漏的 537 个身份，Δ 命中 9 种 12 件的 13 个，S 命中 9 个，交集 6 个。Δ 相对 S 独有的 7 个为 Beryl 3 个，Braunite、Fluorite、Epidote 和 Thomsonite-Ca 各 1 个。按本轮同轨专家重建时，分母变成 541，Δ 命中其中 7 个。这两种定义有重叠。[身份名册](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/scores/g3_identities.csv) · [覆盖与重复](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/g3_coverage_vs_repeat.csv) · [逐身份证据](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/scores/g3_repeat_identity.csv) · [去重说明](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/evidence/MECHANISM.md)

以下标本在历史 537 个身份中仅有一侧至少命中过一次。括号内是同标本实测的参考波数，单位为 cm⁻¹。同一矿种的不同标本分别计数。

- Δ 独有的 7 个为 Beryl R040002 (684)、Beryl R050065 (398)、Beryl R050347 (684)、Braunite R050385 (952)、Epidote R050303 (228)、Fluorite R050115 (874)、Thomsonite-Ca R050091 (442)。
- S 独有的 3 个为 Fluorapatite R050340 (964)、Fluorapatite R060070 (966)、Forsterite R040018 (856)。

![逐峰恢复、损失与位移示例](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/figures/Fig3_recovery.png)

## 7　实际使用条件下的边界

| 预定条件组 | Ω 达标 | Δ 达标 | 最影响判断的结果 |
|---|---:|---:|---|
| G1 内部识别 | 2/14 | 6/14 | Δ 同时通过三项误报上限。正常 F1、Top-1、退化 F1、Mask25 和 SNR10 仍低于 0.232、0.515、0.176、0.150 和 0.136 |
| G2 压力 | 1/7 | 1/7 | 七单元、四类等权。Ω 0.166221，Δ 0.172144，R2 0.181649。Δ 有 1,514 个假峰 |
| G3 真实峰恢复 | 0/5 | 1/5 | Δ 净增 2，目标 20。历史漏峰找回 13，目标 15。精修没有同时提高定位与命中 |
| G4 既有外部回顾 | 2/8 | 2/8 | 两轮都实际改了谱，均未超越同队列的 S |
| G5 模拟补测 | 2/12 | 2/12 | 按每种退化 40/160 件配额恢复完整 IR，Δ 为 0.166720，比随机期望低 0.002989，FP 多 29.75 |
| 合计 | **7/46** | **12/46** | 冲刺都是 0/8。各条件相互关联，通过项数不能当作独立检验次数或综合性能分 |

[逐项原值、方向与阈值](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/comparison.csv) · [压力](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/stress.csv) · [补测期望](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/voi.csv) · [补测区间](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/voi_paired.csv) · [各折结果](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/voi_folds.csv)

**正式结果和已知答案的上限分开。** 88 种部署内选的 381 个神经读出中，仅 7 个符合四项 F1，至少用掉 802 个假峰。加入对照后下界仍为 726，高于 550。五面板均找不到同时满足这四项 F1 和三项 FP 的既有整套策略。正常检索即使逐件知道答案、在五动作里任选，最多命中 35 个查询，按物种加权为 50.8772%，低于 51.5%。若额外允许单独发出第二模板，上界达到 52.1930%，只相差一个查询。该界限只适用于固定菜单和检索库。反过来，模拟补测若提前知道真实收益，上限为 0.237826，高于目标。这里的主要问题是无法提前挑准受益者。

![首选、固定菜单检索上限、训练侧可达性与补测结果](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/figures/preview.png)

图 A 是已锁定分支之间的观测差异。B、C 的空心点和 D 的曲线使用了结果信息，不能作为实测预测成绩。[S1 源图](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/figures/S1.pdf) · [内选](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/readout.csv) · [检索双重计算](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/gallery_check/check.csv) · [模拟补测上界](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/voi/README.md)

### 三种外部证据不能合并

| 评估身份 | 种 / 件 / 观测 | S | Ω | Δ | 解释 |
|---|---:|---:|---:|---:|---|
| 旧共同队列 | 303 / 392 / 734 | 0.115610 | 0.112674 | 0.114309 | 已揭盲，532、780、785 nm，回顾 |
| 包含前一行的坐标修复敏感性集 | 305 / 394 / 736 | 0.118295 | 0.115378 | 0.117002 | 恢复 R250003、R250132。两行 Δ 各改变 113 件，各净少 19 TP |
| 单独登记的同档案检验 | 8 / 9 / 9 | 0.160029 | 未列入本批 | 0.140584 | 514、515、632、633 nm。45 个参考峰，已完成唯一一次目标读取 |

前两行用同一标本的冻结预测，在种内按可用激发波长等权，再按种等权。两行新加入的两个标本在 S 和 Δ 下逐件相同。新种检验的 IR 曾进入库存清点，未用于拟合。原先未比较的 Raman 目标已在封存后评分一次。Δ 对 S 的 F1 差 −0.019444 [−0.083333, +0.025000]，1 种提高、6 种持平、1 种降低。仅两个非零差，双侧精确符号翻转 p = 1，无法证明等效。所有队列来自同一档案，后续只能回顾。没有独立外部检索库。

[首次 Table 4 的部署例外](table4-external.md) · [回顾各波长](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/external.csv) · [同件跨波长](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/paired_wave.csv) · [独立登记协议](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/PROTOCOL.md) · [原事件](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/UNBLIND_EVENT.json) · [新种实测](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/RESULTS.md)

![新种中仅有的两件改谱结果](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/cases.png)

同一种抑制操作有相反后果。Plumbophyllite R130081 的 1058 cm⁻¹ 峰原来匹配 1064 cm⁻¹，删掉后失去命中，两个假峰都留着。Marsaalamite-(Y) R250141 的 292 cm⁻¹ 假峰被删，918 cm⁻¹ 对 924 cm⁻¹ 的真命中保留。[逐件](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/observations.csv) · [逐峰](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/independent/identities.csv)

**计算代价与定位风险。** 同一 CPU、单线程、固定八件、六轮计时，端到端中位数依次为 S 29.135、Rule 61.952、Δ 65.111、Ω 72.706 ms/件。Δ 对规则逐轮配对差中位数 +3.144 ms/件。原生批次有 13/5,000 点浮点差，最大 7.45×10⁻⁹，动作和检峰相同，恢复 200 行矩阵形状后逐点一致。实际部署速度仍依赖硬件、批量和缓存。另行分割的定位分析在有匹配条件下覆盖 71 种，计入漏检的 88 种联合区间在两个标称水平下均为无穷半径。[原生耗时](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/native/README.md) · [不确定性](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/tables/uq.csv)

## 8　建议如何组织论文

| 可以写的贡献 | 必须同时披露的边界 |
|---|---|
| 由可见 IR、跨物种供体和训练库三态支持约束生成，再用可重检的谱线与有限动作连接神经分数和物种级目标 | 这是经验物理和观测约束。注意力、卷积和动态规划有既有来源，创新主张限于任务中的组合和实测检验 |
| 在同一候选池上分解覆盖、排序、位移、删除和代价，提供相同动作谱与规则两类强对照 | 神经分支参与决策，首选安全率却低于物理分。整套系统相对 B/B_G 的提升不能全部归给网络 |
| 将每条实测峰的跨工况身份与反复命中分开，解释为何整体 RMSE、局部 F1 和不同峰覆盖结论不同 | 这些分解和上界属于锁后诊断。现有数据不能证明确切训练损失的因果作用 |
| 以强噪声正结果、普通条件损失、同档案小样本和补测模拟说明应用边界 | 不支持全面性能领先、跨实验室泛化、可部署的风险保证或补测经济收益 |

**推荐读稿顺序。** 先读 [Δ 主稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_delta/manuscript/main.md) 的问题与主要比较，再用 [补充稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/SUPPLEMENT.md) 解释失效机制，以 [Ω 主稿](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/main.md) 和 [补充材料](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/manuscript/supplement.md) 追溯父谱、目标和早期替换实验。稿件保留研究时的原文。论文若聚焦稳健检索与幅度修复，可另以[原版三专家](physroute-former.md)为主，说明外部网络与规则输出相同。两种写法都必须保留负结果。进一步验证普遍优势需要未参与开发的新配对物种和事前固定的独立比较。

**复核入口。** [公开说明](../evidence/spectroflow-omega-delta-20261218/README.md)提供从 GitHub 只取本轮目录的方法。[标准库核对](../evidence/spectroflow-omega-delta-20261218/check.py)检查来源绑定和物种汇总。[完整驱动](../evidence/spectroflow-omega-delta-20261218/review.py)另从封存谱重算、重放内选和权重、核对锁后诊断与图表。原验收器返回 1 表示未过科研目标，复算驱动返回 0 表示复现了这一结果。全量从原始数据训练、计时重测与重新揭盲均不在公开复算范围内。[完整披露](../evidence/spectroflow-omega-delta-20261218/PUBLICATION_SCOPE.json) · [按字节核对](../evidence/spectroflow-omega-delta-20261218/manifest.csv) · [十张主表](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/panels.csv) · [925 个数值位置](../evidence/spectroflow-omega-delta-20261218/work/spectroflow_omega/continuation_delta/paper_tables/numbers.csv)

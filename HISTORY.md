> **历史首页，截于 2026-12-13。** 以下保留原版的阶段说明、图表、复算命令及当时的工程判断。[当前研究结论](README.md) · [后续七动作补强](reports/physroute-dapom.md) · [原始快照](https://github.com/ghy001122/Work-for-SCI/tree/cfb62cb2b077a2583323f4c7529bae72fda128cf)

# Work-for-SCI · NN for Opt

## 从实测 IR 生成未见矿物种的 Raman 光谱

本研究以同标本的实测红外光谱（IR）为条件，预测规定采集条件下的相对 Raman 谱。目标是在训练未见的矿物种上，同时降低整谱 RMSE、提高峰匹配 F1，并量化找回真峰所需付出的假峰代价。推理使用 IR、观测掩码和波数坐标，供体方法同时访问当前训练库。物种名和标本身份用于配对、隔离与统计。

## 2026-12-13　PhysRoute-Former：物理候选与神经整谱选择

[研究进程](docs/progress.md) · [研究报告与四表四图](reports/physroute-former.md) · [方法与协议](evidence/physroute-former-20261213/PROTOCOL.md) · [独立复算](evidence/physroute-former-20261213/README.md) · [English abstract & results](evidence/physroute-former-20261213/reports/FINAL_PAPER_NUMBERS.md)

**当 IR 缺带或含噪，先找谁作参照、再怎样估计幅度，都会改变可检出的 Raman 峰。** PhysRoute-Former 使用三个共享冻结神经背景的物理专家，分别采用原配准 D、共同观测域检索 R1 和稳健差分 R2。Transformer 联合读取可见 IR、算子状态和候选谱，通过六个专家波段节点估计效用，最终选一条完整谱。研究已完成四折开发评价及全量部署回顾，停止扩网，进入英文成文。

| 物种等权宏峰 F1，Seed 2026，fp130 | D | 固定 R1 | 固定 R2 | 简单规则 | 同信息 MLP | PhysRoute |
|---|---:|---:|---:|---:|---:|---:|
| [正常 IR](evidence/physroute-former-20261213/tables/Table1_clean.csv) | 0.21679 | 0.21939 | 0.19779 | 0.21579 | 0.20958 | **0.21397** |
| [四退化均值](evidence/physroute-former-20261213/tables/Table2_robustness.csv) | 0.09140 | 0.15397 | 0.15832 | 0.13924 | 0.12848 | **0.15175** |
| [外部共同队列回顾](evidence/physroute-former-20261213/tables/Table4_transfer.csv) | 0.11217 | 0.11435 | 0.09457 | 0.11227 | 0.11083 | **0.11227** |

- **物理合成。** 在 Mask25 的同一批 160 件标本上，旧参照、只换幅度、只换检索、两者都换分别命中 9、9、21、67 个参考峰。三候选并集仍只覆盖 118/794 个真峰。[机制与损失分解](evidence/physroute-former-20261213/reports/MECHANISM_REPORT.md)
- **网络增量。** 88 种、160 件的开发四折中，对规则的四退化 ΔF1 为 **+0.01251**，物种配对描述性 95% 区间 [0.00329, 0.02396]，10 种改善、76 种持平、2 种下降。640 个退化视图净增 18 个真峰和 33 个假峰。平均 F1 低于固定 R1、R2，增量主要来自 Mask10。[对照与代价](evidence/physroute-former-20261213/tables/Table3_mechanisms.csv)
- **外部边界。** 共同队列 303 种／392 件／734 条观测已在早期 Table 4 揭盲。新模型与规则在全部 394 件上的发布谱一致；共同队列 RMSE 为 0.14516，假峰 1.499/谱。两件坐标修复仅作[305 种敏感性分析](evidence/physroute-former-20261213/tables/SI_transfer305.csv)。没有新独立盲测或跨种子复核。

![PhysRoute-Former 的观测、物理算子与候选三流，六节点交互和整谱硬选择](evidence/physroute-former-20261213/figures/Fig1.png)

**从仓库根目录复算。** 第一条用 Python 标准库独立汇总逐件记录。后两条从归档发布谱、掩码和目标重新评分，核对 35 张 CSV。另有 [4,776 次权重决策重放和绘图说明](evidence/physroute-former-20261213/README.md)。

```bash
python -I -B evidence/physroute-former-20261213/check_core.py
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-former-20261213/src/verify.py --offline-targets
```

## 2026-12-12　RPA-Former 四折与外部回顾完成

RPA-Former 在原 88 种、160 件的物种隔离四折上检验了缺带幅度修复、共同观测域供体匹配，以及带 Anchor-Delta 编码的候选 Transformer。主工作点 fp130 下，完整模型的正常宏峰 F1 为 **0.21609**，与所选物理锚点持平。四种退化的平均 F1 为 **0.09882**，原单供体对数配准 single_log 为 **0.09140**。物种配对的 95% 描述性区间为 [−0.00161, +0.01665]。三个工程晋级条件均未达到，新增网络止于 Seed 2026。[研究裁决与四表四图](reports/rpa-former.md) · [当前研究进展](docs/progress.md) · [公开复算](evidence/rpa-former-20261212/README.md)

单独替换幅度头后，重度缺带（Mask25）的幅度触界从 **157/160** 降至 **1/160**，零检出从 **80 件** 增至 **103 件**。轻度缺带（Mask10）的 F1 从 **0.08804** 升至 **0.15903**。在已揭盲的共同外部队列 303 种／392 件／734 条观测上，完整模型和 single_log 的并集 F1 分别为 **0.10581** 和 **0.11217**。原 Table 4 的预登记结论见下文。[逐折幅度诊断](evidence/rpa-former-20261212/tables/step1_amplitude_diagnostic.csv) · [外部与风险源表](evidence/rpa-former-20261212/tables/table4_retrospective_risk.csv)

## 2026-12-12　LogPhyMoE-Sprint

完成查询 IR 条件化的 LogPhyMoE-Former、同输入 MLP、PhyLite，以及缺带、噪声与已揭盲外部回顾。内部 Seed 2026、88 种／160 件、fp130 上，Transformer 的宏峰 F1 为 **0.18426**，S4_B10 为 **0.18223**，训练侧预选确定性对照为 **0.20578**。Transformer 相对 S4_B10 净多命中 6 个真峰，Top-1 从 43.42% 升至 47.37%，RMSE 从 0.12437 升至 0.12464。三条工程晋级线均未通过，按协议结束新增网络的扩种子。[本轮结果与局限](reports/logphymoe-sprint.md) · [四张源表](evidence/logphymoe-sprint-20261212/tables/table1_main_comparison.csv) · [公开证据与复算](evidence/logphymoe-sprint-20261212/README.md)

方法将有界保序、非负守面积输运与多尺度 CNN、Patch-Conformer、局部频移相关、跨供体注意力组合。固定候选池后的三组异种查询 IR 置换都降低 F1。实际位移匹配后，线性与对数配准的 F1 持平。PhyLite 未通过替代门槛，部署继续包含冻结 B。[模块、物理与选择记录](evidence/logphymoe-sprint-20261212/reports/MODEL_SELECTION.md)

![本轮实际启用的物理候选、跨供体注意力、稀疏选择和冻结 B 架构](evidence/logphymoe-sprint-20261212/figures/fig1_architecture.png)

在旧共同外部队列 303 种／392 件／734 条上，新方法回顾性的宏峰 F1 为 0.11450，S4_B10 为 0.10935，假峰与 RMSE 也略高。仅坐标排序修复的两件另报完整分母。封存前一次文件形状检查读入一条旧目标数组，该访问记录随快照公开。旧 Table 4 的一次揭盲结果继续在下节给出。[压力与外部回顾源表](evidence/logphymoe-sprint-20261212/tables/table3_stress_and_retrospective.csv) · [访问记录](evidence/logphymoe-sprint-20261212/logs/retrospective_access.json)

```bash
python -m pip install -r requirements-replay.txt
python -I -B tools/replay_logphymoe.py --out replayed_logphymoe
```

公开快照含四表四图、25 个新增检查点、52 个正式预测面板、实测掩码、原检索图库、配置和逐峰源表。CPU 从谱重算覆盖 4,073 项数值及 20,952 个几何映射。安装 CPU PyTorch 后还可从权重核对 2,560 次发布决策。[公开副本验收](evidence/logphymoe-sprint-20261212/public_replay/VERIFIED.json) · [权重重放](evidence/logphymoe-sprint-20261212/public_replay/CHECKPOINT_REPLAY.json)

## 2026-12-11　外部验证完成

**冻结的 S4_B10 在同一 RRUFF 档案的未见矿物种上取得更高的峰 F1。** 在主工作点 `fp130` 上，宏峰 F1 为 **0.10935**。相对本机复现的 SpectroGen B、B_G 分别提高 **0.05248** 和 **0.06856**，两项预登记的 97.5% 物种配对区间下限均大于零。两项比较都覆盖 303 种、392 件、734 条未取向 Raman 观测。[Table 4 外部结果](reports/table4-external.md) · [配对源表](evidence/physpec-table4-20261211/tables/Table4A_paired.csv)

S4_B10 从训练库检索一条供体谱，经重排与幅度标定后与 10% 的冻结 B 预测融合。与 B 相比，召回从 3.93% 升至 8.72%，每谱假峰也由 0.794 个增至 1.497 个，超过开发标定目标 1.30。整谱 RMSE 比 B 高 0.00223。神经编辑相对 S4_B10 的外部峰 F1 增量为零。780 和 785 nm 下，Placzek 校正均未显示明确的相对峰高改善。[分层结果](evidence/physpec-table4-20261211/tables/Table4A.csv) · [波长校正](evidence/physpec-table4-20261211/tables/Table4B.csv)

![S4_B10 在两个基线对比中的峰 F1 差和两个激发波长下的相对峰高误差差值](evidence/physpec-table4-20261211/paired_effects.png)

图左为 S4_B10 减基线，正值表示峰 F1 提升。图右为校正减直接，负值表示峰高误差下降。两个波长分别只有 24 件和 15 件满足至少两个共同匹配真峰的条件。完整分母、两例部署失败及不可评分项可在证据页追溯。[外部验证证据与 CPU 复算](evidence/physpec-table4-20261211/README.md)

## 阅读与复算

| 阅读目的 | 入口 |
|---|---|
| 了解 PhysRoute-Former 的创新、强对照和复算 | [最新研究报告](reports/physroute-former.md) · [实际选型](evidence/physroute-former-20261213/reports/MODEL_SELECTION.md) · [评分复算回执](evidence/physroute-former-20261213/validation/public_replay.json) |
| 查看上一轮的退化诊断、强对照与外部回顾 | [RPA-Former 结果](reports/rpa-former.md) · [执行协议](evidence/rpa-former-20261212/PROTOCOL.md) · [离线复算](evidence/rpa-former-20261212/README.md) |
| 核实 Table 4 的独立检验和分母 | [研究结论](reports/table4-external.md) · [登记协议摘录](evidence/physpec-table4-20261211/protocol.json) · [逐物种配对值](evidence/physpec-table4-20261211/external/paired_species.csv) |
| 理解队列、供体与模型选择 | [研究进程](docs/progress.md) · [背景与方法](docs/background-and-methods.md) · [开发阶段报告](reports/physpec-bridge.md) |
| 查明数据、采集条件、分折和评价规则 | [数据与证据](docs/data-and-evidence.md) · [评估协议](docs/study-protocol.md) · [研究规则](docs/research-rules.md) |
| 复核开发期的 113 个工作点和 164 项配对 | [开发快照](evidence/physpec-bridge-20261209/README.md) · [任务规格](docs/physpec-bridge/README.md) · [开发配置](configs/physpec_bridge_final.yaml) |
| 追溯早期基线与实验 | [SpectroGen v3.2](reports/spectrogen-v32.md) · [Sprint 1](reports/specbridgex-sprint1.md) · [SpecBridge-V2](reports/specbridge-v2.md) |

在仓库根目录使用 Python 3.12 运行以下命令。从公开的 21,820 条逐观测读出即可在 CPU 上复算三张表共 376 行。若有对应 RRUFF 档案，也可从原始成员重新检峰和评分。已用两条路径核对结果。[评分记录复算](evidence/physpec-table4-20261211/verification/observation_ledger.json) · [原始成员复算](evidence/physpec-table4-20261211/verification/original_members.json)

```bash
python -m pip install -r requirements-replay.txt
python -B tools/replay_table4.py --out replayed_table4
```

## 2026-12-09　开发阶段与代表选择

PhySpec-Bridge 在可重绘的供体底图上生成 Adjust、Revive、Insert 三类局部动作，学习每个动作的预期真峰、假峰和整谱误差变化。在适配侧冻结工作点后，最多选择三个相容动作，并对同一条最终发布谱评分。完整模型分别使用 S0′ 与 S4 供体，配有同容量无查询、同幅度无动作、原幅度无动作、先验、线性与经典 1D 网络对照。[方法与归因](reports/physpec-bridge.md)

开发库为 **160 件／88 种**，固定四折，每折 66 种训练、22 种评估。22 种按固定 11/11 名册双向适配与评分。`fp130` 为主点，`fp100` 为次点。每个方法的 RMSE、F1、实际 FP、困难峰命中、检索和换 IR 差来自同一条发布谱。

| 三个匹配种子的均值 | 宏 RMSE ↓ | 宏峰 F1 ↑ | 实际 FP/谱 | Raman-only Top-1 |
|---|---:|---:|---:|---:|
| 冻结 B 原发布谱 | .126636 | .050968 | 1.138384 | 7.02% |
| 冻结 B_G 原发布谱 | .126667 | .057607 | 1.267992 | 5.26% |
| 神经代表 PhyPeak-Net，S4+10%B，fp130 | .124844 | .151578 | 1.067551 | 42.03% |
| 强简单代表 S4+10%B，fp130 | .124401 | .180960 | 1.157955 | 43.42% |

B、B_G 沿用冻结的原发布谱。两位代表独立执行预算标定。神经代表和强简单代表均只使用训练侧留种记录锁定，再进行种子 2026、2027、2028 的匹配复核。[逐种子原值与次工作点](evidence/physpec-bridge-20261209/tables/representatives_by_seed.csv) · [冻结基线与预算状态](evidence/physpec-bridge-20261209/tables/workpoints.csv)

| 神经代表减冻结基线，fp130 | Δ 宏 RMSE［98.75% 区间］ | Δ 宏峰 F1［98.75% 区间］ |
|---|---:|---:|
| 对 B | −.001792［−.005919, +.002230］ | +.100610［+.051564, +.154826］ |
| 对 B_G | −.001823［−.005910, +.002132］ | +.093971［+.041550, +.149374］ |

四项主检验的区间同时说明，峰 F1 提高已有证据，整谱误差改善仍有不确定性。相对强简单代表，神经代表的 RMSE 高 .000443、F1 低 .029382，其描述性 95% 配对区间分别为 [.000071, .000857] 和 [−.052871, −.011105]。[确认表](evidence/physpec-bridge-20261209/tables/paired_contrasts.csv)

![神经代表相对冻结基线和机制对照的物种配对效应](evidence/physpec-bridge-20261209/result/figures/01_paired_effects.png)

图中差值均为神经代表减参照。B、B_G 使用主检验的 98.75% 区间，其他对照使用描述性 95% 区间，机制显著性另按四项 Holm 检验。打开峰动作后，相对同供体、同 c/g 的无动作底图，实际 FP/谱下降 .085480，峰 F1 同时下降 .029732，后者的 Holm p=.011999。当前证据暴露出真峰被误删的问题，尚未确认动作模块在强底图上的净收益。[逐峰得失与机制结果](reports/physpec-bridge.md)

### 复算开发阶段结果

在仓库根目录安装 CPU 评分依赖后运行。命令以隔离 Python 进程读取仓库中的 625 点发布谱、固定名册和冻结基线，核对 113 个方法、种子与工作点组合、432 个标定方向、164 项配对比较，以及四个主区间和四项机制 Holm。

```bash
python -m pip install -r requirements-replay.txt
python tools/replay_physpec.py --out replayed_physpec
```

开发快照同时保留完整工作点表、逐物种结果、真实 FP 代价、两类 FROC 源表、物理侧表、图源和代码。事件重渲染、K 上限及线型诊断的完整谱数组随本轮完整评审包归档，其公开范围见证据说明。[公开复算与产物范围](evidence/physpec-bridge-20261209/README.md)

## 从开发到外部验证

开发队列上的三种子结果描述同一组 88 个物种的稳定性。外部验证使用种子 2026 的全量已拟合部署，预先指定简单代表和主比较，预测封存后只揭盲一次。模型从训练档案检索供体，推理时新增输入限于外部标本 IR 及其支持信息。当前证据支持同档案新种的峰检出改善，整谱、假峰和物理校正结果各按实测值报告。[阶段演进与主张边界](docs/progress.md)

# Work-for-SCI · NN for Opt

## 从实测 IR 生成未见矿物种的 Raman 光谱

本研究以同标本的实测红外光谱（IR）为条件，预测规定采集条件下的相对 Raman 谱。目标是在训练未见的矿物种上，同时降低整谱 RMSE、提高峰匹配 F1，并量化找回真峰所需付出的假峰代价。推理使用 IR、观测掩码和波数坐标，供体方法同时访问当前训练库。物种名和标本身份用于配对、隔离与统计。

**截至 2026-12-09，PhySpec-Bridge 的双底图开发、经典网络对照、三种子复核、机制消融、88 种部署拟合和独立数值复算均已完成。神经代表相对冻结 B、B_G 的峰 F1 增益得到支持，RMSE 的两项确认区间仍跨零。同供体强简单代表的 RMSE 和 F1 均优于神经代表。预定双指标目标尚未达到。** 外部两层队列均有 0 个合格新种，揭盲次数为 0。

| 阅读目的 | 入口 |
|---|---|
| 先了解本轮成果及其适用范围 | [PhySpec-Bridge 结果报告](reports/physpec-bridge.md) |
| 看清研究怎样从基线演进到当前方法 | [研究进程](docs/progress.md) · [背景与方法名称](docs/background-and-methods.md) |
| 理解物种隔离、11/11 标定、预算和统计检验 | [任务与评估协议](docs/study-protocol.md) |
| 核对本轮获准规格和执行修订 | [PhySpec-Bridge 任务规格](docs/physpec-bridge/README.md) · [实际配置](configs/physpec_bridge_final.yaml) |
| 查全部实际工作点及物种配对区间 | [113 个工作点](evidence/physpec-bridge-20261209/tables/workpoints.csv) · [164 项配对比较](evidence/physpec-bridge-20261209/tables/paired_contrasts.csv) |
| 读取逐标本谱、逐峰得失、图源和复算命令 | [本轮公开证据](evidence/physpec-bridge-20261209/README.md) |
| 追溯先前结果 | [SpectroGen v3.2](reports/spectrogen-v32.md) · [Sprint 1](reports/specbridgex-sprint1.md) · [SpecBridge-V2](reports/specbridge-v2.md) |
| 核查数据来源、历史接触和研究规则 | [数据与证据](docs/data-and-evidence.md) · [研究规则](docs/research-rules.md) |

## 本轮取得了什么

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

## 复算本轮公开结果

在仓库根目录安装 CPU 评分依赖后运行。命令以隔离 Python 进程读取仓库中的 625 点发布谱、固定名册和冻结基线，核对 113 个方法、种子与工作点组合、432 个标定方向、164 项配对比较，以及四个主区间和四项机制 Holm。

```bash
python -m pip install -r requirements-replay.txt
python tools/replay_physpec.py --out replayed_physpec
```

公开快照同时保留完整工作点表、逐物种结果、真实 FP 代价、两类 FROC 源表、物理侧表、图源和代码。事件重渲染、K 上限及线型诊断的完整谱数组随本轮完整评审包归档，其公开范围见证据说明。[公开复算与产物范围](evidence/physpec-bridge-20261209/README.md)

## 研究进程与结论范围

研究已经完成同标本配对和冻结基线，随后依次检验输运与新生、Sprint 1 四旗舰、V2 的编辑与字典新生、PhySpec-Bridge 的局部动作。持续保留的结果包括峰 F1 相对冻结基线的增益，以及简单检索融合具有竞争力这一对照事实。各阶段的阴性结果、协议变化和待验证问题可从进程页追溯。[研究进程](docs/progress.md)

当前三种子统计描述这组开发物种上的稳定性。四折训练物种相互重叠，全量 88 种的代表和部署配置属于开发后锁定。本轮登记的部署配方为神经代表，强简单代表同时保存。两层外部队列的身份和采集条件仍未达到准入要求，新种效果等待冻结预测后的一次性盲测。[数据与独立确认边界](docs/data-and-evidence.md)

# PhySpec-Bridge 开发结果与研究判断

> 历史阶段 · PhySpec-Bridge 开发阶段的三种子结果。下文的待办、封存和准入状态仅对应当时。后续已有[外部验证结果](table4-external.md)和[完整进程](../docs/progress.md)。

后续的 2026-12-11 外部验证已经完成。简单代表是外部主验证候选。下文的三种子数据、神经代表主对比及外部初筛状态均对应 12 月 9 日的开发阶段。[Table 4 外部验证](table4-external.md)

运行 `physpec-final-11`，2026-12-09 完成。单张 V100-PCIE-32GB 执行正式队列，CPU 并行执行候选诊断、对照、评分与元数据登记。本报告连接方法、实际结果和所需后续证据。精度原值及完整逐臂结果见评估报告。[完整评估](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/RESULTS.md) · [获准规格](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/physpec-bridge/README.md)

## 本轮改动

此前 SpecBridge-V2 已显示检索供体在小数据条件下有竞争力，M2 编辑与字典新生的收益受发布门及误删影响。本轮将局部操作离散为可重绘原子，直接学习 ΔTP、ΔFP 和 ΔMSE，再在有限假峰预算下比较动作与弃权。两个底图为密度校正供体 S0′ 和残差重排供体 S4，各混入 10% 同折冻结 B。

Adjust 调整已发布的可分离供体峰，Revive 增强有源分量的弱峰，Insert 在合法候选中心注入非负伪 Voigt 线型。每谱最多 20 个候选中心，主发布在弃权、单动作、合法双动作及束搜索三动作间按 ΣU−kτ 决胜。中心与旧位移模块固定，动作之间沿用原归一化约定。

PhyPeak-Net 从动作和峰族信息生成三项残差，具有 8643 个可训练参数。PeakAct-Attn 使用 IR 编码和注意力。完整模型均配有同容量无查询臂，两套底图另有先验和线性头。经典对照包括 PLS2、1D-CNN-Bridge、条件 1D-VAE 和按物理波数映射跳连的 1D-ResUNet。[方法名称](../docs/background-and-methods.md) · [实际实现](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/source/physpec_bridge/models.py)

## 评估和锁定

沿用 160 件／88 种的固定四折。每折用 66 种训练，其余 22 种固定分成两个 11 种半折。适配半折用三组留种预测标定，每档 96 点先按未舍入宏 FP/谱判断预算，再最大化 Q=(F1−.18)/.02+(.122−RMSE)/.002。冻结 c、w_mse、τ 后在这 11 种重拟 g，对侧只评分。`fp130` 为主、`fp100` 为次，主动作上限 K≤3。

峰检测在有效连续段内使用突出度 .10、最小峰间距和一对一匹配容差 8 cm⁻¹。F1 先种内合计 TP/FP/FN 后对物种等权。带内 FP 按未匹配预测峰中心归属，所有 160 件都入分母。341 是历史固定困难真峰清单，检索使用 72 个查询／38 种。[协议](../docs/study-protocol.md)

神经代表锁定为 **PhyPeak-Net_S4_B10_full**，强简单代表为 **S4_B10**，匹配无查询臂为 **PhyPeak-Net_S4_B10_none**。训练侧三组记录均未触发科学修复。独立重放 40 个臂折检查点及锁定字段，最大差为 0。合法内折 B 缺失时，B10 与对应 LP10 共用预注册低通代理，同分按登记名称顺序决胜。完整 88 种部署配方保留训练侧锁定的神经代表。[锁](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/lock_physpec.json) · [独立复核](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/engineering/lock_replay/lock_comparison.json)

## 主结果

| 三种子均值 | 点位 | 宏 RMSE | 宏 F1 | 实际 FP/谱 | Top-1 |
|---|---|---:|---:|---:|---:|
| 神经代表 | fp130 | .124844 | .151578 | 1.067551 | 42.03% |
| 强简单代表 | fp130 | .124401 | .180960 | 1.157955 | 43.42% |
| 神经代表 | fp100 | .126137 | .135043 | .846275 | 36.11% |
| 强简单代表 | fp100 | .125725 | .165605 | .847222 | 40.20% |

| 神经代表减基线，fp130 | Δ 宏 RMSE［98.75% 区间］ | Δ 宏 F1［98.75% 区间］ |
|---|---:|---:|
| B | −.001792［−.005919, +.002230］ | +.100610［+.051564, +.154826］ |
| B_G | −.001823［−.005910, +.002132］ | +.093971［+.041550, +.149374］ |

峰 F1 两项区间均高于零，RMSE 两项均跨零。与强简单代表比较，神经代表宏 RMSE 增加 .000443［.000071, .000857］，宏 F1 降低 .029382［−.052871, −.011105］，两项为描述性 95% 区间。两位代表在三个种子中均有 0/3 次同时达到 RMSE≤.122、F1≥.195、FP≤1.30、Top-1≥36.84% 四项门槛。[逐种子读数](../results/development/representatives_by_seed.csv) · [全部确认比较](../results/development/paired_contrasts.csv)

四项主区间对 B/B_G×RMSE/F1 使用 Bonferroni 校正。同 c/g 无动作和同容量无查询×RMSE/F1 的四项形成独立机制 Holm 族。各物种先跨匹配种子平均差，再在四外折内重抽样 10,000 次。简单代表和其余参照报告描述性 95% 区间。

## 动作是否改善了强底图

动作净收益使用同供体、同 c 和 g 的无动作底图。总收益使用原 c=1、相同供体和 g 的无动作底图。两参照分别结算实际 FP 和预算状态。

| 三种子 fp130，神经减参照 | ΔRMSE | ΔF1 | ΔFP/谱 | 统计口径 |
|---|---:|---:|---:|---|
| 同 c/g 无动作 | +.000400 | −.029732 | −.085480 | F1 Holm p=.011999，RMSE p=.121488 |
| c=1、同 g 无动作 | +.000463 | −.030088 | −.108396 | 描述性 95% 区间 |
| 同容量无查询，独立标定 | +.000174 | −.014030 | −.019129 | F1 Holm p=.121488，RMSE p=.304170 |

2026 年 S4 完整臂的 fp130 相对同 c/g 无动作新增 0 个真峰、丢失 22 个，FP 从 179 降到 170。2027 年新增 3 个、丢失 10 个，2028 年新增 7 个、丢失 10 个。假峰减少伴随真实命中损失。fp100 下，三个种子合并的同 c/g 动作反而增加 .008523 FP/谱。[逐峰账](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/action_paired.csv) · [未匹配预测峰中心](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/scores/seed-2026/PhyPeak-Net_S4_B10_full/fp130/no_action_same_cg/unmatched_predictions.csv)

[原图 · 动作相对同底图的峰级收益与代价](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/figures/02_peak_gains_costs.png)

固定供体、幅度、候选、路由、掩码和阈值后更换查询 IR，神经代表宏 ΔF1 在 2026/2027/2028 为 −.010729、+.006169、+.002918，平均 −.000548。无查询臂的发布谱逐件完全相同。当前查询贡献随种子改变，尚无稳定的困难峰恢复证据。

## 必要对照

| 对照 | 观察及其范围 |
|---|---|
| 同权 K≤1/2/3 | 2026 年 S4 主点 F1 为 .13995/.13132/.12771，同 c/g 无动作是 .18223。K1/K2 继承 K3 标定，属于冻结读出回放。 |
| 显式谐波窗 | 完整减去谐波四折的 ΔF1 为 −.006398，95% 区间［−.024546, +.005327］，实际 FP 增加 .043939/谱。 |
| 真实 B 与等面积低通背景 | S4 臂真实 B 的 RMSE 低 .000176、F1 高 .003437，Top-1 高 5.26 个百分点，FP 增加 .003220/谱。困难峰均为 2/341。 |
| Gaussian 与伪 Voigt | 同一动作下，2026 年 S4 两种线型均命中 2/341，RMSE 为 .125222/.125197。 |
| 经典 1D 网络 | CNN 主点命中 20/341，同时实际 FP 为 2.766288/谱。VAE 为 1.662121/谱，也超过 1.30。ResUNet 合规但 F1 为 .023069。 |

每项比较按登记种子与预算解读。固定谱 FROC 扫描检峰突出度，事件 FROC 固定突出度 .10 并沿预定槽位偏移改变动作门，均标出冻结点。候选可达边界和截顶前后覆盖为诊断，实际效果由发布谱确定。[K 与线型](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/k_line_shape_replay.csv) · [谐波](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/harmonic_ablation.csv) · [背景](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/background_transfer/seed-2026/PhyPeak-Net_S4_B10_full/paired_summary.csv) · [两类 FROC](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/froc.csv)

## 物理、效率与外部状态

所有方法报告共同实测域上的 σ_pred/σ_true 和有效分母，真谱方差为零记 NA。2026 年 S4 神经代表在 fp130 的比值为 .22933，强简单代表为 .23822，均有 160 件／88 种有效。SI 侧表另以 height=.05、prominence=.02 检峰，物理机制主张依据对应对照。[物理表](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/baseline_physics.csv) · [SI 表](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/baseline_physics_si.csv)

V100 上 batch=1，预热 30 次、实测 200 次。神经代表端到端 p50/p95 为 53.75/59.00 ms，强简单代表为 12.51/12.90 ms。两者峰值已分配显存约 1596 MiB，包含冻结 B。B200+50 原权重找回后，第 0 折 40 件×625 点与归档的最大误差为 1.49×10⁻⁸，p50/p95 为 7.94/9.10 ms。[效率](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/efficiency.csv) · [计时样本](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/final_side/b250_timing_samples.csv)

截至 12 月 9 日，元数据登记 274 件，Tier‑1 和 Tier‑2 合格新种均为 0。十个部署角色已拟合，外部新种的预测封存角色为 0，揭盲次数为 0。两次官方入口 403 已记录。历史测试种已揭盲，三种子结果解释范围为当前开发物种。[登记名册](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/external_registry.csv) · [盲态](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/deployment/external_state.json)

## 开发阶段的证据边界

本阶段保留了动作误删、困难峰归因与简单方案竞争力的证据。后续 Table 4 预先指定 S4_B10 为主验证候选，并将同供体同 c/g 无动作作为神经编辑的配对参照。CRD、物理教师、五策略补窗、AURC 与 14–120 对少配对曲线仍沿用原阶段数据。[研究进程](../docs/progress.md) · [上轮 V2](specbridge-v2.md)

完整评审包解压后，两个评分入口核对 113 个发布点、432 个标定方向、四个主区间及四项 Holm，绝对容差 10⁻¹⁰，四旧锚点亦通过。七个早期 CPU 对照的峰形侧表由冻结谱重新导出。[归档解压收据](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/replay/evaluation_zip_verification.json) · [修正记录](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/result/engineering/shape_report_recovery.csv)

公开仓库的 CPU 入口复算全部正式主谱、逐种配对、432 个标定方向、固定谱 FROC、形状/SI 与确认族。事件重渲染、K1/K2 和线型诊断的完整谱数组随评审包归档，公开其源表与原核验收据。[公开证据及复算](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/README.md)

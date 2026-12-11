# PhySpec-Bridge 公开证据与复算

运行 `physpec-final-11`，2026-12-09 完成。本快照来自已通过解压复算的完整评审包 `physpec-final-11-evaluation.zip`。研究结论先读结果报告，完整逐臂读数和有效分母见评估正文。[结果报告](../../reports/physpec-bridge.md) · [完整评估](result/RESULTS.md)

## 证据入口

| 要核查的问题 | 文件 |
|---|---|
| 各臂在实际预算点表现如何 | [113 个方法、种子和工作点](tables/workpoints.csv) · [完整逐物种与逐方向评分](result/race_live.csv) |
| 两位代表在三个种子上是否稳定 | [逐种子原值](tables/representatives_by_seed.csv) · [种子均值](tables/representatives_seed_mean.csv) |
| 神经代表对 B/B_G、简单与机制对照的差异 | [164 项配对区间](tables/paired_contrasts.csv) · [确认原表](result/confirmation.csv) |
| 怎样选择代表及判定一次修复 | [锁定](result/lock_physpec.json) · [训练侧选择](result/representative_selection.csv) · [修复](result/scientific_repair.json) · [独立锁定复核](result/engineering/lock_replay/lock_comparison.json) |
| 固定供体换 IR 和两个无动作参照 | [峰级收支](result/action_paired.csv) · [S4 主点真峰得失](result/scores/seed-2026/PhyPeak-Net_S4_B10_full/fp130/no_action_same_cg/truth_peak_changes.csv) · [未匹配预测峰](result/scores/seed-2026/PhyPeak-Net_S4_B10_full/fp130/no_action_same_cg/unmatched_predictions.csv) |
| 候选来源与截顶的上界 | [种等权可达性](result/candidate_reach_species_equal.csv) · [逐件诊断](result/candidate_reach.csv) |
| K 上限、线型、谐波与真实 B 背景 | [同权回放](result/k_line_shape_replay.csv) · [谐波](result/harmonic_ablation.csv) · [真实 B 与等面积低通](result/background_transfer/seed-2026/PhyPeak-Net_S4_B10_full/paired_summary.csv) |
| 标定是否使用合法 11/11 名册和 Q 选择 | [注册槽位](result/registered_slots.csv) · [全部标定格](result/calibration_grid.csv) · [原复核记录](result/replay/workpoint_audit.csv) |
| 物理侧表和效率 | [共同域形状](result/baseline_physics.csv) · [SI 峰形](result/baseline_physics_si.csv) · [效率总表](result/efficiency.csv) · [B200+50 原始计时](result/final_side/b250_timing_samples.csv) |
| 两类 FROC 和训练曲线 | [FROC 长表](result/froc.csv) · [训练与验证曲线](result/convergence.csv) |
| 外部新种与封存状态 | [名册](result/external_registry.csv) · [获取状态](result/external/acquisition.json) · [准入状态](result/external/registration_status.json) · [十角色及盲态](result/deployment/external_state.json) |
| 图源及完整评审包的复核 | [图与源表](result/figures) · [归档解压复核](result/replay/evaluation_zip_verification.json) · [公开快照复算](public_replay/VERIFIED.json) |

`macro_f1` 先种内合计 TP、FP、FN 后对种等权。`actual_fp` 先件内计数、种内平均再种间等权。`top1` 为 0–1 比例，`delta_*` 为候选减所列参照。共同命中峰的中心误差与覆盖量并列。困难 341 是真峰清单，假峰按未匹配预测峰中心归带。

## 逐标本谱和共享输入

`result/releases/seed-<种子>/<方法>/fold<外折>/fp130.npz` 和 `fp100.npz` 保存冻结主谱 `pred`、换 IR 的 `swap` 及适用的 `no_action_same_cg`、`no_action_c1_same_g`，保留原标本身份、波数轴、增益、幅度、工作点和预算元数据。经典方法另有 `original.npz`。目录内 CSV 保留适配名册、三组折外增益与阈值格。

数据沿用已公开的 V2 同一开发库。CPU 入口直接读取[160 件评分输入与原评分器](../specbridge-v2-20261209/kit/inputs/anchor_only/dec07audit/work/s0-v32-20261202/SpectroGen_S0)、[三个种子的冻结基线](../specbridge-v2-20261209/execution/provenance/frozen_baselines)及[历史检索对照](../specbridge-v2-20261209/execution/reports/seed-2026/controls)。本轮所需的补充历史换 IR 谱保存在 [archive/](archive)。所有待复算输入均位于此仓库。

公开 NPZ 保留主分析所需数组的原 dtype 与原值。为控制公开快照体量，`k1`、`k2`、`gaussian`、`rawU0`、`event_froc_preds` 五类诊断谱数组由完整评审包保管；这里提供其结果表、FROC 扫描源表和原始验证收据。逐文件来源与转换在清单中登记。[数组清单](array_manifest.json) · [产物来源](artifact_manifest.csv)

## CPU 复算

在仓库根目录使用 Python 3.12，安装登记的依赖后执行。

```bash
python -m pip install -r requirements-replay.txt
python tools/replay_physpec.py --out replayed_physpec
```

命令在隔离 Python 进程中调用原 S0 评分器，从发布谱逐件重算，再验证主表、逐物种配对差、两条无动作参照、实际 FP、预算状态、432 个标定方向、形状/SI、固定谱 FROC 和全部 164 项确认比较。四个主区间和四项机制 Holm 独立重算，数值绝对容差 10⁻¹⁰。输出 `workpoints.csv`、`calibration.csv`、`confirmation.csv` 和 `VERIFIED.json`。[实际公开快照复算收据](public_replay/VERIFIED.json)

事件重渲染 FROC、K1/K2、线型与 rawU0 的全谱独立复核记录见原归档收据。两种 FROC 的扫描变量、冻结点和 RMSE 均保留在公开长表中。重新绘图可使用 `result/figures/sources/` 的 CSV。

## 实现、配置与来源

`source/` 保存本轮实际评分、动作模型、训练和对照的项目源码。[有效 YAML](../../configs/physpec_bridge_final.yaml) 和[获准规格及修订](../../docs/physpec-bridge/README.md)记录完整队列与科学选择。GPU 训练使用 Python 3.8.10、PyTorch 2.0.0+cu118、单 V100 32 GB；CPU 评分与实例环境分别记录。[实际环境](result/software_environment.json)

完整评审包由项目维护者保存，含训练日志、所需主权重、88 种部署库和 B/B_G 全量权重。公开快照的数值复算依赖已冻结发布谱。旧教师、CRD、补窗、风险和少配对沿用 V2 归档，相应来源见[冻结支线收据](result/final_side/frozen_branch_receipts.csv)与[上轮证据](../specbridge-v2-20261209/README.md)。

数据来自 SpectroGen 补充材料及其 RRUFF 同标本谱源。该快照记录 2026-12-09 的开发状态，十角色已经拟合，外部队列当时尚未启封。2026-12-11 的一次性外部验证另有独立快照。[数据与代码来源](../../docs/data-and-evidence.md) · [Table 4 外部快照](../physpec-table4-20261211/README.md)

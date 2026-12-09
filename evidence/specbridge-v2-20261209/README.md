# SpecBridge-V2 核心证据与复算

运行标识 `sbv2-next-20261209`，2026-12-09完成。文件从已通过离线复核的 `sbv2-next-20261209-evaluation-r2.zip` 复制，逐项来源见[产物清单](artifact_manifest.csv)。辅助结果目录在公开快照中使用 `execution/auxiliary/`，原归档名为 `execution/aux/`，以支持Windows Git检出，表和谱的内容逐字节复制。本目录是面向公开评审的核心证据快照，覆盖主表、机制作用、三种子确认及其评分输入。完整训练权重、逐次日志和实例历史代码修订的原始归档由研究工作区保管。

## 先读哪些结果

| 证据 | 直接入口 |
|---|---|
| 供体×M2四格表 | [matrix_2x2.csv](execution/reports/matrix_2x2.csv) · [逐峰配对](execution/reports/seed-2026/matrix_2x2_paired.csv) · [交互项](execution/reports/seed-2026/matrix_2x2_interaction.csv) |
| 增益、近恒等比例与最终有效位移 | [m2_activity.csv](execution/reports/m2_activity.csv) |
| 等步数和同权新生对照 | [birth_paired.csv](execution/reports/birth_paired.csv) · [未匹配预测中心](execution/reports/seed-2026/unmatched_predictions.csv) · [候选流向](execution/reports/review/birth_flow.csv) |
| 主线对冻结基线及同检索对照 | [paired_contrasts.csv](execution/reports/seed-2026/paired_contrasts.csv) · [S4强对照](execution/reports/seed-2026/controls/S4/summary.csv) |
| 代表及唯一部署选择 | [lock.json](execution/lock.json) · [训练侧选择](execution/reports/representative_selection.csv) · [科学修复门控](execution/repair.json) |
| 三种子实际工作点与正式比较 | [confirmation_scores.csv](execution/reports/confirmation_scores.csv) · [confirmation_contrasts.csv](execution/reports/confirmation_contrasts.csv) · [实际FP差](execution/reports/confirmation_descriptive_pairs.csv) |
| 逐物种评分 | [confirmation_species.csv](execution/reports/confirmation_species.csv) |
| 消融及少配对 | [ablation_paired.csv](execution/reports/ablation_paired.csv) · [paired_data_curve.csv](execution/reports/paired_data_curve.csv) |
| 教师、底座、补窗与风险 | [教师实测结论](execution/auxiliary/seed-2026/paired-teachers-final/README.md) · [底座原谱](execution/auxiliary/seed-2026/surgery-points/surgery_endpoint_table.csv) · [选窗](execution/auxiliary/seed-2026/observations/window_paired.csv) · [风险](execution/auxiliary/seed-2026/risk-refresh/risk_aurc.csv) |
| 独立队列及已知缺件 | [准入回执](execution/auxiliary/seed-2026/cohort/DONE.json) · [研究审查状态](execution/reports/review/review_state.json) |
| FROC及图源 | [FROC长表](execution/reports/froc_source.csv) · [编辑器图](execution/reports/figures/donor_editor_fp130.svg) · [少配对图](execution/reports/figures/nested_training_pairs_fp130.svg) |

CSV保留原精度。`macro_f1`为种内先合计TP/FP/FN再种间等权，`actual_fp`为种内平均FP/谱再种间等权，`top1`为0–1比例。`gained/lost`或`net_tp`的方向取决于行内`reference/candidate`，`delta_*`为候选减参照。`common_mae`只在双方共同命中的真峰上计算，固定参考集的封顶距离把漏峰记作8 cm⁻¹。

`fp130`主点、`fp100`次点、`raw050`审计。S0/S0p没有原生事件概率时，raw050为NA。适配可行与评分侧实际FP超支分别保留。困难341是固定开发真峰集合，带内FP由未匹配预测峰中心归带，所有160件均入分母。

## 逐标本预测和评分输入

- `execution/reports/seed-2026/<臂>/<工作点>/correct/published.npz`保存实际发布谱，`fixed_swap`保存固定草图、幅度后替换查询IR的谱。S1a/S1b另有恒等、仅增益及等总面积对照，S3a/S3b另有同权关闭新生及满预算供体单支。
- `execution/reports/seed-2027|seed-2028/S1a/`保存锁定神经代表的对应种子复核，`execution/matched_anchors/`保存简单代表与同种子B混合的评分台账。
- `execution/provenance/frozen_baselines/seed-<种子>/`保存用于配对的冻结B、B_G折外预测。2027/2028的B200+50缺件按原始记录标记。
- `kit/inputs/anchor_only/dec07audit/work/s0-v32-20261202/SpectroGen_S0/`保存160件开发评分输入、原始评分器和固定折处理。输入NPZ的`sample_id/species/fold`用于按身份对齐，`raman_axis`为625点，`raman_mask`决定实测有效域，`split`全为train。
- `source/`保存此次归档的项目评分、模型、训练与图表源码。训练代码中的实例路径对应原执行环境，完整GPU重训需要按任务规格准备相应的历史底座与上下文。CPU确认区间复算使用以下命令。

数据来自SpectroGen补充资料的同标本配对，归档来源、使用范围和上游代码版本见[来源说明](../../docs/data-and-evidence.md)。新独立候选的Raman数值继续封存。

## CPU复算四项确认区间

在仓库根目录使用Python3.12，安装`requirements-replay.txt`后运行。

```bash
python tools/replay_v2_confirmation.py --out replayed_confirmation.csv
```

命令调用原归档的`offline_confirmation.py`和`score_s0.py`，按标本ID对齐三个种子的S1a、B和B_G，重新计算物种内评分、跨种子配对及四项98.75%区间，再与归档值逐项比较。输入全部来自此目录。[原归档复算回执](execution/reports/review/offline_package_check.json) · [原归档逐项对照](execution/reports/review/offline_confirmation_replay.csv)

## 图源与工作点

`execution/reports/figures/`内SVG可编辑。固定谱FROC扫描预测检峰突出度，`step=10`对应.10；事件重渲染FROC采用事前规定的一维双阈路径，`step=42`对应发布实点。两者均用`frozen=True`标识实测点，全预算donor-only另列，保持实际FP变化顺序。[扫描登记](execution/registration.json) · [长表](execution/reports/froc_source.csv)

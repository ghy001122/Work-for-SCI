# RPA-Former 公开证据和离线复算

本快照对应 2026-12-12 的 Seed 2026 四折与已揭盲外部回顾。从研究动机、数据和此前的 Table 4 开始可阅读[项目首页](../../README.md)。本轮结论和现有研究的关系见 [RPA-Former 结果](../../reports/rpa-former.md)。

| 要复核的问题 | 文件入口 |
|---|---|
| 干净条件下比较哪些冻结角色 | [表 1](tables/table1_main_comparison.csv) · [训练权限与工作点](PROTOCOL.md) |
| 缺带旧幅度为什么触界、修复后检峰如何变化 | [幅度报告](reports/STEP1_DIAGNOSTIC.md) · [逐折诊断](tables/step1_amplitude_diagnostic.csv) · [逐标本幅度](tables/amplitude_specimens.csv) · [表 2](tables/table2_robustness.csv) |
| 神经排序、MLP 与物理锚点的增量和成本 | [表 3](tables/table3_physics_ablation_efficiency.csv) · [物种配对](tables/paired_contrasts.csv) · [半折逐方向](tables/paired_fold_directions.csv) · [逐动作效用](tables/action_utilities.csv) |
| 已揭盲外部队列上的回顾、波长和风险 | [表 4](tables/table4_retrospective_risk.csv) · [外部观测](tables/external_observations.csv) · [预测封存](cache/seal_retrospective.json) · [访问回执](configs/RETROSPECTIVE_ACCESS.json) |
| 所有图、计算和输入的出处 | [四图与绘图源数据](figures/) · [选型报告](reports/MODEL_SELECTION.md) · [核心数字](reports/FINAL_PAPER_NUMBERS.md) · [逐文件来源](artifact_manifest.csv) |

## CPU 评分复算

从 Git 仓库根目录运行。使用 Python 3.12 和仓库固定的 NumPy、pandas、SciPy 版本。

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/rpa-former-20261212/src/verify.py --out replayed_rpa_former/VERIFIED.json
```

独立评分器从 625 点发布谱和实测连续掩码重做峰匹配、整谱误差、检索及队列聚合，并核对组合对照、风险积分、样本分母和已发布的硬选择。历史基线使用归档发布谱。原始运行的复算回执随证据附上。[原复算回执](reports/VERIFIED.json)

## 权重重放和绘图

权重重放额外依赖 CPU PyTorch，原核验版本为 2.5.1+cpu。重放使用正式候选、观测通道和实际门限。绘图只需再安装 Matplotlib。

```bash
python -B evidence/rpa-former-20261212/src/replay_network.py --out replayed_rpa_former/CPU_REPLAY.json
python -B evidence/rpa-former-20261212/src/figures.py --out replayed_rpa_former/figures
```

## 发布范围

公开证据包括两个工作点、五工况的正式发布谱、诊断对照谱、实测评分掩码、18 个新增神经检查点、幅度和重排参数、模型源码、两套复算入口与四图源文件。使用原协议定义的派生数值谱及公开的 RRUFF 标本标识。外部共同队列和坐标修复队列沿用既有 Table 4 的来源记录。[数据与证据](../../docs/data-and-evidence.md) · [文件清单](artifact_manifest.csv) · [发布范围记录](PUBLICATION_SCOPE.json)

本地完整复核 ZIP 为 8.30 GB，包含五份继承的 SpectroGen B 权重及原生部署输入。公开快照使用归档 B 输出完成表图复算，并随附冻结权重身份。[冻结 B 身份](configs/frozen_provenance/checkpoint_index.json)

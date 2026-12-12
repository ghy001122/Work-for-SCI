# LogPhyMoE-Sprint 可复算研究快照

在同一 RRUFF 同标本队列上，根据查询 IR 为受物理约束的供体 Raman 候选排序。已完成 Seed 2026 的物种隔离四折、同输入 MLP、PhyLite、两工作点、缺带与噪声回放，以及全 88 种已拟合模型的一次外部回顾性评价。[研究结果](../../reports/logphymoe-sprint.md) · [研究进程](../../docs/progress.md)

先阅读[论文数字](reports/FINAL_PAPER_NUMBERS.md)、[模型选择](reports/MODEL_SELECTION.md)和[六格诊断](reports/STEP1_DIAGNOSTIC.md)。正式外折仅报告实际完成的 Seed 2026。三条晋级线未通过，新增网络的 2027/2028 复核按止损规则结束。冻结基线的三种子重放有独立源表。

## 从发布谱复算

在仓库根目录运行。评分所需实测谱、掩码、原图库、发布谱及几何源数据均包含在本快照。默认评分只需 CPU 和 NumPy、pandas、SciPy。

```bash
python -m pip install -r requirements-replay.txt
python -I -B tools/replay_logphymoe.py --out replayed_logphymoe
```

它从 625 点谱重新检峰，重建四张论文表的关键数值、两个工作点的配对区间、历史三种子、压力条件与两个外部分母，同时从供体实测谱重新生成 20,952 个输运映射。原复核覆盖 4,073 项数值，最大差 2.85×10⁻¹⁴。[公开副本复算收据](public_replay/VERIFIED.json) · [完整归档验收](reports/PACKAGE_VERIFICATION.json)

安装 CPU PyTorch 后，可从四折权重重放真实和三个置换 IR，核对 2,560 次发布决策。绘图依赖 Matplotlib，四图提供 SVG 与同名 300 DPI PNG。

```bash
python -m pip install "torch==2.5.1" "matplotlib==3.8.4"
python -I -B tools/replay_logphymoe.py --out replayed_logphymoe --checkpoints
python -B evidence/logphymoe-sprint-20261212/src/figures.py
```

## 公开范围与来源

| 目录 | 公开材料 |
|---|---|
| `tables/` | 四张论文表、2×3 诊断、逐件/逐种/逐峰、校准、物理映射和计时 |
| `figures/` | 四图 SVG、300 DPI PNG 和选例曲线数据 |
| `configs/` | 原候选与晋级锁、半折规则、全量部署锁、逐成员外部来源及旧事件 |
| `checkpoints/` | 25 个新训练检查点，含四折 Transformer、MLP、Lite 的选择/重拟与全量 Transformer |
| `cache/releases/` | 52 个正式发布面板和四个位移匹配敏感性面板 |
| `cache/replay_*.npz` | 内部和外部实测目标与掩码、历史三个种子的冻结预测及检索查询身份 |
| `cache/` | 模型训练张量、原生 IR、GPU 应用预测、候选评分和合法供体库 |
| `cache/seed2026/` | 外折候选元数据及各训练范围身份收据 |
| `src/`、`logs/`、`reports/` | 实际实现、训练执行记录、选择理由、访问偏差和独立评分代码 |

重复的逐候选谱缓存与传输归档集中保存在本地完整复核包。五个既有 SpectroGen B 权重通过[路径与字节身份](configs/frozen_provenance/checkpoint_index.json)追溯。公开材料支持 CPU 数值复算及新检查点前向重放，从原生 IR 重新运行整个 405M B 还需同一份继承权重和原项目环境。[逐文件来源与摘要](artifact_manifest.csv) · [发布范围](PUBLICATION_SCOPE.json)

外部 303 种／392 件／734 条为旧共同队列，另列仅坐标排序修复后的 305 种／394 件／736 条。此阶段使用已经揭盲的档案，全部结果标记为 `Post-unblinding retrospective cross-wavelength analysis`。封存前一次格式检查读取一条旧目标数组以取得形状，该访问及其用途随材料公开。[访问记录](logs/retrospective_access.json) · [预测封存](configs/RETROSPECTIVE_SEAL.json)

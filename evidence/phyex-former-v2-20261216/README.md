# PhyEx-Former v2 · 从重检、排序到实际改谱

[中文研究报告](../../reports/phyex-former-v2.md) · [English methods](reports/METHODS.md) · [Results & limitations](reports/RESULTS.md) · [Figure captions](figures/CAPTIONS.md) · [Data dictionary](tables/README.md) · [Scope](PUBLICATION_SCOPE.json)

**16 December 2026 · Internal development evaluation, not external confirmation.** Frozen PhysRoute-Former was retained. The primary policy recovered 10 matches, lost 1 and removed 7 false positives relative to the original router. Its F1 difference of +0.003074 came entirely from first-stage edits. The learned head released no additional line at the primary setting. Use the Python commands below to verify the results from the repository root.

## 不下载大文件也能查的结果

| 问题 | 主档速查 | 对应完整记录 |
|---|---|---|
| 多少种、多少件，哪些对照更强？ | [主档正常与四退化](tables/primary_summary.csv) | [表 1 性能与成本](tables/table1_performance.csv) · [按折](tables/by_fold.csv) · [实际计时](tables/cost.csv) |
| 改善来自哪些种？ | [7 个宏 F1 变化种](tables/primary_species_changes.csv) | [表 2 配对和区间](tables/table2_paired.csv) · [逐物种差](tables/paired_species.csv) · [分解](tables/decomposition.csv) |
| 找回和丢失了哪些参考峰？ | [10 增 1 失](tables/primary_peak_changes.csv) | [表 3 编辑](tables/table3_edits.csv) · [峰次](tables/peaks.csv) · [去重身份](tables/unique_peaks.csv) |
| 哪一步没有放行有利候选？ | [8 个应用半折](tables/primary_paths.csv) | [选择与回退](tables/stage_funnel.csv) · [置换](tables/permutations.csv) · [逐视图](tables/views.csv) |
| 排队能否帮助复核？ | [主档队列](tables/fig4_review.csv) | [表 4 复核与敏感性](tables/table4_review.csv) · [逐条概率](tables/review_assignment.csv) |
| 为什么不升级？ | [未舍入判定](tables/verdict.json) | [冻结设置](PhyExV2/run_spec.json) · [实测输入](tables/full_precision.json) · [判定程序](PhyExV2/ops/grade.py) |

[图 1 架构](figures/fig1_architecture.png) · [图 2 收益与误报](figures/fig2_effects.png) · [图 3 实际谱例](figures/fig3_spectra.png) · [图 4 机会与复核](figures/fig4_flow_review.png) · [PDF、SVG 和 PNG](figures/)。六份 `tables/fig*.csv` 是图源。大型 CSV 请下载后查看。四份 `primary_*.csv` 是便于浏览的主档摘录与汇总，不参与模型选择。

## 从仓库根目录复算 / Verification

完整仓库中运行。参考环境 Python 3.12.4，保留断言。无需 GPU、原始训练环境或远端资源。图表与评分脚本在当前可写目录创建临时文件，退出时清理。九个主要角色为 D、R1、R2、R、P、L、F、Vote、Prior，另有三组直接 IR 对照。

### 1. 仅用标准库复核主裁决 / Python standard library

```bash
python -I -B evidence/phyex-former-v2-20261216/score_replay.py
```

只读取本目录。由峰身份和未匹配检出位置重算 TP、FP 和增失，使用逐视图 RMSE、检索结果，独立聚合并调用原判定函数。主档最大误差为 0。这一步不重新检峰。[回执](validation/core.json)

### 2. 重放选择、固定修复与封存谱评分 / Selection and spectra

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/phyex-former-v2-20261216/check_selection.py
python -B evidence/phyex-former-v2-20261216/replay.py spectra
```

- [选择复算](check_selection.py)用原内选逐条记录重算 64 个检查点、4 个锁；由 4,400 行[对侧标定记录](tables/calibration_frames.csv)核对 96 个模式或门限（含直接回退）。这些标定记录在整理发布时用原标定缓存、归档分数和冻结评分器导出，仅含 `pubcal`，按应用半折命名，实际标定半折与之相反。没有重新搜索正式评价谱。[回执](validation/selection.json)
- [评分复算](replay.py)核对[封存清单](SEALS.json)的 24 项，重建两个工作点共 1,600 行固定处理，重新判定全轴空谱与复核队列，再在实测段内重检封存谱。复算 48,000 行视图记录和 15,880 行参考身份记录，比较 23 张 CSV 和两份 JSON。旧基线引用历史源表，原始计时沿用实测日志。不同工作点、预算、模型和退化的行数不可当作独立样本量。[回执](validation/from_spectra.json)

### 3. 可选：CPU 重放新头 / Selected weights

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -B evidence/phyex-former-v2-20261216/replay_weights.py
```

[权重重放](replay_weights.py)仅用预测输入和已锁门限，按 `weights_only=True` 载入两份入选检查点与两份重拟权重。内选 400 行 CPU 与原 GPU 分数最大绝对差 1.08×10⁻⁶ 以内。重拟折 800 行普通推理、4,800 行等支持直接 IR 干预，两档预算下连同规则及回退共比对 28,800 行首选、发布动作与输出谱，在记录环境下逐点一致。这些是重复计算，不是新观察。[回执](validation/weights_cpu.json)

### 4. 可选：重绘 / Figures

```bash
python -m pip install matplotlib==3.8.4
python -B evidence/phyex-former-v2-20261216/replay.py figures
```

六份图源和四张 PNG 的 RGB 像素在本机匹配。不同平台的字体可能改变像素。需要保留输出时附加 `--out replayed_phyex`，目标须为新目录。[回执](validation/figures.json)

## 证据如何连接 / Provenance

- 上游版本 [551b50a](https://github.com/ghy001122/Work-for-SCI/tree/551b50a36164e97905d125b6d9f269b1ff97b4b0)。[继承文件](inherited_inputs.csv)来自同仓库的 RPA、原版 PhysRoute 和 PSG；[文件清单](artifact_manifest.csv)覆盖本目录除清单自身外的文件。[数据归属与独立性](../../docs/data-and-evidence.md)
- `sealed/pub{f}_{p}.npz` 与 `cache/pub{f}_{p}.npz` 分别为原封存谱与前向缓存。0/1 为 fp130/fp100。由 `views.csv` 的 `seal,row` 找谱，由 `sample_id,condition,ref` 找匹配。一级按 D 距离分位，二级只有动作非负且改变 L 才计实际发布。两种预算 `near` 与 `strict` 的门限都以对侧标定为准。
- [首批梯度和更新](tables/first_updates.csv) · [训练机会](tables/training_opportunities.csv) · [训练曲线](tables/training_curves.csv) · [全部内选比较](tables/inner_funnel.csv) · [原日志](logs/) · [权重](weights/)。当前公开副本用于核对既有选择、推理及评分，未提供全量原始库、训练标签缓存、所有候选权重或优化器。原数据适配、训练和封存脚本供查阅实现，请使用以上复算入口。

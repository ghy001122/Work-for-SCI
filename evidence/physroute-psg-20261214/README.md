# PhysRoute-Former-PSG · 跨供体峰集合生成与复核

[中文报告](../../reports/physroute-psg.md) · [English overview](../../README.en.md) · [实验协议](PROTOCOL.md) · [数字出处与英文结论](reports/FINAL_PAPER_NUMBERS.md) · [模型决定](configs/verdict.json) · [公开范围](PUBLICATION_SCOPE.json)

**14 December 2026 · Retain the original three-expert PhysRoute-Former.** Two validation cases gained a reference peak each. On the primary four-fold evaluation, all 800 outputs preserved the original spectrum. The degraded mean peak F1 was 0.15175, with 291 true and 550 false peaks across 640 degraded views. No new external evaluation took place. This snapshot supports CPU verification using frozen inputs.

## 从结论到源数据

| 要核对的问题 | 关键分母与证据 |
|---|---|
| 正常输入、检索和速度 | [表 1](tables/Table1_clean.csv) · [计时范围](reports/TIMING.md)。160 件、88 种。Top-1 仅 72 个查询、38 种。计时用折 2 的 40 件。 |
| 四退化与强对照 | [表 2](tables/Table2_degraded.csv) · [逐件记录](tables/samples.csv) · [物种均值](tables/species.csv) · [配对差](tables/paired.csv) · [次点](tables/SI_fp100.csv)。主档为 `fp130 / near`。 |
| 原三谱漏掉的峰与新增动作 | [表 3](tables/Table3_mechanism.csv) · [参考峰身份](tables/peak_changes.csv) · [候选动作](tables/peak_actions.csv.gz) · [跨版本漏峰分解](tables/miss_crosswalk.csv)。794 个参考峰，四种退化合计 3,176 峰次。 |
| 外部结果属于哪个模型 | [表 4](tables/Table4_coverage.csv)列出成本、覆盖率和原版对已揭盲档案的回顾。首次外部比较见 [S4_B10 报告](../../reports/table4-external.md)。 |
| 哪些分支真正执行 | [角色与内选](reports/MODEL_SELECTION.md) · [峰族](reports/M1.md) · [有真值辅助的预检](reports/PRECHECK.md) · [网络与损失](reports/LEARNING.md) · [内选编辑](tables/validation_edits.csv) · [正式门限](tables/release_counts.csv) · [评分口径](reports/METRICS.md)。 |
| 如何检查论文图 | [图 1 架构](figures/Fig1.png) · [图 2 误报与检出](figures/Fig2.png) · [图 3 两个阶段的案例](figures/Fig3.png) · [图 4 参考峰与漏峰](figures/Fig4.png) · [图注](figures/CAPTIONS.md) · [八份图源](figures/source_data/)。[矢量版](figures/)与 PNG 同名。 |

## 从仓库根目录复算 / Reproduction

参考环境为 Python 3.12.4。保留断言，使用完整仓库及原相对路径。安装依赖后可离线运行，以下命令无需训练或 GPU。结果以本次提交内的快照为准。

### 1　按物种汇总和跨版本关联 / Standard library

```bash
python -I -B evidence/physroute-psg-20261214/check_core.py
```

[独立核对](check_core.py)只读 CSV。40 组由 2 工作点、2 预算、10 个角色组成，每组 800 视图。按物种和工况还原主指标，检查决策流，并与[三专家逐峰表](../physroute-dapom-20261214/tables/legacy/truth_reachability.csv)逐行关联。命令默认核对已发布的[关联表](tables/miss_crosswalk.csv)。加 `--csv new_crosswalk.csv` 可写入一个新文件。该关联在发布时增加，未参与选型。[运行回执](validation/core.json)

### 2　验证已有结果 / Counts, selection and scoring

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-psg-20261214/src/replay.py
python -B evidence/physroute-psg-20261214/src/check_selection.py
python -B evidence/physroute-psg-20261214/src/rescore_public.py
```

- [归档核对](src/replay.py)复算 40 组计数，核对 PSG 的硬谱与原版锚谱，并重放一个回退和一个内选恢复案例。[原归档回执](reports/CPU_REPLAY.json)
- [内选复核](src/check_selection.py)从 C0 及选定线形按顺序重放三组预检输出，核对 1,144 行内选和 264 行标定记录。配置和实现的破平顺序不同，16 组胜出记录和 4 次分支比较结果一致。按冻结动作核对，不重新搜索。[回执](validation/selection.json)
- [重新检峰](src/rescore_public.py)验证[八个封存文件的 SHA-256](configs/SEALS.json)和历史原谱，在临时目录以内部实测连续段重建峰匹配、配对、形态、置换、判定和四张主表，共比对 22 张表。历史方法比较、预检、计时和原版外部结果沿用已有记录。[回执及各表行数](validation/from_spectra.json)

### 3　选中权重与直接 IR 置换 / Optional CPU inference

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -B evidence/physroute-psg-20261214/src/replay_weights.py
```

[权重重放](src/replay_weights.py)以 `weights_only=True` 载入三份入选检查点及三份重拟权重。内选核对原 GPU 输出，浮点差异及跨门限次数单列，实际决策保留原 GPU 记录。正式重放覆盖启用的 PSG 折 2、3 及 MLP 折 2，共 1,200 条普通前向和 2,400 条跨物种直接 IR 置换前向。两种预算共核对 7,200 条输出，均与封存逐点相同。回退折无需运行新增网络。[权重](checkpoints/) · [实测误差](validation/weights_cpu.json)

### 4　重绘 / Optional figures

```bash
python -m pip install matplotlib==3.8.4
python -B evidence/physroute-psg-20261214/src/plots.py
```

[绘图脚本](src/plots.py)写入仓库根目录的 `replayed_psg/figures/`。本次环境中四张 PNG 的 RGB 像素和八份图源 CSV 均与原归档一致。跨平台字体可能改变排版，数值请核对图源。[重绘回执](validation/figures.json)

## 文件归属和限制 / Scope

- [当前清单](artifact_manifest.csv)记载除清单本身外的路径、字节数、SHA-256 和来源。[继承清单](inherited_inputs.csv)以仓库根目录为起点。依赖[早期 RPA 快照](../rpa-former-20261212/)的分折、派生数据与几何代码，[原版 PhysRoute](../physroute-former-20261213/)的路由缓存和交叉回放，以及[七动作快照](../physroute-dapom-20261214/)的对照、计时及历史回顾。
- 正式前向读取 IR 与掩码、冻结谱、训练折供体和观测特征。标本与物种字段只用于索引和隔离核对。查询 Raman 与实测掩码供评分使用。`sealed/pub{fold}_{point}.npz` 中 0 对应 fp130，1 对应 fp100。回退折中的占位零值不代表网络推理分数。
- `cache/precheck*_anchor.npz` 保留行索引、工况和 C0。`val*_m1.npz` 保留入选案例的锚谱、索引和峰族成员。`pub*_context.npz` 保留原峰上下文和峰高约束。`donors*.npz` 按折内供体索引去重。`peak_actions.csv.gz` 解压后与原始 229,584 行动作表逐字节一致，可用 `pandas.read_csv` 直接读取。
- 本目录提供已完成研究的核对路径。原始训练库、历史底座、未入选权重及完整优化状态留在原归档。训练相关源文件供核对实现，公开依赖仅覆盖上述复算命令。用同一开发集反复比较，单种子结果和描述性区间不能替代新物种独立确认。[数据归属与队列](../../docs/data-and-evidence.md)

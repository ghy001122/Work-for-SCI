# Table 4 · 外部验证源表与 CPU 复算

2026-12-11，运行 `physpec-final-11-table4`。这里保存这次外部验证的登记依据、逐标本预测、逐观测评分、物种配对差和全部三张汇总表。结果对应同一 RRUFF 档案中训练未见的矿物种。[研究判断](../../reports/table4-external.md) · [数据与证据](../../docs/data-and-evidence.md) · [开发快照](../physpec-bridge-20261209/README.md)

## 先读哪张表

| 问题 | 文件及行数 | 读取方法 |
|---|---|---|
| 每个模型的绝对表现如何 | [Table 4A](tables/Table4A.csv) · 240 行 | 按 `role`、`point`、`readout`、`quality_scope` 和 `wavelength_scope` 定位。主结果选 `locked_simple / fp130 / direct / all / union`。 |
| S4_B10 是否优于两个 SpectroGen 参照 | [4A 配对表](tables/Table4A_paired.csv) · 16 行 | 选 `family=primary` 的两行。差值为候选减对照。其余 14 行为预登记的次要对比。 |
| 近红外校正能否改善相对峰高 | [Table 4B](tables/Table4B.csv) · 120 行 | 选 `role=locked_simple`、`point=fp130` 和 `endpoint=height_error`，分别看 780、785 nm。差值为校正减直接。 |
| 区间由哪些种贡献 | [逐物种配对值](external/paired_species.csv) | 对应每项对比的左右臂及种内差。只保留两臂同一观测可评的物种。 |
| 能否追溯到每条观测 | [逐观测读出](external/external_specimens.csv) · 21,820 行 | 键为观测 ID、角色、工作点和读出。空缺项的分母、原因及部署例外另见[不可评分记录](external/unavailable_endpoints.csv)、[原因汇总](external/unavailable_summary.csv)和[部署失败](external/deployment_failures.csv)。 |

`registered_*`、`covered_*`、`scored_*` 分别为注册、有预测、实际可评分分母。配对表使用双方交集，其中 `spectrum_scorable_*` 是通过整谱评分条件的数量。峰高误差另要求至少两个共同匹配真峰。4A 中形态指标与召回按各自的 `valid_*` 计数。NA 表示该指标或区间不可定义。缺少独立检索库及外部困难峰定义，Top-1 和 hard341 记 NA。读取 CSV 时将 `observation_id` 当作字符串，以保留前导零。

## 方法一　从公开评分记录复算

在仓库根目录运行。使用 CPU，实测环境为 Python 3.12.4、NumPy 1.26.4、pandas 2.2.2、SciPy 1.13.1。

```bash
python -m pip install -r requirements-replay.txt
python -B tools/replay_table4.py --out replayed_table4
```

程序从 830 件初筛表核对入组集合和历史审计的 A 档结果，检查观察身份、20 份预测和缺失情况。随后从逐观测读出重新汇总检峰、误差、召回、形态与配对区间。输出目录包含三张重算数值表和 `VERIFIED.json`。程序逐键比对全部数值及缺失位置，表格绝对容差 2×10⁻¹¹。[公开记录复算回执](verification/observation_ledger.json) · [CPU 实现](../../tools/replay_table4.py)

## 方法二　从获准的原始 Raman 成员重算

若本地有与[成员清单](external/target_manifest.csv)同版本的 RRUFF `excellent_unoriented.zip` 和 `fair_unoriented.zip`，把两个 ZIP 放在同一目录。将下例的 `/path/to/rruff` 换成该目录。

```bash
python -B tools/replay_table4.py --archives /path/to/rruff --out replayed_table4_raw
```

程序逐条核对 736 个成员的 SHA-256。实测目标投影到 180–1428 cm⁻¹ 的 625 点网格，在连续支持段内插值，在有效域逐谱 min–max。由预测和实测谱重新检测、匹配和评分，核对逐观测读出后重建相同三表。两种复算都使用原评分事件所确定的名册。原始 RRUFF 谱、历史 IR 数值及训练权重保存在研究归档。完整归档的核验还覆盖历史 IR 数值和目标数组。[原始成员重放回执](verification/original_members.json) · [完整归档独立复算](verification/archive_replay.json) · [RRUFF 项目](https://www.rruff.net/about/)

## 预测、协议与来源

- **来源筛选**　[初筛](screening.csv)摘录标本 ID、规范物种、登记状态与原因码。字段 `admission_review` 是协议中待核状态的来源。按[协议摘录](protocol.json)的五项原因集合精确匹配，得到[394 件 IR](external_ir_roster.csv)及[736 条同标本未取向观测](external_observations_metadata.csv)。其中 600 条为 excellent，136 条为 fair。处理状态和质量为不同字段。
- **历史输入**　[历史对应关系](historical_ir_roster.csv)、[160 对审计](historical_ir_audit.csv)、[分布摘要](historical_ir_summary.json)、[原始数据复算](historical_ir_replay.json)、[外部 IR 特征提取](external/ir_preprocessing.csv)记录冻结输入的适用范围。
- **预测身份**　[封存时的原始回执](predictions/PARTIAL_SEALS.json)记录读取实测目标之前的部分覆盖状态。[逐件覆盖](prediction_coverage_392.csv)、[唯一揭盲事件](external/UNBLIND_EVENT.json)与[评分后状态](external/registration_status.json)记录后续阶段。完整协议与签认原件的哈希由事件绑定，公开的协议文件摘录科研条款。事件中的文件路径对应原运行环境。
- **可复原的发布谱**　`predictions/<role>/<point>.npz` 包含原始 `sample_id`、`species`、`raman_axis`、`pred`。两个校正数组按冻结公式从直接谱重建。20 个文件在本次验证环境中重建后均逐字节命中原封存哈希。附加 `--strict-npz` 可强制检查此项，跨平台 ZIP 压缩实现可能影响容器字节。默认两种模式均检查公开文件哈希并报告原容器命中数。[文件与原封存对应关系](predictions/index.json)
- **统计**　同种同波长先合并 TP、FP、FN，再平均种内可用波长，最后对物种等权。重抽样以规范物种排序，用 NumPy `default_rng(2026)` 生成 10,000 次成组配对百分位区间。相对峰高误差的有效性按观测判定。无物种记 NA，单物种只报个体值。SI 峰宽直方图按[内部参照](external/si_development_widths.csv)的十分位数划箱，单列无峰箱，报告以 2 为底的 Jensen–Shannon 散度。[评分细节](../../docs/study-protocol.md)
- **图与数据**　[配对效应图](paired_effects.png)直接使用 4A 配对表的两个主行和 4B 的两个 S4_B10 主工作点峰高行。可用 Matplotlib 3.8 运行 `python tools/plot_table4.py` 在当前目录重绘。仓库源表使用原发布精度，图文仅作显示舍入。

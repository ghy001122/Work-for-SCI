# PhysRoute-Former · 七动作扩展的复核入口

[中文研究报告](../../reports/physroute-dapom.md) · [English overview](../../README.en.md) · [实际协议](PROTOCOL.md) · [数值索引](FINAL_PAPER_NUMBERS.md) · [结论边界](LIMITATIONS.md) · [公开范围](PUBLICATION_SCOPE.json) · [SHA-256 清单](artifact_manifest.csv)

**Frozen decision · 2026-12-14.** Retain the original three-expert PhysRoute. The extension includes two fallback folds. It lost 0.00713 in degraded peak F1, with 7 fewer true peaks and 19 more false peaks. The extended network did not release a relative-intensity edit. External rows describe the original model retrospectively.

本目录对应 `PhysRoute-Former-DAPOM-Final`。文件按角色组织，易混淆的三个标签为 `PhysRoute`（保留的原版）、`Graph`（两折原版加两折新图策略）和 `Rule*`（四折加强规则）。旧 Rule 和旧 MatchedMLP 同样保留。首次独立外部比较见[早期 Table 4](../../reports/table4-external.md)。

## 从仓库根目录复算 / Reproduction

参考环境为 Python 3.12.4，启用断言。以下四种检查均无需训练、GPU 或网络服务。若只下载这个目录，可运行前两种和绘图。重新检峰还需要相邻的 [RPA 快照](../rpa-former-20261212/)，权重重放另需[原三专家快照](../physroute-former-20261213/)。普通克隆已包含依赖。先在新环境安装依赖，复算时无需访问原始 ZIP。

### 1　标准库独立汇总 / Independent count audit

```bash
python -I -B evidence/physroute-dapom-20261214/check_core.py
```

[check_core.py](check_core.py) 只读 CSV，不导入项目的训练与评分代码。复算 12 个角色在两个工作点下的正常和退化指标，按物种配对计算重点差值，检查实际动作和原版路由增失。另从原版逐观测表，复算两外部队列中 PhysRoute、旧 Rule、固定 R1 的三波长与并集结果。无参考峰的组在召回计算中跳过。输出末尾应为 `"checks": "passed"`。[实测回执](validation/core.json)

### 2　冻结判定 / Seals, locks and bootstrap

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-dapom-20261214/src/replay.py
```

[原复算程序](src/replay.py) 从归档的峰身份、计数、内选解和预测谱起算。检查逐折准入、240 行训练侧检查点与阈值比较、8 份 SHA-256 封存、11/11 双向标定、动作选择、四步重放、物种配对区间与版本裁决。复核 55,952 条峰身份、386 行性能、1,440 行配对以及历史回顾的共同和修复队列。输出 `verified=true`、`decision=PhysRoute`，A/B/S 均为 false。[运行时回执](reports/CPU_REPLAY.json) · [公开副本回执](validation/count_replay.json) · [英文说明](reports/REPLAY.md)

### 3　重新检峰 / Re-score the sealed curves

```bash
python -B evidence/physroute-dapom-20261214/src/rescore_public.py
```

[重新评分入口](src/rescore_public.py) 先核对封存，再调用既有内部目标、有效掩码和检索库，从 625 点输出重新检峰。重算新策略、简单规则、置换和四步分解，生成 32 张 CSV，按表头、行序、数值及缺失值对照，容差 atol=1e−12、rtol=1e−10。程序使用当前工作目录下的临时子目录，退出时清理。训练日志和内选明细为输入，旧对照与外部表使用原存档。**该命令没有重读外部真值。** 原版外部目标级复核另见[原版评分入口](../physroute-former-20261213/README.md)。[32 张表及行数](validation/from_spectra.json)

### 4　CPU 权重重放 / Rebuild actions and run both refitted models

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -B evidence/physroute-dapom-20261214/src/replay_weights.py
```

[权重入口](src/replay_weights.py) 以 `weights_only=True` 在 CPU 载入四个重拟检查点。使用原三专家的归档分量和已存的异种供体投票，重新生成 G7/H7、65 维响应、规则与模型输入。重放两个启用折 × 两工作点 × 每折 200 视图 × 图模型和 MLP 共 1,600 次常规决策，以及 4,800 次图模型置换决策。另在 800 个回退视图中比对归档选择。分数容差 atol=rtol=1e−5，动作和发布谱要求一致。实测最大得分误差 0。[权重回执](validation/weights_cpu.json) · [导出前后张量核验](validation/checkpoints.json)

候选来自前轮派生文件。投票汇总已固定，未从原始档案重建供体搜索。检查点保留推理需要的参数、训练侧标准化量和签名，省略优化器、调度器、随机状态与路径日志。这里的训练代码是实验实现记录。完整新训练、断点恢复与旧背景重训不在公开复算范围。

### 5　重绘 / Regenerate figures

```bash
python -m pip install matplotlib==3.8.4
python -B evidence/physroute-dapom-20261214/src/plots.py
```

输出写入 `replayed_dapom/figures/`。本机检查了四张 PNG 的全部像素和 12 份图源 CSV。SVG 的导出时间、字体渲染等可能随平台变化。[重绘回执](validation/figures.json) · [图注](figures/CAPTIONS.md) · [图源](figures/source_data/)

## 四表四图与查数键

| 研究问题 | 主表与图 | 筛选方法和明细 |
|---|---|---|
| 正常 IR 下性能和成本 | [表 1](tables/Table1_clean.csv) · [图 1](figures/Fig1.png) | `point=fp130`、`condition=clean`。缺失时延表示未实测。[参数与计时](tables/cost.csv) |
| 缺带、噪声、强规则与 MLP | [表 2](tables/Table2_robustness.csv) · [图 2](figures/Fig2.png) | `panel=performance`、`condition=degraded_mean`。总计用四工况之和，均值行的 TP/FP 为单工况平均。[配对](tables/official_paired.csv)中 `subset=policy` 表示四折，`joint_enabled` 只含启用的两折。 |
| 从可达性到发布 | [表 3](tables/Table3_mechanisms.csv) · [图 3](figures/Fig3.png) | `panel=intervention`、`menu_gate`、`fourstep`、`opportunity` 区分交叉回放、内选、四步和机会。`version` 标识源版本。[分解报告](reports/FOURSTEP.md) · [候选分析](reports/INNER_MECHANISMS.md) |
| 历史外部迁移、覆盖与风险 | [表 4](tables/Table4_transfer.csv) · [图 4](figures/Fig4.png) | 仅原版。`panel=performance`、`wavelength=0` 为并集。`panel=risk` 另计保留子集。[305 种](tables/SI_transfer305.csv) · [逐观测](tables/legacy/external_observations.csv) |

- [逐件记录](tables/official_samples.csv) 以 `point/model/condition/sample_id` 唯一关联。`changed_spectrum` 相对 Graph 计算，用 Rule* 行且 `graph_enabled=True` 才是新图头相对加强规则的实际变化。`edited` 则相对 D。[匹配明细](tables/official_peak_identity.csv) · [逐种结果](tables/official_species.csv) · [逐折结果](tables/official_folds.csv)
- [四步逐视图](tables/fourstep_views.csv) 与[动作记录](tables/fourstep_actions.csv) 区分未调制、标量、相对调制。`raw_opportunity` 为全折 H7 探测，`opportunity` 只算实际允许的候选。无相对发布时[示例表](tables/fourstep_examples.csv)仅表头，形态差无分母。
- [封存记录](configs/SEALS.json)中的 `f{fold}_p{130|100}.npz` 以 `i,c` 标识标本和工况，`c=0…4` 依次为正常、Mask10、Mask25、SNR20、SNR10。`Rule_y` 对应本轮 Rule*。原版旧 Rule 在 [legacy](tables/legacy/) 中。`fs_y1…fs_y4` 对应四步。配置、投票、分数文件名中工作点编号 0/1 对应 fp130/fp100。
- [文件清单](artifact_manifest.csv)按本目录相对路径列出字节、哈希和来源。旧表的副本与前轮公开版字节一致。[依赖路径](inherited_inputs.csv)标出两个相邻版本的复用文件。[推理与成本边界](reports/COST.md) · [复核范围](PUBLICATION_SCOPE.json)

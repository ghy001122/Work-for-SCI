# PhysRoute-Former 公开证据与 CPU 复算

[中文研究报告](../../reports/physroute-former.md) · [英文摘要和数字出处](reports/FINAL_PAPER_NUMBERS.md) · [执行口径与方法](PROTOCOL.md) · [试验与选型](reports/MODEL_SELECTION.md) · [机制分析](reports/MECHANISM_REPORT.md) · [发布范围](PUBLICATION_SCOPE.json) · [逐文件清单](artifact_manifest.csv)

**从仓库根目录执行，勿开 `-O`。** 固定复算参考环境为 Python 3.12.4；不需要 GPU、网络调用、原始 ZIP 或模型训练。除第一种轻量复算外，请保留相邻的 [RPA 证据目录](../rpa-former-20261212/)。解压完整仓库或普通 Git 克隆均可。数值容差和计算层级如下。

### 1. 快速独立汇总（仅 Python 标准库）

```bash
python -I -B evidence/physroute-former-20261213/check_core.py
```

[check_core.py](check_core.py) 不导入训练或原评分代码，从逐件及逐观测的 TP、FP、FN 和掩码 RMSE 起算，分别汇总 8 个角色的正常、四退化、303 种与 305 种结果，核对 4 张主表及敏感性表。另算配对差与胜平负、Mask25 四格、实际改谱、外部规则持平及风险阈值子集。仅此路径可以只下载本脚本和同目录下的 [tables/](tables/)。运行结果末尾应为 `"checks": "passed"`。[实测回执](validation/core.json)

复核锚点：fp130 四退化宏峰 F1 为 **0.15175**，相对锁定规则 **+0.01251**（10/76/2），改谱 123/640；Mask25 四格 TP 为 **9/9/21/67**。外部 303 种并集 F1 **0.11227**，逐种与规则全平。轻量汇总不重新检峰，区间请走下一条。

### 2. 从 625 点发布谱和归档目标重新计峰

```bash
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-former-20261213/src/verify.py --offline-targets
```

[评分入口](src/verify.py) 从内部三候选、规则、神经分数、发布门限和归档对照重建发布谱；核验外部封存哈希，再使用**早已揭盲的归档目标**及实测掩码评分。输出置于工作目录下的临时文件夹，结束后自动清理。将临时重建的 35 个 CSV 和仓库源表按行列比较，绝对容差 1e−8、相对容差 1e−7，失败时返回非零退出码。去掉 `--offline-targets` 可直接沿用外部逐观测得分，此时独立重算其余 34 张表。GPU 耗时来自原始计时 JSON 的重新汇总。[公开副本复算回执](validation/public_replay.json)

### 3. 从本轮重拟权重验证整谱选择（可选）

在上述环境中另装 CPU PyTorch，验证版本为 2.5.1+cpu。使用模型参数、各折训练侧标准化量、候选与输入通道，重新计算规则、神经和匹配 MLP 的前向得分，按相反半折的标定门限作决策。代码只把观测特征与候选状态送入网络，Raman 真值不参与选择。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -B evidence/physroute-former-20261213/src/replay_weights.py
```

[权重重放](src/replay_weights.py) 使用 `weights_only=True`。10 份重拟检查点，2 个工作点 × 2 个角色 ×（800 个内部视图 + 394 件外部）= **4,776 次**硬选择；决策须逐条完全一致，得分容差 atol=rtol=1e−5。核对的是已有物理候选上路由器的前向，未从原始 IR 重做历史 B、供体库或训练。[各折切换次数和数值误差](validation/weights_cpu.json)

### 4. 重绘与来源

```bash
python -m pip install matplotlib==3.8.4
python -B evidence/physroute-former-20261213/src/figures.py
```

输出在 `replayed_physroute/figures/`，参考图保存在 [figures/](figures/)。图 1 使用手工排版的[模块坐标](figures/source_data/Fig1_blocks.csv)；图 2–4 从源表、发布预测和相同示例规则重绘。[原图源](figures/source_data/) · [重绘脚本](src/figures.py)

| 要复核的内容 | 主要输入与输出 |
|---|---|
| 预测与工作点 | [发布谱与标定面板](cache/)：pub{fold}_{point}，pubcal{fold}_{point}_{scored_half}，pubext{point}；0=fp130，1=fp100。ys 的专家顺序为 D/R1/R2。i 是内部名册下标，c=0…4 依次为正常、Mask10、Mask25、SNR20、SNR10。外部以 ids 关联。 |
| 正常和退化 | [表 1](tables/Table1_clean.csv) · [表 2](tables/Table2_robustness.csv) · [逐件](tables/internal_samples.csv) · [逐种](tables/internal_species.csv) · [配对差](tables/paired.csv) |
| 检索、幅度与选择 | [表 3](tables/Table3_mechanisms.csv) 的 panel 区分交叉、路由、代价等；[四格逐件](tables/mechanism_cross_replay.csv) · [候选](tables/candidate_ledger.csv) · [逐峰](tables/truth_reachability.csv) · [路由](tables/route_decisions.csv) |
| 跨波长、风险与覆盖 | [表 4](tables/Table4_transfer.csv) 的 performance、paired、risk 分栏；wavelength=0 为并集。[逐观测](tables/external_observations.csv) · [逐种](tables/external_species.csv) · [风险阈值](tables/risk_inputs.csv) · [修复队列](tables/SI_transfer305.csv) |
| 训练与复核边界 | [配置与锁](configs/) · [本轮权重](checkpoints/) · [实际批次和轨迹](reports/) · [日志与退出码](logs/) · [继承输入清单](inherited_inputs.csv) |

可复算的起点包括冻结背景输出、物理候选和派生评分输入。完整历史 B 权重、原始数据包、远端调度、临时拟合缓存和私人任务材料不在这次发布范围。训练、原生计时和部署源码用于查阅实际实现，不能把它们当作无需历史依赖的一键训练入口。原运行目录名映射为相邻的公开证据目录，外部关联入口要求已有回顾记录，绘图改为写到单独输出目录。

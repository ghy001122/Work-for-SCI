# PhysRoute-Former · 从红外谱预测未见矿物种的 Raman 谱

[English overview](README.en.md) · [最新研究报告与四表四图](reports/physroute-dapom.md) · [各轮进展](docs/progress.md) · [数据来源](docs/data-and-evidence.md) · [CPU 复算](evidence/physroute-dapom-20261214/README.md)

给定一件矿物的实测红外谱（IR），能找回同一标本的哪些 Raman 峰？如果 IR 缺失一段或混入噪声，哪些峰还找得到，代价是多少假峰？本项目从 [SpectroGen 复现](reports/spectrogen-v32.md)出发，用按物种隔离的实测数据检验这些问题。预测目标是**相对强度谱**，模型可使用查询 IR、有效掩码、坐标和相应训练库，不能用查询 Raman 或矿物名称选谱。

**截至 2026 年 12 月 14 日，保留原版三专家 PhysRoute-Former，结束模型扩展，转入论文撰写。** 原版在四种退化下优于旧路由规则，但低于固定稳健专家 R2 和本轮加强规则。允许修改相对峰强的七动作扩展未通过晋级条件。本轮未做新模型的全量部署或外部评价。[裁决记录](evidence/physroute-dapom-20261214/configs/verdict.json)

## 三个主要发现

1. **供体选择与幅度估计要一起看。** 在低波数端遮挡 25% 的同一批 160 件标本上，以修复幅度外推的 R0a 为起点，原先命中 9 个真峰。只换幅度仍命中 **9** 个，只换检索为 **21** 个，两者都换为 **67** 个。联合更换也让假峰从 70 增至 144。[同件交叉回放](evidence/physroute-dapom-20261214/tables/legacy/cross_scores.csv)
2. **神经路由的收益取决于对照。** 原版从三条物理候选中选一条完整谱。相对旧规则，四退化下改变了 123/640 个输出，新增 29、丢失 11 个真峰，同时多报 33 个假峰。宏峰 F1 差为 **+0.01251**，物种配对描述性 95% 区间 [0.00329, 0.02396]。88 种中 10 种改善、76 种持平、2 种下降，主要收益来自轻度缺带。[逐件决策](evidence/physroute-dapom-20261214/tables/legacy/route_decisions.csv) · [配对区间](evidence/physroute-dapom-20261214/tables/legacy/paired.csv)
3. **候选有变化，最终输出未必采用。** 主工作点下，若四折都开放相对调制，90/640 个退化视图可得到原三条谱任意调阈都无法复现的峰集。实际启用策略中有 21 个这样的机会，最终采用 0 个。新策略相对原版少命中 7 个真峰、多报 19 个假峰。[四步分解](evidence/physroute-dapom-20261214/reports/FOURSTEP.md) · [折内选择与回退](evidence/physroute-dapom-20261214/PROTOCOL.md)

## 同一开发队列上的取舍

88 种、160 件，按物种隔离四折，Seed 2026，主工作点 `fp130`。每件有正常、遮挡 10% 和 25%、信噪比 20 和 10 dB 五种视图。第一列 F1 来自正常 IR，其余指标均为**四种退化等权均值**。FP/谱是物种等权的实测假峰数。反复使用的开发队列仅支持开发期比较。

| 方法 | 正常 F1 ↑ | 退化 F1 ↑ | RMSE ↓ | 召回 ↑ | FP/谱 ↓ |
|---|---:|---:|---:|---:|---:|
| D · 单供体配准 | 0.21679 | 0.09140 | 0.14505 | 0.08747 | 1.550 |
| R1 · 共同有效域检索 | 0.21939 | 0.15397 | 0.12861 | 0.11929 | 1.073 |
| R2 · 稳健检索 | 0.19779 | 0.15832 | 0.12865 | 0.12476 | 1.074 |
| Rule · 原版规则 | 0.21579 | 0.13924 | 0.12894 | 0.10742 | 0.915 |
| **PhysRoute · 保留版本** | **0.21397** | **0.15175** | **0.12868** | **0.11822** | **0.969** |
| Rule* · 加强规则 | 0.22051 | 0.15330 | 0.12853 | 0.11867 | 1.133 |
| MLP · 本轮匹配对照，含回退 | 0.21173 | 0.14575 | 0.12893 | 0.11386 | 0.965 |
| Graph · 七动作扩展，含回退 | 0.21173 | 0.14462 | 0.12892 | 0.11290 | 0.980 |

[正常源表](evidence/physroute-dapom-20261214/tables/Table1_clean.csv) · [退化与逐折源表](evidence/physroute-dapom-20261214/tables/Table2_robustness.csv) · [扩展减各参照](evidence/physroute-dapom-20261214/tables/official_paired.csv) · [各角色定义及全部简单规则](reports/physroute-dapom.md)

![保留的三专家合成与整谱选择路径，虚线标示本轮检验的扩展](evidence/physroute-dapom-20261214/figures/Fig1.png)

## 外部证据分两次读

| 研究问题 | 共同队列结果 | 支持范围 |
|---|---|---|
| [首次外部验证](reports/table4-external.md) | 预先指定的 S4_B10 并集 F1 为 0.10935，相对复现的 B、B_G 分别高 0.05248、0.06856。两项 97.5% 配对区间下限均为正。 | 同一 RRUFF 档案的 303 个未见种、392 件、734 条观测。峰 F1 获支持，整谱 RMSE 未同时改善。 |
| [原版 PhysRoute 回顾](evidence/physroute-dapom-20261214/tables/Table4_transfer.csv) | 同一共同队列并集 F1 为 0.11227，RMSE 0.14516，FP/谱 1.499。原版与旧规则同谱。 | 目标已揭盲。修复两件降序坐标后的 [305 种敏感性分析](evidence/physroute-dapom-20261214/tables/SI_transfer305.csv) 为 0.11473。七动作扩展没有外部成绩。 |

## 从哪里开始

| 我想了解 | 建议入口 |
|---|---|
| 数据从何而来，何谓“未见种” | [224 件／126 种的配对与分折](docs/data-and-evidence.md) · [评价协议与统计单位](docs/study-protocol.md) |
| 研究如何从基线走到当前方法 | [背景与方法](docs/background-and-methods.md) · [分阶段结果](docs/progress.md) · [历史首页与原复算命令](HISTORY.md) |
| 物理限制、神经网络和强规则分别起什么作用 | [原版三专家实验](reports/physroute-former.md) · [七动作检验、负结果和代价](reports/physroute-dapom.md) |
| 复核数字、模型选择与结果图 | [本轮证据说明](evidence/physroute-dapom-20261214/README.md) · [原版权重与回顾复算](evidence/physroute-former-20261213/README.md) · [发布范围](evidence/physroute-dapom-20261214/PUBLICATION_SCOPE.json) |

从仓库根目录运行下列命令。第一条仅用 Python 标准库，从逐件计数独立汇总核心结果。后两项检查封存与配对区间，并从内部封存谱重新检峰。权重重放与重绘另见[复算说明](evidence/physroute-dapom-20261214/README.md)。

```bash
python -I -B evidence/physroute-dapom-20261214/check_core.py
python -m pip install -r requirements-replay.txt
python -B evidence/physroute-dapom-20261214/src/replay.py
python -B evidence/physroute-dapom-20261214/src/rescore_public.py
```

仓库提供按阶段固定的研究证据、分析代码和派生输入。完整仪器档案、旧基线训练权重和全套训练环境留在原工作区。数据与代码来源见[归属说明](docs/data-and-evidence.md)。

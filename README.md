# 从红外谱预测未见矿物种的 Raman 谱

[English overview](README.en.md) · [最新实验与失败分析](reports/spectroflow-id.md) · [研究沿革](docs/progress.md) · [58 张结果表](evidence/spectroflow-id-20261221/tables/README.md) · [离线复算](evidence/spectroflow-id-20261221/README.md)

**只拿到一件矿物的红外谱，能找回它的哪些 Raman 峰？** 我们把整个矿物种留到测试时才交给模型，预测同一标本的相对强度谱。IR 和 Raman 对振动的可见性不同。模型既可能漏掉鉴别用的弱峰，也可能生成看似合理的假峰。因此，我们既统计真峰和假峰，也追踪不同输入下反复命中的是否总是同一批峰。

## 最新结果 · 2026 年 12 月 21 日

**SpectroFlow-ID+ 控制住了误报，却少找回了 24 个不同的真实峰。** 对 160 件标本各模拟四种输入退化后，ID+ 相对起始谱 S 少报 136 个假峰，也少了 49 次真实匹配。原来能检出的 157 个独立峰中，130 个保留，27 个丢失，另有 3 个新峰。逐动作核对显示，损失主要发生在弱峰衰减这一步。

| 同一套开发数据 | 正常峰 F1 | 四退化峰 F1 | 真命中 / 假峰 | 独立峰 / 重复命中 | 三项误报预算 |
|---|---:|---:|---:|---:|:---:|
| 本地重建的 SpectroGen B_G | 0.0469 | 0.0397 | 79 / 474 | 53 / 26 | 通过 |
| 平滑起始谱 S | 0.2302 | 0.1543 | 291 / 569 | 157 / 134 | 未全过 |
| 稳健专家 R2 | 0.2029 | 0.1579 | 299 / 603 | 145 / 154 | 未全过 |
| 上轮神经峰编辑 Δ | 0.2040 | 0.1577 | 293 / 535 | 142 / 151 | 通过 |
| 与 ID+ 共享候选的线性选择器 | 0.2206 | 0.1464 | 244 / 426 | 129 / 115 | 通过 |
| **SpectroFlow-ID+** | **0.2206** | **0.1443** | **242 / 433** | **133 / 109** | **通过** |

F1 按物种等权，计数列仅指四退化。每个标本的同一参考峰命中四次，计作一个独立峰和三次重复命中。S、R2、Δ 和 ID+ 可检索训练库，B_G 的信息条件不同。判断新增网络有没有贡献，重点看 S 和共享候选的线性选择器。[完整对照](evidence/spectroflow-id-20261221/tables/T1.csv) · [峰身份](evidence/spectroflow-id-20261221/tables/T3.csv) · [配对区间](evidence/spectroflow-id-20261221/tables/TS2.csv)

四折各五轮已结束。ID+ 通过 13/46 项主判、6/7 项严格附加比较、0/8 项冲刺和 0/4 项新增挑战，两个等级均未通过。项目保留此前冻结的 [PhysRoute-Former](reports/physroute-former.md)。本轮完成了英文研究稿，尚未投稿。公开版提供研究报告、算法、表图和评分证据。[全部判定](evidence/spectroflow-id-20261221/replay/all_gates.csv)

## 从一条输入到一个结论

1. **先按标本配对。** 用 RRUFF 标本号对齐 [SpectroGen 补充数据](https://doi.org/10.1016/j.matt.2025.102434)中的实测 IR 和 Raman。两份清单排列不同。配对能追溯到同一标本，不能确定光斑完全重合。[数据来源与筛选](docs/data-and-evidence.md)
2. **整种留出。** 开发队列有 88 种、160 件。每折留出 22 种，其余 66 种内轮换 44 种拟合、22 种验证。同一物种的不同标本和全部退化视图始终在一起。[评估协议](docs/study-protocol.md)
3. **先生成起始谱，再决定要不要改。** 从训练库检索红外形状相近的供体，用配准和强度约束得到 S。网络读取查询 IR 和可见区间，比较保留、整谱替换、弱峰衰减及三条单峰添加方案。每次只输出一条谱。[模型与物理约束](docs/background-and-methods.md)
4. **锁定后重新找峰。** 对发出的光谱重新检峰，在 ±8 cm⁻¹ 内一对一匹配。按标本与参考波数跨工况去重，追踪峰从候选、入选到最终命中的每一步。单独评估噪声、缺带、跨激发波长和模拟补测。[逐步分析](reports/spectroflow-id.md)

![四折物种隔离、候选谱编辑和完整 IR 补测模拟流程](evidence/spectroflow-id-20261221/figures/F1.svg)

图中 A 展示一次内层轮换，B 对照 Δ 与 ID+ 的动作，C 展示冻结生成器之后的补测模拟。预测时不使用查询 Raman、物种标签、真实退化类别或其他视图的答案。[图源](evidence/spectroflow-id-20261221/figures/F1.csv)

## 哪些结论经得起比较

- **强噪声下有局部收益。** Δ 在 SNR10 下相对 S 的 F1 增加 0.04292，物种配对 95% 区间为 [0.01541, 0.07237]。24 次新增匹配中有 19 次对应 S 在另一视图已找回的峰。四退化合计净增 2 次匹配，独立峰却少 15 个。[逐工况得失](evidence/spectroflow-id-20261221/tables/TS10.csv)
- **候选质量和实际选择可以分别检验。** Δ 的混合排序在相同候选表上提高了 AUC，首位安全率却降低。ID+ 扩大候选池后，仍有 171 个不同的真峰存在安全添加机会，最终没有一次安全添加兑现。[排序](evidence/spectroflow-id-20261221/scores/history_common_ranking.csv) · [候选去向](evidence/spectroflow-id-20261221/tables/TS14.csv)
- **外推证据有明确边界。** 88 种已多轮用于开发。303 种和 305 种是同一档案中相互重叠、此前已揭盲的回顾队列，ID+ 两组均比 S 少 61 次命中。此前另登记的 8 种 9 件仅评价过 Δ。本轮没有新的独立盲验。[历次外部评价](docs/progress.md) · [当前外部结果](evidence/spectroflow-id-20261221/tables/T4.csv)

## 如何复核

已有仓库副本时，在根目录用 Python 3.10 或以上版本执行以下命令。只需 CPU、NumPy 和 pandas。

```bash
python -m pip install -r evidence/spectroflow-id-20261221/requirements.txt
python -B evidence/spectroflow-id-20261221/verify.py
```

复算从六张压缩账本读取计数，并用上一版冻结 Δ 的独立记录核对共同对照。程序检查 55 个数值、65 条判定、四折选型、峰身份和实际动作。通过复算表示记录一致。原始数据重处理、网络重训及逐谱复检所需的全部资产未随本次更新发布。[轻量下载与复算说明](evidence/spectroflow-id-20261221/README.md) · [文件摘要](evidence/spectroflow-id-20261221/manifest.csv)

## 项目是怎样走到这一步的

| 研究问题 | 代表工作 |
|---|---|
| 实测配对和物种隔离下，原有方法能恢复多少峰？ | [SpectroGen 复现](reports/spectrogen-v32.md) · [SpecBridge-X](reports/specbridgex-sprint1.md) · [V2](reports/specbridge-v2.md) |
| 训练库检索与配准能带来什么？ | [PhySpec-Bridge](reports/physpec-bridge.md) · [首次外部验证](reports/table4-external.md) · [LogPhyMoE](reports/logphymoe-sprint.md) |
| 网络能否选好一条完整光谱？ | [RPA-Former](reports/rpa-former.md) · [PhysRoute-Former](reports/physroute-former.md) · [七动作](reports/physroute-dapom.md) |
| 只改少量峰能否保护已有命中？ | [PSG](reports/physroute-psg.md) · [PhyEx v2](reports/phyex-former-v2.md) · [SpectroFlow](reports/spectroflow.md) · [Repair](reports/spectroflow-repair.md) |
| 候选排序、首选和实际峰恢复之间发生了什么？ | [Ω 与 Δ](reports/spectroflow-omega-delta.md) · [ID+](reports/spectroflow-id.md) · [历次证据索引](docs/progress.md) |

[前版仓库快照和当时的英文稿](https://github.com/ghy001122/Work-for-SCI/tree/abdaf1400abf6fcad22f5a0b6ee2b8534e559a3f)保留原始口径。不同轮次的上游标定、预算、数据接触历史和工作点可能不同，跨轮比较请优先使用同表内复算的数据。

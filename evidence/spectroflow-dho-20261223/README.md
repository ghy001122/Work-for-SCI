# SpectroFlow-DHO · 汇总数据与核验

[项目首页](../../README.md) · [English overview](../../README.en.md) · [完整研究报告](../../reports/spectroflow-dho.md) · [研究沿革](../../docs/progress.md) · [协议](../../docs/study-protocol.md)

**四退化物种宏 F1 为 0.170963，冻结 L 为 0.184614。** DHO 减 L 为 −0.013651，配对 95% 区间 [−0.025291, −0.002755]。四折同向下降。已揭盲外部回顾中所有 394 件都保留 L+。五组科学要求各有未达项。当前没有可独立验证的新种。

This snapshot contains **aggregate study results only**. It covers internal comparisons, attribution, retrospective transfer and all 76 decisions. Use the standard-library checker to validate arithmetic, without model or data dependencies. The reported paired intervals are inputs to the checks. They cannot be regenerated from group means.

![Four-corruption macro F1, true and false detections and distinct lines](comparison.svg)

## 轻量下载和核验 · Sparse checkout and checks

从一个没有同名子目录的位置执行下面的命令。已有完整副本时只需在仓库根目录执行最后一行。Python 3.10 或更高版本，无第三方依赖。

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ghy001122/Work-for-SCI.git
cd Work-for-SCI
git sparse-checkout set evidence/spectroflow-dho-20261223
python -B evidence/spectroflow-dho-20261223/verify.py
```

预期输出包括以下两行。

```text
DHO 0.170963   L 0.184614   difference -0.013651
SUMMARY CHECKS PASSED | 20 aggregate tables | 76 criteria | independent new species UNTESTED
```

[核验程序](verify.py)按[文件清单](manifest.csv)检查字节摘要，再核对四工况均值、历史误报限额、独立峰和重复命中、折别与系统差值、压力类别均值、外部换谱、部署是否修改以及判据。每条门槛使用未舍入值。`SUMMARY CHECKS PASSED` 表示汇总算术一致。`NOT_MET` 是五个组的科学判断，`UNTESTED` 指独立新种未测。核验不改变任何文件。

## 数据字典 · Aggregate table guide

| 研究问题 | 组级结果 | 数字怎样读 |
|---|---|---|
| 哪些数据重复使用？ | [队列与分母](tables/cohorts.csv) · [训练、时序和新种登记](study.json) | 正常与扰动共享内部 160 件，305 种队列包含 303 种队列。标本、观测、参考峰和波长对分开计数。 |
| 系统表现如何？ | [32 个系统、对照和单种子结果](tables/systems.csv) · [配对差值](tables/contrasts.csv) | `deg` 指四退化，`clean` 为正常。空白压力列表示未评估。`budget` 检查三项历史上限。 |
| 损失集中在哪里？ | [各工况](tables/conditions.csv) · [折别选择与结果](tables/folds.csv) | `over` 是内选三项历史上限的最大相对超支，`changes_all_views` 为每个外折 200 个输入中的实际修改次数。 |
| 编辑到底改变了什么？ | [动作](tables/actions.csv) · [可用机会](tables/opportunities.csv) · [实际决策](tables/decisions.csv) · [独立身份](tables/identities.csv) | 动作相对 L+。机会依赖评分后真值。`best_win` 为增益动作排首位的输入数，`select_win` 为实际选中数。身份行按各自 base 去重比较。 |
| 复杂扰动下是否稳健？ | [压力单元](tables/stress.csv) · [九格噪声](tables/noise.csv) · [模拟补测](tables/restoration.csv) | 压力先按重复、单元、类别合成。每个噪声格 800 条，净 TP 与 FP 差按重复平均。补测只模拟恢复完整输入。 |
| 回顾队列是否达线？ | [外部结果](tables/external.csv) · [外部差值](tables/external_contrasts.csv) | 先在种和激发波长内汇总，再种内平均波长，最终等权平均物种。`changed_vs_Lplus` 以标本计。 |
| 两次实测能否被同一预测中心命中？ | [双波长汇总](tables/wavelengths.csv) · [召回差](tables/wave_differences.csv) | `both` 是两次匹配指向同一预测中心的共现峰数。`macro` 使用有共现的 259 种。 |
| 自身预测比等数换谱好吗？ | [换谱](tables/swaps.csv) · [等数换谱的方法间差异](tables/swap_differences.csv) | 各控制条件只保留五种方法共同可换的交集。`own − swapped` 是方法内部差值。比较不同方法的这个差值需要再相减。 |
| 哪些目标通过？ | [76 条判据](tables/goals.csv) · [分组判定](tables/groups.csv) | `primary` 是主项。整组通过要求该组所有主项同时通过。`stretch`、`secondary`、`descriptive` 和 `context` 分列。 |

**单位。** `mfp` 为先在物种内按每件平均、再对物种平均的假峰数。`U` 在四次退化间按标本和同一参考峰去重，`R = TP − U`。F1 先对每个物种和工况汇总计数，之后等权平均。总 TP 和 FP 不能直接还原物种宏 F1。`lo` 与 `hi` 是固定模型条件下按物种配对重抽的区间端点，差值方向按各表的 `arm − base` 读取。

**命名。** `B` 和 `B_G` 是同协议本地基线，`S` 是训练供体底谱，`L` 为冻结强对照，`Lfit` 为新扰动下重拟，`Lgap` 为历史启发的覆盖诊断，`Lplus` 为编辑前的新路由。`Delta` 和 `IDPlus` 指 Δ 与 ID+。系统表的 R1、R2 为历史方案，配方 R1_BASE 到 R4_HIGH_PRECISION 属于 DHO。其余对照见[对照定义](../../docs/background-and-methods.md)。

**范围。** 本轮不含逐物种、逐标本或逐条评分记录，未提供测量谱、权重、完整源码、研究日志或未投稿全文。公开核验无法从原始谱重检、复演训练和内选、恢复个体预测、重抽置信区间或重新求解已知真值的可达性问题。上游数据出处见 [SpectroGen](https://doi.org/10.1016/j.matt.2025.102434) 和 [RRUFF](https://www.rruff.net/about/)。引用时建议同时标明 Git 提交、队列、方法、工况、表名及比较方向。

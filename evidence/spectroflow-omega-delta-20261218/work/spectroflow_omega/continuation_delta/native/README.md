# 同机单线程的冻结推理开销

原生八件批次下，Δ 中位耗时为 **65.111 ms/件**。同候选物理规则为 61.952 ms/件，S 为 29.135 ms/件。Δ 相对规则的中位数之差为 +3.158 ms/件，逐轮相减后再取中位数为 +3.144 ms/件。六轮中有五轮 Δ 较慢。重复测量的是同一批输入，不能据此推断其他设备、批量或数据上的速度差异。

| 方法 | 相似度矩阵行数 | 新编辑器参数量 | 每件中位耗时（ms） | 最小到最大（ms） | 与封存谱逐点一致（件） |
|---|---:|---:|---:|---:|---:|
| S | — | 0 | 29.135 | 28.007–37.707 | 8/8 |
| 物理规则 | 8 | 0 | 61.952 | 59.492–64.672 | 8/8 |
| Δ | 8 | 61,368 | 65.111 | 61.888–72.917 | 7/8 |
| Ω | — | 72,954 | 72.706 | 69.323–108.543 | 8/8 |
| 物理规则，封存矩阵形状 | 200 | 0 | 72.648 | 70.467–100.653 | 8/8 |
| Δ，封存矩阵形状 | 200 | 61,368 | 75.647 | 72.053–83.835 | 8/8 |

**测量边界。** 沿用原 [Ω 首批方案](../../src/omega_native.py)，使用第 0 折前八件正常样本和第 3 数据流。模型输入为 1,814 点归一化 IR 与掩码，输出为 625 点相对谱。每条路径都重新计算这八件的供体检索、专家构造和 S。S 在原父谱构造函数处停止，不计算后续才需要的候选族。其余路径包含候选族、试谱、特征构建及各自决策，包含共享父谱构建器连带计算的 W。Δ 与规则都按原实现构造全部同池特征和图。冻结权重的载入与三种子推理计入各批，Ω 的参数量包含已加载但无发布作用的质量分支。参数量不包含共用上游。

CPU 进程、BLAS、OpenMP 和 PyTorch 各层均限一线程。六种路径逐轮轮换顺序，每轮计同一批八件，无预热。模块导入 3.568 秒，已拟合 66 种 120 件库、输入和风险参考的一次性准备 0.494 秒，均单列。排除采集、归一化之前的处理、评分和事后的输出比对。时间为共享主机批处理摊销值。未测 GPU 推理或独立单件延迟。

**数值差异。** 全部 36 批的检峰集合与封存结果一致，各编辑器动作全部一致。Δ 原生八行有 1 件的 13/5,000 个点出现至多 7.45058×10⁻⁹ 的偏差。只将神经前向恢复至 200 行仍存在同样差异。只将 IR 与供体的多尺度相似度计算恢复至 200 行，候选特征、分数和预测谱便全部逐点一致。复现仅重复本次八行并取前八行，没有读取其他查询作为填充。两种形状的开销分列，原封存记录不变。

## Methods and interpretation

We timed six cyclically counterbalanced passes over the first eight clean queries in fold 0 on one CPU thread. Each method started with normalized 1,814-point spectra and masks and returned 625-point predictions. Timings cover query retrieval from the frozen 66-species library, expert construction, physical mixing and all required downstream computations, including loading the editor checkpoints. S stopped after physical mixing. The rule and Δ shared the same proposal generator. Imports, initial library setup and verification were measured separately or excluded.

Median time per input was 29.135 ms for S, 61.952 ms for the rule, 65.111 ms for Δ and 72.706 ms for Ω. The median paired excess of Δ over the rule was 3.144 ms per input across repeated batches. The number of repeated batches does not increase the number of independent specimens. All action and detected-peak sets matched their sealed counterparts. In the eight-row Δ batch, 13 of 5,000 intensities differed by at most 7.45 × 10⁻⁹. Restoring the original 200-row shape for the query–donor similarity computation alone reproduced every intensity exactly. This check used repeated copies of the same eight inputs and increased the median time for Δ to 75.647 ms per input.

## 复算

从项目根目录运行下列命令。同一命令依次运行原生推理、矩阵形状对照和源表断言。新计时另存带时间的子目录，保留首轮结果。加 `--tables-only` 可直接复算归档时间和差值。

~~~powershell
python -B -X utf8 work/spectroflow_omega/continuation_delta/native/replay.py
~~~

[每批分阶段秒数](timings.csv) · [主机与样本](host.json) · [汇总](summary.csv) · [配对差值](paired.csv) · [数值差异](batch_check.csv) · [表核对](verified.json) · [原生测量程序](measure.py) · [数值对照程序](batch_check.py)

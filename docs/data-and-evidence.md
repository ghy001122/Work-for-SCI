# 数据与证据

## 数据来源与入组

科学数据源为 Zhu 与 Tadesse 的 SpectroGen 补充数据 S1–S4。S1、S2 为 Raman 与 IR 数值谱，S3、S4 为文件名。两份清单各有 319 项，逐行比较只有 105 行的 RRUFFID 相同，本项目据标本号重建配对。复核得到 224 件合格同标本双模态观测，覆盖 126 个归档矿物种。配对能确认到标本，仪器照射位置缺少跨模态对应标签。原始 IR 纵轴物理单位不能从文件名普遍确定，预处理保留源信号约定。 [SpectroGen 论文及补充材料入口](https://doi.org/10.1016/j.matt.2025.102434) · [RRUFF 项目](https://www.rruff.net/about/)

历史 19 个测试种已有揭盲记录。严格的新独立队列仍无合格记录，另有 19 件／18 个归档种进入备选元数据预筛，待核验别名、采集条件和接触史。Sprint 1 独立队列只做元数据登记。 [研究进程](progress.md)

## 仓库里的证据

| 文件 | 内容 |
| --- | --- |
| [旗舰汇总](../evidence/sprint1-flagships.csv) | 四旗舰三个工作点的原始精度汇总，含困难峰命中、检索和换 IR 差 |
| [逐项裁决](../evidence/sprint1-verdict.csv) · [晋级结果](../evidence/sprint1-winners.json) | 主预算资格、同 FP 对照、目标差距和帕累托前沿 |
| [物种配对汇总](../evidence/sprint1-paired-summary.csv) | 相对冻结基线和检索对照的物种配对区间，行粒度为方法、工作点和参照 |
| [检索强对照](../evidence/sprint1-strong-controls.csv) | 历史检索和四组同检索对照的模型级原始精度汇总 |
| [实测补窗配对](../evidence/sprint1-window-paired.csv) · [教师同预算诊断](../evidence/sprint1-teacher-fp.csv) | 选窗配对区间，以及 B 线固定谱评分的假峰和召回 |
| [S0 配置](../configs/spectrogen_s0_v32.yaml) · [Sprint 1 配置](../configs/specbridgex_s1.yaml) | 训练预算、随机种子、模型接线、阈值规则和工作点 |

CSV 中 `fp_per_spectrum` 为实际假峰数，`top1` 为 0–1 比例，`delta_peak_f1` 在旗舰汇总中指正确查询减固定草图换 IR 后的值。配对汇总中的差值按列出的参照计算。B 线同预算诊断在冻结谱上扫检峰阈值，旗舰工作点改变的是峰发布阈值。两者各自保留适用口径。

公开快照可用于核对指标、已完成工作、负结果和主张边界。完整重跑另需原始谱和逐标本划分、实验代码、冻结权重及运行环境。逐标本预测、模型权重、运行日志、独立真值和内部实验归档保留在研究工作区。 [Sprint 1 完整汇总](../reports/specbridgex-sprint1.md)

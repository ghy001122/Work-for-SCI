# 新种核验结果

**本批结果未支持 Delta 相对 S 的峰恢复收益。** 9 件、8 种、45 个参考峰均可评分。直接迁移谱的物种宏 F1 为 0.140584，S 为 0.160029，配对差 −0.019444。两套计算直接从未舍入值求差，物种配对重抽的描述性 95% 区间为 [−0.083333，+0.025000]。8 种中 1 种提高、6 种持平、1 种下降。双侧精确符号翻转 p = 1.000。仅有 2 个非零物种差，无法证明等效或稳定劣势。

| 预测 | 宏 F1 | 宏 RMSE | 宏假峰/谱 | 宏召回 | TP | FP | 相对 S 改谱件数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Delta | 0.140584 | 0.187717 | 1.1875 | 0.097222 | 4 | 10 | 2 |
| S | 0.160029 | 0.187785 | 1.3125 | 0.118056 | 5 | 11 | 0 |
| W | 0.180862 | 0.193596 | 0.8125 | 0.118056 | 5 | 7 | 9 |
| Simple | 0.140584 | 0.187490 | 0.9375 | 0.097222 | 4 | 8 | 4 |
| Rule | 0.140584 | 0.187490 | 0.9375 | 0.097222 | 4 | 8 | 4 |
| NoShift | 0.140584 | 0.187717 | 1.1875 | 0.097222 | 4 | 10 | 2 |
| B | 0.031250 | 0.182226 | 0.5000 | 0.020833 | 1 | 4 | 9 |

[波长分层及七臂源表](summary.csv) · [全对照配对差](contrasts.csv) · [逐种](species.csv) · [逐观察](observations.csv) · [逐参考峰](identities.csv) · [分母](target_manifest.csv)

## 两次改谱的真实后果

![新种上的两次改谱及对应实测 Raman 谱](cases.png)

[矢量 SVG](cases.svg) · [PDF](cases.pdf) · [逐点源表](cases.csv) · [图形程序](cases.py)

- Plumbophyllite R130081，514 nm。S 的 1058 cm⁻¹ 检出峰匹配 1064 cm⁻¹ 参考峰。Delta 局部抑制使该峰不再被检出，另外两个假峰都保留，F1 从 0.222222 降至 0。
- Marsaalamite-(Y) R250141，633 nm。抑制后 292 cm⁻¹ 假峰不再检出，918 cm⁻¹ 对 924 cm⁻¹ 的真命中保留，F1 从 0.333333 升至 0.400000。
- 两件合计少 1 个假峰，损失 1 个旧命中，新增 0 个命中。省下假峰与损失真峰发生在不同标本上。W 在该小样本的宏 F1 最高，同时 RMSE 最高。这个对照没有参与模型重选。

## 可直接用于英文稿的描述

We evaluated a locked set of nine additional specimens from eight mineral species in the same archive. The IR records had previously been inventoried but were excluded from fitting. The paired Raman targets were accessed only after the prediction files had been sealed. All nine observations were evaluable. Species-macro peak F1 was 0.140584 for Delta and 0.160029 for S. The paired difference was −0.019444 (descriptive 95% species bootstrap interval, −0.083333 to 0.025000). Only two species had nonzero paired differences. Delta removed one false detection on one specimen and lost one matched peak on another. These observations do not establish a reproducible gain or equivalence across species.

## 评分记录

[事前协议](PROTOCOL.md) · [名册锁](ROSTER_LOCK.json) · [主锁](../locks/SEALED.json) · [独立封存](SEAL.json) · [唯一事件](UNBLIND_EVENT.json) · [主终点](RESULT.json) · [复算核验](verification.json)

独立封存时间为 2026-12-17 22:40:33（北京时间），唯一目标访问事件于 22:40:34 持久化。按原名册解析，没有补样或重复揭盲。事件隔离后重算所有表，逐表一致。另一套原评分器复算七个模型的匹配身份、峰数及物种汇总，最大浮点差 2.78×10⁻¹⁷。该队列今后只能作回顾，不能再次作为新盲测。

# PhysRoute-Former-PSG | 最终研究裁决 · 2026-12-14

**主方法保留原版 PhysRoute-Former，PSG 不升级。** 通过同标本 IR 及掩码、合法异种供体实测 Raman 峰族、原专家位置与观测状态，模型学习存在分数、离散面积和有界峰位，经固定宽度伪 Voigt 核及逐线保护写回原谱。原版 OSA-Conformer、PO-FiLM、SA-Delta、HBEGA 神经整谱决定保持冻结。PSG 在正式 88 种中 **0 种**新增，主档四退化保留 291、丢失 0、新增 0，FP 仍 550。CPU 启用折每件实际增量中位 30.69 ms。路径 A、B 均失败，停止寻优和新外部评估。

## 哪一步有效，哪一步失败

- 验证侧 C4 同一条硬谱严格及近预算均通过。按折净 TP +341/+367/+375/+429。搜索有真值辅助，只证明找到了可实现的试加组合，不是预测性能。内选折间物种重复，不合并为独立样本。见 precheck.csv 的 C4strict/C4near 与 PRECHECK.md。
- 合法内选 PSG：Heulandite-Ca R040021，Mask10，供体 R050194 与 R050226 的 606/612 cm⁻¹ 形成 609 中心，输出 608.96，608→608 命中；Arsenopyrite R050071，Mask25，R050390 提供 1074 中心，输出 1074.58，参考 1072 对预测 1074。各 +1 TP、0 额外 FP、无旧命中损失。MLP 在另一件 Diopside 找回 1 个。只作内选案例，见 validation_edits.csv。两折局部抑制比较未晋级。折 0/1 回退；折 2/3 的 PSG 纯加线完成重拟。
- release_counts.csv：主档 800 视图，400 个内选回退；已启用的 400 个中，305 个对侧门限定为 ∞，余 95 个视图共 2,280 条候选，最高存在分数 0.541260 < 0.548784。无一到达保护环节。三组固定候选异种 IR 置换也未改谱，因此无法识别直接 IR 路径的净增量。无三谱外命中可撤销，新增检测精度和归因分母为零，均 NA。
- peak_strata.csv：3,176 参考峰次，2,885 漏峰次中 619 无几何可行边、2,266 有边未发布；其中 1,179 在内选回退折，1,087 在启用折。生成后漏检、保护撤销、匹配重分配均 0。537 个历史始终未达身份中，495 个至少一次出现几何候选，正式新增 0；余 257 个身份中保留 152 个不同旧身份。跨工况去重键为标本、连续段、网格索引。几何近邻不保证恢复。

## 取数索引

表均在 tables/，内部默认 point=fp130、budget=near，四退化为 degraded_mean，按物种内计数再平均，整数 TP/FP 为四工况之和。

|来源及键|核对值|
|---|---|
|Table1_clean.csv，panel=clean，160 件/88 种|原版与 PSG 宏峰 F1 .21397，D .21679，B .04549，B_G .04685。正常 Top-1 .50877（38 种、72 查询），RMSE .12465。|
|Table2_degraded.csv，panel=scores，640 视图|原版、PSG、MLP、Det 均 .15175；宏 FP .96922、召回 .11822、RMSE .12868、宏静默 16.09%，直接计数 113/640。严格预算同谱。SI_fp100.csv 的正常/四退化为 .19697/.14617。|
|paired.csv，metric=macro_f1，88 种|PSG−原版 0 [0,0]；对 R2 −.00657 [−.02187,.00956]，TP −25、FP −73；对 Rule* −.00156。原版对旧 Rule +.01251 [.00329,.02396]，TP +18、FP +33。10,000 次折内成组物种配对描述性区间。|
|Table3_mechanism.csv，original_interaction，mask25，common，macro_f1|原流程检索×幅度交互 +.08242；不能归为 PSG。峰位 MAE 4.6873 cm⁻¹（291 峰次），可靠峰高与宽度误差见 shape_summary.csv，283 峰次。|
|Table4_coverage.csv，original303/305，source_panel=performance，wavelength=0|原版 303 种/392 件/734 观测 .11227；修复敏感性 305/394/736 .11473。原版 distance/threshold 保留 164/392，F1 .16225、FP 1.620，覆盖改变。PSG 未作外部评估。|
|timing2.csv，单线程 CPU、40 件、batch=1|原版 947.89 ms，PSG 985.20 ms；配对耗时差中位 30.69 ms，P95 47.77 ms。新增 58,866 参数。时间差的中位数不等于两个中位数之差。|

## Manuscript-ready interpretation

We retained PhysRoute-Former as the primary model. A physically constrained peak-set decoder recovered two reference peaks in separate inner validation folds, but no proposed component survived the locked release thresholds during four-fold evaluation. At the primary operating point, 2,266 of 2,885 missed peak occurrences had a geometrically feasible candidate. This gap between candidate availability and realized recovery limits the case for adding a peak-level decoder under the tested false-positive budget. The strongest fixed expert achieved higher mean peak F1 (0.15832 versus 0.15175), with 73 more false peaks over 640 degraded views.

可写贡献：观测一致的供体物理专家及干预；原版神经整谱路由的检出和误报权衡；可追踪的峰级生成、候选可达与正式释放差距。不能主张网络独立胜过强规则或固定专家、恢复新振动模式、独立外部确认或所有峰级生成均无效。单一训练种子、反复接触的开发种、合成扰动及有限分位门限限制外推。外部仅为旧版回顾。

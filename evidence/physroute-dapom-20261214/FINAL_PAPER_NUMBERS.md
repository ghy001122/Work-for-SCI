# 2026-12-14 | PhysRoute-Former 最终数字与裁决

冻结 **原版 PhysRoute-Former**。本次扩展 Graph 未通过 A、B、S。折 0/3 用原版，折 1/2 启用 H7/G7 政策但 fp130 新图头实际改选 0/400；最强固定 R2 为 .15832，原版 .15175，新策略 .14462，相对原版 TP −7、FP +19。表 4 仅原版回顾。停止扩网、换种子和额外寻优。

## 可引用数字和复算键

下表文件均在 tables/。默认 point=fp130，Seed 2026。内部每工况 88 种、160 件；先在种内汇总峰计数，再等权平均种和四退化。跨条件 TP/FP 总量取四工况求和，不能把 summary 的工况均值当总数。

|证据|文件和筛选|结果与比较对象|
|---|---|---|
|正常|Table1_clean.csv，condition=clean，model=PhysRoute/D/B/Graph|.21397/.21679/.04549/.21173；新策略未过正常 F1 保护|
|四退化|official_summary.csv，condition=degraded_mean，model=PhysRoute/D/B/Rule/Rule*/R1/R2/Graph/MLP|.15175/.09140/.03358/.13924/.15330/.15397/.15832/.14462/.14575。640 视图，原版 291 TP、550 FP，R2 为 316/623，新策略为 284/569。|
|原版减旧规则|legacy/paired.csv 和 legacy/paired_species.csv，PhysRoute vs Rule，四退化 macro_f1；详见 [原版结果](../physroute-former-20261213/reports/FINAL_PAPER_NUMBERS.md)|88 种 +.01251，描述性 95% 区间 [.00329,.02396]，10 胜 76 平 2 负，TP +18、FP +33。不能替换成 Rule*。|
|新策略减原版|official_paired.csv，model=Graph，subset=policy，condition=degraded_mean，metric=macro_f1，reference=PhysRoute/Rule*/R2/MLP|88 种 −.00713 [−.01658,−.00007]、−.00868、−.01370、−.00113。计数差依次 −7/+19、−37/−95、−32/−54、0/+5。|
|交互|Table3_mechanisms.csv，panel=intervention，condition=mask25，effect=interaction，metric=macro_f1|同件 2×2，88 种 160 件，(X11−X01)−(X10−X00)=+.08242；同时报告 FP 交互，不解释为单项幅度收益。|
|内选与发布|inner_menu_gate.csv，role=val，fold=0..3；train_trials.csv 与 configs/lock*.json；official_samples.csv，model=Rule*，graph_enabled=True，changed_spectrum 相对 Graph|每折 22 种，H7/H7/G7/G7。0、3 正常保护失败，1、2 图/MLP 重拟轮次分别 1/2、5/4。两折共 44 种 400 视图，主档 0 个改谱；fp100 折 2 改 15 个（正常 1、四退化 14），其余 0。fp100 Graph 正常/四退化 .19203/.13759，见 official_summary.csv。|
|四步|fourstep_views.csv、fourstep_opportunity.csv、SI_formal_expressivity.csv，四退化；见 reports/FOURSTEP.md|640 视图，假设全部使用 H7 时 90 个超出纯调阈；实际 H7 折有 21 个机会，发布相对动作 0。四步均 .14462；fp100 标量 10 个，相对 0，TP 0、FP +1。|
|原版外部|Table4_transfer.csv / SI_transfer305.csv，panel=performance，wavelength=0，model=PhysRoute|共同 303 种/392 件/734 观测 .11227，与旧 Rule 同谱；修复敏感性 305/394/736 为 .11473。共同队列 wavelength=532/780/785 分别 379/245/110 观测，.11747/.10537/.10558。|

## Manuscript basis

**PhysRoute-Former: Physics-guided expert routing for IR-to-Raman spectral prediction of unseen mineral species under incomplete and noisy observations**

Across four controlled degradations, the original router improved species-macro peak F1 over the original rule at the cost of 33 additional false peaks. A fixed robust expert and a stronger observable rule both attained higher mean F1. The constrained extension expanded the set of attainable peak patterns but released no relative-intensity changes at either operating point. We therefore retained the original three-expert model. External estimates describe retrospective transfer of that version only.

三条贡献：① 将可见 IR、供体检索、幅度与受限频率输运落实为可追踪专家，用同件交叉干预定位耦合失效。② 让原版神经路由在物理候选间选择完整谱，量化相对旧规则的真峰收益和误报代价。③ 用等面积相对调制、任意正阈值反证和四步重放，区分候选表达空间与真实发布收益。最强反证是固定 R2 和更强规则均高于原版，且外部路由与旧规则同谱。不能写普遍优于规则、真实相对峰强改善或新版本独立外部验证。

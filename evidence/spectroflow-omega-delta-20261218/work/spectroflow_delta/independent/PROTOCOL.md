# 同档案新增未取向观测的物种隔离验证

**范围**　本队列用尚未用于比较的 Raman 目标检验一次训练锁定后的跨波长直接预测。IR 以前进入过单模态库存清点，未用于拟合。标本与历史测试、训练和评审所列预训练物种分开。同一 RRUFF 档案内的结果不能证明跨实验室泛化。原 303／305 种仍单列为已揭盲回顾，新增队列不改变 G1–G5 判据。

## 1　如何得到分母

1. 历史登记（原项目路径 `../../../runs/physpec-final-11-external-preblind-20261210/external_registry.csv`）共有 830 件 RAW IR。343 件发生历史接触，438 件进入待核，49 件在原 532、780、785 nm 没有配对。待核中，394 件已进入历史外部队列（原项目路径 `../../../runs/physpec-final-11-table4/external_ir_roster.csv`），其余 43 件存在 CRD 或历史接触疑点，1 件无规范身份。全部排除。
2. 查询 49 件在原三类 Raman ZIP 中的其他波长。17 件有同登录号线索。其中一件只有波长缺失的 RAW，一件为 514-5 且历史接触未解。保留名义 514、515、632、633 nm 的未取向 Processed。必须核实两个独立头的 RRUFFID、矿名、矿物鉴定状态、理想式、波长与文件名匹配，取向由未取向归档及空角度与旋转字段共同确定。文件名子编号保留原样，只有头部声明一致才合并。无任何需要按谱值选取的重复观测。定向多方向线索只涉及已用过的种或接触未解的种。
3. [15 件筛选表](screening.csv)逐件列出排除证据。Fluorophlogopite 与 Renierite 属已见种，Topaz 两件存在历史接触。进一步核对旧 Raman 单模态清单（原项目路径 `../../spectroflow_final/pretrain/raman_roster.csv`）排除 Chalcocite 与 Siegenite，均有同种异件预训练名册记录。保留 [9 件、8 种、9 条观测](roster.csv)。514 nm 有 5 件 4 种，515 nm 有 1 件 1 种，632 nm 有 2 件 2 种，633 nm 有 1 件 1 种。质量分为 excellent 5 件、fair 4 件。
4. 旧 IR 库存只有 39 件，未过当时的外部 IR 预训练准入线。训练脚本（原项目路径 `../../spectroflow_final/pretrain/mae.py`）加载的是 44 个开发种的 80 件 IR（原项目路径 `../../spectroflow_final/pretrain/prepare_ir.py`）。实际回执（原项目路径 `../../spectroflow_final/pretrain/ir_mae.json`）的拟合数和种数与其一致。旧 Raman 入库程序（原项目路径 `../../spectroflow_final/pretrain/inventory.py`）先检查 532、780、785 nm 才允许解析数值。本批 9 件都曾有 IR 清点，未见其进入训练、供体、评审选模或评分，也未见所选目标强度接触记录。该结论限于可核实的本地记录。
5. 物种比较沿用头部和文件名别名表、大小写及连字符归一，保留元素区分。历史名 manganocolumbite 归入 Columbite-(Mn)，它与 Columbite-(Fe) 为不同种，见 [IMA 名表](https://cnmnc.units.it/files/editor/master_list/IMA_Master_List_%282014-01%29.pdf#page=39)及 [Burke 的命名说明](https://rruff.info/uploads/MR39_131.pdf#page=2)。[Chukhrovite-(Ca)](https://www.mindat.org/min-41907.html) 与 [Chukhrovite-(Nd)](https://www.mindat.org/min-27474.html) 亦分列。历史比较中有近缘种，不能声称未见整个矿物族。CRD 无实证名称的条目以结构号和理想式元素集保守排除，规则见 历史名册模块（原项目路径 `../../../physpec_bridge/external_preblind.py`）。

## 2　隔离与锁定

先签发 [ROSTER_LOCK.json](ROSTER_LOCK.json)，再运行本轮 IR 入口，最后在所有策略及对照封存后才允许生成本次唯一的 UNBLIND_EVENT。元数据边界使用按字节停止的白名单（原项目路径 `../../../physpec_bridge/preblind_zip.py`），不解压整包，不用谱值选择样本。历史 160 件 RAW 对开发预处理审计（原项目路径 `../../../runs/physpec-final-11-table4/historical_ir_summary.json`）已达到 A 档，不据此声称所有新件都有明确物理单位。IR 在 374–4000 cm⁻¹ 每 2 cm⁻¹ 一点，只在连续有效段插值并逐谱归一。R130040 横轴严格递减，成对反转。R130081 和 R130082 的重复坐标只在重网格时合并，生成 B 源端两参数保留原采样数。R250141 解析分号分列。逐件记录见 [ir_adapters.json](ir_adapters.json)。

部署按[输入核验记录](INPUT_READY.json)加载 88 种完整冻结 B 权重和原 fp130 路由器。B 使用种子 2026 和原标本号确定随机读出，共享背景为 0.1 B。已授权 GPU 仅收到由原规则确定的整数种子，原 CUDA 噪声向量本地归档。编码、解码及路由均在 CPU 完成。历史单例 R040006 的 B 对 GPU 存档最大绝对差为 4.47×10⁻⁸，固定该例归档 B 后核对上游各字段的最大浮点差为 1.20×10⁻⁷ 以内。S、W、Simple、NoShift、B 与 Delta 均使用同一批 IR。新件没有训练监督作用，不参与选型或阈值确定。标本号只用于配对、审计和原 B 固定随机数生成，不能作为路由特征。

## 3　评分约定

预测前补充对照定义。Simple 指在相同槽位决策的 SimpleArbiter，Rule 为同池解析规则。两者和 NoShift 均只作次要对照，不改变名册和主终点。

主终点为全部可评分种的 Delta 减 S 配对宏峰 F1 差。直接迁移，禁用目标侧校正。谱网格 180–1428 cm⁻¹，每 2 cm⁻¹ 一点。沿用 Table 4 重网格（原项目路径 `../../../physpec_bridge/table4_unblind.py`）和连续有效段评分器（原项目路径 `../../../runs/PhysRoute-Former-PSG/src/frozen_geometry.py`）。分号只作两列格式适配。峰突出度至少 0.10，最小距离 8 cm⁻¹，在 8 cm⁻¹ 容差内一对一匹配。若参考与预测均无峰，F1 取 1，无参考峰时召回未定义，列出有效分母。一个物种只有一个名义波长。先在种内合计 TP、FP、参考峰数，再计算 F1。RMSE 与 FP/谱先在种内平均，再对种等权。另报原始总数与新增、丢失、保留的参考身份。缺失行记录原因，不补样，不修改封存预测。

推断使用物种成对差的双侧精确符号翻转，枚举全部符号组合，零差与并列均保留。按种有放回成对重抽 10,000 次，种子 20261217，给出描述性 95% 百分位区间。单种只报观测。514–515、632–633 两层及逐波长、其余对照均只作描述，不选择最有利层。小样本、同档案、未取向、波长和质量共变限制推断，显著性检验需物种配对差在零假设下满足符号可交换性。没有独立检索库，检索为 NA。

## 4　复算与恢复

在本目录可运行 `python -B -X utf8 paired.py selftest`，只用合成数据测试有效段、零峰、重复标本、单种、配对统计和一次事件保护。正式评分由主运行显式调用，程序将主锁、逐成员名册、各模型预测、代码和 ZIP 中央目录 CRC 绑定。持久化唯一事件后才打开登记目标。中断恢复只补同一事件的未解析条目。

完成后用 `python -B -X utf8 paired.py replay` 从事件绑定的隔离真值复算，不重开 ZIP。复算时逐表检查 observations、identities、species、summary、contrasts、target_manifest 与 RESULT，保留此前结果。再按 `python -B -X utf8 verify.py` 用原 PhySpec 评分器和独立汇总代码核对逐峰身份、配对主效应与符号检验。复算依赖本项目原目录和脚本。新批次证据与冻结 Ω 完全分开。

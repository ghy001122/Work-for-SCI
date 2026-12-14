# PSG 决策与复现路径 | 2026-12-14

本记录保留 Seed 2026 开发性四折的实际选择顺序和原始角色名。上游为 [08defeb](https://github.com/ghy001122/Work-for-SCI/commit/08defeb01bb91169c91666739df2b49a3e8b8383)。公开文件与原运行目录的对应关系见[复算说明](../README.md)，两种同分顺序的核对见[协议](../PROTOCOL.md)。

1. configs/psg.yaml 固定方案。角色读取 src/roles.py，范围取 RPA-Former-Final/cache/scopes.json。train 采用 nested1/2，44 种，每个查询在子折外；refit 采用 inner0/1/2，66 种。两者使用分库 LP 背景及 R1→R2→D 首合法代理：不存在覆盖这些角色的无自见教师；不用在该级标签上确定的旧规则替代留种教师。val 使用 inner0 的 22 种 + 只在该折 44 种拟合的原网络和原 LP。train/val/refit 专家张量复用 DAPOM cache 的原专家字段，拒收 met/comp。外层取 PhysRoute-Former-Final/cache/pubcal* 的 r、neural_s、legal 及 cal*.json 的门限运行 hard；pub* 直接用 neural 指定整谱，已含 0.1B。每个角色来源与标本、库在 configs/*role.json、ledger*.json。流分别为 0、1、0、2、3。新增头统一用显式观测和候选特征，不借用缺失角色的网络隐层。
2. 预检 C4 以真值辅助的有限选择为诊断。四折均通过，内选同种可能跨折重复。见 PRECHECK.md。程序仅以 gate*.json 的 passed 放行，不导入试加动作。原始训练侧拟合数据和无标签 val 特征按训练角色白名单同步。AutoDL 既有 V100 32GB、PyTorch 2.0.0+cu118；内选每方法每折一条八轮轨迹，2/4/6/8 读取。每个检查点比较发布分数 0:5:100 百分位和 ∞。目标是过正常保护和近 FP 预算的退化 F1，破平依次净 TP、低 FP、早轮次、少编辑。严格预算同一选定模型独立标定。所有候选见 tables/epochs*.csv。
3. 第一阶段折 0/1 不编辑胜出。折 2、3 纯加线 PSG 各有一条三谱外真命中，旧命中均保住，放宽预算可得更高 F1。仅此两折获准追加同规模局部抑制对照，两方法同权。阶段 B 从头拟合，不继承 A；合计 8 条基础轨迹、4 条条件轨迹，两个方法均无 B 晋级。锁见 configs/inner*.json、lock*.json。PSG 在折 2/3 选 A8/A2，MLP 仅折 2 选 A2，Det 全回退。未获选轮次保留在原始归档，公开目录提供入选权重及全部轮次的评价记录。入选三项从头重拟一次；无其他训练。初次冒烟脚本误把 details 元组的计数向量用作标量，已修正为解包 hits，未触发网络重训。
4. tables/calibration*.csv 与 configs/cal*.json 对应目标 h，标定观测取 half != h，stream 2。标定中 ∞ 同样参选。正式用 stream 3，所有条件共用同一标量。各档按相同锁和三组异种互换生成，固定候选和物理摘要，只换新增直接 IR 路径和可见性。每个原件五视图共用映射。未启用折直接留锚，封存中分数和面积零是未运行占位，须按 inner_fallback 排除，不能解释为存在分数观测。全部预测写入 sealed/pub{f}_{p}.npz，configs/SEALS.json 标记完成后才运行正式关联。p=0/1 对应 fp130/fp100。
5. 公开复算从仓库根目录执行[复算说明](../README.md)中的命令。`src/check_selection.py` 用固定动作重算预检并核对选择记录。`src/rescore_public.py` 在临时目录从封存谱重建评分和主表。`src/replay_weights.py` 从入选与重拟权重执行前向。旧底座、未选训练状态和原始光谱档案均未在此重复发布。

源码细节见 M1.md、LEARNING.md、METRICS.md、TIMING.md。正文应区分“模型训练完成”“进入对侧标定”“正式改变谱”三个分母。没有三谱外新增时撤销表只含表头；没有新增检出时精度分母为零，标为 NA，不能写成 0% 精度。

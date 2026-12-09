# 给实例 Codex 的启动指令

配套发送同版《01_PhySpec-Bridge_最终冲刺技术规格.md》和 `physpec_bridge_final.yaml`，将 YAML 放入项目 `configs/`。以下正文可直接粘贴；CLI 是需在实例实现并执行的入口。

读取 01 规格后直接在原 AutoDL 单 V100 32 GB 实例完成 PhySpec-Bridge 最后一轮研究。以本机冻结的 B、B_G 和同检索强底图为对照，交付可复算实验，不写论文初稿。请按以下顺序执行。

1. **定位并复用。** 在项目根读取 `docs/study-protocol.md`、`reports/specbridge-v2.md`、`configs/specbridge_v2_next.yaml`、`configs/specbridge_v2_overrides.yaml`。设 `E=evidence/specbridge-v2-20261209`。复用 `E/source/specbridge_v2/{scoring,controls,confirm,curves}.py`、`E/kit/inputs/anchor_only`、`E/execution/provenance/frozen_baselines/seed-*`、V2 强底图与正式输出。按标本、物种、外折、半折和波数轴校验；2026 的 S0′+10%B 主点应还原约 .124251/.174317/1.224432/42.11%（RMSE/F1/FP/Top-1）。同时核对 S4+10%B 的 .124358/.182876/1.188447/43.42%。两行是 c=1 的旧锚点。复用原工作区全量 2026 B、B_G 权重，不重训 2D 底座。加载随附 1.1 配置，建立新运行目录及双代表锁，不覆盖 V2。
2. **实现并启动。** 按随附 YAML 实现 `python -m physpec_bridge.run`。prepare 检查 schema_version="1.1"，输出实际展开的臂表、96 槽位及家族清单。在实例项目根执行以下命令。run-id 如已占用仅恢复相同配置，变更科学配置另建目录。开工时启动 CPU 工作者做候选/标签、PLS2、RRUFF 元数据与评分；单卡受调度器独占。冒烟仅需 fold0 小批与既有合法名册，公用检查通过即上卡。CPU 网络预检和外部数据获取不得占用 GPU 队列。

```bash
python -m physpec_bridge.run prepare --config configs/physpec_bridge_final.yaml --run-id physpec-final-11
python -m physpec_bridge.run sprint --config configs/physpec_bridge_final.yaml --run-id physpec-final-11 --seed 2026 --device cuda:0 --resume
```

3. **按依赖自动接续。** CPU 同时缓存两底图×两档 c 的原子真值、准备名单并跑 PLS2，单卡优先给两支完整 PhyPeak-Net（S0′、S4）出分，接续各自无查询同容量，PeakAct-Attn 仅在 S0′ 做完整/无查询。Adjust 用 0/.35/.70/1.35，单原子训练、精确一二阶＋束宽 32 的三级主发布。伪 Voigt 固定 η=.40；Gaussian η=0 对同一已选动作重绘。动作网最多 750 步，三个经典 1D 网络统一验证到 1000 步并保留曲线。11 种三组按原 c=1 规则交叉拟合 g，再固定同底图同预算的 g 比较两个 c，在折外正 U 上联合选两档 c、两档 w_mse 与 24 档 τ；冻结数值后出对侧谱。
4. **逐臂回传与确认。** 回传 `race_live.csv`、`action_paired.csv`、`calibration_grid.csv`、`k_line_shape_replay.csv`、物理/效率审计及训练曲线。记录每个方法、种子、底图、预算的 c/g/w_mse/τ、实际 FP、动作数、完整/待评状态；同权三种 K、两线型与动作全关单列。只按 66 种内留种合规与固定复合收益锁定一个神经代表和一个简单代表，均进 2027/28；最多一次训练内定向修复。主验证 B/B_G×RMSE/F1 四项 98.75%，机制验证无动作同底图和无查询同容量×RMSE/F1 四项 Holm，其他参照按种配对 95% 区间。已完成支线冻结复用。工程目标为同谱 RMSE≤.122、F1≥.195、FP≤1.30、Top-1≥36.84%。
5. **外部与落盘。** 先做两层元数据预登记。Tier‑1 有 ≥10 个严格新种且已封存纯 IR 预测时一次揭盲；不足 10 个则自动启用跨 IR 模式/多方向 Tier‑2。若 Tier‑2 至少有 1 个合格独有新种，则两层一次揭盲、分别作描述性评估；否则继续封存严格小样，照常交付内部成果。按层、激发波长及实际种数报告 Placzek 比较。退化为跨工况验证时不得合并两层计入严格队列。将评审结果、三层比较、图源、谱与事件、代码/YAML/双代表锁、日志、权重索引与重放命令回传到 `F:\Work for SCI\temp\PhySpec-Bridge-final\<run_id>\`。每跑完一臂即发只读快照，记清断点；不反复清点文件大小、字数或 SHA。

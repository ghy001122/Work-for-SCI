# SpecBridge-V2 下一轮启动指令

把下面这一段作为新 Codex 会话的任务。只发本开工包即可启动 CPU 回归。V100 训练使用现有实例工程与冻结资产。

> 在现有 `F:\Work for SCI` 工程和已配置的单 V100 实例执行本包。先读 `01_任务与准出.md`、`02_主线计算与评分.md`、`03_底座物理与观测.md` 及 `configs/v2_next.yaml`，新建 V2 实现和运行目录。立即用本页命令真实重放四锚点，随后按 T1–T7 连续推进。第一份回传是 `{遗产供体 S0, 密度校正供体 S0′} × {关闭编辑, 开启 M2}` 四格配对表及固定全局幅度的换 IR 逐峰证据；第二份是在相同强底图上比较 birth-off、Birth-NMF、Birth-LISTA 的困难峰净收益及 FP 代价。CPU 并行做同检索强对照、教师/缺带与盲测元数据；单 V100 优先主线，底座在空档运行。主点 fp130、次点 fp100、raw050 概率审计；每条谱统一结算，以 66 训练种内留种选择和 11/11 隔离标定，评分侧不回调。每臂完成即回传，断点续跑。唯一配置冻结后才跑 2027/2028 与必要消融；多方向合格新种达到 10、全方法 IR 预测已封存才一次性揭盲。只交数据、图表、代码、真实命令和逐臂结论。无需撰写论文正文或摘要，无需反复核查文件数、大小、字数或哈希。

## 现在可直接运行的命令

在解包根目录用项目既有 Python 环境运行。CPU 需 NumPy、SciPy、pandas。下方路径都是相对本包。为首次复算预留空的 `run/anchors_2026` 子目录路径；脚本原子发布到该路径。如果已经成功完成，则直接用第二条复验，不重复拟合。

```bash
python tools/replay_anchors.py --cpu-zip evidence/SpecBridge-V2_CPU复算与重放包.zip --sprint1 inputs/anchor_only/sprint1 --dec07audit inputs/anchor_only/dec07audit --out run/anchors_2026
python checks/check_anchors.py --actual run/anchors_2026/anchors_2026.csv
python tools/paired_peak_changes.py evidence/peak_example/same_weights_birth_off.csv evidence/peak_example/correct.csv run/peak_example
```

前两条真实重算 2026 两个幅度模型并重渲染两个固定 B 混合。回归应通过 8 行 × 6 项，回传 `anchors_2026.csv` 和 `donor_changes.csv`，后者应为 47/160 件换供体。第三条给出发布谱后的逐峰配对示例，历史 F3 应为净增 32 个真峰、其中困难峰 3 个、物种宏 FP 增加约 .694/谱。该工具也用于本轮新谱与换 IR 的评分导出。`evidence/replayed_2026` 为本包制备时实际重跑的参考输出。GPU 的 M2、Birth、底座和教师是本任务要编码、排程、跑分的工作；复用旧可用类，将真实 GPU 命令写入新运行目录。

## 文件和外部依赖

| 在哪里 | 用来做什么 |
|---|---|
| 本包 `configs/v2_next.yaml`、01/02/03 | 现行任务规格和接入配置。旧入口只接受 Sprint 1 协议。 |
| 本包 `evidence/SpecBridge-V2_CPU复算与重放包.zip`、`inputs/anchor_only/`、`tools/`、`checks/` | 小型可重放开发数据、归档代码、锚点校验与逐峰比较。无新种盲测标签。 |
| 本包 `refs/conclusion of gemini.md`、`refs/SpecBridge-V2_研究裁定与执行细则.md`、`refs/sprint1_source/` | Gemini 建议、前轮实测裁定、旧编码器/移位头与训练辅助代码。优先执行本轮规格。 |
| 实例已有 `work/specbridgex_s1_inputs`、四折及种子对应的 B/B_G/B200+50、旧证据目录 | 正式训练使用完整原生 IR、有效掩码、原供体/评分/划分与三种子对照；先映射已存在的路径。 |
| 实例 B 原始同折权重、CRD 理论缓存 | B 手术用对应 `fold_*/epoch_200/model.pth`，教师用原 `teacher_source/CRD_v1.0.1` 缓存。缺单项暂停该支，继续独立工作。 |
| **仅实例缺 Sprint 1 结果树或上下文才补发** `NN_for_Opt_SpecBridge-X_Sprint1_20261208.zip` | 原包顶层有 `execution/`、`identity/`、`support/` 与 `provenance/`；`execution/weight_paths.txt` 定位实例文件。最终已验证上下文含 `work/specbridgex_s1_inputs/dec07audit`。原始 B 的大权重和完整 CRD 仍以实例为准。 |

研究停止点为结果已锁定、证据表可复算、已写明仍待解决的问题。下一次写作单独开始。

# 公开快照复算

在仓库根目录运行以下命令。CPU 数值评分依赖根目录的 `requirements-replay.txt`。检查点前向需要 CPU PyTorch 2.5.1，绘图需要 Matplotlib 3.8.4。

```bash
python -I -B tools/replay_logphymoe.py --out replayed_logphymoe
python -I -B tools/replay_logphymoe.py --out replayed_logphymoe --checkpoints
python -I -B evidence/logphymoe-sprint-20261212/src/tie_audit.py
python -B evidence/logphymoe-sprint-20261212/src/figures.py
```

评分入口读取本快照的测量掩码、正式发布谱和冻结图库，重新计算四表、物种配对区间、真峰得失、缺带/噪声以及外部两个分母的统计。物理检查从供体掩码和 Raman 数据重建 20,952 个形变。权重检查加载 12 个四折重拟检查点，核对两个工作点与真实/置换 IR 共 2,560 次发布决策。平手检查列出中位位移与 RMS 位移两种排序的正式决策影响，实际为 0。

[文件目录及复算范围](../README.md) · [公开评分收据](../public_replay/VERIFIED.json) · [权重重放收据](../public_replay/CHECKPOINT_REPLAY.json) · [执行记录](EXECUTION_SUMMARY.md)

训练实现由 `src/fit.py`、`src/network.py` 和 `src/physics.py` 保存。整理后的合法训练张量与所有新增权重随快照发布。`src/common.py` 中用于从头重新构建候选的历史路径对应原完整工作区。完整 GPU 应用重跑还需[五个继承 B 权重](../configs/frozen_provenance/checkpoint_index.json)和原数据整理环境。原本机完整复核包的标识、容量与摘要见[发布范围](../PUBLICATION_SCOPE.json)。

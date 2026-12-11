# PhySpec-Bridge 执行规格与获准裁定

本轮 `physpec-final-11` 于 2026-12-09 完成，结果和解释见报告。此目录保存执行前的任务文本，实际有效的数值规则在 YAML 中登记，最后获准裁定覆盖早期冲突条款。[结果报告](../../reports/physpec-bridge.md) · [有效配置](../../configs/physpec_bridge_final.yaml)

| 材料 | 作用 |
|---|---|
| [最终冲刺技术规格](01_PhySpec-Bridge_最终冲刺技术规格.md) | 供体底图、动作原子、网络、经典对照、物理审计、外部队列与准出 |
| [启动指令](02_PhySpec-Bridge_Codex启动指令.md) | 四锚点、六项冒烟、单卡队列和逐臂回传 |
| [获准执行修订](execution-rulings.md) | Q 优先标定、K≤3、双无动作参照、物理侧表、唯一修复及外部获取规则 |

每预算 96 个点仅使用当前 11 个适配种的三组留种预测。先以未舍入的宏 FP 判断合规，再按 Q、召回、实际 FP、动作数和冻结平手规则决胜。冻结 c、w_mse、τ 后重拟 g，对面 11 种只评分。主发布 K≤3，K≤1/2 为同权同标定回放。

唯一科学修复只读取种子 2026、外折 0、S0′ 完整臂的训练侧三组记录，当前实际门控保留原版。该门控和代表锁定均有独立训练侧复核。[修复记录](../../evidence/physpec-bridge-20261209/result/scientific_repair.json) · [锁定复核](../../evidence/physpec-bridge-20261209/result/engineering/lock_replay/lock_comparison.json)

2026-12-09 的外部初筛按 Tier‑1/Tier‑2 登记，当时两层合格新种均为零。12 月 10 日锁定历史 IR 定量审计及 Table 4 主次比较，12 月 11 日按已签认的两例部署失败例外完成一次揭盲。[原初筛状态](../../evidence/physpec-bridge-20261209/result/external/registration_status.json) · [外部协议修订](../study-protocol.md) · [Table 4 结果](../../reports/table4-external.md)

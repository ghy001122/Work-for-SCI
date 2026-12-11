# 版本与证据索引

正文和表格取自公开仓库 [36f5673](https://github.com/ghy001122/Work-for-SCI/tree/36f5673e35fdb1362a87ae687919dbf24bda91a3)，对应 2026-12-11 的结果。此分支封存当时的科研信息，主分支以后发生的变更需要单独同步。

- 本分支的 [README](README.md) 和 [论文评审笔记](PAPER.md) 综合已发布的研究结果与待讨论的问题。研究解释、后续建议和实验实测分别标示。
- 下表中的 Markdown 保留原报告的结果，加入时间提示并重定向链接。CSV、JSON 和两份早期 YAML 按原文件字节保留。开发配置 physpec_bridge_final.yaml 仅移除机器专属的输出路径字段。开发期配置属于历史记录，外部准入和统计采用 [Table 4 修订协议](results/table4/protocol.json)。
- [四项逐种配对](results/table4/key_species.csv) 从[完整物种配对表](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/external/paired_species.csv)选取 640 行，保留物种、双臂数值与差值。仅取全质量、fp130。f1_vs_B 和 f1_vs_B_G 为 4A 的 direct、union、primary，左臂为 S4_B10。height_780 和 height_785 取 4B 中 S4_B10 的 height_error，左臂为校正，右臂为直接。每行对应一个物种在一项比较中的贡献。
- [小型核对程序](check_pairs.py) 从逐种配对值重算四项重点估计及区间。[公开仓库的完整评分复算](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/README.md)从逐观测评分或同版本 RRUFF 归档开始。两份 JSON 复算回执均来自完整发布。轻量分支省去预测数组、完整观测明细、二进制图和训练资产。
- 外部链接均用于追溯。理解主要结果及运行小型核对程序只需本分支文件。

| 本分支文件 | 固定来源 |
|---|---|
| [configs/physpec_bridge_final.yaml](configs/physpec_bridge_final.yaml) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/physpec_bridge_final.yaml) |
| [configs/spectrogen_s0_v32.yaml](configs/spectrogen_s0_v32.yaml) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/spectrogen_s0_v32.yaml) |
| [configs/task_spec.yaml](configs/task_spec.yaml) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/configs/task_spec.yaml) |
| [docs/background-and-methods.md](docs/background-and-methods.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/background-and-methods.md) |
| [docs/data-and-evidence.md](docs/data-and-evidence.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/data-and-evidence.md) |
| [docs/progress.md](docs/progress.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/progress.md) |
| [docs/research-rules.md](docs/research-rules.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/research-rules.md) |
| [docs/study-protocol.md](docs/study-protocol.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/docs/study-protocol.md) |
| [reports/physpec-bridge.md](reports/physpec-bridge.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/reports/physpec-bridge.md) |
| [reports/specbridge-v2.md](reports/specbridge-v2.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/reports/specbridge-v2.md) |
| [reports/specbridgex-sprint1.md](reports/specbridgex-sprint1.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/reports/specbridgex-sprint1.md) |
| [reports/spectrogen-v32.md](reports/spectrogen-v32.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/reports/spectrogen-v32.md) |
| [reports/table4-external.md](reports/table4-external.md) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/reports/table4-external.md) |
| [results/development/paired_contrasts.csv](results/development/paired_contrasts.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/tables/paired_contrasts.csv) |
| [results/development/representatives_by_seed.csv](results/development/representatives_by_seed.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/tables/representatives_by_seed.csv) |
| [results/development/representatives_seed_mean.csv](results/development/representatives_seed_mean.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-bridge-20261209/tables/representatives_seed_mean.csv) |
| [results/development/sprint1-flagships.csv](results/development/sprint1-flagships.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-flagships.csv) |
| [results/development/sprint1-verdict.csv](results/development/sprint1-verdict.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/sprint1-verdict.csv) |
| [results/development/v2_ablation_paired.csv](results/development/v2_ablation_paired.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/ablation_paired.csv) |
| [results/development/v2_confirmation_contrasts.csv](results/development/v2_confirmation_contrasts.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/confirmation_contrasts.csv) |
| [results/development/v2_matrix_2x2.csv](results/development/v2_matrix_2x2.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/specbridge-v2-20261209/execution/reports/matrix_2x2.csv) |
| [results/table4/Table4A.csv](results/table4/Table4A.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/tables/Table4A.csv) |
| [results/table4/Table4A_paired.csv](results/table4/Table4A_paired.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/tables/Table4A_paired.csv) |
| [results/table4/Table4B.csv](results/table4/Table4B.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/tables/Table4B.csv) |
| [results/table4/deployment_failures.csv](results/table4/deployment_failures.csv) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/external/deployment_failures.csv) |
| [results/table4/historical_ir_summary.json](results/table4/historical_ir_summary.json) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/historical_ir_summary.json) |
| [results/table4/observation_ledger.json](results/table4/observation_ledger.json) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/verification/observation_ledger.json) |
| [results/table4/original_members.json](results/table4/original_members.json) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/verification/original_members.json) |
| [results/table4/protocol.json](results/table4/protocol.json) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/protocol.json) |
| [results/table4/registration_status.json](results/table4/registration_status.json) | [主分支原件](https://github.com/ghy001122/Work-for-SCI/blob/36f5673e35fdb1362a87ae687919dbf24bda91a3/evidence/physpec-table4-20261211/external/registration_status.json) |

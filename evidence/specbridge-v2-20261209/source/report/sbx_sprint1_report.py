"""Build the Sprint 1 evaluation index from completed experiment receipts."""

import argparse
import csv
import json
from pathlib import Path


POINTS = ("raw050", "fp100", "fp130")
ARMS = ("F1", "F2", "F3", "F4")
B_CELLS = ("none/off", "raw/off", "raw/on", "schur/off", "schur/on", "shuffled/off", "shuffled/on")
MECHANISMS = ("shared_kernel", "birth_off", "free_residual", "nmf24")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits=5, signed=False):
    if value in ("", None):
        return "—"
    return format(float(value), f"{ '+' if signed else ''}.{digits}f")


def render_table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def a_row(row, point):
    field = lambda metric: row[f"{point}_{metric}"]
    raw = point == "raw050"
    return (row["model"], point, fmt(field("rmse")), fmt(field("peak_f1")), fmt(field("fp_per_spectrum"), 3),
            f"{field('hard341_tp')}/{field('hard341_n')}", fmt(100 * float(field("top1")), 2) + "%",
            fmt(field("delta_peak_f1"), signed=True), "审计" if raw else ("通过" if field("budget_eligible") == "1" else "未通过"),
            "—" if raw else field("n_infeasible_halves"))


def arm_tables(lines, run):
    gates = json_file(run / "p0_winners.json")
    lines.extend(["## P0 旗舰与强对照", "", "四折共 160 件、88 种。整谱 RMSE、峰 F1 与 FP/谱均按物种等权。"
                  "硬漏峰沿用 341 个固定历史事件。Raman-only Top-1 统计 72 个查询、38 种，先种内平均。"
                  "换 IR 的 F1 差为正确查询减固定草图下的异种查询。"])
    columns = ("方法", "工作点", "宏 RMSE", "宏峰 F1", "FP/谱", "硬漏峰找回", "Top-1", "换 IR 的 F1 差", "FP 预算", "不可达半折")
    render_table(lines, columns, [a_row(row, point) for row in table(run / "p0_race_live.csv") for point in POINTS])
    for point, outcome in gates["by_point"].items():
        winner = outcome["winner"] or "无达标者"
        frontier = "、".join(outcome["pareto"]) or "无预算合规臂"
        lines.append(f"- `{point}` 晋级结果为 **{winner}**。预算内帕累托前沿为 {frontier}。")
    lines.append("")
    verdict = table(run / "p0_verdict.csv")
    render_table(lines, ("方法", "工作点", "RMSE 差距¹", "Top-1 差距²", "FP", "双基线峰恢复", "同检索 M3", "同检索等权"),
                 [(r["arm"], r["operating_point"], fmt(r["rmse_gap_to_target"], signed=True),
                   fmt(100 * float(r["top1_gap_to_entry"]), 2, signed=True) + " pp",
                   *["通过" if r[k].lower() == "true" else "未通过" for k in
                     ("budget_pass", "frozen_peak_recovery_pass", "matched_M3_pass", "matched_equal_pass")]) for r in verdict])
    lines.extend(["¹ 距 0.1204 的 RMSE 差。² 距 >35% 的 Top-1 入口差。",
                  "", "物种配对表含冻结原谱 B/B_G、按工作点标定的 legacy 和 matched M3、等权及纯供体。"
                  "差值方向均为旗舰减对照，区间为单种子物种配对的描述性区间。",
                  "[逐项裁决](execution/sprint1/p0_verdict.csv) · [物种配对表](execution/sprint1/p0_paired_comparisons.csv) · "
                  "[Legacy](execution/sprint1/anchors/legacy/summary.csv) · " + " · ".join(
                      f"[matched {arm}](execution/sprint1/anchors/matched/{arm}/summary.csv)" for arm in ARMS)])
    return columns


def c_tables(lines, run, p1):
    lines.extend(["", "## C 线底座改造", "", "P0 各新臂四折、每折 750 次更新，Hygiene 原条件原损失格来自冻结 B200+50。"])
    gate = json_file(run / "C/hygiene/hygiene_gate.json")
    locations = ["pure1d", "physevo", "hygiene"]
    if p1:
        if gate["eligible"]:
            locations.extend(("p1-condition_only", "p1-loss_only"))
        locations.append("p1-pure1d-long")
    rows = []
    for key in locations:
        source = run / f"C/{key}"
        scores = {r["model"]: r for r in table(source / "summary.csv")}
        pairs = {}
        for r in table(source / "paired_intervals.csv"):
            if r["baseline"] == "B200plus50":
                pairs.setdefault(r["model"], {})[r["metric"]] = fmt(r["delta"], signed=True)
        for model, diffs in pairs.items():
            r = scores[model]
            rows.append((model, fmt(r["rmse"]), fmt(r["peak_f1"]), fmt(r["fp_per_spectrum"], 3),
                         diffs["rmse"], diffs["peak_f1"], diffs["fp_per_spectrum"]))
    render_table(lines, ("方法", "宏 RMSE", "宏峰 F1", "FP/谱", "ΔRMSE", "ΔF1", "ΔFP/谱"), rows)
    gate_text = "达到联合研发门槛" if gate["eligible"] else gate["on_ineligible"]
    lines.append(f"Hygiene 裁定为 **{gate_text}**。表中配对差均相对 B200+50。")
    if p1:
        lines.append("Pure-1D 的 200、250 读数累计更新分别为 3,000 次和 3,750 次。"
                     "续训恢复 P0 第 750 步的参数、Adam 和随机状态，再重启前 50 步线性预热至 5×10⁻⁴、余弦降至零的日程。")


def b_tables(lines, run):
    lines.extend(["", "## B 线教师与主动补窗", "", "理论端复核历史 43 条及 26 条亏秩记录。"
                  "现有留出按精确元素集合及重复谱代理分组，宽化学族、近同构与同源别名的充分排除仍待核验。"
                  "理论教师在单独端点支路计算。下表实测光谱为外折的固定重检口径。"])
    metrics = []
    for cell in B_CELLS:
        rows = table(run / f"B/{cell}/summary.csv")
        row, = [r for r in rows if float(r["stress"]) == 0 and r["repeat"] == ("mean_of_three" if cell.startswith("shuffled") else "1")]
        metrics.append((cell, fmt(row["rmse"]), fmt(row["peak_f1"]), fmt(row["fp"], 3), fmt(row["recall"]),
                        fmt(row["mode_shift_mae_cm"]), fmt(row["relative_error"])))
    render_table(lines, ("教师/PCGrad", "实测宏 RMSE", "实测宏峰 F1", "FP/谱", "实测宏召回", "计算频移 MAE", "计算导数相对误差"), metrics)
    obs = table(run / "observation/measured_window/summary.csv")
    render_table(lines, ("遮挡", "补窗策略", "补窗件数", "补窗前 RMSE", "补窗后 RMSE", "补窗前 F1", "补窗后 F1"),
                 [(f"{100*float(r['fraction']):.0f}%", r["policy"], r["n_replayed"], fmt(r["before_rmse"]), fmt(r["after_rmse"]),
                   fmt(r["before_peak_f1"]), fmt(r["after_peak_f1"])) for r in obs])
    lines.append("实测回放先遮挡，在可见段重归一并重检索，锁定动作后最多揭开一窗，再重新推理。"
                 "0% 为无窗可补参照。理论收益为计算代理，不可代替实测收益。 "
                 "[理论回放](execution/sprint1/observation/theory_window/summary.csv) · "
                 "[实测配对差](execution/sprint1/observation/measured_window/paired_policy_deltas.csv)")
    paired = [r for r in table(run / "observation/measured_window/paired_policy_deltas.csv") if float(r["fraction"]) > 0]
    if paired and all(float(r["bootstrap_lower"]) <= 0 <= float(r["bootstrap_upper"]) for r in paired):
        lines.append("学习选窗相对固定窗和随机窗的实测配对损失区间均跨零，当前回放尚未确立学习策略的优势。")
    supplemental = {
        "理论 IR 增秩对照": "observation/theory_window_rank_audit/summary.csv",
        "实测盲化审计": "observation/measured_window/blind_audit.json",
        "B 线同预算证据": "B-comparison/evidence_scope.json",
    }
    evidence = [f"[{label}](execution/sprint1/{path})" for label, path in supplemental.items() if (run / path).is_file()]
    if evidence:
        lines.extend(["", " · ".join(evidence)])


def report(args):
    run = args.evidence / "sprint1"
    p0 = (run / "P0_READY").is_file()
    p1 = (run / "P1_READY").is_file()
    lines = ["# SpecBridge-X Sprint 1 评估", "", f"种子 2026。P0 {'已发布' if p0 else '尚未发布'}，P1 {'已发布' if p1 else '尚未发布'}。"
             "独立队列只登记元数据，Raman 继续封存。", ""]
    if p0:
        columns = arm_tables(lines, run)
        c_tables(lines, run, p1)
        b_tables(lines, run)
    if p1:
        lines.extend(["", "## P1 机制旁支", "", "各臂共享 F3 的分折与预算协议。用相同工作点与 P0 F3 比较。"])
        lines.append("自由残差替换头有 1,393 个活跃参数，F3 的新生预测与峰中心微调各自使用一个头，合计 1,349 个参数，另有单独适配标量。"
                     "两者作为近容量对照解释。")
        rows = [table(run / f"mechanisms/{mechanism}/report/live_row.csv")[0] for mechanism in MECHANISMS]
        render_table(lines, columns, [a_row(row, point) for row in rows for point in POINTS])
        f3 = next(r for r in table(run / "p0_race_live.csv") if r["model"] == "F3")
        render_table(lines, ("旁支", "工作点", "ΔRMSE", "Δ宏峰 F1", "ΔFP/谱", "Δ硬漏峰找回"), [
            (row["model"], point, *[fmt(float(row[f"{point}_{key}"])-float(f3[f"{point}_{key}"]), digits, signed=True)
                                    for key, digits in (("rmse", 5), ("peak_f1", 5), ("fp_per_spectrum", 3), ("hard341_tp", 0))])
            for row in rows for point in POINTS[1:]])
        shared, no_birth, free, _ = rows
        delta_swap = "fp130_delta_peak_f1"
        lines.append(f"完整 F3、共享核和关闭新增三臂在 `fp130` 下的换 IR 差分别为 "
                     f"{fmt(f3[delta_swap], signed=True)}、{fmt(shared[delta_swap], signed=True)} 和 "
                     f"{fmt(no_birth[delta_swap], signed=True)}。共享核保留了查询信号，新增峰支路是当前峰恢复的重要来源。"
                     f"自由残差在同档找回 {free['fp130_hard341_tp']} 个硬漏峰。各臂实际 FP 不同，归因限于当前消融与工作点。")
    lines.extend(["", "## 重放与证据范围", "",
                  "1. 输入用主运行 `context.txt` 中的历史投影，冻结 B、B_G、B200+50 和原始分折。"
                  "数据清单在 `identity/`，训练集原始 IR 经原插值重放，独立 Raman 不进入投影流程。",
                  "2. AutoDL 项目根目录从已有运行时调用 `powershell -File scripts/autodl.ps1 Sync -Scope SpecBridgeXSprint1`，"
                  "再使用该不可变 `ContextId` 调用 `Start -TaskPath scripts/autodl_sbx_sprint1.sh` 复现实验。"
                  "B 线用修订版原生 ATen CPU 路径，七格预算各折 400 次实测更新。参见修复及接续脚本。",
                  "3. 六项实际冒烟、单卡调度测试、逐折记录、逐标本预测、预算阈值与评分证据见 `execution/`。"
                  "旧 oneDNN 数值故障原件在 `execution/sprint1/repair_evidence/`，有效 B 结果使用修订版。",
                  "4. 当前结论是种子 2026 的开发筛选。论文主张需要冻结选择后独立确认。", ""])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args())

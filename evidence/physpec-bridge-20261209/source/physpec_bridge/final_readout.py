"""Create a Chinese research readout from verified, frozen PhySpec-Bridge releases."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["seed", "arm", "point"]
BASE = ["rmse", "macro_f1", "actual_fp", "recall", "hard341", "top1"]
BUDGET = {"fp130": 1.30, "fp100": 1.00}
GATES = [("rmse", "RMSE", .122, -1), ("macro_f1", "F1", .195, 1),
         ("actual_fp", "FP", 1.30, -1), ("top1", "Top‑1", .3684, 1)]
REFS = {"no_action_same_cg": "同 c、g 关动作", "no_action_c1_same_g": "c=1、同 g 关动作",
        "no_query": "同容量无查询（独立标定）", "simple": "强简单代表"}
KEY_ARMS = {"PLS2", "1D-CNN-Bridge", "1D-VAE", "1D-ResUNet", "archive_B", "archive_B_G"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, float_precision="round_trip")


def fmt(value, places=5, signed=False):
    if pd.isna(value):
        return "NA"
    return format(float(value), ("+" if signed else "") + "." + str(places) + "f")


def percent(value):
    return "NA" if pd.isna(value) else fmt(100 * value, 2) + "%"


def interval(row):
    return "[" + fmt(row.lower, 6) + ", " + fmt(row.upper, 6) + "]"


def budget_label(fp, point):
    if point not in BUDGET or pd.isna(fp):
        return "原谱" if point == "original" else "—"
    return "合规" if fp <= BUDGET[point] else "超 " + fmt(fp - BUDGET[point], 6)


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", " / ").replace("\n", " ") for v in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers))] + [line(row) for row in rows])


def failed_gates(row):
    return [label for field, label, target, direction in GATES
            if pd.isna(row[field]) or direction * (row[field] - target) < 0]


def verified_scores(run, partial):
    race = read_csv(run / "race_live.csv")
    macro = race[race.scope == "macro"].set_index(KEY, verify_integrity=True)
    path = run / ("independent_replay.csv" if partial else "replay/from_625_spectra.csv")
    verified = read_csv(path)
    if partial:
        verified = verified[verified.status == "replayed"]
    else:
        receipt = read_json(run / "replay/VERIFIED.json")
        if (receipt.get("verified") is not True or receipt.get("intervals") != 4
                or receipt.get("mechanism_holm") != 4 or receipt["replayed_workpoints"] != len(verified)):
            raise ValueError("Final independent replay is incomplete")
    independent = verified.set_index(KEY, verify_integrity=True)
    if (not partial and set(independent.index) != set(macro.index)) or not len(independent):
        raise ValueError("Independent verification and race have different workpoint rosters")
    macro = macro.loc[independent.index].reset_index()
    np.testing.assert_allclose(macro[BASE], independent[BASE], rtol=0, atol=1e-10, equal_nan=True)
    if not ((macro.n_species == 88) & (macro.n_specimens == 160)
            & (macro.n_queries == 72) & (macro.n_query_species == 38)).all():
        raise ValueError("Unexpected specimen, species or retrieval denominator in race")
    return macro, race[race.scope == "direction"]


def six_metrics(rows):
    headers = ["方法", "种子", "工作点", "宏 RMSE", "宏 F1", "宏 FP/谱", "预算",
               "召回", "命中/341", "Top‑1", "正确−换 IR 的 F1"]
    out = []
    for r in rows.itertuples():
        label = {"whole_ir_input_swap": "整 IR", "fixed_foundation_query_ir": "固定底图"}.get(r.swap_kind, "归档")
        swap = "NA" if pd.isna(r.query_swap_delta_f1) else fmt(r.query_swap_delta_f1, 5, True) + "（" + label + "）"
        out.append([r.arm, r.seed, r.point, fmt(r.rmse, 6), fmt(r.macro_f1), fmt(r.actual_fp, 6),
                    budget_label(r.actual_fp, r.point), fmt(r.recall), int(r.hard341), percent(r.top1), swap])
    return table(headers, out)


def confirmation_section(run):
    c = read_csv(run / "confirmation.csv")
    contrasts = c[c.scope == "contrast"]
    first = contrasts[(contrasts.family == "primary") & (contrasts.point == "fp130")]
    second = contrasts[(contrasts.family == "mechanism") & (contrasts.point == "fp130")]
    expected = {"rmse", "macro_f1"}
    for frame, names, level in [(first, {"B", "B_G"}, .9875), (second, {"no_action_same_cg", "no_query"}, .95)]:
        if (len(frame) != 4 or set(zip(frame.comparator,frame.endpoint)) != {(n,e) for n in names for e in expected}
                or set(frame.n_species) != {88} or set(frame.level) != {level}
                or set(frame.seeds.astype(str)) != {"2026|2027|2028"}):
            raise ValueError("Invalid registered confirmatory contrast family")
    out = ["## 三种子配对确认", "差值统一为神经代表减参照。每种先平均三个匹配种子的差，随后按外折分层、种内配对重采样 10,000 次。F1 上升和 RMSE 下降为改善。"]
    rows = []
    for r in first.sort_values(["comparator","endpoint"]).itertuples():
        improved = r.upper < 0 if r.endpoint == "rmse" else r.lower > 0
        worse = r.lower > 0 if r.endpoint == "rmse" else r.upper < 0
        rows.append([r.comparator, r.endpoint, fmt(r.delta,6,True), interval(r),
                     "支持改善" if improved else ("支持变差" if worse else "区间含零")])
    out += ["### 四项 Bonferroni 主验证", table(["冻结参照","指标","配对差","双侧 98.75% 区间","结论"],rows)]
    both = all((r.upper < 0 if r.endpoint == "rmse" else r.lower > 0) for r in first.itertuples())
    out.append("四项区间均支持相对 B 与 B_G 的 RMSE、F1 双胜。" if both else "四项区间未同时支持相对 B 与 B_G 的 RMSE、F1 双胜。")
    rows = []
    for r in second.sort_values(["comparator","endpoint"]).itertuples():
        improves = (r.delta < 0 if r.endpoint == "rmse" else r.delta > 0)
        status = ("改善" if improves else "变差") if r.p_holm <= .05 else "未通过 Holm"
        rows.append([REFS[r.comparator], r.endpoint, fmt(r.delta,6,True), fmt(r.raw_p,6),
                     fmt(r.p_holm,6),status,fmt(r.actual_fp_candidate,6),fmt(r.actual_fp_reference,6)])
    out += ["### 四项机制检验", "物种配对双侧符号翻转 10,000 次，原始 p 采用蒙特卡洛加一，四项内作 Holm 调整。",
            table(["参照","指标","配对差","原始 p","Holm p","结论","神经 FP/谱","参照 FP/谱"],rows)]
    out += ["### 同检索与强简单参照", "同 c、g 关闭动作保留神经方法的留白；c=1 的对照在相同供体和 g 下恢复原幅度。两类差值分别回答动作本身和包括留白在内的总收益。下表的 95% 区间为描述性物种配对区间。"]
    rows=[]
    for r in contrasts[contrasts.comparator.isin(REFS)].sort_values(["point","comparator","endpoint"]).itertuples():
        rows.append([r.point,REFS[r.comparator],r.endpoint,fmt(r.delta,6,True),interval(r),
                     fmt(r.actual_fp_candidate,6),budget_label(r.actual_fp_candidate,r.point),
                     fmt(r.actual_fp_reference,6),budget_label(r.actual_fp_reference,r.point),fmt(r.delta_actual_fp,6,True)])
    out.append(table(["点位","参照","指标","差","95% 区间","神经 FP","神经预算","参照 FP","参照预算","ΔFP/谱"],rows))
    out.append("其余已验证参照的实际配对种子、区间及 FP 代价见 [全景配对表](confirmation.csv)。")
    return out


def readout_mechanism(run, macro, arms):
    out=["## 动作的峰级得失", "表内为种子 2026。逐件先做同一有效连续段内的一对一匹配，再统计新获或失去的真峰及未匹配预测峰。同检索总账覆盖 160 件，FP/谱按物种等权。"]
    p=read_csv(run/"action_paired.csv")
    valid=set(map(tuple, macro[KEY].to_numpy()))
    rows=[]
    for r in p[(p.arm.isin(arms)) & (p.seed==2026) & (p.band=="all")].sort_values(["arm","point","comparison"]).itertuples():
        if (r.seed,r.arm,r.point) not in valid:continue
        label=REFS.get(r.comparison,"正确 IR − 固定底图换 IR" if r.comparison=="correct_minus_swap" else r.comparison)
        rows.append([r.arm,r.point,label,int(r.gained),int(r.lost),int(r.net_tp),int(r.fp_cand),int(r.fp_ref),
                     fmt(r.macro_fp_cand,6),fmt(r.macro_fp_ref,6),fmt(r.delta_macro_fp,6,True),
                     f"{int(r.top1_entered)} / {int(r.top1_left)}"])
    if rows:
        out.append(table(["方法","点位","参照/干预","新增 TP","丢失 TP","净 TP","候选 FP 总数","参照 FP 总数",
                          "候选 FP/谱","参照 FP/谱","ΔFP/谱","检索进 / 出"],rows))
    if arms:
        utility=lambda f,rmse:(f-.18)/.02+(.122-rmse)/.002
        tag=macro[(macro.seed==2026)&(macro.point=="fp130")].set_index("arm")
        costs=[]
        for arm in sorted(arms):
            r=tag.loc[arm]
            candidate=utility(r.macro_f1,r.rmse)
            neural_off=arm.replace("_full","_none")
            linear="linear_"+("S4" if "_S4_" in arm else "S0p")+"_B10_full"
            matched=[("同 c、g 关动作",r.action_net_delta_macro_f1/.02-r.action_net_delta_rmse/.002,r.action_net_ref_actual_fp)]
            for other in [linear,neural_off]:
                if other in tag.index:
                    t=tag.loc[other]
                    matched.append((other,candidate-utility(t.macro_f1,t.rmse),t.actual_fp))
            for other,diff,ref_fp in matched:
                costs.append([arm,other,fmt(diff,4,True),fmt(r.actual_fp,6),fmt(ref_fp,6),fmt(r.actual_fp-ref_fp,6,True)])
        out.extend(["种子 2026 的 fp130 外折配对比较同时给出 Q 增益与实际 FP 代价。Q 将 .02 的 F1 增量和 .002 的 RMSE 降幅赋予相同权重。",
                    table(["方法","参照","ΔQ","方法 FP/谱","参照 FP/谱","ΔFP/谱"],costs)])
    out.append("带内收支及共同真峰中心误差见 [峰级账](action_paired.csv)。[K 上限与线型回放](k_line_shape_replay.csv) 使用相同权重和标定。[FROC](froc.csv) 分开扫描固定谱的检峰突出度与固定突出度 .10 下的动作门，两条曲线分别标出冻结点。")
    return out


def shape_section(run, arms, checked):
    source=read_csv(run/"baseline_physics.csv")
    si=read_csv(run/"baseline_physics_si.csv")
    rows=[]
    for r in source[(source.fold.astype(str)=="all") & (source.seed==2026) & source.arm.isin(arms)].sort_values(["arm","point"]).itertuples():
        if (r.seed,r.arm,r.point) not in checked or (r.arm.startswith("archive_") and r.point!="original"):continue
        sub=si[(si.arm==r.arm)&(si.point==r.point)&(si.seed==r.seed)&(si.fold.astype(str)=="all")]
        if len(sub)!=1:raise ValueError("Missing SI shape score for "+r.arm)
        s=sub.iloc[0]
        rows.append([r.arm,r.point,fmt(r.sigma_pred_over_sigma_true),f"{int(r.sigma_pred_over_sigma_true_n_specimens)} / {int(r.sigma_pred_over_sigma_true_n_species)}",
                     fmt(r.appd_matched_cm,3),f"{int(r.n_matched_peaks)} / {int(r.n_true_peaks)}",
                     fmt(r.pearson_r),fmt(r.derivative_r),fmt(r.sam_rad),fmt(s.si_height_js),fmt(s.si_fwhm_js)])
    return ["## 物理与形状", "预测/真谱标准差比在共同有效域逐件计算并按种等权，真谱方差为零记 NA。APPD 为主评分中共同命中峰的中心绝对误差；其覆盖量与误差并列。SAM 单位为 rad。SI 两列分别为峰高、半突出度宽的 JS 散度，SI 检峰采用 height .05、prominence .02。",
            table(["方法","点位","标准差比","有效件 / 种","APPD cm⁻¹","匹配峰 / 真峰","Pearson r","差分 r","SAM","SI 峰高 JS","SI 峰宽 JS"],rows),
            "所有方法、各折及有效分母可由[主形状表](baseline_physics.csv)和 [SI 侧表](baseline_physics_si.csv)复核。"]


def frozen_ablations(run, lock):
    name=lock["neural_arm"]
    line=read_csv(run/"k_line_shape_replay.csv")
    one=line[(line.seed==2026)&(line.arm==name)&(line.point=="fp130")]
    expected={"K3","K1","K2","same_actions_gaussian","all_off","rawU0"}
    if len(one)!=len(expected) or set(one["replay"])!=expected:
        raise ValueError("Locked K/line-shape replay lacks one of the prespecified readings")
    entries=[]
    for r in one.itertuples():
        entries.append([r.replay,fmt(r.rmse,6),fmt(r.macro_f1),fmt(r.actual_fp,6),int(r.hard341),percent(r.top1)])
    out=["### 锁定代表的机制回放",
         f"{name} 在种子 2026、fp130 上使用同一组已学习权重。K1、K2 继承 K3 的标定；Gaussian 使用相同已选动作，仅替换线型。",
         table(["读出","RMSE","F1","FP/谱","命中/341","Top‑1"],entries)]
    for path,title in [("harmonic_ablation.csv","同容量同步数，显式谐波窗减去谐波窗"),
                       ("no_query_sensitivity.csv","冠军参数回放无查询权重")]:
        if not (run/path).exists():
            out.append(f"{title}的实测记录待核。")
            continue
        data=read_csv(run/path)
        rows=data[(data.seed==2026)&(data.arm==name)&(data.point=="fp130")&
                  (data.scope=="macro")&data.endpoint.isin(["rmse","macro_f1","actual_fp"])]
        if rows.empty:raise ValueError("Missing locked 2026 fp130 macro ablation in "+path)
        labels={"explicit_seven_windows_minus_harmonic_removed":"完整 − 去谐波",
                "neural_minus_noquery_at_champion_settings":"神经 − 无查询（冠军参数）",
                "noquery_champion_settings_minus_independent_settings":"无查询（冠军参数 − 独立标定）"}
        values=[[labels.get(r.comparison,r.comparison),r.endpoint,fmt(r.delta,6,True),
                 "["+fmt(r.lower95,6)+", "+fmt(r.upper95,6)+"]",fmt(r.candidate_actual_fp,6),fmt(r.reference_actual_fp,6)]
                for r in rows.itertuples()]
        out.extend([title+"，描述性物种配对 95% 区间。",
                    table(["比较","指标","差","95% 区间","候选 FP","参照 FP"],values)])
    return out


def external_section(run):
    e=read_json(run/"external/registration_status.json")
    n1,n2,events,seals=(e[k] for k in ("strict_verified_species","tier2_verified_unique_species","unblind_events","primary_prediction_seals"))
    if events not in (0,1) or (events and (seals!=10 or (n1<10 and n2==0))):
        raise ValueError("Unexpected external unblinding/seal counts")
    out=["## 外部队列",f"元数据登记 {e['metadata_specimens']} 件。Tier‑1 有 {n1} 个合格新种，Tier‑2 有 {n2} 个独有合格新种。已封存预测角色 {seals}/10，揭盲 {events} 次。"]
    acquisition=read_json(run/"external/acquisition.json")
    forbidden=[r for r in acquisition.get("requests",[]) if r.get("status")==403]
    if forbidden:
        out.append(f"获取日志记录 {len(forbidden)} 个 403 响应，合法本地缓存"+("已使用。" if acquisition.get("cache_manifest") else "未登记。")+" [获取日志](external/acquisition.json)")
    if not events:
        out.append("队列继续封存，本轮没有独立新种的效果读数。" if n1<10 and n2==0 else "队列尚未揭盲，外部确认待完成。")
    else:
        scores=read_csv(run/"external_blind.csv")
        main=scores[(scores.point=="fp130") & scores.role.isin(["locked_neural","locked_simple","B","B_G"])]
        rows=[[r.tier,int(r.wavelength_nm),r.role,r.readout,int(r.n_species),int(r.n_specimens),
               fmt(r.rmse),fmt(r.macro_f1),fmt(r.actual_fp),fmt(r.recall)] for r in main.itertuples()]
        out.append("Tier‑1 达到严格主队列门槛。" if n1>=10 else "本次仅作分层描述性评估，Tier‑1 与 Tier‑2 分表、分波长报告。")
        out.append(table(["层","激发 nm","角色","读出","种","件","RMSE","F1","FP/谱","召回"],rows))
        out.append("完整角色、工作点、共同峰高度比分母及 Placzek 对照见[外部盲测表](external_blind.csv)。独立 341 峰和检索参考库均不适用。")
    out.append("入组排除、历史接触与盲态见[登记名册](external_registry.csv)和[状态收据](external/registration_status.json)。")
    return out


def render_readout(run, partial=False):
    """Render from archived tables. Partial mode reports replayed workpoints without final claims."""
    run=Path(run)
    macro,directions=verified_scores(run,partial)
    valid=set(map(tuple,macro[KEY].to_numpy()))
    lock=None if partial else read_json(run/"lock_physpec.json")
    s=read_json(run/"smoke/SIX_PASS.json")
    anchors=read_csv(run/"anchors/anchor_replay.csv")
    if s.get("passed") is not True or len(s["checks"])!=6 or len(anchors)!=4 or set(anchors.status)!={"replayed"}:
        raise ValueError("Four old workpoints and six wiring checks must pass first")
    focus=(set(macro.loc[macro.arm.str.startswith("PhyPeak-Net_") & macro.arm.str.endswith("_full"),"arm"])
           if partial else {lock["neural_arm"],lock["simple_arm"]})
    out=["# PhySpec-Bridge 研究评估", ("本表是逐臂快照。双代表与三种子确认尚待正式签收。" if partial else
             f"训练侧锁定神经代表 **{lock['neural_arm']}**、强简单代表 **{lock['simple_arm']}**。"
             f"88 种部署配方为 **{lock['deployment']['arm']}**。"),
         f"本次独立重算核对了 {len(macro)} 个方法、种子与工作点组合。开发库为 160 件、88 种，每个外折用 66 种拟合，22 种分为 11/11 双向适配与评分。预算用未舍入的物种宏 FP/谱判定，fp130 为主、fp100 为次。"]
    if not partial:
        expected={(s,a,p) for s in (2026,2027,2028) for a in focus|{lock["no_query_arm"]} for p in BUDGET}
        if not expected<=valid:raise ValueError("Verified spectra for one or both representatives are missing")
        z=macro[(macro.arm==lock["neural_arm"]) & (macro.point=="fp130")].set_index("seed").sort_index()
        t=macro[(macro.arm==lock["simple_arm"]) & (macro.point=="fp130")].set_index("seed").sort_index().loc[z.index]
        out+=["## 主要结果",
              f"在三个匹配种子的 fp130 工作点，神经代表平均宏 RMSE 为 **{fmt(z.rmse.mean(),6)}**、宏 F1 为 **{fmt(z.macro_f1.mean())}**、宏 FP/谱为 **{fmt(z.actual_fp.mean(),6)}**。相对强简单代表，配对均值差分别为 {fmt((z.rmse-t.rmse).mean(),6,True)}、{fmt((z.macro_f1-t.macro_f1).mean(),6,True)} 和 {fmt((z.actual_fp-t.actual_fp).mean(),6,True)}。",
              f"保持供体、c 和 g 并关闭动作后，以神经代表减去该参照计，恢复动作带来的平均 ΔRMSE 为 {fmt(z.action_net_delta_rmse.mean(),6,True)}、ΔF1 为 {fmt(z.action_net_delta_macro_f1.mean(),6,True)}；参照的宏 FP/谱为 {fmt(z.action_net_ref_actual_fp.mean(),6)}。固定供体换 IR 时，正确查询减换 IR 的平均 ΔF1 为 {fmt(z.query_swap_delta_f1.mean(),6,True)}。"]
        repair=read_json(run/"scientific_repair.json")
        if lock["scientific_repair"]!=repair["repair"]:raise ValueError("Lock disagrees with registered repair")
        selection=[]
        for kind,label in [("neural","神经"),("simple","强简单")]:
            role=lock[kind]
            selection.append([label,role["arm"],fmt(role["Q"]),fmt(role["actual_fp"],6),budget_label(role["actual_fp"],"fp130")])
        out += ["## 代表选择与一次修复", "锁模只使用各外折 66 种内的三组留种记录，重复物种先在种内平均。下表为训练侧锁定读数，后文分列外折表现。部署属于开发后锁定。",
                table(["代表","方法","训练侧 Q","训练侧宏 FP/谱","预算"],selection)]
        improved=sum(g["improved"] for g in repair["groups"])
        collapsed=sum(g["collapsed"] for g in repair["groups"])
        out.append(f"2026、外折 0、S0′ 完整臂的三个训练侧留种组中，额外异种保留席改善覆盖 {improved}/3 组，满足首选塌缩与效用条件 {collapsed}/3 组。预注册门控选择 **{repair['repair']}**。"
                   +("修复版其余三折及其合并分数按开发探索解释。" if repair["changes"] else "原注册配置保留。")
                   +" [锁定记录](lock_physpec.json) · [修复证据](scientific_repair.json)")
        audit_path=run/"engineering/lock_replay/lock_comparison.json"
        if audit_path.is_file():
            audit=read_json(audit_path)
            if audit["status"]!="same_selection" or any(audit["representatives"][k]["replayed_arm"]!=lock[k+"_arm"] for k in ("neural","simple")):
                raise ValueError("Independent CPU lock reproduction differs from the formal lock")
            out.append(f"从训练侧三组留种谱独立重放 {audit['selected_fold_checkpoints']} 个臂折检查点，"
                       f"{audit['changed_checkpoints']} 个改变。代表与各折选择一致，锁定字段最大绝对差 {audit['max_abs_selection_field_difference']:.3g}。"
                       "合法内折 B 缺失时，B10 与对应 LP10 共同使用低通代理，其代表选择按预注册同分规则处理。"
                       " [独立锁模复核](engineering/lock_replay/lock_comparison.json)")
    primary=macro[(macro.point=="fp130")&macro.arm.isin(focus)].sort_values(["arm","seed"])
    gates=[]
    for _,r in primary.iterrows():
        misses=failed_gates(r)
        gates.append([r.arm,int(r.seed),fmt(r.rmse,6),fmt(r.macro_f1),fmt(r.actual_fp,6),percent(r.top1),
                      "四项达标" if not misses else "未达 " + "、".join(misses)])
    out+=["## 工程验收", "每行分别判断同一工作点发布的整谱。门槛为 RMSE ≤ .122、峰 F1 ≥ .195、宏 FP/谱 ≤ 1.30、Top‑1 ≥ 36.84%。",
          table(["方法","种子","宏 RMSE","宏 F1","宏 FP/谱","Top‑1","同谱四项结论"],gates)]
    if not partial:
        for name in (lock["neural_arm"],lock["simple_arm"]):
            frame=primary[primary.arm==name]
            hits=[str(r.seed) for _,r in frame.iterrows() if not failed_gates(r)]
            out.append(f"**{name}** 三种子中 {len(hits)}/3 次同时达到四项工程门槛。"+("达标种子为 "+ "、".join(hits)+"。" if hits else ""))
        out+=confirmation_section(run)
    out+=["## 同谱工作点", "峰突出度 .10、匹配容差 8 cm⁻¹。F1 在种内合计 TP、FP、FN 后对物种等权。341 是固定困难真峰数；Top‑1 使用 72 个查询、38 种。换 IR 栏按方法注明固定底图与整输入干预。"]
    if not partial:
        panel=macro[macro.arm.isin(focus)&macro.point.isin(BUDGET)].sort_values(["arm","seed","point"],ascending=[True,True,False])
        out += ["### 双代表逐种子",six_metrics(panel)]
    candidates=macro[(macro.seed==2026) & (~macro.arm.str.startswith("archive_") | macro.arm.isin({"archive_B","archive_B_G","archive_B200plus50"}))]
    out+=["### 注册候选、经典网络与冻结基线（2026）",six_metrics(candidates.sort_values(["arm","point"],ascending=[True,False]))]
    archival=macro[(macro.seed==2026)&macro.arm.str.startswith("archive_")&macro.point.isin(BUDGET)]
    if len(archival):
        out+=["### 归档供体与同检索对照（2026）",six_metrics(archival.sort_values(["arm","point"],ascending=[True,False]))]
    out.append("各方法的逐折、逐种及方向评分见[完整成绩](race_live.csv)。主、次预算分开；raw050 仅在有相应发布门的历史方法适用。")
    assess=macro[(macro.seed==2026)&macro.arm.isin(focus)&macro.point.isin(BUDGET)]
    budget_rows=[]
    for r in assess.sort_values(["arm","point"],ascending=[True,False]).itertuples():
        group=directions[(directions.arm==r.arm)&(directions.point==r.point)&(directions.seed==r.seed)]
        if group.empty:continue
        if len(group)!=8:raise ValueError(f"Incomplete 11/11 direction records for {r.arm}/{r.point}")
        observed=group.adaptation_feasible.dropna().astype(str).str.lower()
        infeasible=f"{(observed=='false').sum()}/{len(observed)}" if len(observed) else "NA"
        budget_rows.append([r.arm,r.point,infeasible,f"{(group.actual_fp>BUDGET[r.point]).sum()}/8",
                            fmt(r.actual_fp,6),budget_label(r.actual_fp,r.point)])
    if budget_rows:
        out+=["### 11/11 方向预算", "每档 96 个动作点仅用适配侧三组折外预测标定。按未舍入 FP 筛合规点后最大化 Q，同分依次看召回、FP 与动作数；对面 11 种只评分。评分总合规与方向超支分别列账。",
              table(["方法","点位","适配超支方向","评分超支方向","合并 FP/谱","合并预算"],budget_rows)]
    all_actions=set(macro.loc[(macro.seed==2026)&macro.arm.str.startswith(("PhyPeak-Net_","PeakAct-Attn_"))&macro.arm.str.contains("_full"),"arm"])
    out+=readout_mechanism(run,macro,all_actions)
    if not partial:
        out+=frozen_ablations(run,lock)
    out+=shape_section(run,focus|KEY_ARMS,valid)
    out+=external_section(run)
    arows=[[r.foundation,r.point,fmt(r.rmse,6),fmt(r.macro_f1),fmt(r.actual_fp,9),budget_label(r.actual_fp,r.point)] for r in anchors.itertuples()]
    out+=["## 回归与复核入口",f"已在 {s.get('device','登记设备')} 通过六项公共冒烟，并重放四个归档工作点。",
          table(["底图","归档点","RMSE","F1","实际 FP/谱","预算"],arows),
          "候选来源、截顶及独有覆盖见[种等权可达性](candidate_reach_species_equal.csv)。关键运行证据包括[标定格](calibration_grid.csv)、[训练曲线](convergence.csv)及[按实际设备测得的时延和显存](efficiency.csv)。"]
    if (run/"final_side/frozen_branch_receipts.csv").exists():
        out.append("CRD、缺带、风险分流、少配对和既有底座从[冻结支线收据](final_side/frozen_branch_receipts.csv)追溯；其中的实验归属原运行。")
    if not partial:
        eff=read_csv(run/"efficiency.csv")
        measurements=eff[eff.arm.isin(focus|{"archive_B","archive_B_G"}) & (eff["mode"]=="end_to_end")]
        if len(measurements):
            latency=[]
            for r in measurements.sort_values("arm").itertuples():
                gpu=getattr(r,"peak_gpu_allocated_bytes",np.nan)
                memory="NA" if pd.isna(gpu) else fmt(gpu/(1024**2),1)
                reason=getattr(r,"reason","")
                latency.append([r.arm,getattr(r,"device","NA"),fmt(r.p50_ms,3),fmt(r.p95_ms,3),memory,
                                fmt(getattr(r,"trainable_parameters",np.nan),0),"" if pd.isna(reason) else str(reason)])
            out+=["### 端到端效率", "计时采用 batch=1，预热 30 次、随后测量 200 次。显存为峰值已分配量，单位 MiB。",
                  table(["方法","设备","p50 ms","p95 ms","峰值显存","可训练参数","缺项原因"],latency)]
        out.append("逐标本发布谱、数值工作点和统计复算的核验结果见[625 点谱重算表](replay/from_625_spectra.csv)、[复算工作点](replay/workpoint_audit.csv)与[独立确认收据](replay/VERIFIED.json)。")
    return "\n\n".join(out)+"\n"


def write_readout(run, destination=None):
    """Write the final report atomically only after its complete offline verification."""
    run=Path(run)
    dest=Path(destination) if destination is not None else run/"RESULTS.md"
    content=render_readout(run)
    with tempfile.NamedTemporaryFile(mode="w",dir=dest.parent,encoding="utf-8",delete=False) as f:
        f.write(content)
        tmp=f.name
    os.replace(tmp,dest)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--preview",action="store_true",help="Print an explicitly partial, read-only progress snapshot")
    args=parser.parse_args()
    if args.preview:
        print(render_readout(args.run,partial=True))
    else:
        print(write_readout(args.run,args.out))

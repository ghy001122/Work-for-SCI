"""Score frozen training OOF predictions on the 2026 roster. CPU: NumPy + SciPy.
python race_report.py --root dec07audit --model C=correct.npz --query-swap C=swapped.npz --out scores
A named input can also select a nondefault array with NAME=FILE.npz::KEY.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def named_files(args):
    result = {}
    for arg in args:
        name, sep, spec = arg.partition("=")
        path, marker, key = spec.partition("::")
        if not (sep and name.strip() and path and (not marker or key)) or name in result:
            raise ValueError(f"Expected unique NAME=FILE[::KEY], received {arg}")
        result[name] = (Path(path), key or "pred")
    return result


def validated_ledger(rows, identity):
    events = {}
    for row in rows:
        sid = row["sample_id"]
        if identity.get(sid) != (row["species"], int(row["fold"])):
            raise ValueError(f"Ledger species/fold mismatch: {sid}")
        event = sid, float(row["true_cm"])
        if event in events:
            raise ValueError(f"Duplicate true peak in ledger: {event}")
        events[event] = row
    return events


def retrieval(pred, truth, queries, tag):
    ids, sp, fold, y, mask = [truth[k] for k in ("sample_id", "species", "fold", "raman", "raman_mask")]
    out = []
    for f in sorted(set(fold)):
        gallery = sorted((i for i in range(len(ids)) if fold[i] == f and ids[i] not in queries),
                         key=lambda i: sp[i])
        if len(gallery) != len(set(sp[gallery])) or len(gallery) != 22:
            raise ValueError("Each fold must have one distinct measured reference for each of 22 species")
        support = mask[gallery].all(0)
        g = y[gallery][:, support].astype(float)
        norm = np.linalg.norm(g, axis=1)
        if not np.all(norm > 0):
            raise ValueError("Empty gallery reference or support")
        g /= norm[:, None]
        for i in np.flatnonzero(fold == f):
            if ids[i] not in queries:
                continue
            v = pred[i, support].astype(float)
            target = np.flatnonzero(sp[gallery] == sp[i])
            if len(target) != 1 or not np.isfinite(v).all():
                raise ValueError(f"Unscorable gallery query {ids[i]}")
            size = np.linalg.norm(v)
            rank = None
            if size:
                order = np.argsort(-(g @ (v / size)), kind="stable")
                rank = int(np.flatnonzero(order == target[0])[0] + 1)
            out.append(dict(**tag, sample_id=ids[i], species=sp[i], fold=int(f), rank=rank,
                            support_bins=int(support.sum()),
                            **{f"top{k}": int(rank is not None and rank <= k) for k in (1, 3, 5)}))
    groups = sorted({r["species"] for r in out})
    summary = {"n_gallery_queries": len(out), "n_gallery_query_species": len(groups)}
    for k in (1, 3, 5):
        summary[f"top{k}"] = np.mean([
            np.mean([r[f"top{k}"] for r in out if r["species"] == s]) for s in groups])
    return out, summary


def markdown_report(summaries, contrasts, out):
    def display(value):
        if value is None:
            return "—"
        return f"{value:.4f}"

    lines = [
        "# 训练集四折 OOF 六联战报", "",
        "主谱形与峰指标覆盖 160 件、88 种。检索使用其中 72 条查询、38 种，每折 22 个实测 Raman 参考。"
        "评分固定 2026 训练名册及困难峰台账。", "",
        "| 方法 | 输入 | RMSE ↓ | 重检 F1 ↑ | FP/谱 ↓ | 图库 Top1 ↑ | Top3 | Top5 | 困难命中 / 341 | 正确减错配 ΔF1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        name = r["model"].replace("|", "&#124;").replace("\n", " ")
        label = "原查询" if r["condition"] == "correct" else "单换查询 IR"
        values = (display(r[k]) for k in ("rmse", "peak_f1", "fp_per_spectrum", "top1", "top3", "top5"))
        lines.append("| " + " | ".join((name, label, *values, f"{r['hard341_tp']} / 341",
                                       display(r["delta_peak_f1"]))) + " |")
    lines += ["", "### 显式查询 IR 的配对干预", "",
              "按同一标本先求得正确与错配输入的独占命中，再累计困难层变化。"
              "F1 和困难召回区间分别重抽全部 88 种和有困难峰的物种，均为 10,000 次普通配对 bootstrap 的描述性 95% 区间。", "",
              "| 方法 | ΔF1 [95%] | 困难峰正确独有 / 错配独有 | 困难净变化 / 341 | 种等权困难召回差 [95%] |",
              "|---|---:|---:|---:|---:|"]
    for row in contrasts:
        name = row["model"].replace("|", "&#124;").replace("\n", " ")
        if not row["query_swap_present"]:
            lines.append(f"| {name} | — | — | — | — |")
            continue
        def interval(key):
            return f"{display(row[key])} [{display(row[key+'_lo95'])}, {display(row[key+'_hi95'])}]"
        lines.append(f"| {name} | {interval('delta_peak_f1')} | {row['hard341_correct_only']} / "
                     f"{row['hard341_swap_only']} | {row['delta_hard341_tp']:+d} / 341 | "
                     f"{interval('delta_hard341_macro_recall')} |")
    lines += ["", "Raman 真值有效区逐标本计算 RMSE，再种内平均、种间等权。各物种合计 TP/FP/FN 后求 F1。"
              "每谱误报以种内 FP 总数除以该种标本数，再对物种等权。"
              "峰突出度 0.10，最小峰距与一对一容差均为 8 cm⁻¹。", "",
              "所有行都来自各自的同一份冻结谱。单换 IR 由生成器保证固定权重、图库、供体身份及双草图；"
              "评分只验证可从预测归档观察的标本、物种、折、坐标、可选掩码与成对元数据。", "",
              "summary.csv 同时列出 465 层和 599 层，events.csv 中的 794 个固定真峰可追溯每次匹配。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="extracted dec07audit root")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=FILE[::KEY]")
    parser.add_argument("--query-swap", action="append", default=[], metavar="NAME=FILE[::KEY]",
                        help="same IDs/checkpoint/drafts/donor; only visible query IR and its mask changed")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    normal = named_files(args.model)
    swap = named_files(args.query_swap)
    if swap.keys() - normal.keys():
        parser.error("Every --query-swap must have a corresponding --model")
    kit = args.root / "work/s0-v32-20261202/SpectroGen_S0"
    sys.path.insert(0, str(kit.resolve()))
    from score_s0 import join_predictions, score
    from reference_metrics import _peak_centres
    from weak_proposals import match

    base = args.root / "runs/autodl"
    s0 = base / "s0-v32-seed2026-20261202-oof"
    with np.load(kit / "train_with_source_params.npz", allow_pickle=False) as data:
        if "split" not in data or set(data["split"]) != {"train"}:
            raise ValueError("Only the archived train OOF roster is supported")
        truth = {k: data[k] for k in ("sample_id", "species", "fold", "raman_axis", "raman", "raman_mask")}
    ids, sp, folds, grid, y, masks = truth.values()
    if (len(ids), len(set(ids)), len(set(sp))) != (160, 160, 88):
        raise ValueError("Unexpected training roster")
    identity = {sid: (s, int(f)) for sid, s, f in zip(ids, sp, folds)}
    if any(len(set(folds[sp == s])) != 1 for s in set(sp)):
        raise ValueError("Species crosses outer folds")
    all_events = validated_ledger(read_rows(s0 / "double_miss/peak_events.csv"), identity)
    expanded = validated_ledger(read_rows(s0 / "donor_comparison/expanded_strata.csv"), identity)
    layers = {
        "hard341": {e for e, r in expanded.items() if r["expanded_neighbor"] == "0"},
        "no_neighbor465": {e for e, r in all_events.items() if r["layer"] == "no_neighbor"},
        "double_miss599": {e for e, r in all_events.items() if r["b_hit"] == r["donor_hit"] == "0"},
    }
    if (len(all_events), *map(len, layers.values())) != (794, 341, 465, 599):
        raise ValueError("Frozen 2026 event strata differ")
    if set(expanded) != layers["no_neighbor465"] or not layers["no_neighbor465"] <= layers["double_miss599"]:
        raise ValueError("Inconsistent archived event strata")
    segments = []
    recovered = set()
    for i, sid in enumerate(ids):
        sample_segments = []
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, masks[i], False])).reshape(-1, 2):
            t = _peak_centres(y[i, lo:hi], grid[lo:hi], .10, 8.)
            recovered.update((sid, float(w)) for w in t)
            sample_segments.append((lo, hi, t))
        segments.append(sample_segments)
    if recovered != set(all_events):
        raise ValueError("Re-detected true peak IDs disagree with frozen scoring ledger")
    rank_rows = read_rows(base / "s3-ablations-20261202/retrieval/query_ranks.csv")
    queries = {r["sample_id"] for r in rank_rows}
    if (len(queries), len({identity[s][0] for s in queries})) != (72, 38):
        raise ValueError("Unexpected retrieval query roster")
    if any(identity[r["sample_id"]] != (r["species"], int(r["fold"])) for r in rank_rows):
        raise ValueError("Retrieval roster has inconsistent IDs")

    all_samples, all_species, all_ranks, all_hits, summaries, contrasts = [], [], [], [], [], []
    for name, model_file in normal.items():
        conditions = {"correct": model_file}
        if name in swap:
            conditions["query_swapped"] = swap[name]
        states = {}
        metas = {}
        for condition, (path, key) in conditions.items():
            pred, fraction = join_predictions(path, key, truth, ids, sp, folds)
            if fraction != 0:
                raise ValueError("This fixed 341-event roster requires the complete-IR condition")
            with np.load(path, allow_pickle=False) as packed:
                metas[condition] = {k: str(packed[k].item()) for k in ("seed", "variant") if k in packed}
            tag = dict(model=name, condition=condition)
            samples, species_rows, summary = score(y, grid, masks, ids, sp, folds, pred, tag)
            hits = set()
            for i, sample in enumerate(samples):
                emitted = []
                for lo, hi, t in segments[i]:
                    p = _peak_centres(pred[i, lo:hi].astype(float), grid[lo:hi], .10, 8.)
                    found = match(t, p)
                    if found:
                        emitted.extend((ids[i], float(t[j])) for j in sorted(found))
                if len(emitted) != sample["tp"]:
                    raise ValueError(f"Peak attribution disagrees with official score at {ids[i]}")
                hits.update(emitted)
            ranks, rsum = retrieval(pred, truth, queries, tag)
            summary.update(rsum)
            for layer, events in layers.items():
                total_by_id, hit_by_id = defaultdict(int), defaultdict(int)
                for sid, centre in events:
                    total_by_id[sid] += 1
                    hit_by_id[sid] += int((sid, centre) in hits)
                for row in samples:
                    sid = row["sample_id"]
                    row[layer + "_tp"], row[layer + "_n"] = hit_by_id[sid], total_by_id[sid]
                ratios = []
                for row in species_rows:
                    same = ids[sp == row["species"]]
                    count = sum(total_by_id[sid] for sid in same)
                    nhit = sum(hit_by_id[sid] for sid in same)
                    row[layer + "_tp"], row[layer + "_n"] = nhit, count
                    if count:
                        ratios.append(nhit / count)
                summary[layer + "_tp"] = len(hits & events)
                summary[layer + "_n"] = len(events)
                summary[layer + "_event_recall"] = len(hits & events) / len(events)
                summary[layer + "_macro_recall"] = float(np.mean(ratios))
                summary[layer + "_n_species"] = len(ratios)
            all_hits.extend(dict(**tag, sample_id=sid, true_cm=centre, hit=int((sid, centre) in hits),
                                 **{k: int((sid, centre) in e) for k, e in layers.items()})
                            for sid, centre in sorted(all_events))
            states[condition] = (summary, species_rows, hits)
            all_samples.extend(samples)
            all_species.extend(species_rows)
            all_ranks.extend(ranks)
            summaries.append(summary)
        row = dict(model=name, query_swap_present=int(name in swap))
        fields = ["delta_peak_f1", "delta_peak_f1_lo95", "delta_peak_f1_hi95", "delta_hard341_tp",
                  "hard341_correct_only", "hard341_swap_only", "delta_hard341_event_recall",
                  "delta_hard341_macro_recall", "delta_hard341_macro_recall_lo95", "delta_hard341_macro_recall_hi95"]
        row.update(dict.fromkeys(fields))
        if name in swap:
            for k in metas["correct"].keys() & metas["query_swapped"].keys():
                if metas["correct"][k] != metas["query_swapped"][k]:
                    raise ValueError(f"{name}: mismatched {k} in paired predictions")
            good, bad = states["correct"], states["query_swapped"]
            def paired_interval(diffs):
                rng = np.random.default_rng(20261208)
                delta = np.asarray(diffs, dtype=float)
                samples = rng.choice(delta, size=(10000, len(delta)), replace=True)
                return (delta.mean(), *np.quantile(samples.mean(1), [.025, .975]))
            f1, hard = [], []
            for a, b in zip(good[1], bad[1]):
                if a["species"] != b["species"]:
                    raise ValueError("Unaligned species")
                f1.append(a["peak_f1"] - b["peak_f1"])
                if a["hard341_n"]:
                    hard.append((a["hard341_tp"] - b["hard341_tp"]) / a["hard341_n"])
            row["delta_peak_f1"], row["delta_peak_f1_lo95"], row["delta_peak_f1_hi95"] = paired_interval(f1)
            row["hard341_correct_only"] = len((good[2] - bad[2]) & layers["hard341"])
            row["hard341_swap_only"] = len((bad[2] - good[2]) & layers["hard341"])
            row["delta_hard341_tp"] = row["hard341_correct_only"] - row["hard341_swap_only"]
            row["delta_hard341_event_recall"] = row["delta_hard341_tp"] / 341
            (row["delta_hard341_macro_recall"], row["delta_hard341_macro_recall_lo95"],
             row["delta_hard341_macro_recall_hi95"]) = paired_interval(hard)
        states["correct"][0].update({k: v for k, v in row.items() if k != "model"})
        if name in swap:
            states["query_swapped"][0].update({k: None for k in row if k != "model"})
        contrasts.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    for fname, records in (("summary", summaries), ("query_swap", contrasts), ("samples", all_samples),
                           ("species", all_species), ("ranks", all_ranks), ("events", all_hits)):
        write_rows(args.out / (fname + ".csv"), records)
    markdown_report(summaries, contrasts, args.out)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

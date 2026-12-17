"""仅复核历史快照，不参与 Ω 训练、候选选择、调参或发布。

python -B kit/frozen_geometry_probe.py PATH_TO_D814C5B OUT.csv
也可用解出的 repair 目录作首参，并传 --arrays DIR 指向 S0..3.npy、
bases0..3.npy、i0..3.npy。读取已冻结的 menu.csv 和 views.csv 评分列。
oracle_save 只在无旧匹配损失且减 FP 的动作中，逐视图最大化节省，
并列取新增命中多者、再按旧索引。其余保留 S。此行是事后机会量。
old_rank 在有候选的视图强制用旧分数最高的一条替换，无决策门，仅作诊断。
all_action_gained/lost 按所有动作累加，不能当作同时可实现的命中数。
"""
import argparse
import csv
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import numpy as np

if __package__:
    from . import physics as ph
else:
    import physics as ph


def load_inputs(root, fold, arrays):
    if arrays is not None:
        return tuple(np.load(arrays / f"{k}{fold}.npy", allow_pickle=False)
                     for k in ("S", "bases", "i"))
    key = "t" + "0123".replace(str(fold), "") + "_q" + str(fold)
    e = root / "evidence"
    with np.load(e / "spectroflow-repair-20261216" / "predictions" / (key+".npz"),
                 allow_pickle=False) as p, np.load(
            e / "spectroflow-20261216" / "inputs" / key / "shared.npz",
            allow_pickle=False) as b:
        for col in ("i", "c"):
            np.testing.assert_array_equal(p[col], b[col])
        return p["S"], b["bases"], p["i"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def replay(root, arrays=None):
    repair = root / "evidence" / "spectroflow-repair-20261216" if arrays is None else root
    spec = importlib.util.spec_from_file_location(
        "frozen_anchor", repair / "src" / "anchor" / "anchor.py")
    anchor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(anchor)
    tables = repair / "tables"
    blocks = defaultdict(list)
    for row in read_csv(tables / "menu.csv"):
        blocks[int(row["fold"]), int(row["row"])].append(row)
    if len(blocks) != 800 or sum(map(len, blocks.values())) != 45399:
        raise ValueError("wrong d814c5b menu snapshot")
    # 几何核查先行。传入物理层的字段均为历史预测或预测侧参数。
    audited = {}
    for f in range(4):
        S, B, ids = load_inputs(root, f, arrays)
        if S.shape != (200, 625) or B.shape != (200, 8, 625):
            raise ValueError("unexpected frozen arrays")
        for j, (s, b) in enumerate(zip(S, B)):
            block = sorted(blocks[f, j], key=lambda r: int(r["index"]))
            if any(int(r["i"]) != ids[j] for r in block):
                raise ValueError("view alignment failure")
            np.testing.assert_array_equal(ph.peak_indices(s), anchor.peak_indices(s))
            lines = []
            for r in block:
                if r["kind"] != "ADD":
                    continue
                x = ph.Line(int(r["family"]), float(r["center"]), float(r["width"]),
                            float(r["height"]), float(r["rank_logit"]), r["arm"])
                # 已冻结可用的高度。重放上限 1 仅用于检查渲染函数，不估计新 cap。
                args = (s, x.center, x.width, x.height, 1.)
                near = ph.render_line(*args)
                old = anchor.render_line(*args)
                if (near is None or old is None or near[1] != float(r["detected"])
                        or near[1] != old[1] or not np.array_equal(near[0], old[0])):
                    raise ValueError(f"single-line mismatch at {f}/{j}/{r['index']}")
                lines.append(x)
            menu = ph.build_menu(s, b, lines, 1., lambda a: 0.)
            pair = ph.build_menu(s, b, lines, 1., lambda a: 0., pair=True)
            np.testing.assert_array_equal(menu.spectra[:4], pair.spectra[:4])
            pools = {a.source: a.pool for a in ph.alt_pool(s, b)}
            alts = []
            prior = set(ph.peak_indices(s))
            for r in block:
                if r["kind"] == "ALT":
                    removed = prior - set(ph.peak_indices(b[ph.EXPERTS.index(r["arm"])]))
                    label = pools.pop(r["arm"], "multiple")
                    expected = ("T0", "T1", "multiple")[min(len(removed), 2)]
                    if label != expected:
                        raise ValueError("T0/T1 geometry mismatch")
                    alts.append((label, r))
            if pools:
                raise ValueError("unexpected new ALT without a frozen score")
            audited[f, j] = (len(lines), int(menu.valid[4]), int(pair.valid[4]), alts)
    # 只有以下评分部分读取参考计数、物种、工况和命中变动。
    views = {(int(r["fold"]), int(r["row"])): r for r in read_csv(tables / "views.csv")
             if r["model"] == "S"}
    if audited.keys() != views.keys():
        raise ValueError("S scoring panel mismatch")
    for phase in ("clean", "degraded"):
        rows = {k: v for k, v in views.items() if (v["condition"] == "clean") == (phase == "clean")}
        n, abc, pair = (sum(audited[k][j] for k in rows) for j in range(3))
        for pool, allowed in (("K", set()), ("T0", {"T0"}), ("T1", {"T1"}),
                              ("T0+T1", {"T0", "T1"}), ("legacy_nonT0", {"T1", "multiple"})):
            actions = defaultdict(list)
            for k in rows:
                for tag, r in audited[k][3]:
                    if tag in allowed:
                        gain, loss = (len(set(r[z].split("|")) - {""}) for z in ("new", "lost"))
                        actions[k].append((gain, loss, int(r["delta_fp"]),
                                           float(r["rank_logit"]), int(r["index"])))
            all_actions = [v for group in actions.values() for v in group]
            for mode in (("keep",) if not allowed else ("oracle_save", "old_rank")):
                selected = {}
                for k, options in actions.items():
                    if mode == "oracle_save":
                        legal = [a for a in options if a[1] == 0 and a[2] < 0]
                        if legal:
                            selected[k] = min(legal, key=lambda a: (a[2], -a[0], a[4]))
                    elif mode == "old_rank":
                        selected[k] = min(options, key=lambda a: (-a[3], a[4]))
                counts = defaultdict(Counter)
                for k, v in rows.items():
                    g, l, dp = selected.get(k, (0, 0, 0))[:3]
                    cell = counts[v["species"], v["condition"]]
                    cell.update(n=1, tp=int(v["tp"])+g-l, fp=int(v["fp"])+dp, ref=int(v["truth"]))
                scores, rates = [], []
                for cell in counts.values():
                    d = cell["tp"] + cell["fp"] + cell["ref"]
                    scores.append(2*cell["tp"]/d if d else 1.)
                    rates.append(cell["fp"]/cell["n"])
                g, l, dp = (sum(a[idx] for a in selected.values()) for idx in range(3))
                yield dict(scope=phase, pool=pool, mode=mode, views=len(rows), add_identical=n,
                           abc_legal=abc, ab_legal=pair, actions=len(all_actions),
                           candidate_views=len(actions), all_action_gained=sum(a[0] for a in all_actions),
                           all_action_lost=sum(a[1] for a in all_actions), edits=len(selected),
                           gained=g, lost=l, delta_tp=g-l, delta_fp=dp,
                           tp=sum(t["tp"] for t in counts.values()),
                           fp=sum(t["fp"] for t in counts.values()), macro_fp=float(np.mean(rates)),
                           macro_f1=float(np.mean(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--arrays", type=Path, default=None)
    args = parser.parse_args()
    result = list(replay(args.root, args.arrays))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Historical diagnostic only: {len(result)} rows -> {args.csv}")

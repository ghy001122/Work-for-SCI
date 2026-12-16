"""Reproduce selection and threshold choices using only inner and opposite-half records."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "PhyExV2/kit"), str(ROOT / "PhyExV2/ops"), str(ROOT)]
import bridge
import selection as sel
from replay import verify_seal, compare_json


def normalized(x):
    if isinstance(x, dict):
        return {str(k): normalized(v) for k, v in x.items()}
    if isinstance(x, np.generic):
        return normalized(x.item())
    return "+inf" if x == np.inf else x


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    report = dict(verified_files=verify_seal(), inner=[], thresholds=0)
    cal = pd.read_csv(ROOT / "tables/calibration_frames.csv", float_precision="round_trip")
    for f in range(4):
        df = pd.read_csv(ROOT / f"tables/inner{f}.csv", float_precision="round_trip")
        configs = {}
        projected = read(f"tables/points{f}.json")
        fit = set(read(f"cache/train{f}_role.json")["species"])
        outer = set(read(f"cache/pub{f}_0_role.json")["species"])
        val = set(df.species)
        assert len(fit) == 44 and len(val) == len(outer) == 22 and len(fit | val | outer) == 88
        for (seed, lr, ep), frame in df.groupby(["seed", "lr", "epoch"]):
            key = (int(seed), float(lr), int(ep))
            halves = sel.balanced_halves(frame)
            assert frame.species.map(halves).eq(frame.half).all()
            decision = sel.inner_crossfit(frame, halves=halves)
            compare_json(normalized(decision), projected[str(key)])
            configs[key] = decision
        lock = sel.select_checkpoint(configs)
        assert lock == read(f"lock{f}.json")
        if lock["mode"] == "refit":
            assert set(read(f"cache/refit{f}_role.json")["species"]) == (fit | val)
        report["inner"].append(dict(fold=f, rows=len(df), checkpoints=len(configs),
                                    feasible=sum(int(d["feasible"]) for d in configs.values()), lock=lock))
        for p in (0, 1):
            archived = read(f"cal{f}_{p}.json")
            for half in (0, 1):
                part = cal[(cal.fold == f) & (cal.p == p) & (cal.apply_half == half)]
                opposite = set(read(f"cache/pubcal{f}_{p}_{1-half}_role.json")["species"])
                assert len(opposite) == 11 and set(part.species) == (outer - opposite)
                for name in ("F", "Prior", "Vote"):
                    mode = lock["mode"] if name == "F" else "refit"
                    frame = part[part.model == name]
                    assert frame.empty == (mode == "base")
                    for budget in ("near", "strict"):
                        k = str((budget, name, half))
                        fit_point = None if frame.empty else sel.calibrate_opposite(frame, half, budget)
                        compare_json(normalized(fit_point), archived["calibration"][k])
                        compare_json(normalized(bridge.release_point(mode, fit_point)), archived["points"][k])
                        report["thresholds"] += 1
    report["calibration_rows"] = len(cal)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

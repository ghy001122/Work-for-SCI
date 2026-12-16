"""Replay the selected heads and all formal releases without a target or fitting step."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from replay import verify_seal
import train
import wiring


def model_at(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = train.PhyEx().eval()
    model.load_state_dict(state["model"])
    return model


def release(a, first, scores, half, thresholds):
    top = wiring.forecast(a, first, scores, dict(mode="cascade", tau=-np.inf))[1].numpy()
    pairs = [wiring.forecast(a, first, scores, point) for point in thresholds]
    values = [np.stack([v.numpy() for v in pair])[half, np.arange(len(half))] for pair in zip(*pairs)]
    return top, values[0], values[1]


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be on")
    torch.set_num_threads(1)
    result = dict(verified_files=verify_seal(), torch=str(torch.__version__), inner={},
                  ordinary=0, paired_IR_forward=0, checked_outputs=0, max_abs_score_error=0.)
    for fold in range(4):
        w = ROOT / "weights" / f"f{fold}"
        lock = json.loads((ROOT / f"lock{fold}.json").read_text())
        fitted = lock["mode"] == "refit"
        if fitted:
            checkpoint = w / ("s%d_lr%s" % (lock["seed"], lock["lr"])) / ("e%d.pt" % lock["epochs"])
            val = train.Feed(f"val{fold}", "cpu")
            scored = train.evaluate(model_at(checkpoint), val.a)[0]
            with np.load(checkpoint.with_suffix(".npz")) as old:
                delta = float(np.max(np.abs(scored - old["scores"])))
                np.testing.assert_allclose(scored, old["scores"], atol=2e-5, rtol=2e-5)
            result["inner"][fold] = dict(rows=len(scored), max_abs_cpu_gpu_error=delta)
            head = model_at(w / "refit.pt")
        for p in (0, 1):
            key = f"pub{fold}_{p}"
            cal = json.loads((ROOT / f"cal{fold}_{p}.json").read_text())["points"]
            feed = train.Feed(key, "cpu")
            a = feed.a
            with np.load(ROOT / "cache" / (key + ".npz")) as data:
                first = torch.from_numpy(data["first"])
            with np.load(ROOT / "sealed" / (key + ".npz")) as archive:
                seal = dict(archive)
            scores = {"Vote": a["member_ok"].sum(-1).float(), "Prior": a["prior"].float(),
                      "F": torch.full(a["valid"].shape, -torch.inf)}
            cases = {}
            if fitted:
                with np.load(w / (key + ".npz")) as z:
                    recorded = dict(z)

                def evaluate(inputs, target):
                    pred = train.evaluate(head, inputs)[0]
                    np.testing.assert_allclose(pred, target, atol=2e-5, rtol=2e-5)
                    result["max_abs_score_error"] = max(result["max_abs_score_error"],
                                                        float(np.max(np.abs(pred - target))))
                    return torch.from_numpy(pred)

                scores["F"] = evaluate(a, recorded["scores"])
                result["ordinary"] += len(feed.i)
            for k, pi in enumerate(train.ir_permutations(feed, fold)):
                assert np.array_equal(pi, seal["permutation"][k])
                left, right, valid = wiring.direct_ir_pair(a, pi)
                assert np.array_equal(valid.numpy(), seal["joint"][k])
                for tag, inputs in [("orig", left), ("swapped", right)]:
                    if fitted:
                        trial = evaluate(inputs, recorded[tag][k])
                        cases[tag, k] = trial.masked_fill(~valid[:, None], -torch.inf)
                        result["paired_IR_forward"] += len(pi)
                    else:
                        cases[tag, k] = scores["F"]

            for bd in ["near", "strict"]:
                streams = [((name, None), score) for name, score in scores.items()] + list(cases.items())
                for (name, rep), s in streams:
                    model = "F" if rep is not None else name
                    pts = [dict(cal[str((bd, model, h))]) for h in (0, 1)]
                    for pt in pts:
                        pt["tau"] = float(pt["tau"])
                    top, spectrum, j = release(a, first, s, feed.half, pts)
                    for suffix, x in [("_top", top), ("", spectrum), ("_j", j)]:
                        label = bd + "_" + name + suffix
                        expected = seal[label] if rep is None else seal[label][rep]
                        assert np.array_equal(x, expected), (key, label, rep)
                    result["checked_outputs"] += len(j)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

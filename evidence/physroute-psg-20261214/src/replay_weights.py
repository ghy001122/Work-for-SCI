"""CPU inference on frozen, derived inputs. Never fit a model or choose a threshold."""
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
import fit
import inputs
import render
from net import FEATURES
from rescore_public import check_seals, config

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT.parent / "rpa-former-20261212/cache"
ARCHIVE = ROOT.parent / "physroute-former-20261213/cache"
CACHE = ROOT / "cache"


def read(path, fields=None):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in (fields or a.files)}


def close(out, expected, prefix=""):
    errors = {}
    for k in ("score", "area", "mu", "soft"):
        a = out[k]
        b = expected[prefix+k]
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=k)
        errors[k] = float(np.max(np.abs(a-b)))
    return errors


def features(fold, key, z):
    """Gather only query IR/visibility and pre-indexed, fold-legal donor traces."""
    ctx = read(CACHE/f"{key}_context.npz")
    old = read(ARCHIVE/f"{key}.npz", ["support", "donor", "legal", "op", "i", "c"])
    for k in ("i", "c"):
        np.testing.assert_array_equal(z[k], old[k])
        np.testing.assert_array_equal(z[k], ctx["_"+k])
    old.update({k: z[k] for k in ("anchor", "idx", "ys")})
    bank = read(CACHE/f"donors{fold}.npz")
    scope = json.loads((CORPUS/"scopes.json").read_text(encoding="utf-8"))[f"{fold}/outer"]
    assert set(bank["index"]) <= set(scope["fit"])
    assert set(z["i"]) == set(scope["query"])
    assert set(bank["index"]).isdisjoint(z["i"])
    with np.load(CORPUS/"inputs2026.npz", allow_pickle=False) as obs:
        assert not set(obs["species"][bank["index"]]) & set(z["species"])
        np.testing.assert_array_equal(z["ids"],obs["ids"][z["i"]])
        x = obs["x"][3, z["c"], z["i"]]
        mask = obs["mask"][z["c"], z["i"]].astype(bool)
    ctx.update({k: z[k] for k in ("w", "mu", "valid", "members", "families", "donor", "member_ok")})
    used = z["donor"] >= 0
    ix = np.searchsorted(bank["index"], z["donor"][used])
    np.testing.assert_array_equal(bank["index"][ix], z["donor"][used])
    for target, k in (("donor_y","y"), ("donor_ym","ym")):
        ctx[target] = np.zeros(used.shape+(625,), bank[k].dtype)
        ctx[target][used] = bank[k][ix]
    return inputs.pack(key, old, ctx, native=(x,mask))


def run():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    seals = check_seals()
    validation, formal = [], []
    for f in range(4):
        lock = config(f"lock{f}.json")
        for model in ("PSG", "MLP"):
            opt = lock[model]
            if not opt["enabled"]:
                continue
            epoch = opt["epoch"]
            assert opt["stage"] == "A"
            train = fit.restore(ROOT/f"checkpoints/train{f}_{model}_e{epoch}.pt")
            val = read(CACHE/f"nn_val{f}.npz")
            assert set(val) == set(FEATURES)
            saved = read(CACHE/f"val{f}_{model}_e{epoch}.npz")
            trial = fit.forward(train, val)
            above = lambda p: (p["score"] >= opt["tau"]) & val["valid"]
            gpu, cpu = above(saved), above(trial)
            validation.append(dict(fold=f, method=model, epoch=epoch, views=len(val["mu"]),
                                   max_abs_error=close(trial, saved), archived_above=int(gpu.sum()),
                                   cpu_above=int(cpu.sum()), threshold_disagreements=int((gpu!=cpu).sum())))
            refit = fit.restore(ROOT/f"checkpoints/refit{f}_{model}_e{epoch}.pt")
            for p, point in enumerate(("fp130", "fp100")):
                key = f"pub{f}_{p}"
                z = read(ROOT/"sealed"/(key+".npz"))
                inputs_f = features(f, key, z)
                for arm in [model]+(["Swap0", "Swap1", "Swap2"] if model=="PSG" else []):
                    perm = None if arm == model else z[arm+"_map"]
                    if perm is not None:
                        assert np.array_equal(np.sort(perm), np.arange(len(perm)))
                        assert np.all(z["species"] != z["species"][perm])
                        for k in ("c", "half"):
                            assert np.array_equal(z[k], z[k][perm])
                    pred = fit.forward(refit, inputs_f, perm=perm)
                    errors = close(pred, z, arm+"_")
                    n = len(pred["mu"])
                    for budget in ("near", "strict"):
                        tag = arm+"_"+budget
                        for j, tau in enumerate(z[tag+"_tau"]):
                            y, accepted, reason = render.release(
                                z["anchor"][j], pred["mu"][j], z["w"][j], pred["area"][j],
                                pred["score"][j], tau, z["valid"][j])
                            assert np.array_equal(y, z[tag+"_y"][j])
                            assert np.array_equal(accepted, z[tag+"_accepted"][j])
                            assert np.array_equal(reason, z[tag+"_reason"][j])
                    formal.append(dict(fold=f, point=point, method=arm, views=n, max_abs_error=errors))
    assert len(validation)==3 and len(formal)==18
    return dict(verified=True, seals=seals, selected_checkpoints=3, refit_checkpoints=3,
                formal_views=sum(d["views"] for d in formal if not d["method"].startswith("Swap")),
                swapped_views=sum(d["views"] for d in formal if d["method"].startswith("Swap")),
                releases_compared=2*sum(d["views"] for d in formal), formal_hard_outputs_identical=True,
                validation_source="Archived GPU outputs determine validation edits. CPU differences near a cutoff are counted separately.",
                validation=validation, formal=formal)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    print(json.dumps(run(),indent=2))

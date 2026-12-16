"""PhyEx v2 fitting and target-free inference. Run this file in a fresh process.

Examples: train.py probe 0 --device cpu; train.py inner 0;
train.py refit 0 --seed 2026 --lr .001 --epoch 4; train.py predict 0.
The refit arguments must be the selected configuration; there is no pub selector.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "PhyExV2"
sys.path[:0] = [str(KIT / "kit"), str(KIT / "ops")]
from bridge import row_weights, training_pairs
from phyex import PhyEx
from wiring import batch_loss, direct_ir_pair

SPEC = json.loads((KIT / "run_spec.json").read_text(encoding="utf-8-sig"))
FIT = SPEC["fit"]
FIELDS = "x mask mu w valid members member_ok off anchor trial ok prior evidence".split()
FLAGS = {"mask", "valid", "member_ok", "off", "ok", "eligible"}
LABELS = "gain lost dfp outside votes eligible".split()


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as f:
        writer(f)
    tmp.replace(path)


def dump(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, ensure_ascii=False, indent=2,
                                              allow_nan=False).encode("utf8")))


def save(path, obj):
    atomic(path, lambda f: torch.save(obj, f))


def archive(path, **data):
    atomic(path, lambda f: np.savez_compressed(f, **data))


def restore(path):
    # Only checkpoints produced here. Loading on CPU makes local replay portable.
    return torch.load(path, map_location="cpu", weights_only=True)


def fresh(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return PhyEx().to(device)


def tensors(z, names, prefix, device):
    return {k: torch.as_tensor(z[prefix + k], device=device,
                               dtype=torch.bool if k in FLAGS else torch.float32)
            for k in names}


class Feed:
    """Role-local cache. Only train/refit (and the train probe) load consequences."""
    def __init__(self, key, device):
        self.key = key
        self.device = device
        with np.load(ROOT / "cache" / (key + ".npz"), allow_pickle=False) as z:
            self.i, self.c, self.species = (z[k] for k in ("i", "c", "species"))
            self.a = tensors(z, FIELDS, "input_", device)
            if key.startswith("pub"):
                self.half = z["half"]
            self.groups = {i: np.flatnonzero(self.i == i) for i in np.unique(self.i)}
            if not key.startswith(("train", "refit", "probe")):
                return
            self.role = "refit" if key.startswith("refit") else "train"
            self.y = tensors(z, LABELS, "label_", device)
            ids = z["identity"]
            self.ids = ids.reshape(len(self.i), self.a["ok"].shape[1], -1)
            counts = Counter()
            for inds in self.groups.values():
                if set(self.c[inds]) != set(range(5)) or len(set(self.species[inds])) != 1:
                    raise ValueError("bad specimen grouping in " + key)
                counts[self.species[inds[0]]] += 1
            if not key.startswith("probe") and len(counts) != SPEC["data"]["per_fold_species"][self.role]:
                raise ValueError("wrong fit species count")
            self.w = row_weights(self.i, self.species, self.c, counts)
            legal = self.a["ok"] & self.a["valid"] & self.a["member_ok"].any(-1)
            legal &= self.a["mask"].any(-1)[:, None] & self.y["eligible"][:, None]
            self.legal = legal.cpu().numpy()
            good = legal & (self.y["gain"] > 0) & (self.y["lost"] == 0) & (self.y["dfp"] <= 0)
            if not np.array_equal((self.ids > 0).any(-1), good.cpu().numpy()):
                raise ValueError("identity and no-cost gain labels differ")
            self.summary = dict(role=key, species=len(counts), specimens=len(self.groups), rows=len(self.i),
                                active_rows=int(self.legal.any(-1).sum()), legal=int(legal.sum()),
                                good=int(good.sum()), good_outside=int((good & (self.y["outside"] > 0)).sum()))

    def batches(self, seed, epoch):
        # Epoch-specific generator supports deterministic restart from any completed epoch.
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        shuffled = rng.permutation(list(self.groups))
        size = FIT["specimens_per_batch"]
        for start in range(0, len(shuffled), size):
            yield np.concatenate([self.groups[i] for i in shuffled[start:start + size]])

    def batch(self, rows):
        inds = torch.as_tensor(rows, dtype=torch.int64, device=self.device)
        def take(d):
            return {k: t.index_select(0, inds) for k, t in d.items()}
        ids = self.ids[rows]
        refs = {(r, j): ids[r, j][ids[r, j] > 0] for r, j in zip(*np.where((ids > 0).any(-1)))}
        pairs, weights = training_pairs(self.role, self.i[rows], self.c[rows], refs)
        return take(self.a), take(self.y), self.w[rows], pairs, weights


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, a):
    model.eval()
    scores, gates = [], []
    for start in range(0, len(a["x"]), 64):
        out = model(**{k: v[start:start + 64] for k, v in a.items()})
        scores.append(out["score"])
        gates.append(out["prior_weight"])
    scores = torch.cat(scores).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("invalid action score")
    return scores, torch.cat(gates).cpu().numpy()


def first_update(path, model, before, init, feed, rows, loss, norm, n_pairs):
    delta = torch.cat([(p.detach() - v).flatten() for p, v in zip(model.parameters(), before)])
    if not (0 < float(norm) and torch.isfinite(delta).all() and float(delta.norm()) > 0):
        raise FloatingPointError("empty or nonfinite first update")
    receipt = dict(init, data=feed.summary, batch_specs=np.unique(feed.i[rows]).tolist(),
                   batch_rows=len(rows), active_actions=int(feed.legal[rows].sum()),
                   positive_pairs=n_pairs, loss=float(loss), grad_norm=float(norm),
                   delta_l2=float(delta.norm()), params=sum(p.numel() for p in model.parameters()),
                   prior_gate_norm=float(model.prior_gate.weight.norm()),
                   device=str(feed.device), torch_version=str(torch.__version__),
                   hardware=torch.cuda.get_device_name() if feed.device == "cuda" else "cpu")
    state = path.with_suffix(".pt")
    save(state, dict(model=model.state_dict(), **receipt))
    loaded = PhyEx()
    loaded.load_state_dict(restore(state)["model"])
    receipt["reload"] = all(torch.equal(a.cpu(), b) for a, b in zip(model.parameters(), loaded.parameters()))
    if not receipt["reload"]:
        raise ValueError("first batch roundtrip")
    dump(path, receipt)
    print("first_update", receipt, flush=True)


def fit(feed, out, seed, lr, epochs, val=None, probe=False):
    model = fresh(seed, feed.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=FIT["weight_decay"])
    config = dict(role=feed.key, seed=seed, lr=lr, epochs=epochs)
    out.mkdir(exist_ok=True, parents=True)
    resume, curve = out / "resume.pt", []
    if resume.exists() and not probe:
        last = restore(resume)
        if last["config"] != config:
            raise ValueError("a different configuration already exists")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        curve = last["curve"]
    for epoch in range(len(curve) + 1, epochs + 1):
        model.train()
        clock = time.perf_counter()
        losses, weights, norms = [], [], []
        n_pairs, steps = 0, 0
        for rows in feed.batches(seed, epoch):
            if not feed.legal[rows].any():
                continue  # no supervised term and no optimizer/decay step
            batch = feed.batch(rows)
            pairs = 0 if batch[3] is None else len(batch[3])
            n_pairs += pairs
            capture = epoch == 1 and steps == 0 and (probe or not (out.parent / "first.json").exists())
            before = [p.detach().clone() for p in model.parameters()] if capture else None
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, *batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), FIT["clip_grad_norm"],
                                                  error_if_nonfinite=True)
            optimizer.step()
            if capture:
                first_update((out if probe else out.parent) / "first.json", model, before,
                             config, feed, rows, loss.detach(), norm, pairs)
                if probe:
                    return
            steps += 1
            losses.append(float(loss.detach()))
            norms.append(float(norm))
            weights.append(float(batch[2].sum()))
        if not steps:
            raise ValueError("no editable train batch")
        line = dict(epoch=epoch, steps=steps, mean_batch_loss=float(np.average(losses, weights=weights)),
                    positive_pairs=n_pairs, max_grad_norm=max(norms), seconds=time.perf_counter() - clock)
        print(feed.key, seed, lr, line, flush=True)
        if val is not None and epoch in FIT["checkpoint_epochs"]:
            scores, gates = evaluate(model, val.a)
            save(out / ("e%d.pt" % epoch), dict(config=config, epoch=epoch, model=model.state_dict()))
            archive(out / ("e%d.npz" % epoch), scores=scores, prior_weight=gates)
        curve.append(line)
        dump(out / "curve.json", dict(config=config, data=feed.summary, curve=curve))
        save(resume, dict(config=config, curve=curve, optimizer=optimizer.state_dict(), model=model.state_dict()))
    return model


def inner(fold, device, out):
    train, val = Feed("train%d" % fold, device), Feed("val%d" % fold, device)
    if len(set(val.species)) != 22 or set(train.species).intersection(val.species):
        raise ValueError("inner separation")
    print(train.summary, flush=True)
    rows = []
    for seed in FIT["seeds"]:
        for lr in FIT["learning_rates"]:
            sub = out / ("s%d_lr%g" % (seed, lr))
            fit(train, sub, seed, lr, FIT["epochs"], val=val)
            for e in FIT["checkpoint_epochs"]:
                with np.load(sub / ("e%d.npz" % e)) as z:
                    rows.append((seed, lr, e, z["scores"]))
    archive(out / "inner.npz", seed=[x[0] for x in rows], lr=[x[1] for x in rows],
            epoch=[x[2] for x in rows], scores=np.stack([x[3] for x in rows]), i=val.i, c=val.c)


def ir_permutations(feed, fold):
    # Contiguous species blocks, randomized order. A circular shift by at least
    # the longest block yields an exact different-species bijection in each half.
    rng = np.random.default_rng([SPEC["analysis"]["seed"], fold])
    lookup = {(i, c): n for n, (i, c) in enumerate(zip(feed.i, feed.c))}
    if len(lookup) != len(feed.i):
        raise ValueError("multiple anchors on pub")
    for _ in range(SPEC["analysis"]["ir_swaps"]):
        mapping = {}
        for h in (0, 1):
            inds = np.flatnonzero((feed.half == h) & (feed.c == 0))
            labels = rng.permutation(np.unique(feed.species[inds]))
            groups = [rng.permutation(feed.i[inds[feed.species[inds] == g]]) for g in labels]
            size = max(map(len, groups))
            if size * 2 > len(inds):
                raise ValueError("no half-wise derangement")
            order = np.concatenate(groups)
            shift = rng.integers(size, len(inds) - size + 1)
            mapping.update(zip(order, np.roll(order, int(shift))))
        permutation = np.asarray([lookup[mapping[i], c] for i, c in zip(feed.i, feed.c)])
        if (np.any(feed.species[permutation] == feed.species) or
                np.any(feed.half[permutation] != feed.half)):
            raise ValueError("bad IR intervention")
        yield permutation


def predict(fold, device, out, model=None):
    if model is None:
        state = restore(out / "refit.pt")
        model = fresh(state["seed"], device)
        model.load_state_dict(state["model"])
    for point in (0, 1):
        for key in ["pubcal%d_%d_%d" % (fold, point, h) for h in (0, 1)] + ["pub%d_%d" % (fold, point)]:
            path = out / (key + ".npz")
            if path.exists():
                continue
            feed = Feed(key, device)
            synchronize(device)
            clock = time.perf_counter()
            scores, gates = evaluate(model, feed.a)
            seconds = time.perf_counter() - clock
            values = dict(scores=scores, prior_weight=gates, seconds=seconds, i=feed.i, c=feed.c, half=feed.half)
            if not key.startswith("pubcal"):
                original, swapped, joint, mappings = [], [], [], []
                for pi in ir_permutations(feed, fold):
                    left, right, usable = direct_ir_pair(feed.a, pi)
                    original.append(evaluate(model, left)[0])
                    swapped.append(evaluate(model, right)[0])
                    mappings.append(pi)
                    joint.append(usable.cpu().numpy())
                values.update(orig=original, swapped=swapped, permutation=mappings, joint=joint)
            archive(path, **values)
            print("inference", key, scores.shape, seconds, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["probe", "inner", "refit", "predict"])
    p.add_argument("fold", type=int, choices=SPEC["data"]["folds"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, choices=FIT["seeds"])
    p.add_argument("--lr", type=float, choices=FIT["learning_rates"])
    p.add_argument("--epoch", type=int, choices=FIT["checkpoint_epochs"])
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = ROOT / "weights" / ("f%d" % args.fold)
    out.mkdir(exist_ok=True, parents=True)
    print("command", sys.argv, "torch", str(torch.__version__), "device", args.device, flush=True)
    if args.stage == "probe":
        fit(Feed("probe%d" % args.fold, args.device), out / "probe",
            FIT["seeds"][0], FIT["learning_rates"][0], 1, probe=True)
    elif args.stage == "inner":
        inner(args.fold, args.device, out)
    elif args.stage == "predict":
        predict(args.fold, args.device, out)
    else:
        if None in (args.seed, args.lr, args.epoch):
            p.error("refit requires the selected --seed --lr --epoch")
        model = fit(Feed("refit%d" % args.fold, args.device), out / "refit",
                    args.seed, args.lr, args.epoch)
        if not (out / "refit.pt").exists():
            save(out / "refit.pt", dict(seed=args.seed, lr=args.lr, epoch=args.epoch,
                                        fold=args.fold, model=model.state_dict()))
        if not args.fit_only:
            predict(args.fold, args.device, out, model)


if __name__ == "__main__":
    main()

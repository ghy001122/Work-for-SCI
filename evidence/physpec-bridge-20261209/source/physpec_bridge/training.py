"""Fit feature scales, species-cross-fitted priors and registered atomic residual heads."""
from dataclasses import dataclass
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from specbridge_v2.train import put_torch
from .models import ActionNetwork

MAX_ATOMS = 65
KINDS = {"Adjust": 0, "Revive": 1, "Insert": 2}
CONTINUOUS = np.r_[6:24, 28:30, 32:55]


@dataclass
class Example:
    index: int
    species: str
    item: object
    labels: np.ndarray
    weight: float


def fit_normalizer(examples):
    sums, squares, counts = np.zeros(64), np.zeros(64), np.zeros(64)
    for ex in examples:
        x = ex.item.features.astype(float)
        if not len(x):
            continue
        w = ex.weight * valid_features(x, ex.item.query) / len(x)
        sums += (x*w).sum(0)
        squares += (x*x*w).sum(0)
        counts += w.sum(0)
    mean, std = np.zeros(64), np.ones(64)
    valid = CONTINUOUS[counts[CONTINUOUS] > 0.]
    mean[valid] = sums[valid]/counts[valid]
    variance = squares[valid]/counts[valid] - mean[valid]**2
    std[valid] = np.sqrt(variance.clip(0.))
    std[std < 1e-6] = 1.
    return mean.astype("f"), std.astype("f")


def valid_features(x, query):
    valid = np.ones(x.shape, dtype=bool)
    valid[:, 20:24] = x[:, 24:28] > 0
    valid[:, 28:30] = x[:, 30:32] > 0
    valid[:, 32:48] = np.any(query[1] > 0)
    valid[:, 48:55] = x[:, 55:62] > 0
    return valid


def atom_groups(item):
    # Stable across dictionaries, whose component order is not identifiable.
    return [(KINDS[a.kind], int(a.level), int((float(a.center)-180.)//16)) for a in item.atoms]


def fit_priors(examples, scale):
    per_species = defaultdict(lambda: defaultdict(list))
    for ex in examples:
        for key, signed in zip(atom_groups(ex.item), ex.labels):
            y = np.asarray(signed, dtype="d") / [1., 1., scale]
            for group in (key, key[:2]):
                per_species[str(ex.species)][group].append((ex.weight, y))
    out = {}
    for species, groups in per_species.items():
        out[species] = {key: np.average([x[1] for x in vals], axis=0, weights=[x[0] for x in vals])
                        for key, vals in groups.items()}
    return out


def prior_group_map(per_species, exclude=None):
    groups = defaultdict(list)
    for species, vectors in per_species.items():
        if species != exclude:
            for k, v in vectors.items():
                groups[k].append(v)
    mean = {k: np.mean(vs, axis=0) for k, vs in groups.items() if len(k) == 2}
    for k, vs in groups.items():
        if len(k) == 3:
            mean[k] = (np.sum(vs, axis=0) + 5*mean[k[:2]])/(len(vs)+5)
    return mean


def prior_array(item, lookup):
    return np.asarray([lookup.get(k, lookup.get(k[:2], (0., 0., 0.))) for k in atom_groups(item)],
                      dtype="f").reshape(-1, 3)


def pack_items(items, normalizer):
    n, nf = len(items), MAX_ATOMS
    x, valid = np.zeros((n,nf,64), "f"), np.zeros((n,nf), bool)
    q, d = np.empty((n,2,1814), "f"), np.empty((n,2,1814), "f")
    for j, item in enumerate(items):
        raw = item.features
        if raw.shape != (len(item.atoms),64) or len(raw)>nf:
            raise ValueError("Bad candidate shape")
        x[j,:len(raw)] = np.where(valid_features(raw, item.query), (raw-normalizer[0])/normalizer[1], 0.)
        valid[j,:len(raw)] = True
        q[j], d[j] = item.query, item.donor
    if not all(np.isfinite(arr).all() for arr in (x,q,d)):
        raise ValueError("Nonfinite inputs")
    return x, valid, q, d


class TrainingData:
    def __init__(self, examples, device):
        self.examples = examples
        self.normalizer = fit_normalizer(examples)
        dy = np.concatenate([abs(ex.labels[:,2]) for ex in examples])
        nz = dy[dy>0.]
        self.scale = max(1e-6, float(np.median(nz)) if len(nz) else 0.)
        priors = fit_priors(examples, self.scale)
        exclude = {sp:prior_group_map(priors,sp) for sp in {ex.species for ex in examples}}
        self.eval_prior = prior_group_map(priors)
        tensors = list(pack_items([ex.item for ex in examples], self.normalizer))
        self.n = tensors[1].sum(1)
        y = np.zeros((len(examples),MAX_ATOMS,3), "f")
        p = np.zeros_like(y)
        self.keys = np.full((len(examples), MAX_ATOMS), -1, int)
        self.mapping = defaultdict(lambda: defaultdict(list))
        for i,ex in enumerate(examples):
            n = self.n[i]
            y[i,:n] = ex.labels / [1.,1.,self.scale]
            p[i,:n] = prior_array(ex.item, exclude[ex.species])
            self.mapping[ex.species][int(ex.index)].append((i,ex.weight))
            self.keys[i,:n] = [(a*8+b)*128+c for a,b,c in atom_groups(ex.item)]
        self.draws = {}
        for sp, rows in self.mapping.items():
            self.draws[sp] = []
            for entries in rows.values():
                variants = [k for k,_ in entries]
                weights = np.array([w for _,w in entries])
                self.draws[sp].append((variants,weights/weights.sum()))
        self.species = sorted(self.draws)
        self.species_per_row = np.array([ex.species for ex in examples])
        self.utility = (y[...,0] - y[...,1] - .25*y[...,2]).astype("d")
        self.arrays = [torch.as_tensor(arr,device=device) for arr in tensors+[y,p]]

    def sample(self,rng):
        # One specimen per sampled species and exactly one nominal variant per specimen.
        rows = []
        for sp in rng.choice(self.species,size=min(8,len(self.species)),replace=False):
            specimens = self.draws[sp]
            variants, weights = specimens[rng.integers(len(specimens))]
            rows.append(rng.choice(variants,p=weights))
        return np.asarray(rows)

    def rank_pairs(self, rows, rng):
        within, cross = [], []
        def select(a,b,v,w):
            hits = np.flatnonzero(np.abs(v-w)>=.1)
            if not len(hits):
                return []
            opposite = (v[hits]*w[hits])<0
            order = np.r_[rng.permutation(hits[opposite]),rng.permutation(hits[~opposite])][:16]
            positive = v[order]>w[order]
            return list(zip(np.where(positive,a[order],b[order]),np.where(positive,b[order],a[order])))
        batch_keys = self.keys[rows].ravel()
        owners = np.repeat(np.arange(len(rows)),MAX_ATOMS)
        utility = self.utility[rows].ravel()
        for i,r in enumerate(rows):
            total = self.n[r]
            a,b = np.triu_indices(total,1)
            a,b = a+i*MAX_ATOMS,b+i*MAX_ATOMS
            within.extend(select(a,b,utility[a],utility[b]))
            own = np.arange(total)+i*MAX_ATOMS
            # Species are sampled without replacement.
            match = (batch_keys[own,None]==batch_keys[None,:]) & (owners[None,:]!=i)
            a,b = np.where(match)
            a = own[a]
            cross.extend(select(a,b,utility[a],utility[b]))
        return within,cross


def rank_loss(utility,pairs):
    if not pairs:
        return utility.sum()*0
    ids = torch.as_tensor(np.asarray(pairs),device=utility.device)
    scores = utility.reshape(-1)
    return F.softplus(-(scores[ids[:,0]]-scores[ids[:,1]])).mean()


def expected_utility(outputs,w=.25):
    return outputs[...,0]-outputs[...,1]-w*outputs[...,2]


def train_head(dataset, architecture, query, harmonic, cross_weight, seed,
               checkpoints, dest, device):
    dest=Path(dest)
    checkpoints=sorted(set(checkpoints))
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    net=ActionNetwork(architecture,query,harmonic).to(device)
    dest.mkdir(parents=True,exist_ok=True)
    if architecture=="prior":
        for k in checkpoints:
            put_torch(dest/f"step{k}.pt",dict(model=net.state_dict(),normalizer=dataset.normalizer,
                      eval_prior=dataset.eval_prior,scale=dataset.scale,architecture=architecture,query=query,
                      harmonic=harmonic,step=0))
        return []
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01 if architecture!="linear" else 0.)
    logs=[]
    reached=0
    for k in reversed(checkpoints):
        p=dest/f"step{k}.pt"
        if p.exists():
            prior=torch.load(p,map_location="cpu",weights_only=False)
            net.load_state_dict(prior["model"],strict=True)
            opt.load_state_dict(prior["optimizer"])
            rng.bit_generator.state=prior["rng"]
            logs=prior["training_log"]
            reached=k
            break
    for step in range(reached+1,max(checkpoints)+1):
        ratio = step/50. if step<=50 else .5*(1+math.cos(math.pi*(step-50)/700))
        for group in opt.param_groups:
            group["lr"]=.0005*ratio
        rows=dataset.sample(rng)
        within,cross=dataset.rank_pairs(rows,rng)
        ids=torch.as_tensor(rows,device=device)
        x,valid,q,d,y,prior=[t.index_select(0,ids) for t in dataset.arrays]
        residual=net(x,valid,q,d)
        delta=residual+prior
        per_atom=F.huber_loss(delta,y,reduction="none",delta=1.).mean(-1)
        regression=((per_atom*valid).sum(-1)/valid.sum(-1).clamp_min(1)).mean()
        spectrum_loss=rank_loss(expected_utility(delta),within)
        cross_loss=rank_loss(expected_utility(residual),cross)
        loss=regression+.25*spectrum_loss+cross_weight*cross_loss
        if architecture=="linear":
            loss=loss+.01*net.readout.weight.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step==1 or step%50==0 or step in checkpoints:
            logs.append(dict(step=step,lr=opt.param_groups[0]["lr"],loss=float(loss.detach()),
                        huber=float(regression.detach()),n_within=len(within),n_cross=len(cross),
                        rank_within=float(spectrum_loss.detach()),rank_cross=float(cross_loss.detach())))
        if step in checkpoints:
            put_torch(dest/f"step{step}.pt",dict(model=net.state_dict(),optimizer=opt.state_dict(),
                    normalizer=dataset.normalizer,eval_prior=dataset.eval_prior,scale=dataset.scale,
                    architecture=architecture,query=query,harmonic=harmonic,step=step,
                    rng=rng.bit_generator.state,training_log=logs))
    return logs


class Predictor:
    def __init__(self,path,device):
        self.state=torch.load(path,map_location="cpu",weights_only=False)
        st=self.state
        self.device=device
        self.net=ActionNetwork(st["architecture"],st["query"],st["harmonic"]).to(device)
        self.net.load_state_dict(st["model"],strict=True)
        self.net.eval()

    @torch.inference_mode()
    def __call__(self,items):
        predictions=[]
        for i in range(0,len(items),32):
            batch=items[i:i+32]
            pack=pack_items(batch,self.state["normalizer"])
            res=self.net(*[torch.as_tensor(v,device=self.device) for v in pack]).cpu().numpy()
            predictions.extend(r[:len(item.atoms)]+prior_array(item,self.state["eval_prior"])
                               for r,item in zip(res,batch))
        return predictions

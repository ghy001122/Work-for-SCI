"""Fit one leakage-isolated first-stage role. No selection on test endpoints.

Role ownership and cross-fitting remain explicit: build candidate pools from
view-local eligible donors and rebuild pseudo-galleries for the role BEFORE
calling fit_role. The permitted-species list covers all species used by that
role, including donor and training-label sources. predict_oof refuses any
overlap with the allowed role. It cannot inspect provenance missing upstream.

TrainConfig.noise>0 adds a conditional, fixed-pool consistency regularizer
on observed IR points. Full-pipeline perturbation analysis must regenerate
donors, masks, parent and menu upstream. No perturbation at prediction.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import os
import tempfile
import numpy as np

if __package__:
    from . import wide_pool, lightglue_spec as net
else:
    import wide_pool, lightglue_spec as net

torch = net.torch
SEEDS = (2026, 2027, 2028)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 8
    batch_size: int = 8
    lr: float = .001
    weight_decay: float = .0001
    width: int = 32
    heads: int = 4
    dropout: float = .05
    noise: float = 0.
    consistency: float = .05
    loss_weights: dict = field(default_factory=dict)

    reserve_shift_options: dict = field(default_factory=dict)
    dense_sup: bool = False
    hierarchical: bool = False

    def __post_init__(self):
        if type(self.dense_sup)!=bool or not isinstance(self.reserve_shift_options,dict):raise ValueError("invalid controls")
        if any(type(n) is not int or n < 1 for n in
               (self.epochs,self.batch_size,self.width,self.heads)):
            raise ValueError("positive integer training dimensions required")
        x = [self.lr,self.weight_decay,self.dropout,self.noise,self.consistency]
        if (self.width % self.heads or not np.isfinite(x).all()
                or min(x) < 0 or self.lr == 0 or self.dropout >= 1):
            raise ValueError("invalid training options")
        if not isinstance(self.loss_weights,dict) or any(
                not isinstance(k,str) or not np.isfinite(v) or v < 0
                for k,v in self.loss_weights.items()):
            raise ValueError("invalid auxiliary loss scales")


@dataclass(frozen=True)
class FittedRole:
    models: tuple
    allowed: frozenset
    config: TrainConfig
    history: tuple
    effect: object = None
    hierarchy: object = None


def _id(t):
    if (not isinstance(t,(str,int,np.integer)) or isinstance(t,(bool,np.bool_))
            or not str(t).strip()):
        raise ValueError("expected nonempty role keys")
    return str(t).strip()


def _ids(seq):
    if isinstance(seq,(str,bytes)):
        raise ValueError("expected a sequence of keys")
    return [_id(x) for x in seq]


def view_weights(species,specimen=None):
    """Equal species mass; then equal specimen mass; then equal view mass."""
    s = _ids(species)
    ids = _ids(specimen) if specimen is not None else list(map(str,range(len(s))))
    if not s or len(s) != len(ids):
        raise ValueError("need one species and specimen key per training row")
    owner = {}
    for sp,i in zip(s,ids):
        if owner.setdefault(i,sp) != sp:
            raise ValueError("one specimen assigned to more than one species")
    n = Counter(owner.values())
    k = Counter(ids)
    return np.asarray([1./(len(n)*n[sp]*k[i]) for sp,i in zip(s,ids)],dtype=float)


def _features(block,device):
    raw = wide_pool.batch_inputs(block)
    return {k:torch.as_tensor(v,device=device,
                              dtype=torch.bool if v.dtype.kind == 'b' else torch.float32)
            for k,v in raw.items()}


def _consistency(model,features,weights,sigma):
    # Compare predictions on the same hypotheses, without dropout noise.
    model.eval()
    with torch.no_grad():
        teacher = model(**features)
        x = features['ir']
        perturbed = torch.where(features['observed'],
                                (x + sigma*torch.randn_like(x)).clamp(0.,1.),x)
    pupil = model(**{**features,'ir':perturbed})
    model.train()
    def row_loss(key,mask):
        delta = (teacher[key]-pupil[key]).square()
        if delta.ndim == 3:
            delta = delta.sum(-1)
        valid = teacher[mask]
        return (delta*valid).sum(1)/valid.sum(1).clamp_min(1)
    penalty = row_loss('keep_probability','anchor') + row_loss('recovery_probability','addon')
    penalty += row_loss('shift_probs','addon')
    penalty += (teacher['state_probs']-pupil['state_probs']).square().sum(1)
    return (penalty*penalty.new_tensor(weights)).sum()/float(weights.sum())


def _model(c):
    return net.LightGlueSpec(c.width,c.heads,c.dropout)


def fit_role(pools,targets,species,allowed_species,*,specimen=None,config=None,device='cpu'):
    """Train three seeds. Supply specimen keys whenever rows repeat specimens.

    Pools/targets are aligned lists from build_pool / Labeler.family_targets.
    No caller-provided validation set, gallery or test metric enters training.
    Record only weighted batch losses as optimization diagnostics.
    """
    net._needs_torch()
    if __package__:
        from .geometry_labels import batch_targets
    else:
        from geometry_labels import batch_targets
    c = config if isinstance(config,TrainConfig) else TrainConfig(**(config or {}))
    train = _ids(species)
    allowed = frozenset(_ids(allowed_species))
    n = len(train)
    if n != len(pools) or n != len(targets) or not n or not set(train) <= allowed:
        raise ValueError("training rows misaligned or species outside this fit role")
    weight = view_weights(train,specimen)
    for p,y in zip(pools,targets):
        if len(p.mu) != len(y['shift_targets']):
            raise ValueError("pool and labels do not share the same candidate axis")
    models,log = [],[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = _model(c).to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=c.lr,weight_decay=c.weight_decay)
        for epoch in range(c.epochs):
            order = rng.permutation(n)
            stats = Counter()
            model.train()
            for start in range(0,n,c.batch_size):
                idx = order[start:start+c.batch_size]
                x = _features([pools[i] for i in idx],device)
                weights = weight[idx]
                y = batch_targets([targets[i] for i in idx],size=x['valid'].shape[1],
                                  view_weight=weights)
                opt.zero_grad(set_to_none=True)
                loss,parts = net.proposal_loss(model(**x), y, weights=c.loss_weights, reserve_shift_options=c.reserve_shift_options)
                if c.noise and c.consistency:
                    parts['consistency'] = _consistency(model,x,weights,c.noise)
                    loss = loss + c.consistency*parts['consistency']
                if not torch.isfinite(loss):
                    raise FloatingPointError("invalid proposal loss")
                # Relative batch mass avoids giving a small final batch
                # the same effective sample weight as a full one.
                mass = float(weights.sum())
                (loss*(mass*n/c.batch_size)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                for k,v in dict(total=loss,**parts).items():
                    stats[k] += float(v.detach())*mass
            log.append(dict(seed=seed,epoch=epoch+1,**stats))
        models.append(model.eval())
    return FittedRole(tuple(models),allowed,c,tuple(log))


def predict_role(role,pools,*,query_species=None,batch_size=None):
    """One dict of unpadded NumPy predictions per view, no hidden states.

    With query_species only a preflight disjointness check is performed; no
    species values enter the network. Deployment can omit species entirely.
    """
    net._needs_torch()
    if query_species is not None:
        keys = _ids(query_species)
        if len(keys) != len(pools) or role.allowed.intersection(keys):
            raise ValueError("query overlaps training role or missing assignment")
    batch_size = role.config.batch_size if batch_size is None else batch_size
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    device = next(role.models[0].parameters()).device
    out = []
    for start in range(0,len(pools),batch_size):
        block = pools[start:start+batch_size]
        pred = net.ensemble_predict(role.models, **_features(block,device))
        keys = ('keep_probability','recovery_probability','rank','coarse','gain',
                'rank_sd','margin','reserve_score','reserve_sd','relative_reserve_sd','shift_logits','shift_probs','local_known','anchor','addon')
        for j,p in enumerate(block):
            row = {k:pred[k][j,:len(p.mu)].cpu().numpy().copy() for k in keys}
            row['state_probs'] = pred['state_probs'][j].cpu().numpy().copy()
            out.append(row)
    return out


def predict_oof(role,pools,query_species):
    """OOF calls must include legal grouping information for exclusion."""
    if query_species is None:
        raise ValueError("OOF checks require species keys")
    return predict_role(role,pools,query_species=query_species)


def save_role(role,directory):
    """Atomic, pickle-free training checkpoint. Never replace an existing role."""
    path = Path(directory)
    path.mkdir(parents=True,exist_ok=True)
    name = path/'proposal.npz'
    if name.exists():
        raise FileExistsError(name)
    if len(role.models) != len(SEEDS) or not role.allowed:
        raise ValueError("incomplete role")
    meta = dict(format=1,config=asdict(role.config),allowed=sorted(role.allowed),
                history=role.history,seeds=SEEDS)
    arrays = {'meta':np.array(json.dumps(meta,allow_nan=False))}
    if role.config.hierarchical:
        if role.hierarchy is None:raise ValueError('missing hierarchy')
        role.hierarchy.save(path/'hierarchy.npz')
    if role.effect is not None:
        for k,v in vars(role.effect).items():arrays["sup_"+k]=v
    for seed,model in zip(SEEDS,role.models):
        for k,v in model.state_dict().items():
            arr = v.detach().cpu().numpy()
            if not np.isfinite(arr).all():
                raise FloatingPointError("nonfinite model state")
            arrays[f'{seed}_{k}'] = arr
    with tempfile.NamedTemporaryFile(dir=path,suffix='.npz',delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp,**arrays)
        # Windows rename in the same directory fails if the destination exists.
        # POSIX rename could replace another writer's checkpoint, so use link there.
        if os.name == 'nt':
            os.rename(tmp, name)
        else:
            os.link(tmp, name)
    finally:
        tmp.unlink(missing_ok=True)
    return name


def load_role(directory,device='cpu'):
    """Load only known schema, finite arrays and matching tensor shapes."""
    net._needs_torch()
    with np.load(Path(directory)/'proposal.npz',allow_pickle=False) as z:
        meta = json.loads(z['meta'].item())
        if (meta.get('format') != 1 or tuple(meta['seeds']) != SEEDS
                or not meta.get('allowed')):
            raise ValueError("incompatible or incomplete checkpoint")
        c = TrainConfig(**meta['config'])
        if c.width > 4096:
            raise ValueError("unexpected network dimensions")
        allowed = frozenset(_ids(meta['allowed']))
        models = []
        for seed in SEEDS:
            model = _model(c)
            state = {}
            for k,v in model.state_dict().items():
                a = z[f'{seed}_{k}']
                if tuple(v.shape)!=a.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError("incompatible model weights")
                state[k] = torch.from_numpy(a)
            model.load_state_dict(state,strict=True)
            models.append(model.to(device).eval())
        effect=None
        if 'sup_beta' in z:
            from sup_effect import Effect
            effect=Effect(*(z['sup_'+k] for k in ('mean','scale','beta','samples')))
    import hierarchy
    hh=hierarchy.split_load(Path(directory)/'hierarchy.npz') if c.hierarchical else None
    return FittedRole(tuple(models),allowed,c,tuple(meta['history']),effect,hh)

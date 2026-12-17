"""Matched-menu control and deterministic training-only calibration helpers (PyTorch).
Use only complete cross-fitted training policies. No tuning on the outer observations.
"""
import math
import torch
from torch import nn
if __package__:
    from .neural import SlotOutput
    from .budget_dp import hard_select,SEEDS
else:
    from neural import SlotOutput
    from budget_dp import hard_select,SEEDS

class SimpleArbiter(nn.Module):
    """One affine score per operator with identical inputs, K=0, shared A/B/C."""
    def __init__(self, context_dim, alt_dim, add_dim):
        super().__init__()
        self.t=nn.Linear(context_dim+alt_dim,1)
        self.a=nn.Linear(context_dim+add_dim,1)

    def forward(self,context,alt,add,valid):
        b=len(context)
        if valid.shape!=(b,5) or valid.dtype!=torch.bool or not valid[:,0].all():
            raise ValueError("five-slot mask with K required")
        c=context.detach()
        t=alt.detach().masked_fill(~valid[:,1:2],0.)
        a=add.detach().masked_fill(~valid[:,2:,None],0.)
        q=self.t(torch.cat([c,t],-1))
        w=self.a(torch.cat([c[:,None].expand(-1,3,-1),a],-1)).squeeze(-1)
        x=torch.cat([torch.zeros_like(q),q,w],1).masked_fill(~valid,-torch.inf)
        if not torch.isfinite(x[valid]).all():
            raise ValueError("non-finite input")
        return SlotOutput(x,valid,x.softmax(-1))

# (all T, extra T1, all single ADD), applied to K-centred logits without a new fit.
OFFSETS = {"direct":(0.,0.,0.), "guard":(-.20,-.15,-.20),
           "precision":(-.10,-.10,-.45), "gain":(0.,0.,.20),
           "exchange":(.10,.10,-.10), "caution":(.0,-.30,.0)}

@torch.no_grad()
def apply_policy(seed_logits, valid, is_t1, name):
    if set(seed_logits)!=set(SEEDS):
        raise ValueError("3 aligned seeds required")
    if is_t1.shape!=(len(valid),) or is_t1.dtype!=torch.bool or (is_t1&~valid[:,1]).any():
        raise ValueError("is_t1 [V] must refer to valid T")
    t,extra,a=OFFSETS[name]
    adjusted={}
    for seed,x in seed_logits.items():
        z=x.clone()
        z[:,1]+=t+extra*is_t1.to(z.dtype)
        z[:,2:]+=a
        adjusted[seed]=z
    return hard_select(adjusted,valid)

@torch.no_grad()
def choose_training_policy(panel, seed_logits, is_t1):
    """Select once on held-out TRAINING rows reassembled by species.
    Panel must contain out-of-fit rows from both heads. Do not pass a final evaluation Panel.
    """
    options=[]
    for i,name in enumerate(OFFSETS):
        pick=apply_policy(seed_logits,panel.valid,is_t1,name)
        r=panel.hard_score(pick)
        rates=[float(x) for x in r.rates]
        excess=sum(max(0.,v/b-1.) for v,b in zip(rates,(1.171,.96,550/640)))
        f=r.condition_f1
        # clean, all four degradations and extra focus on mask25/snr10
        score=.30*float(f[0])+.50*float(f[1:].mean())+.10*float(f[2]+f[4])
        stats=dict(name=name,violation=excess,score=score,clean=float(r.clean_f1),
                   deg=float(r.degraded_f1),rates=rates,edits=int((pick!=0).sum()))
        if not all(map(math.isfinite,[excess,score,*rates])):
            raise ValueError("invalid training statistics")
        options.append(((excess>0,excess,-score,-float(r.degraded_tp),i),stats))
    return min(options,key=lambda x:x[0])[1]["name"],[item[1] for item in options]


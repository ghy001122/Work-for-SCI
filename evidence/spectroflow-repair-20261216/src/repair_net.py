"""Small query-conditioned set model, forward pass only. No labels or identifiers."""
import torch
from torch import nn


def ir_tokens(ir, mask, block=32):
    """[N,L] observed relative IR and validity, grid 374 + 2*i. Output [N,P,9]."""
    if mask.dtype!=torch.bool or ir.shape!=mask.shape or ir.ndim!=2:
        raise ValueError('expected IR and a bool mask of the same [N,L] shape')
    if not torch.isfinite(ir[mask]).all():
        raise ValueError('nonfinite IR in a valid bin')
    x=ir.masked_fill(~mask,0).float()
    n,l=x.shape
    if l<3 or block<1:
        raise ValueError('too few bins or invalid patch size')
    pad=(-l)%block
    def chunks(z):
        return nn.functional.pad(z,(0,pad)).reshape(n,-1,block)
    m=chunks(mask)
    pop=m.sum(-1).clamp_min(1)
    den=chunks(torch.ones_like(x)).sum(-1)
    y=chunks(x)
    mean=y.sum(-1)/pop
    hi=y.masked_fill(~m,-torch.inf).amax(-1).masked_fill(~m.any(-1),0)
    pair=mask[:,1:]&mask[:,:-1]
    triple=pair[:,1:]&pair[:,:-1]
    d=x[:,1:]-x[:,:-1]
    def diff_mean(v,ok):
        a=chunks(nn.functional.pad(v.masked_fill(~ok,0),(l-v.size(1),0)))
        b=chunks(nn.functional.pad(ok,(l-v.size(1),0)))
        return a.sum(-1)/b.sum(-1).clamp_min(1)
    grid=(374.+2*torch.arange(l,device=x.device).float()).expand_as(x)
    loc=chunks(grid).sum(-1)/den/4000.
    t=torch.stack([m.sum(-1)/den,mean,hi,(y*y).sum(-1)/pop,
                   diff_mean(d,pair),diff_mean(d.abs(),pair),
                   diff_mean((d[:,1:]-d[:,:-1]).abs(),triple),loc,torch.log(loc)],-1)
    return t,m.any(-1)


class RepairNet(nn.Module):
    """Set self-attention + IR cross-attention. MLP control has no attention."""
    def __init__(self, features, width=32, heads=4, attention=True):
        super().__init__()
        self.attention=attention
        self.embed=nn.Sequential(nn.Linear(features,width), nn.LayerNorm(width),nn.SiLU())
        self.ir=nn.Sequential(nn.Linear(9,width), nn.LayerNorm(width),nn.SiLU())
        if attention:
            self.cross=nn.MultiheadAttention(width,heads,batch_first=True)
            self.selfatt=nn.MultiheadAttention(width,heads,batch_first=True)
        else:
            self.pooled=nn.Sequential(nn.Linear(width*2,width*3),nn.SiLU(),
                                      nn.Linear(width*3,width))
        self.norm=nn.LayerNorm(width)
        self.out=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self, x, legal, ir, mask):
        # x is standardized on training rows only. Include peak position, type,
        # relative location to measured windows, anchor and donor evidence explicitly.
        if x.ndim!=3 or x.shape[:2]!=legal.shape or legal.dtype!=torch.bool:
            raise ValueError('expected [N,K,F] features and [N,K] bool legality')
        if x.shape[1]==0:
            empty=x.sum(-1)
            return empty,empty
        if not torch.isfinite(x[legal]).all():
            raise ValueError('invalid legal feature')
        t,v=ir_tokens(ir,mask)
        def safe(valid):
            u=valid.clone()
            u[:,0]|=~valid.any(1)
            return ~u
        def avg(q,ok):
            return q.masked_fill(~ok[...,None],0).sum(1,keepdim=True)/ok.sum(1)[:,None,None].clamp_min(1)
        h=self.embed(x.masked_fill(~legal[...,None],0))
        z=self.ir(t).masked_fill(~v[...,None],0)
        if self.attention:
            ctx=self.cross(h,z,z,key_padding_mask=safe(v),need_weights=False)[0]
            h=h+ctx*v.any(1)[:,None,None]
            h=h+self.selfatt(h,h,h,key_padding_mask=safe(legal),need_weights=False)[0]
        else:
            h=h+self.pooled(torch.cat([h,avg(z,v).expand_as(h)],-1))
        h=self.norm(h)
        return self.out(torch.cat([h,h-avg(h,legal)],-1)).unbind(-1)

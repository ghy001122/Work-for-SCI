"""Anchor-Delta scorer on shared physical candidate spectra."""
import torch
from torch import nn
from torch.nn import functional as F
from network import Ranker,pooling
class AnchorDelta(Ranker):
    def __init__(self,attention=True):
        super().__init__(48,attention)
        del self.head;del self.shift
        self.delta=nn.Sequential(nn.Conv1d(4,16,7,stride=3,padding=3),nn.GELU(),nn.Conv1d(16,24,7,stride=3,padding=3),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.join=nn.Sequential(nn.Linear(48+18+24,48),nn.GELU(),nn.Dropout(.10))
        self.utility=nn.Linear(48,1);self.positive=nn.Linear(48,1)
        nn.init.zeros_(self.utility.weight);nn.init.zeros_(self.utility.bias)
    def forward(self,q,don,ram,rm,slots,meta,features,center,scale,ys,win):
        n,k=don.shape[:2];jr=torch.arange(n,device=q.device)[:,None]
        enc=self.enc(torch.cat([q[:,None],don],1).flatten(0,1)).reshape(n,k+1,4,-1)
        qe=enc[:,:1,:3].expand(-1,k,-1,-1);de=enc[:,1:,:3]
        r=self.renc(torch.stack([ram*rm,rm,self.rcoord.expand_as(ram)],2).flatten(0,1)).transpose(1,2)
        rmask=F.max_pool1d(rm.reshape(-1,1,625),5,5).squeeze(1)>0
        re=torch.stack([pooling(r,rmask&b[None]) for b in self.rb],1).reshape(n,k,3,-1)
        co=self.corr(self.local_corr(q,don));high=enc[:,0,3][:,None,None,:].expand_as(qe)
        ctx=self.interact(torch.cat([qe-de,qe*de,re,co,high],-1));per=ctx.mean(2)
        ca=self.cross(per,per,per,key_padding_mask=~slots,need_weights=False)[0] if self.cross is not None else self.poolmix(pooling(per,slots))[:,None,:]
        candidate=(ctx+ca[:,:,None])[jr,meta[:,:,0],meta[:,:,1]]
        base=ys[:,:1].expand_as(ys)
        stack=torch.stack([base,ys-base,win,self.rcoord.expand_as(ys)],2)
        delta=self.delta(stack.flatten(0,1)).reshape(n,ys.shape[1],24)
        h=self.join(torch.cat([candidate,delta,((features-center)/scale).clamp(-8,8)],-1))
        u=self.utility(h).squeeze(-1);u=u-u[:,:1]
        return u,self.positive(h).squeeze(-1)

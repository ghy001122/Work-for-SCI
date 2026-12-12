"""Query-conditioned candidate scores. No sample or mineral identifier is a model feature."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def pooling(x,mask):
    w=mask.to(x.dtype)
    return (x*w[...,None]).sum(-2)/w.sum(-1,keepdim=True).clamp_min(1)

class Encoder(nn.Module):
    def __init__(self,d,attention):
        super().__init__()
        self.stems=nn.ModuleList(nn.Conv1d(4,8,k,padding=k//2) for k in (3,7,15))
        self.patch=nn.Conv1d(24,d,8,stride=8)
        self.position=nn.Linear(4,d,bias=False)
        self.pre=nn.LayerNorm(d);self.post=nn.LayerNorm(d)
        self.conv=nn.Sequential(nn.Conv1d(d,d,7,padding=3,groups=d),nn.GELU(),nn.Conv1d(d,d,1))
        self.attention=nn.MultiheadAttention(d,4,.1,batch_first=True) if attention else None
        self.mix=nn.Linear(d,d) if not attention else None
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,d))
        axis=torch.linspace(math.log(374),math.log(4000),1024).exp().reshape(128,8).mean(1)
        u=(axis.log()-math.log(374))/math.log(4000/374)
        self.register_buffer('pos',torch.stack([u,axis/4000,torch.sin(2*math.pi*u),torch.cos(2*math.pi*u)],1))
        self.register_buffer('bands',torch.stack([axis<=1428,(axis>=374)&(axis<=850),(axis>=850)&(axis<=1428),axis>1428]))
    def forward(self,x):
        m=F.max_pool1d(x[:,2:3],8,8).squeeze(1)>0
        x=torch.cat([F.gelu(stem(x)) for stem in self.stems],1)
        x=self.patch(x).transpose(1,2)+self.position(self.pos)
        n=self.pre(x); empty=~m.any(1); safe=m.clone();safe[empty,0]=True
        a=self.attention(n,n,n,key_padding_mask=~safe,need_weights=False)[0] if self.attention else self.mix(pooling(n,m))[:,None,:]
        x=x+a
        x=x+self.conv(self.post(x).transpose(1,2)).transpose(1,2)
        x=x+self.ff(x)
        return torch.stack([pooling(x,m&region[None]) for region in self.bands],1)

class Ranker(nn.Module):
    def __init__(self,d,attention=True):
        super().__init__()
        self.enc=Encoder(d,attention)
        self.renc=nn.Sequential(nn.Conv1d(3,d,5,stride=5),nn.GELU(),nn.Conv1d(d,d,5,padding=2,groups=d))
        ra=torch.arange(180.,1429.,2).reshape(125,5).mean(1)
        self.register_buffer('rb',torch.stack([ra>374,(ra>374)&(ra<=850),ra>=850]))
        axis=torch.linspace(math.log(374),math.log(4000),1024).exp()
        self.register_buffer('ib',torch.stack([axis<=1428,axis<=850,(axis>=850)&(axis<=1428)]))
        self.register_buffer('axis',axis)
        self.register_buffer('rcoord',torch.linspace(180/1428,1,625))
        self.corr=nn.Linear(51,d)
        self.interact=nn.Sequential(nn.Linear(5*d,d),nn.GELU(),nn.LayerNorm(d))
        self.cross=nn.MultiheadAttention(d,4,.1,batch_first=True) if attention else None
        self.poolmix=nn.Linear(d,d) if not attention else None
        self.head=nn.Sequential(nn.Linear(d+14,d),nn.GELU(),nn.Dropout(.1),nn.Linear(d,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.shift=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))
    def local_corr(self,q,don):
        # The last axis is displacement on the log grid, not a learned donor rank.
        qv=q[:,None,0]+3*q[:,None,1];dv=don[:,:,0]+3*don[:,:,1]
        dv=F.pad(dv,(25,25)).unfold(-1,51,1)
        valid=F.pad(don[:,:,2],(25,25)).unfold(-1,51,1)*q[:,None,2,:,None]
        qv=qv[...,None]
        out=[]
        for b in self.ib:
            m=valid*b[None,None,:,None];n=m.sum(2).clamp_min(1)
            a=(qv*m).sum(2)/n; v=(dv*m).sum(2)/n
            va=((qv*qv*m).sum(2)/n-a*a).clamp_min(1e-7)
            vb=((dv*dv*m).sum(2)/n-v*v).clamp_min(1e-7)
            cov=(qv*dv*m).sum(2)/n-a*v
            out.append(torch.where(n>=16,(cov/(va*vb).sqrt()).clamp(-1,1),0.))
        return torch.stack(out,2)
    def forward(self,q,don,ram,rm,slots,meta,features,center,scale):
        n,k=don.shape[:2]; jr=torch.arange(n,device=q.device)[:,None]
        encoded=self.enc(torch.cat([q[:,None],don],1).flatten(0,1)).reshape(n,k+1,4,-1)
        qe=encoded[:,:1,:3].expand(-1,k,-1,-1)
        de=encoded[:,1:,:3]
        r=self.renc(torch.stack([ram*rm,rm,self.rcoord.expand_as(ram)],2).flatten(0,1)).transpose(1,2)
        rmask=F.max_pool1d(rm.reshape(-1,1,625),5,5).squeeze(1)>0
        re=torch.stack([pooling(r,rmask&b[None]) for b in self.rb],1).reshape(n,k,3,-1)
        co=self.corr(self.local_corr(q,don))
        high=encoded[:,0,3][:,None,None,:].expand_as(qe)
        ctx=self.interact(torch.cat([qe-de,qe*de,re,co,high],-1))
        per=ctx.mean(2)
        cross=self.cross(per,per,per,key_padding_mask=~slots,need_weights=False)[0] if self.cross else self.poolmix(pooling(per,slots))[:,None,:].expand_as(per)
        grid=ctx+cross[:,:,None]
        candidate=grid[jr,meta[:,:,0],meta[:,:,1]]
        normalized=((features-center)/scale).clamp(-8,8)
        res=self.head(torch.cat([candidate,normalized],-1)).squeeze(-1)
        det=features[:,:,:2].mean(-1)
        return det+res-res[:,:1]
    def shift_loss(self,q):
        # Move each contiguous measured interval by a known bounded physical shift.
        n=q.shape[0]; k=torch.randint(-3,4,(n,1),device=q.device)
        axis=self.axis
        edge=((axis-374)/48).clamp(0,1)*((1428-axis)/48).clamp(0,1)
        shift=24*torch.tanh(axis*torch.expm1(.025*k/3*edge)/24)
        forward=axis+shift
        i=torch.searchsorted(forward.contiguous(),axis.expand(n,-1).contiguous()).clamp(1,1023)
        lo=i-1; frac=((axis-forward.gather(1,lo))/(forward.gather(1,i)-forward.gather(1,lo)).clamp_min(1e-5)).clamp(0,1)
        m=q[:,2].gather(1,lo)*q[:,2].gather(1,i)
        v=(q[:,0].gather(1,lo)*(1-frac)+q[:,0].gather(1,i)*frac)*m
        der=torch.zeros_like(v);der[:,1:]=(v[:,1:]-v[:,:-1])*m[:,1:]*m[:,:-1]
        ed=torch.zeros_like(v);ed[:,1:]=(m[:,1:]-m[:,:-1]).abs()
        syn=torch.stack([v,der,m,ed],1)
        a,b=self.enc(torch.cat([q,syn],0))[:,0].chunk(2,0)
        return F.smooth_l1_loss(self.shift(torch.cat([a,b-a],1)).squeeze(-1),k[:,0].float()/3)

class Lite(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(4,16,11,4,5),nn.GELU(),nn.Conv1d(16,32,7,4,3),nn.GELU(),
                         nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(256,48),nn.GELU(),nn.Linear(48,32))
    def forward(self,q):
        return F.interpolate(F.softplus(self.net(q))[:,None],size=625,mode='linear',align_corners=True)[:,0]

"""PSG and the matched pooled MLP. The two models share coordinates, anchor
conditioning, evidence, proposal limits, kernel normalization and losses.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from render import torch_kernels

D=48
Q=24
L=3
FEATURES='x mask mu w valid hmax fam mem m_ok donor_y donor_m old o_ok shared op anchor ys support'.split()

def block(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))

def pooled(z,mask):
    v=mask.unsqueeze(-1)
    n=v.sum(-2).clamp_min(1)
    avg=(z*v).sum(-2)/n
    std=((((z-avg.unsqueeze(-2))**2*v).sum(-2)/n)+1.e-8).sqrt()
    mx=z.masked_fill(~v,-1.e6).amax(-2)
    return torch.cat((avg,mx.masked_fill(~v.any(-2),0.),std),-1)

def attend(score,z,mask):
    s=score.masked_fill(~mask,-1.e6).softmax(-1)*mask
    return (z*s.unsqueeze(-1)).sum(-2)


def ir_source(x,m,mu):
    """Physical wavenumber, not Raman grid position. Only same-segment differences."""
    n=x.shape[0]
    k=(torch.arange(x.shape[1],device=x.device,dtype=x.dtype)*2+374)/4000
    dx=F.pad((x[:,1:]-x[:,:-1])*m[:,1:]*m[:,:-1],(1,0))
    z=torch.stack([x,10*dx,m.float(),k.expand(n,-1)],-1)
    # 114 patch summaries include all 1814 bins, no derivative across gaps.
    global_mask=F.pad(m,(0,10)).view(n,114,16)
    g=F.pad(z,(0,0,0,10)).view(n,114,16,4)
    glob=torch.cat([(g*global_mask[...,None]).sum(2)/global_mask.sum(-1,keepdim=True).clamp_min(1),
                    (g[...,0]*global_mask).amax(-1,keepdim=True),
                    global_mask.float().mean(-1,keepdim=True)],-1)
    b=torch.round((mu-374)/2).long()
    rel=torch.arange(-12,13,device=x.device)
    idx=b[:,:,None]+rel[None,None]
    rows=torch.arange(n,device=x.device)[:,None,None]
    good=m[rows,idx.clamp(0,x.shape[1]-1)] & (idx>=0)&(idx<x.shape[1]) & (mu[:,:,None]>=374)
    # Center must be measured; retain the contiguous visible region only.
    cm=torch.cat([good[...,:13].flip(-1).float().cumprod(-1).flip(-1)[...,:-1],
                  good[...,12:].float().cumprod(-1)],-1).bool()
    cm=cm & (cm.sum(-1,keepdim=True)>=8)
    visibility=cm.float().mean(-1)
    loc=z[rows,idx.clamp(0,x.shape[1]-1)]
    loc=torch.cat([loc,(rel.float()/12).view(1,1,-1,1).expand(n,Q,-1,1)],-1)
    return loc,cm,glob,global_mask.any(-1),visibility


def expert_context(a,nu):
    """Shared old/new query evidence at centers ±8 and ±16 cm-1."""
    anchor=a['anchor'][:,None]
    sig=torch.cat((anchor,a['ys'],a['ys']-anchor,a['support'].float()),1)
    idx=torch.round((nu-180)/2).long().unsqueeze(-1)+torch.arange(-8,9,4,device=nu.device)
    rows=torch.arange(len(idx),device=nu.device)[:,None,None]
    return sig.transpose(1,2)[rows,idx.clamp(0,624)].flatten(-2)


class PeakSet(nn.Module):
    def __init__(self,method,stageB=False):
        super().__init__()
        assert method in ('PSG','MLP')
        self.method=method
        self.stageB=stageB
        self.oper=block(108,D,D)
        self.old=block(54,D,D)
        self.new=block(62,D,D)
        self.mem=block(14,32,24)
        self.g=block(6,32,D)
        self.loc=block(5,32,D)
        self.dval=block(26,D,D)
        self.pre=nn.LayerNorm(D)
        self.post=nn.LayerNorm(D)
        self.ff=block(D,96,D)
        if method=='PSG':
            self.offset=block(D+24,D,L)
            nn.init.zeros_(self.offset[-1].weight)
            with torch.no_grad():
                self.offset[-1].bias.copy_(torch.atanh(torch.tensor([-1/3,0.,1/3])))
            self.lq=nn.Linear(D,D)
            self.gq=nn.Linear(D,D)
            self.dq=nn.Linear(D,D)
            self.qkv=nn.Linear(D,D*3)
            self.relation=block(3,24,4)
            self.project=nn.Linear(D,D)
        else:
            self.gpool=nn.Linear(D*3,D)
            self.lpool=nn.Linear(D*3,D)
            self.dpool=nn.Linear(D*3,D)
            self.spool=nn.Linear(D*3,D)
        self.head=block(D+1,D,3)
        with torch.no_grad():
            self.head[-1].bias[:] = torch.tensor([-.4,0.,.35])
            self.head[-1].weight[1].mul_(.02)
        if stageB:
            self.exit=block(D,D,1)
            nn.init.constant_(self.exit[-1].bias,-.5)

    def donors(self,a,q):
        mem=self.mem(a['mem'])
        if self.method=='PSG':
            inp=torch.cat([q.unsqueeze(-2).expand(-1,-1,mem.size(2),-1),mem],-1)
            delta=12*torch.tanh(self.offset(inp))
        else:
            delta=q.new_tensor([-4.,0.,4.]).reshape(1,1,1,L).expand(*mem.shape[:-1],-1)
        k=(a['mu'][:,:,None,None]+delta-180)/2
        lo=k.floor().long()
        hi=lo+1
        rows=torch.arange(len(k),device=k.device)[:,None,None,None]
        ids=torch.arange(mem.size(2),device=k.device)[None,None,:,None]
        left=(rows,ids,lo.clamp(0,624))
        right=(rows,ids,hi.clamp(0,624))
        mask=(lo>=0)&(hi<625)&a['donor_m'][left]&a['donor_m'][right]&a['m_ok'][...,None]
        val=a['donor_y'][left]*(hi.float()-k)+a['donor_y'][right]*(k-lo.float())
        token=self.dval(torch.cat([mem.unsqueeze(-2).expand(-1,-1,-1,L,-1),val[...,None],
                                   delta[...,None]/12],-1)).flatten(2,3)
        ok=mask.flatten(2,3)
        if self.method=='PSG':
            agg=attend((self.dq(q)[:,:,None]*token).sum(-1)/math.sqrt(D),token,ok)
        else:
            agg=self.dpool(pooled(token,ok))
        return agg*ok.any(-1,keepdim=True),~ok.any(-1)

    def sets(self,z,mu,width,ok,incidence):
        b,n,d=z.shape
        if self.method=='MLP':
            return self.spool(pooled(z,ok)).unsqueeze(1)
        q,k,v=self.qkv(z).reshape(b,n,3,4,12).permute(2,0,3,1,4).unbind(0)
        # Bias from distance, cosine overlap of unit-area kernels, shared real donor.
        y=F.normalize(torch_kernels(mu,width),dim=-1)
        h=incidence.float()
        rel=torch.stack([torch.log1p(abs(mu[:,:,None]-mu[:,None,:])/8),
                         y@y.transpose(1,2),((h@h.transpose(1,2))>0).float()],-1)
        logits=(q@k.transpose(-1,-2))/math.sqrt(12)+self.relation(rel).permute(0,3,1,2)
        keep=ok[:,None,None,:]
        alpha=logits.masked_fill(~keep,-1.e6).softmax(-1)*keep
        return self.project((alpha@v).transpose(1,2).reshape(b,n,d))

    def forward(self,a):
        loc,cm,glob,gm,gate=ir_source(a['x'],a['mask'],a['mu'])
        valid=a['valid'] & a['mask'].any(-1,keepdim=True)
        both=torch.cat([valid,a['o_ok']],1)
        nu=torch.cat([a['mu'],a['old'][...,0]*1428],1)
        width=torch.cat([a['w'],a['old'][...,2]*24],1)
        ex=expert_context(a,nu)
        oper=self.oper(a['op'])[:,None]
        old=self.old(torch.cat([ex[:,Q:],a['old']],-1))+oper
        q=self.new(torch.cat([ex[:,:Q],a['fam'],gate[...,None],(gate==0).float()[...,None]],-1))+oper
        local=self.loc(loc)
        global_v=self.g(glob)
        if self.method=='PSG':
            loc_ctx=attend((self.lq(q).unsqueeze(-2)*local).sum(-1)/math.sqrt(D),local,cm)
            gl_ctx=attend((self.gq(q)@global_v.transpose(1,2))/math.sqrt(D),
                          global_v[:,None],gm[:,None])
        else:
            loc_ctx=self.lpool(pooled(local,cm))
            gl_ctx=self.gpool(pooled(global_v,gm))[:,None]
        donor,empty=self.donors(a,q)
        z=self.pre(torch.cat([q+gate[...,None]*loc_ctx+(1-gate[...,None])*gl_ctx+donor,old],1))
        joint=self.post(z+self.sets(z,nu,width,both,a['shared']))
        h=joint[:,:Q]
        logits,delta,u=self.head(torch.cat([h+self.ff(h),empty.float()[...,None]],-1)).unbind(-1)
        score=logits.sigmoid()*valid
        mu=(a['mu']+12*delta.tanh()).clamp(180,1428)
        kernel=torch_kernels(mu,a['w'])
        nominal=a['hmax']*u.sigmoid()/kernel.amax(-1).clamp_min(1.e-7)*valid
        area=score*nominal
        y=a['anchor']+(kernel*area[...,None]).sum(1)
        out=dict(score=score,mu=mu,area=area,soft=y,logits=logits,nominal=nominal,gate=gate,empty=empty,valid=valid)
        if self.stageB:
            active=(a['parts'].sum(-1)>0)&a['o_ok']&a['mask'].any(-1,keepdim=True)&valid.any(-1,keepdim=True)
            h_old=joint[:,Q:]
            logit=self.exit(h_old+self.ff(h_old)).squeeze(-1)
            q=logit.sigmoid()*active
            out.update(sup_logit=logit,suppress=q,sup_valid=active,
                       soft=y-.2*(q[...,None]*a['parts']).sum(1))
        return out

"""PhyEx-Former proposed ADD head. PyTorch, prediction-side tensors only.

References: Rao et al., MSA Transformer, ICML 2021 (two axes);
Ye et al., Differential Transformer, ICLR 2025 (subtractive attention).
Here the axes are donors and aligned Raman families. The two distributions
are supported on physically different sets. No pretrained parameters.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

def dense(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))

def weights(logits, allowed):
    """All-masked rows return zero, including on half precision inputs."""
    a=logits.float().masked_fill(~allowed,-1e20).softmax(-1)
    return (a*allowed).to(logits.dtype)

def margin(logits):
    """Same ordering as P(good)-P(harm), without imposing a 0 cutoff."""
    g,h,n=logits.float().unbind(-1)
    return torch.logaddexp(g+math.log(2.),n)-torch.logaddexp(h+math.log(2.),n)

def local_window(mask,mu):
    # Match m1.visible. Fractional centres require both bracketing samples.
    b=torch.arange(mask.shape[0],device=mask.device)[:,None,None]
    c=(mu-374.)/2.
    ix=c.floor().long()[...,None]+torch.arange(-12,13,device=mask.device)
    ix0=ix.clamp(0,mask.size(1)-1)
    measured=mask[b,ix0]&(ix==ix0)&(mu[...,None]>374)&((ix-c[...,None]).abs()<=12.)
    good=measured[...,12] & ((c==c.floor()) | measured[...,13])
    connected=torch.cat((measured[...,:13].flip(-1).int().cumprod(-1).flip(-1)[...,:-1],
                         measured[...,12:].int().cumprod(-1)),-1).bool()
    m=connected & good[...,None] & (connected.sum(-1,keepdim=True)>=8)
    return ix0, m, (ix.float()-c[...,None])/12.

def at(y,mu):
    # Five points at -16,-8,0,+8,+16 cm^-1 for a 2 cm^-1 grid.
    ix=((mu-180)/2).round().long()[...,None]+torch.arange(-8,9,4,device=mu.device)
    return y.gather(-1,ix.clamp(0,624))*((ix>=0)&(ix<625))

class PhyEx(nn.Module):
    def __init__(self,d=48,heads=4):
        super().__init__()
        assert d%heads==0
        self.h=heads
        self.d=d
        self.k=d//heads
        self.ir=nn.Linear(6,d)
        self.local=dense(5,32,d)
        self.nu=dense(3,24,d)
        self.globalq=nn.Linear(d,d)
        self.row_q=nn.Linear(d,d)
        self.cell=dense(14+5+2,d,d)
        self.row_kv=nn.Linear(d,2*d)
        self.interval=dense(3,16,heads)
        self.member_key=nn.Linear(14+3,d)
        self.prior_gate=nn.Linear(d,1)
        nn.init.zeros_(self.prior_gate.weight)
        nn.init.zeros_(self.prior_gate.bias)
        self.col=nn.Linear(d*2,d)
        self.col_q=nn.Linear(d,d)
        self.neg_q=nn.Linear(d,d)
        self.col_kv=nn.Linear(d,2*d)
        self.neg_gate=nn.Linear(d,heads)
        self.state=dense(5*3+6+7+1,d,d)
        self.combine=nn.Sequential(nn.Linear(d*3,d),nn.LayerNorm(d),nn.SiLU())
        self.out=dense(d,d,6)

    def split(self,z):
        return z.reshape(*z.shape[:-1],self.h,self.k)

    def ir_queries(self,x,mask,mu):
        # x [B,1814], physical coordinates start at 374 cm^-1.
        x=x.masked_fill(~mask,0.)
        dx=F.pad(x.diff(dim=1)*(mask[:,1:]&mask[:,:-1]),(1,0))
        n=x.shape[0]
        pos=(374+2*torch.arange(x.shape[1],device=x.device,dtype=x.dtype))/4000.
        pos=pos.expand_as(x)
        ix0,m,rel=local_window(mask,mu)
        b=torch.arange(n,device=x.device)[:,None,None]
        vis=m.float().mean(-1,keepdim=True)
        # No derivative may use a point outside this exact, contiguous local window.
        lx=x[b,ix0]
        ldx=F.pad(lx.diff(dim=-1)*(m[...,1:]&m[...,:-1]),(1,0))
        local=torch.stack([lx,ldx*10,pos[b,ix0],rel,rel.abs()],-1)
        local=(self.local(local)*m[...,None]).sum(-2)/m.sum(-1,keepdim=True).clamp_min(1)
        def patch(a):
            return F.pad(a,(0,(-a.size(-1))%16)).reshape(n,-1,16)
        pm=patch(mask)
        count=pm.sum(-1).clamp_min(1)
        patch_features=torch.stack((patch(x).sum(-1)/count,patch(x).amax(-1),
            patch(dx.abs()).sum(-1)*10/count,patch(mask.float()).mean(-1),
            patch(pos*mask).sum(-1)/count,patch(x*x).sum(-1)/count),-1)
        memory=self.ir(patch_features)
        coord=self.nu(torch.stack((mu/1428.,(mu<=374).float(),vis.squeeze(-1)),-1))
        q=self.globalq(coord)
        align=torch.matmul(q,memory.transpose(-1,-2))/math.sqrt(self.d)
        glob=weights(align,pm.any(-1)[:,None]) @ memory
        return coord+glob+vis*local,vis

    def forward(self,x,mask,mu,w,valid,members,member_ok,off,anchor,trial,ok,prior,evidence):
        # Axes of evidence are [batch, family, donor, feature].
        B,Q,D,_=members.shape
        on=member_ok & valid[...,None]
        off=off & ~on & valid[...,None]
        q,vis=self.ir_queries(x,mask,mu)
        m=members.masked_fill(~on[...,None],0.)
        scale=m.new_tensor([8,24,1,1,5,1,1,1,1,1,1,1,1,1])
        m=torch.cat((m[...,:1]-mu[...,None,None],m[...,1:]),-1)/scale
        m=m.masked_fill(~on[...,None],0.)
        orig=at(anchor[:,None,:].expand(-1,Q,-1),mu)
        base=orig[:,:,None].expand(-1,-1,D,-1)
        cell=self.cell(torch.cat((m,base,on[...,None].float(),off[...,None].float()),-1))
        # No anchor intensities in the row branch. Only observed companion
        # peaks can contribute. Both their actual and family centres must be far.
        nu=mu[:,:,None].expand(-1,-1,D)
        key=self.member_key(torch.cat([m,torch.stack([nu/1428.,members[...,0]/1428.,
                            w[:,:,None].expand(-1,-1,D)/24.],-1)],-1)) + q[:,:,None]
        Qr=self.split(self.row_q(q))
        kr,vr=map(self.split,self.row_kv(key).chunk(2,-1))
        diff=mu[:,None,:]-mu[:,:,None]
        band=(mu>374).int()+(mu>850).int()
        rel=torch.stack((diff/1248.,diff.abs()/1248.,(band[:,None,:]==band[:,:,None]).float()),-1)
        bias=self.interval(rel).permute(0,3,1,2)[:,None]
        score=torch.einsum('bjhk,bidhk->bdhji',Qr,kr)/math.sqrt(self.k) + bias
        gap=(members[...,0].transpose(1,2)[:,:,None,:]-mu[:,None,:,None]).abs()
        allowed=(gap>16.)&(diff.abs()[:,None]>16.)&on.transpose(1,2)[:,:,None,:]
        allowed=allowed[:,:,None]
        roww=weights(score,allowed)
        companion=torch.einsum('bdhji,bidhk->bjdhk',roww,vr).flatten(-2)
        # Along each column, donors with a peak and measured counterexamples
        # have separate normalizers. Unknown coverage enters neither side.
        kv=self.col(torch.cat((cell,companion),-1))
        kc,vc=map(self.split,self.col_kv(kv).chunk(2,-1))
        def cross(proj,eligible):
            s=torch.einsum('bqhk,bqdhk->bqhd',self.split(proj(q)),kc)/math.sqrt(self.k)
            a=weights(s,eligible[:,:,None,:])
            return torch.einsum('bqhd,bqdhk->bqhk',a,vc),a
        yes,yes_w=cross(self.col_q,on)
        no,no_w=cross(self.neg_q,off)
        contrast=(yes-self.neg_gate(q).sigmoid()[...,None]*no).flatten(-2)
        after=at(trial,mu)
        delta=trial-anchor[:,None,:]
        state=self.state(torch.cat((orig,after,after-orig,vis,
            (w/24.)[...,None],on.float().mean(-1,keepdim=True),off.float().mean(-1,keepdim=True),
            delta.amax(-1,keepdim=True),delta.sum(-1,keepdim=True)/5.,evidence,prior[...,None]),-1))
        embedding=self.combine(torch.cat((q,contrast,state),-1))
        pred=self.out(embedding)
        gate=torch.tanh(self.prior_gate(embedding)).squeeze(-1)
        shift=gate*prior
        logits=pred[...,:3]+torch.stack((shift,-shift,torch.zeros_like(shift)),-1)
        legal=ok & valid & on.any(-1) & mask.any(-1)[:,None]
        utility=margin(logits)
        # Scores for invalid actions are ignored via legal, never via a magic cutoff.
        return dict(score=utility.masked_fill(~legal,0.),legal=legal,logits=logits,
            prior_weight=gate,
            gains=F.softplus(pred[...,3]),losses=F.softplus(pred[...,4]),dfp=pred[...,5],
            embedding=embedding,visibility=vis.squeeze(-1),context=companion,
            support_weight=yes_w,counter_weight=no_w)

def publish(a,scores,locked,tau):
    """Release the finite top action if it clears the calibrated threshold.
    Low-level helper. Use dispatch() to restore locked repairs in the final output.
    Ties go to the lower physical wavenumber, then to the earlier family.
    """
    allowed=a['ok']&a['valid']&a['member_ok'].any(-1)&a['mask'].any(-1)[:,None]
    if scores.shape!=allowed.shape:raise ValueError('scores shape mismatch')
    scores=scores.masked_fill(~(allowed&torch.isfinite(scores)),-torch.inf)
    v=scores.amax(-1)
    tied=scores.eq(v[:,None])
    j=a['mu'].masked_fill(~tied,torch.inf).argmin(-1)
    tau=torch.as_tensor(tau,device=v.device,dtype=v.dtype)
    if tau.ndim and tau.shape!=v.shape: raise ValueError("one cutoff per row or scalar")
    use=(~locked)&torch.isfinite(v)&(v>=tau)
    y=a['trial'][torch.arange(len(j),device=j.device),j]
    return torch.where(use[:,None],y,a['anchor']),torch.where(use,j,-1)

def conditional_loss(out,gain,lost,dfp,outside,votes,eligible):
    """TRAIN/REFIT ONLY. Per-view losses; caller handles species, view and anchor weights.
    Includes clean hits within and beyond the three-expert union, and explicit FP costs.
    """
    legal=out['legal'] & eligible[:,None]
    good=(gain>0)&(lost==0)&(dfp<=0)
    harm=(lost>0)|(dfp>0)
    label=torch.where(good,0,torch.where(harm,1,2))
    ce=F.cross_entropy(out['logits'].transpose(1,2),label,reduction='none')
    effects=sum(F.smooth_l1_loss(out[k],v.float(),reduction='none')
                for k,v in [('gains',gain),('losses',lost),('dfp',dfp)])/3.
    u=margin(out['logits'])
    win=legal & good & (outside>0)
    bad=legal & harm
    pairs=win[:,:,None] & bad[:,None,:]
    gate=out['visibility']>0
    same=(votes[:,:,None]==votes[:,None,:])&(gate[:,:,None]==gate[:,None,:])
    rank=F.softplus(u[:,None,:]-u[:,:,None])
    def avg(val,m):
        return (val.masked_fill(~m,0.).flatten(1).sum(1)/
                m.flatten(1).sum(1).clamp_min(1))
    # One output per view. Accept any clean outside recovery, otherwise any
    # clean recovery. If neither exists, KEEP is the only admissible positive.
    positive=torch.where(win.any(1,keepdim=True),win,legal&good)
    use_keep=~positive.any(1,keepdim=True)
    selected=torch.cat((use_keep,positive),1)
    actions=torch.cat((torch.ones_like(use_keep),legal),1)
    energies=torch.cat((torch.zeros_like(u[:,:1]),u),1)
    def mass(mask):
        return torch.logsumexp(energies.masked_fill(~mask,-torch.inf),1)
    choice=mass(actions)-mass(selected)
    return avg(ce+effects,legal)+choice+avg(rank,pairs&same)

def paired_consistency(out,first,second):
    """Optional TRAIN-only positive pairs [N,2] = (batch index, family index).
    Caller matches identical reference peaks in different views with actual useful edits.
    Do not impose equal probabilities or identical output spectra.
    """
    h=out['embedding']
    return 1-F.cosine_similarity(h[first[:,0],first[:,1]],h[second[:,0],second[:,1]],dim=-1)

def dispatch(a,first,scores,tau):
    """Return a locked first-stage repair, the original spectrum, or one ADD.
    first can have higher precision than a['anchor']. Never downcast a locked repair.
    Calibrate only on eligible first-stage unchanged samples, with +inf for KEEP; no query species, true mask or target involved.
    """
    if first.shape!=a['anchor'].shape:
        raise ValueError('inconsistent first-stage dimensions')
    locked=first.ne(a['anchor']).any(-1)
    y,j=publish(a,scores,locked,tau)
    return torch.where(locked[:,None],first,y),j,locked

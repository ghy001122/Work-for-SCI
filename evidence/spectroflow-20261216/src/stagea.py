"""SpectroFlow Stage A. Full-cohort, exact finite-state gradients on fixed actions.
Derived from final_dynamic, optiqual and final_joint, with a batched count DP.
Inputs and scoring labels are deliberately handled by separate functions.
"""
import os, time, math, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Only predictive fields in prepare(). All preprocessing below, including graph
# statistics, is per query except the explicit training-only fitted z-scores.
def _quality(x, mask):
    n, l = x.shape
    t = np.arange(l)
    x = np.where(mask, x, 0.).astype('float64')
    ok = mask[:, :-1] & mask[:, 1:]
    three = ok[:, :-1] & ok[:, 1:]
    lognu = np.log(374 + 2*t)
    d = np.diff(x, axis=1)/np.diff(lognu)
    curv = abs(np.diff(d,axis=1))*(lognu[2:]-lognu[:-2])/2
    # Distance to both observed-band boundaries, with explicit array ends.
    left = t - np.maximum.accumulate(np.where(mask,-1,t),axis=1)
    right = np.minimum.accumulate(np.where(mask,l,t)[:,::-1],axis=1)[:,::-1]-t
    boundary = np.minimum(64, np.minimum(left,right))/64
    def chunk(a):
        return np.pad(a, ((0,0),(0,(-a.shape[-1])%64))).reshape(n,-1,64)
    m = chunk(mask); p = chunk(ok); u = chunk(np.pad(three, ((0,0),(1,0))))
    def mean(a, b):
        return ((chunk(a)*b).sum(-1)/b.sum(-1).clip(1))
    sizes = chunk(np.broadcast_to(np.ones(l),(n,l))).sum(-1)
    kappa = np.pad(curv, ((0,0),(1,0)))
    return np.stack([m.sum(-1)/sizes, p.sum(-1)/sizes, u.sum(-1)/sizes,
        np.log1p(1000*mean(kappa,u)), np.arcsinh(mean(d,p)),
        np.log1p(mean(abs(d),p)),mean(boundary,m),
        chunk(np.broadcast_to(lognu,(n,l))).sum(-1)/sizes], -1).astype('f')

def _sparse(a,k=4):
    top = a.topk(min(k,a.size(-1)),-1).indices
    mask = torch.zeros_like(a,dtype=torch.bool).scatter_(-1,top,True)
    return a * (mask & mask.transpose(-1,-2))

def _graph(panel, heights, nu, valid):
    # Per-species columns have already collapsed repeated sources. Restrict
    # incidence to pairwise shared coverage; shrink very small co-occurrences.
    seen = (panel != 0).float()
    yes = (panel > 0).float()
    leverage = (1 + yes.sum(-2,keepdim=True)/6).rsqrt()
    def pair(a,b):
        return a @ b.transpose(-1,-2)
    def wt(a,b):
        return pair(a*leverage,b)
    both = pair(yes,yes)
    n = wt(seen,seen)
    left = wt(yes,seen)
    excess = (wt(yes,yes) - left*left.transpose(-1,-2)/n.clamp_min(1)).relu()
    active = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    distant = (nu[...,None]-nu.unsqueeze(-2)).abs()>16
    affinity = 4*excess/(n+5)*((both>=2)&(pair(seen,seen)>=4))
    good = ((heights>0)&(yes>0)).float()
    degree = pair(good,good).clamp_min(1)
    lh = heights.clamp_min(1e-6).log()*good
    ldiff = pair(lh,good)
    mean = (ldiff-ldiff.transpose(-1,-2))/degree
    lsq = pair(lh.square(),good)
    var = ((lsq+lsq.transpose(-1,-2)-2*pair(lh,lh))/degree-mean.square()).relu()
    # Amplitude regularization only on stable ratios, in donor-normalized units.
    scale = ((heights*good).sum(-1)/good.sum(-1).clamp_min(1)).clamp(.05,1.)
    ratio = scale.log()
    stable = (degree>=3)&(var<=.4**2)&((mean-ratio[...,None]+ratio.unsqueeze(-2)).abs()<=.4)
    presence = affinity[:,None]*active*distant
    amp = presence*stable[:,None]
    sym = lambda a:_sparse(.5*(a+a.transpose(-1,-2)))
    return sym(presence), sym(amp), scale[:,None], torch.stack([
        seen.mean(-1),yes.sum(-1)/seen.sum(-1).clamp_min(1),scale,
        torch.log1p(yes.sum(-1))],-1)

def _shuffle(a,valid):
    # Simultaneous relabeling of supported vertices preserves the entire
    # degree distribution, symmetry and exact edge count of each graph.
    gen = torch.Generator(device=a.device).manual_seed(2026)
    K = a.size(-1)
    order = torch.rand(valid.shape,generator=gen,device=a.device).masked_fill(~valid,2.).argsort(-1)
    r = valid.long().cumsum(-1)-1
    perm = torch.where(valid,order.gather(-1,r.clamp_min(0)),torch.arange(K,device=a.device))
    return a.gather(-1,perm.unsqueeze(-2).expand_as(a)).gather(-2,perm.unsqueeze(-1).expand_as(a))

@torch.no_grad()
def prepare(data, device, graph='real'):
    def ar(k,dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(data[k]),device=device,dtype=dtype)
    legal = ar('legal',torch.bool)
    valid = ar('valid',torch.bool)
    nu = ar('nu')
    n,h,k = nu.shape
    assert legal.shape==(n,h,k+1) and legal[:,0,0].all() and not (legal[:,:,1:]&~valid).any()
    assert k<=24 and valid.shape==nu.shape
    raw,mask = np.asarray(data['x']),np.asarray(data['m'],bool)
    assert raw.shape==(n,1814) and mask.shape==raw.shape and np.isfinite(raw[mask]).all()
    q = torch.as_tensor(_quality(raw,mask),device=device)
    m = ar('m',torch.bool)
    x = ar('x').masked_fill(~m,0.)
    # Three nested within-patch scales (2, 8, 32 cm^-1). Values are accompanied
    # by support fractions, and zero outside the observed contiguous segments.
    patch = F.pad(torch.stack((x,m.float()),1),(0,(-x.shape[1])%64)).reshape(n,2,-1,64).transpose(1,2)
    coarse = [patch.reshape(n,q.size(1),2,-1,w).mean(-1).flatten(-2) for w in (1,4,16)]
    idx = ((nu-374)/2).round().long()
    count = F.pad(m.int().cumsum(1),(1,0))
    gather = lambda t:count.gather(1,t.flatten(1).clamp(0,x.size(1))).view_as(t)
    local = valid & (nu>374) & (gather(idx+5)-gather(idx-4)==9)
    inds = (idx//64).clamp(0,q.size(1)-1)
    panel = ar('panel')
    assert panel.ndim==3 and panel.shape[:2]==(n,k) and ((panel==-1)|(panel==1)|(panel==0)).all()
    present,amp,scale,summary = _graph(panel,ar('heights'),nu,valid)
    if graph=='off':
        present.zero_(); amp.zero_()
    elif graph=='random':
        present,amp = _shuffle(present,valid), _shuffle(amp,valid)
    elif graph!='real':
        raise ValueError('unknown graph '+graph)
    anchor,measured,cap = [ar(k0).masked_fill(~valid,0.)/scale for k0 in ['anchor','measured','cap']]
    assert ((cap>=anchor)&(anchor>=0)&(measured>=0)).all()
    family = torch.cat([ar('family'),summary[:,None].expand(-1,h,-1,-1),
                        torch.stack((anchor,measured,cap,local.float(),present.sum(-1),amp.sum(-1)),-1)],-1)
    base = ar('base')
    d = dict(legal=legal,valid=valid,base=base.masked_fill(~legal.any(-1,keepdim=True),0.),
        family=family.masked_fill(~valid[...,None],0.),local=local,idx=inds,
        context=ar('context'),q=q,patch=torch.cat(coarse,-1),
        present=present,amp=amp,anchor=anchor,cap=cap,measured=measured)
    for key,v in d.items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError('nonfinite predictive field: '+key)
    return d

def _norm(x,mask,temp):
    # Temperature belongs inside each branch normalization, not on leaves.
    empty=~mask.any(-1,keepdim=True)
    return F.log_softmax((x/temp).masked_fill(~mask,-torch.inf).masked_fill(empty,0.),-1)

def hierarchical(parent,gate,raw,legal,temp):
    edit=legal[...,1:]
    mass = _norm(parent,legal.any(-1),temp)
    which = _norm(torch.stack((gate*0.,gate),-1),torch.stack((legal[...,0],edit.any(-1)),-1),temp)
    leaves = _norm(raw,edit,temp)
    paths = torch.cat([which[...,:1],which[...,1:]+leaves],-1)
    return (paths+mass[...,None]).masked_fill(~legal,-torch.inf)

def _mlp(n,i,j):
    return nn.Sequential(nn.Linear(n,i),nn.SiLU(),nn.Linear(i,j))

class Selector(nn.Module):
    def __init__(self,fb,ff,cfg,width=24):
        super().__init__()
        self.temp=float(cfg['branch_temperature'])
        self.mlp=cfg['id']=='MLP'
        self.static=cfg['energy_mode']=='static'
        self.norm_fields={'q':8,'context':2,'family':ff,'base':fb,'patch':168}
        for k,n in self.norm_fields.items():
            self.register_buffer('mu_'+k,torch.zeros(n))
            self.register_buffer('sd_'+k,torch.ones(n))
        j=width
        # MLP sees identical multiscale features and relation summaries, without
        # attention, multiplicative FiLM, message propagation or projection.
        self.stem=nn.Linear(168,j)
        self.quality=nn.Linear(10,j)
        self.cross=(_mlp(j,4*j,j) if self.mlp else nn.TransformerEncoderLayer(
            j,4,2*j,batch_first=True,dropout=0.,norm_first=True))
        self.film=nn.Linear(j,2*j)
        self.inp=_mlp(ff+fb+2*j,2*j,j)
        if not self.mlp:
            self.presence=nn.Linear(j,j)
            self.edge=nn.Linear(j,1)
            if not self.static:
                self.ratio=_mlp(2*j,j,3)
                self.d=nn.Linear(j,1)
            self.step=nn.Parameter(torch.ones(2))
        self.parent=_mlp(fb+2*j+2,j,2)
        self.out=_mlp(j+3,j,2)
        nn.init.constant_(self.parent[-1].bias[1],-.9)
        nn.init.constant_(self.out[-1].bias[1],-2.3)

    @torch.no_grad()
    def adapt(self,d):
        for k in self.norm_fields:
            x=d[k]
            if k=='family':
                x=x[d['valid']]
            if k=='base':
                x=x[d['legal'].any(-1)]
            if x.numel():
                z=x.reshape(-1,x.shape[-1])
                getattr(self,'mu_'+k).copy_(z.mean(0))
                getattr(self,'sd_'+k).copy_(z.std(0,unbiased=False).clamp_min(1e-4))

    def forward(self, d):
        def norm(k):
            return ((d[k]-getattr(self,'mu_'+k))/getattr(self,'sd_'+k)).clamp(-6.,6.)
        valid=d['valid']; legal=d['legal']
        n,h,k=valid.shape
        q=norm('q')
        g=self.quality(torch.cat((q,norm('context')[:,None].expand(-1,q.size(1),-1)),-1))
        g=self.cross(g)
        a,b=self.film(g).tanh().chunk(2,-1)
        patch=self.stem(norm('patch'))
        mod=patch+.2*(a+b) if self.mlp else patch*(1+.2*a)+.2*b
        glob=(g+mod).mean(1)[:,None].expand(-1,h,-1)
        local=mod[torch.arange(n,device=q.device)[:,None,None],d['idx']]
        local=local*d['local'][...,None]
        base=norm('base')
        def expand(x): return x.unsqueeze(-2).expand(-1,-1,k,-1)
        def avg(x): return (x*valid[...,None]).sum(-2)/valid.sum(-1,keepdim=True).clamp_min(1)
        state=self.inp(torch.cat((norm('family'),expand(base),local,expand(glob)),-1))
        anchor,obs,cap = d['anchor'],d['measured'],d['cap']
        support=valid.sum(-1,keepdim=True).clamp_min(1)
        if not self.mlp:
            P=d['present']
            state=state+(P @ self.presence(state))/P.sum(-1,keepdim=True).clamp_min(1.)
            factor=self.edge(state).sigmoid()
            W=d['amp']*(factor@factor.transpose(-1,-2))
            W=W/W.sum(-1).amax(-1,keepdim=True).unsqueeze(-1).clamp_min(1.)
            deg=W.sum(-1)
            connected=deg.sum(-1,keepdim=True)>0
            if self.static:
                lam=.12*connected.float()
                scalar=1/(1.+lam+.3)
                D=valid*scalar; lam=scalar*lam; kap=.3*scalar
            else:
                mix=self.ratio(torch.cat((glob,avg(state)),-1))
                avail=torch.cat((torch.ones_like(connected),connected,torch.ones_like(connected)),-1)
                coef=.94*mix.masked_fill(~avail,-torch.inf).softmax(-1)+.06*avail/avail.sum(-1,keepdim=True)
                data,lam,kap=coef.split(1,-1)
                u=(.5+self.d(state).squeeze(-1).sigmoid())*valid
                D=data*u*support/u.sum(-1,keepdim=True).clamp_min(1e-6)
            lip=(D+kap+2*lam*deg).amax(-1,keepdim=True)
            z=anchor
            def lap(x):
                return deg*x-(W@x.unsqueeze(-1)).squeeze(-1)
            def energy(x):
                return .5*(D*(x-obs).square()+kap*(x-anchor).square()+lam*x*lap(x)).sum(-1)
            energies=[energy(z)]
            for step in self.step:
                grad=D*(z-obs)+kap*(z-anchor)+lam*lap(z)
                z=torch.minimum((z-step.sigmoid()*grad/lip).clamp_min(0),cap)
                energies.append(energy(z))
            en=torch.stack(energies,-1)
        else:
            z=anchor
            lam=anchor[...,:1]*0.
            en=anchor.new_zeros(n,h,3)
        extra=torch.stack((en[...,0]-en[...,2],z.sum(-1)),-1)/support
        parent,gate=self.parent(torch.cat((base,glob,avg(state),extra),-1)).unbind(-1)
        raw,repair=self.out(torch.cat((state,torch.stack((z,z-anchor,obs-z),-1)),-1)).unbind(-1)
        lp=hierarchical(parent,gate,raw,legal,self.temp)
        return dict(logp=lp,repair=repair,energy=en,lam=lam.squeeze(-1),
                    features=state.masked_fill(~valid[...,None],0.))

def _ratio(t,k,n):
    return torch.where(k+n==0,torch.ones_like(t),2*t/(k+n).clamp_min(1))

class Cohort:
    """Compress each row by predicted peak count. Propagate its probability z
    and probability-weighted TP m together for *every* species/condition.
    Padded specimens are exact identity distributions. No Monte Carlo ratio.
    """
    def __init__(self, data, legal, device):
        ar=lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
        index=lambda x:torch.as_tensor(x,device=device,dtype=torch.long)
        c=np.asarray(data['c']).astype(int)
        sp,si=np.unique(np.asarray(data['species']),return_inverse=True)
        g=si+c*len(sp)
        ng=5*len(sp)
        size=np.bincount(g,minlength=ng)
        if not np.all(size.reshape(5,-1)==size[:len(sp)]) or np.any(size==0):
            raise ValueError('unaligned species/conditions')
        if 'i' in data:
            id0=np.sort(np.asarray(data['i'])[c==0])
            assert len(id0)==len(np.unique(id0))
            assert all(np.array_equal(np.sort(np.asarray(data['i'])[c==j]),id0) for j in range(1,5))
        n=len(g)
        self.ok=legal.flatten(1)
        self.rep=ar(data['repair'])[...,1:]
        self.rmask=(self.rep>=0)&legal[...,1:]
        self.tp=ar(data['tp']).flatten(1).masked_fill(~self.ok,0.)
        self.fp=ar(data['fp']).flatten(1).masked_fill(~self.ok,0.)
        self.truth=ar(data['truth']).reshape(n)
        assert ((self.tp>=0)&(self.tp<=self.truth[:,None])&(self.fp>=0)).all()
        assert (self.tp==self.tp.round()).all() and (self.fp==self.fp.round()).all()
        self.c=index(c)
        self.J=F.one_hot(index(g),num_classes=ng).T.float()
        total=lambda x:self.J@x
        self.size=ar(size)
        self.ref=total(self.truth)
        self.nsp=len(sp)
        self.g=index(g)
        self.length=n//5
        self.condition=index(np.argsort(c,kind='stable')).reshape(5,-1)
        self.count=(self.tp+self.fp).long()
        self.maxp=int(self.count.max())
        self.count_basis=F.one_hot(self.count,num_classes=self.maxp+1).float()
        self.slots=[]
        for i in range(size.max()):
            self.slots.append(index([np.where(g==j)[0][i] if size[j]>i else n for j in range(ng)]))
        self.pad=ar([1.]+[0.]*self.maxp)[None]
        self.zero=self.pad*0.
        self.idx=[]
        for t in range(1,len(self.slots)):
            idx=index(np.arange(1+(1+t)*self.maxp)[:,None]-np.arange(self.maxp+1)[None])
            self.idx.append((idx.clamp(0,t*self.maxp),(idx>=0)&(idx<=t*self.maxp)))
        self.den=self.ref[:,None]+index(np.arange(1+len(self.slots)*self.maxp))[None]
        T=total(self.tp[:,0])[self.g,None]
        B=total(self.fp[:,0])[self.g,None]
        N=self.ref[self.g,None]
        dt=self.tp-self.tp[:,:1]
        df=self.fp-self.fp[:,:1]
        self.utility=_ratio(T+dt,T+B+dt+df,N)-_ratio(T,T+B,N)-.01*df/self.size[self.g,None]
        self.teacher=(self.utility/.04).masked_fill(~self.ok,-torch.inf).softmax(-1)
        self.ranking=legal.clone()
        self.ranking[...,0]=False
        self.ranking=self.ranking.flatten(1)
        self.has=self.ranking.any(-1)[self.condition]
        self.nvalid=self.has.sum(1)
        self.weights=ar([.30,.175,.175,.175,.175])
        self.rw=(self.rmask.sum()-self.rep.masked_fill(~self.rmask,0.).sum())/self.rep.masked_fill(~self.rmask,0.).sum().clamp_min(1)
        self.rw=self.rw.clamp(1.,10.)

    def exact(self,p):
        q=torch.bmm(torch.stack((p,p*self.tp),1),self.count_basis)
        mass=torch.cat((q[:,0],self.pad))
        tp=torch.cat((q[:,1],self.zero))
        z,m=mass[self.slots[0]],tp[self.slots[0]]
        for slot,(idx,ok) in zip(self.slots[1:],self.idx):
            zp=mass[slot,None,:]*ok
            mp=tp[slot,None,:]*ok
            prev=z[:,idx]
            z,m=(zp*prev).sum(-1),(zp*m[:,idx]+mp*prev).sum(-1)
        value=torch.where(self.den==0,z,2*m/self.den.clamp_min(1)).sum(1)
        return value.reshape(5,-1).mean(1)

    def loss(self, output, cfg):
        lp=output['logp'].flatten(1)
        p=lp.exp()
        f1=self.exact(p)
        fp=(p*self.fp).sum(-1)
        macro=((self.J@fp)/self.size).reshape(5,-1).mean(1)
        raw=fp[self.condition][1:].mean()
        cost=(F.relu(macro[1:].mean()-float(cfg['macro_deg']))**2+
              F.relu(raw-float(cfg['raw_rate_deg']))**2+
              F.relu(macro[0]-float(cfg['macro_clean']))**2)
        ll=-(self.teacher*lp.masked_fill(~self.ok,0.)).sum(1)
        lists=((self.J@ll)/self.size).reshape(5,-1).mean(1)
        # Rank the proposed highest-probability actual edit vs Q1. No aliases
        # and no KEEP-only actions in the top-of-list pairwise ranking.
        best,j=lp.masked_fill(~self.ranking,-torch.inf).max(1)
        v=(best-lp[:,0])[self.condition].masked_fill(~self.has,-1e4)
        y=self.utility.gather(1,j[:,None]).squeeze(-1)[self.condition]
        frac=float(cfg['head_fraction'])
        ids=v.detach().topk(max(1,math.ceil(self.length*frac)),dim=1).indices
        top=(torch.arange(ids.size(1),device=p.device)[None]<torch.ceil(self.nvalid[:,None]*frac))
        bad=(y.gather(1,ids)[:,:,None]<y[:,None,:]-1e-8)&self.has[:,None,:]&top[:,:,None]
        pairs=F.softplus(2*(v.gather(1,ids)[:,:,None]-v[:,None,:]))
        rank=(pairs*bad).sum((1,2))/bad.sum((1,2)).clamp_min(1)
        repair=F.binary_cross_entropy_with_logits(output['repair'],self.rep.clamp(0.,1.),
                                                  reduction='none',pos_weight=self.rw)
        aux=(repair*self.rmask).sum()/self.rmask.sum().clamp_min(1)
        loss=((1-f1+float(cfg['list_weight'])*lists+float(cfg['head_weight'])*rank)@self.weights
              +float(cfg['fp_weight'])*cost+.05*aux)
        return loss,torch.stack([loss,f1[0],f1[1:].mean(),macro[0],macro[1:].mean(),raw,
                                 cost,lists.mean(),rank.mean(),aux])

_CACHE={}
def _get(data,device,labels=False,graph='real'):
    # Data arrays are immutable once passed to fit/predict. Retain at most a
    # train/validation pair plus two auxiliary batches while sweeping seeds.
    key=(id(data),str(device),labels,graph)
    cached=_CACHE.get(key)
    if cached and cached[0] is data:
        return cached[1:]
    while len(_CACHE)>=4:
        _CACHE.pop(next(iter(_CACHE)))
    d=prepare(data,device,graph)
    y=Cohort(data,d['legal'],device) if labels else None
    _CACHE[key]=(data,d,y)
    return d,y

def clear_cache():
    _CACHE.clear()

def _save(payload,path):
    tmp=Path(str(path)+'.tmp')
    torch.save(payload,tmp)
    os.replace(str(tmp),str(path))

def _load(path):
    return torch.load(str(path),map_location='cpu',weights_only=True)

def _state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def _init(device):
    if str(device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))

def fit(train,val,cfg,seed,out,device='cuda',epochs=None):
    """One optimizer update per epoch on the entire grouped cohort.
    val=None requires fixed positive refit epochs. Select by the full joint
    validation objective. Publication policy is calibrated separately."""
    refit=val is None
    if refit and not epochs:
        raise ValueError('refit requires fixed epoch count')
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    resume=Path(str(out)+'.resume')
    limit=int(epochs or 40)
    assert 0<limit<=40
    meta={'cfg':dict(cfg),'seed':int(seed),'refit':refit,'limit':limit}
    if out.exists():
        state=_load(out)
        if state['meta']!=meta:
            raise ValueError('existing checkpoint configuration mismatch')
        return state['summary']
    _init(device)
    t0=time.perf_counter()
    torch.manual_seed(int(seed))
    d,y=_get(train,device,True)
    fb,ff=d['base'].size(-1),d['family'].size(-1)
    net=Selector(fb,ff,cfg).to(device)
    net.adapt(d)
    opt=torch.optim.AdamW(net.parameters(),lr=float(cfg['lr']),weight_decay=.01)
    if not refit:
        vd,vy=_get(val,device,True)
        vy.rw=y.rw
    best_score=math.inf; best_epoch=0; history=[]; best=None; prior=0.
    if resume.exists():
        prev=_load(resume)
        if prev['meta']!=meta:
            raise ValueError('resume configuration mismatch')
        net.load_state_dict(prev['state'])
        opt.load_state_dict(prev['opt'])
        history=prev['history']
        best=prev['best'];best_score=prev['score'];best_epoch=prev['best_epoch']
        prior=prev['elapsed']; probe=prev['probe']
    columns=['loss','clean_expected_f1','degraded_expected_f1','clean_macro_fp','degraded_macro_fp',
             'degraded_raw_fp_rate','fp_cost','listnet','head_rank','repair']
    for epoch in range(1+len(history),limit+1):
        net.train()
        pred=net(d)
        loss,stat=y.loss(pred,cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if epoch==1:
            grad={k:float(p.grad.norm()) for k,p in net.named_parameters() if p.grad is not None}
            init=[p.detach().clone() for p in net.parameters()]
        opt.step()
        if epoch==1:
            delta=sum((p.detach()-a).square().sum() for p,a in zip(net.parameters(),init)).sqrt().item()
            if not delta>0:
                raise ValueError('no parameter update')
            probe=dict(grad=grad,update_l2=delta,views=len(d['base']),actions=int(d['legal'].sum()),
                       edges=int((d['present']>0).sum())//2,stable_edges=int((d['amp']>0).sum())//2)
        en=pred['energy'].detach()
        violation=(en.diff(dim=-1)/(1+en[...,:-1])).max()
        with torch.no_grad():
            if not refit:
                net.eval()
                _,vs=vy.loss(net(vd),cfg)
            else:
                vs=stat
            stats=torch.cat((stat,vs,norm[None],violation[None])).cpu().numpy()
        if not np.isfinite(stats).all() or stats[-1]>1e-5:
            raise FloatingPointError('nonfinite objective or rising energy '+str(stats))
        score=float(stats[len(columns)])
        record={'epoch':epoch,'gradient':float(stats[-2]),'max_relative_energy_rise':float(stats[-1])}
        for j,key in enumerate(columns):
            record['train_'+key]=float(stats[j])
            if not refit:
                record['val_'+key]=float(stats[j+len(columns)])
        history.append(record)
        if refit or score < best_score:
            best_score=score; best_epoch=epoch; best=_state(net)
        if not refit and epoch-best_epoch>=6:
            break
        if epoch%5==0 and epoch<limit:
            _save(dict(meta=meta,state=_state(net),history=history,opt=opt.state_dict(),
                       best=best,best_epoch=best_epoch,score=best_score,elapsed=prior+time.perf_counter()-t0,probe=probe),resume)
    summary=dict(seed=int(seed),config=cfg['id'],best_epoch=best_epoch,epochs=len(history),
        n_parameters=sum(p.numel() for p in net.parameters()),elapsed_s=prior+time.perf_counter()-t0,
        best_val_loss=None if refit else best_score,
        device=torch.cuda.get_device_name(device) if str(device).startswith('cuda') else 'cpu',
        peak_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else 0,
        train_views=int(len(d['base'])),val_views=0 if refit else int(len(vd['base'])),
        update_l2=probe['update_l2'],grad=history[0]['gradient'],torch=str(torch.__version__))
    _save(dict(meta=meta,fb=fb,ff=ff,state=best,history=history,summary=summary,probe=probe),out)
    if resume.exists():
        resume.unlink()
    return summary

@torch.no_grad()
def predict(out,data,device='cuda',graph='real'):
    _init(device)
    state=_load(out)
    d,_=_get(data,device,False,graph)
    net=Selector(state['fb'],state['ff'],state['meta']['cfg']).to(device)
    net.load_state_dict(state['state'])
    net.eval()
    o=net(d)
    result=dict(prob=o['logp'].exp(),repair_prob=o['repair'].sigmoid().masked_fill(~d['legal'][...,1:],0.),
                energy=o['energy'],lam=o['lam'],features=o['features'])
    if not torch.isfinite(result['prob']).all() or (result['prob'].sum((1,2))-1.).abs().max()>1e-5:
        raise FloatingPointError('invalid action distribution')
    return {k:v.cpu().numpy() for k,v in result.items()}

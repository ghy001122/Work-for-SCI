"""Stage B: sequential event gates and three equally sized refiners.

Forward features are made exclusively from raw observable fields and a fixed
Stage-A proposal. Fitting labels consist of event classes and, for each
feasible event, up to three training-only near-best shape targets. No labels
are read in predict, sample or conditioning. No spectrum is released here:
hard detection, inherited-hit protection and calibration are downstream.
"""
import math
import os
import time
import itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import find_peaks

EPOCHS=24
STEPS=4
TRAJECTORIES=16
SCALE=.2

def _pack(data,jhl):
    j,h,l=np.asarray(jhl,dtype=np.int64).reshape(-1,3).T
    valid=data['legal'][j,h,l+1]
    if not valid.all():raise ValueError('invalid proposal given for refinement')
    h0=data['height'][j,h,l]
    w0=data['width'][j,l]
    mu=data['nu'][j,h,l]
    det=data['detected'][j,h,l]
    cap=data['cap'][j,h,l]
    assert ((h0>0)&(w0>0)&(cap+1e-6>=h0)).all()
    # Condition on the observed IR near the line *only* within full continuous
    # visible windows. Do not extrapolate through gaps or the low blind range.
    x=data['x']; m=data['m']
    xi=np.rint((mu-374)*.5).astype(int)[:,None]+np.arange(-4,5)
    xc=xi.clip(0,x.shape[1]-1)
    covered=(m[j[:,None],xc]&(xc==xi)).all(1)
    local=np.where(covered[:,None],x[j[:,None],xc],0.)
    amp=data['bases']
    ai=np.rint((mu-180)*.5).astype(int)[:,None]+np.arange(-12,13,2)
    ac=ai.clip(0,624)
    profile=amp[j[:,None],h[:,None],ac]*(ac==ai)
    other=np.stack((mu,det-mu,h0,w0,cap,covered),1)
    cond=np.concatenate((data['base'][j,h],data['family'][j,h,l],data['context'][j],
                         other,profile,local),1).astype('f')
    pars=np.stack((mu,h0,w0,cap),1).astype('f')
    if not np.isfinite(cond).all():raise ValueError('nonfinite B condition')
    return cond,pars

def _weight(specimen, event):
    # Equal specimen weight. Within specimen, give each event equal total
    # weight irrespective of the number of valid optimization targets.
    _,i,count=np.unique(specimen[event],return_inverse=True,return_counts=True)
    w=1/count[i].astype('f')
    return w/w.sum().clip(1.)

def _labels(data,ids,pars):
    j,h,l=ids.T
    code=data['repair'][j,h,l+1]
    assert np.isin(code,[0,1]).all()
    idx=np.full(data['legal'].shape,-1,dtype=np.int64)
    idx[j,h,l+1]=np.arange(len(j))
    sol=np.asarray(data['solutions']).reshape(-1,13)
    u,v,a,r=sol[:,:4].astype(int).T
    rows=idx[u,v,a]
    if not ((rows>=0)&(r>=0)&(r<=2)).all():
        raise ValueError('offset or rank mismatch in training solutions')
    event,count=np.unique(rows,return_counts=True)
    if len(event)==0:raise ValueError('no feasible events to fit Stage B')
    direct=np.zeros(len(j),bool)
    direct[event]=True
    direct &= code==0
    assert np.isin(np.flatnonzero(code==1),event).all()
    target=np.zeros((len(j),3,3),dtype='f')
    # Scale additive displacements and fractional amplitude/width residuals
    # to comparable coordinates. Parameter bounds are imposed on endpoints.
    target[rows,r,0]=sol[:,10]/8.
    target[rows,r,1:]=(sol[:,11:13]/pars[rows,1:3]-1.)/SCALE
    score=np.full((len(j),3),-np.inf,dtype='f')
    score[rows,r]=-sol[:,4]/2.-sol[:,5]/.01-sol[:,6]/.1-.001*sol[:,7]
    assert np.isfinite(target).all() and np.all(np.isfinite(score[event]).sum(1)==count)
    assert np.all(np.isfinite(score[event])==(np.arange(3)[None]<count[:,None]))
    score=score[event]
    weight=np.exp(score-score.max(1,keepdims=True))
    weight/=weight.sum(1,keepdims=True)
    sid=np.asarray(data['i'])[j] if 'i' in data else j
    qweight=_weight(sid,np.arange(len(j)))
    eweight=_weight(sid,event)
    return dict(event=event,count=count,target=target[event],weight=weight,
                direct=direct,rescue=code==1,qw=qweight,ew=eweight,
                specimens=len(np.unique(sid)),event_specimens=len(np.unique(sid[event])))

class EventGate(nn.Module):
    """p, (1-p)q, (1-p)(1-q) as in final_heads/heads.py."""
    def __init__(self,n):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))

    def forward(self,x):
        p,q=self.body(x).sigmoid().unbind(1)
        return torch.stack((p,(1.-p)*q,(1.-p)*(1.-q)),1)

    def loss(self,x,d,r,w):
        a,b=self.body(x).unbind(-1)
        return ((F.binary_cross_entropy_with_logits(a,d,reduction='none')+
                 F.binary_cross_entropy_with_logits(b,r,reduction='none')*(1-d))*w).sum()

class Field(nn.Module):
    """Common topology for regression and the two velocities."""
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n+4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,x,z=None,t=None):
        # For regression the extra four channels are nonlinear transforms of
        # the first four shared features, not extra information or time noise.
        aux=x[:,:4].tanh() if z is None else torch.cat((z,t),1)
        return self.net(torch.cat((x,aux),1))

def _decode(z,params):
    mu,h,w,cap=params.unbind(-1)
    s=8*z[...,0].clamp(-1.,1.)
    pred_h=torch.minimum(h*(1+SCALE*z[...,1]).clamp(.85,1.18),cap)
    pred_w=w*(1+SCALE*z[...,2]).clamp(.8,1.2)
    return torch.stack((s,pred_h,pred_w),-1)

def _windows(data,ids):
    # Local anchor context for soft contrast. Central +/- 80 cm-1 and
    # shoulders are used only when the complete neighborhood exists.
    j,h,l=ids.T
    base=data['bases']
    mu=data['nu'][j,h,l]
    middle=np.rint((mu-180)/2).astype(int)
    ind=middle[:,None]+np.arange(-40,41)
    grid=(180+2*ind).astype('f')
    full=(ind[:,0]>=0)&(ind[:,-1]<625)
    amp=base[j[:,None],h[:,None],ind.clip(0,624)].astype('f')
    pos=np.full((len(ids),4),-1,dtype='f')
    for pair in np.unique(np.stack((j,h),1),axis=0):
        a,b=pair
        use=np.flatnonzero((j==a)&(h==b))
        # Conservative soft regularizer on the nearest existing prominent
        # maxima. The actual release veto uses the exact frozen detector.
        idx=find_peaks(base[a,b],prominence=.10)[0]
        if not len(idx):continue
        sep=np.abs(middle[use,None]-idx[None])
        nearest=np.argsort(sep,axis=1)[:,:4]
        value=np.where(np.take_along_axis(sep,nearest,1)<34,180.+2*idx[nearest],-1.)
        pos[use,:value.shape[1]]=value
    return (amp,grid,pos,full)

def _soft_shape(pars,z,window):
    # Only final endpoint estimates, never the noisy interpolant. Positive
    # compact pseudo-Voigt, same support convention as the hard renderer.
    b,g,old,full=window
    shift,h,w=_decode(z,pars).unbind(-1)
    center=pars[:,0]+shift
    u=(g-center[:,None]).abs()/w[:,None]
    k=(.4/(1+4*u.square())+.6*torch.exp(-4*math.log(2.)*u.square()))*(.5+.5*torch.cos(math.pi*(u-2.).clamp(0,1)))
    y=b+h[:,None]*k/k.amax(-1,keepdim=True).clamp_min(1.e-8)
    # Interpolated samples with a 1 cm^-1 Gaussian. Use a complete +/-1.5
    # FWHM test on the new line and 8 cm^-1 neighborhoods for old peaks.
    positions=torch.cat((center[:,None],old),1)
    widths=torch.cat((1.5*w[:,None],torch.full_like(old,8.)),1)
    def contrast(field):
        def at(s):
            return ((-.5*(g[:,None,:]-s[:,:,None]).square()).softmax(-1)*field[:,None]).sum(-1)
        return at(positions)-torch.maximum(at(positions-widths),at(positions+widths))
    current=contrast(y)
    known=(old>=180.)
    before=contrast(b)
    preserve=((before[:,1:]-current[:,1:]).relu().square()*known).sum(1)/known.sum(1).clamp_min(1)
    add=(.10-current[:,0]).relu().square()
    ok=full.bool()&(center-1.5*w>=g[:,0])&(center+1.5*w<=g[:,-1])
    return (preserve+add)*ok

def _coupled(z,target,buckets):
    # Brute-force assignment is exact for size <=3. Each group is a single
    # observed specimen/view/base/family and a fixed reference event. Only
    # destinations can move; weights were incorporated by stratified sampling.
    result=target.clone()
    changed=torch.zeros(len(target),device=z.device,dtype=torch.bool)
    for ids,perms in buckets:
        sol=target[ids,:perms.size(1)]
        variants=sol[:,perms,:]
        cost=(variants-z[ids,None,:perms.size(1)]).square().sum((-1,-2))
        assignment=perms[cost.argmin(1)]
        result[ids,:perms.size(1)]=sol.gather(1,assignment[...,None].expand(-1,-1,3))
        changed[ids]=(result[ids]!=target[ids]).any(-1).any(-1)
    return result,changed

def _endpoint_loss(z,ref,weight,index,pars,window):
    # Repeating near-tied alternatives does not increase event weight.
    dist=(z-ref).square().mean(-1)
    penalty=_soft_shape(pars[index],z,[v[index] for v in window])
    return ((dist+2.*penalty)*weight).sum()

def _load(out,device):
    state=torch.load(str(out),map_location='cpu',weights_only=True)
    net=_models(len(state['mu'])).to(device)
    net.load_state_dict(state['state'])
    net.eval()
    return net,state['mu'].to(device),state['sd'].to(device),int(state['summary']['seed'])

def _models(n):
    return nn.ModuleDict({'gate':EventGate(n),'ot':Field(n),'cfm':Field(n),'reg':Field(n)})

def _save(out,payload):
    tmp=Path(str(out)+'.tmp')
    torch.save(payload,tmp)
    os.replace(str(tmp),str(out))

def _scale(x,mu,sd):
    return ((x-mu)/sd).clamp(-6.,6.)

def _init(device):
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32=False
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))


def fit(data,seed,out,device='cuda'):
    _init(device)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        summary=torch.load(str(out),map_location='cpu',weights_only=True)['summary']
        if summary['seed']!=int(seed):raise ValueError('stale checkpoint')
        return summary
    start=time.perf_counter()
    torch.manual_seed(int(seed))
    ids=np.argwhere(data['legal'][...,1:]&(data['repair'][...,1:]>=0))
    cond,p=_pack(data,ids)
    y=_labels(data,ids,p)
    ix=y['event']; count=y['count']; n=len(ix)
    put=lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
    index=lambda x:torch.as_tensor(x,device=device,dtype=torch.long)
    d,r,qw,ew,ref,wt=map(put,(y['direct'],y['rescue'],y['qw'],y['ew'],y['target'],y['weight']))
    c=put(cond)
    mu=c.mean(0);sd=c.std(0,unbiased=False).clamp_min(1.e-5)
    x=_scale(c,mu,sd)
    ev=index(ix)
    pars=put(p[ix])
    window=list(map(put,_windows(data,ids[ix])))
    model=_models(c.size(1)).to(device)
    for name in ['ot','reg']:
        model[name].load_state_dict(model['cfm'].state_dict())
    with torch.no_grad():
        rate=torch.stack((d.mean(),r.sum()/(1.-d).sum().clamp_min(1))).clamp(.001,.999)
        model['gate'].body[-1].bias.copy_(torch.logit(rate))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    batches=max(1,math.ceil(n/1024))
    history=[];resume=Path(str(out)+'.resume')
    prior=0.;changes=0
    if resume.exists():
        prev=torch.load(str(resume),map_location='cpu',weights_only=True)
        assert prev['seed']==int(seed) and prev['n']==n
        model.load_state_dict(prev['state']);opt.load_state_dict(prev['opt'])
        history=prev['history'];prior=prev['elapsed'];changes=prev['changes']
    perms={k:index(list(itertools.permutations(range(k)))) for k in (2,3)}
    for epoch in range(len(history),EPOCHS):
        gen=torch.Generator(device=device).manual_seed(int(seed)+epoch*1013)
        rng=np.random.default_rng(int(seed)+epoch*1013)
        total=torch.zeros(6,device=device)
        # One stratified, conditionally weighted draw per target slot. All
        # solutions remain possibilities. Equal per-slot weights ensure the
        # source marginal is unchanged by a within-context permutation.
        ct=put(count)[:,None]
        u=(torch.arange(3,device=device)[None]+torch.rand((n,1),generator=gen,device=device))/ct
        choice=(u[...,None]>wt[:,None].cumsum(-1)).sum(-1).clamp_max(2)
        target=ref.gather(1,choice[...,None].expand(-1,-1,3))
        noise=torch.randn(target.shape,generator=gen,device=device)
        buckets=[(index(np.flatnonzero(count==k)),perms[k]) for k in (2,3)]
        ot,changed=_coupled(noise,target,buckets)
        changes+=int(changed.sum())
        for aj,gj in zip(np.array_split(rng.permutation(n),batches),np.array_split(rng.permutation(len(ids)),batches)):
            # Full support for all known gate labels and all solution events
            # each epoch. Batches contain entire candidate events.
            a=index(aj);g=index(gj)
            ei,alt=np.where(np.arange(3)[None]<count[aj,None])
            row=a[index(ei)];col=index(alt)
            coords=x[ev[row]]
            loss_gate=model['gate'].loss(x[g],d[g],r[g],qw[g])
            reg=model['reg'](x[ev[a]])[index(ei)]
            loss_reg=_endpoint_loss(reg,ref[row,col],ew[row]*wt[row,col],row,pars,window)
            z=noise[row,col]
            t=torch.rand((len(row),1),device=device,generator=gen)
            losses=[loss_gate,loss_reg]
            for key,b in [('cfm',target),('ot',ot)]:
                dest=b[row,col]
                y0=z+(dest-z)*t
                vel=model[key](coords,y0,t)
                loss_vel=(vel-(dest-z)).square().mean(1)
                # Soft protection only at a predicted endpoint, never at t.
                end=y0+(1.-t)*vel
                shape=_soft_shape(pars[row],end,[v[row] for v in window])
                losses.append(((loss_vel+2.*shape)*ew[row]/ct[row,0]).sum())
            loss=sum(losses)*batches
            opt.zero_grad(set_to_none=True);loss.backward()
            norms=[nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                   for net in model.values()]
            opt.step()
            total+=torch.stack([v.detach() for v in losses]+[min(norms)/batches,max(norms)/batches])
        trace=total.detach().cpu().numpy()
        if not np.isfinite(trace).all():raise FloatingPointError('Stage B loss or gradient')
        history.append(dict(epoch=epoch+1,gate=float(trace[0]),reg=float(trace[1]),
                            cfm=float(trace[2]),ot=float(trace[3]),min_grad=float(trace[4]),
                            max_grad=float(trace[5]),ot_swapped_total=changes))
        if (epoch+1)%6==0 and epoch+1<EPOCHS:
            _save(resume,dict(state=model.state_dict(),opt=opt.state_dict(),history=history,n=n,
                              seed=int(seed),elapsed=prior+time.perf_counter()-start,changes=changes))
    summary=dict(seed=int(seed),epochs=EPOCHS,updates=EPOCHS*batches,elapsed_s=prior+time.perf_counter()-start,
                 n_candidates=len(ids),n_events=n,n_multiple=int((count>1).sum()),
                 ot_eligible_fraction=float((count>1).mean()),ot_nonidentity_fraction=changes/(n*EPOCHS),
                 n_direct=int(d.sum()),n_rescuable=int(r.sum()),n_unknown=int(data['legal'][...,1:].sum())-len(ids),
                 n_specimens=y['specimens'],n_event_specimens=y['event_specimens'],
                 device=torch.cuda.get_device_name(device) if str(device).startswith('cuda') else 'cpu',
                 peak_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else 0,
                 params={name:sum(t.numel() for t in m.parameters()) for name,m in model.items()})
    _save(out,dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                   mu=mu.cpu(),sd=sd.cpu(),summary=summary,history=history))
    if resume.exists():resume.unlink()
    return summary

@torch.no_grad()
def predict(out,data,device='cuda'):
    _init(device)
    net,mu,sd,_=_load(out,device)
    ids=np.argwhere(data['legal'][...,1:])
    result=np.zeros((*data['legal'].shape[:2],data['legal'].shape[-1]-1,3),dtype='f')
    for start in range(0,len(ids),32768):
        take=ids[start:start+32768]
        x,_=_pack(data,take)
        a=net['gate'](_scale(torch.as_tensor(x,device=device),mu,sd)).cpu().numpy()
        assert np.allclose(a.sum(1),1.,atol=1.e-6)
        result[tuple(take.T)]=a
    return result

@torch.no_grad()
def sample(out,data,jhl,device='cuda'):
    _init(device)
    net,mu,sd,seed=_load(out,device)
    ids=np.asarray(jhl,dtype=int).reshape(-1,3)
    cond,pars=_pack(data,ids)
    params=torch.as_tensor(pars,device=device)
    x=_scale(torch.as_tensor(cond,device=device),mu,sd)
    # Common random numbers across candidates and generator arms. Independent
    # 16-vectors within an action. Reordering a shortlist never changes a draw.
    noise=np.random.default_rng(seed+1604).normal(size=(TRAJECTORIES,3)).astype('f')
    z=torch.as_tensor(noise,device=device)[None].expand(len(ids),-1,-1).reshape(-1,3)
    v=x[:,None].expand(-1,TRAJECTORIES,-1).reshape(len(ids)*TRAJECTORIES,x.size(1))
    result={'reg':_decode(net['reg'](x),params).unsqueeze(1)}
    for method in ('cfm','ot'):
        endpoint=z
        for i in range(STEPS):
            t=endpoint.new_full((len(endpoint),1),i/STEPS)
            endpoint=endpoint+net[method](v,endpoint,t)/STEPS
        result[method]=_decode(endpoint.reshape(len(ids),TRAJECTORIES,3),params[:,None])
    ans={k:v.cpu().numpy() for k,v in result.items()}
    if not all(np.isfinite(a).all() for a in ans.values()):raise FloatingPointError('trajectory')
    return ans

"""Neural peak existence, retention, displacement. Only scoped OOF inputs."""
from pathlib import Path
import sys,time,os,json,itertools
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
SEEDS=[2026,2027,2028]
CASES={1:(24,.003,36,.07,.0),2:(40,.002,52,.25,.3),3:(48,.0017,60,.35,.6)}
class PeakNet(nn.Module):
 def __init__(self,d,h):
  super().__init__()
  self.evidence=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h))
  self.observed=nn.Sequential(nn.Conv1d(2,8,5,padding=2),nn.SiLU(),nn.Conv1d(8,8,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool1d(3),nn.Flatten(),nn.Linear(24,h))
  self.graph=nn.Sequential(nn.Linear(h*2,h),nn.SiLU(),nn.Linear(h,h))
  self.qkv=nn.Linear(h,h*3)
  self.norm=nn.LayerNorm(h)
  self.fusion=nn.Sequential(nn.Linear(3*h+1,h),nn.SiLU(),nn.Dropout(.14),nn.Linear(h,4))
  self.skip=nn.Linear(d,2)
 def forward(self,x,local,edge,valid,keep):
  b,k,d=x.shape
  atom=self.evidence(x)
  ir=self.observed(local.flatten(0,1)).reshape(b,k,-1)
  def message(a):return torch.bmm(a/a.sum(2,keepdim=True).clamp_min(.001),atom)
  graph=self.graph(torch.cat([message(edge.relu()),message((-edge).relu())],-1))
  z=self.norm(atom+ir+graph)
  q,r,v=self.qkv(z).chunk(3,-1)
  cross=((q@r.transpose(1,2))/q.shape[-1]**.5+edge*.33).masked_fill(~valid[:,None,:],-1e4).softmax(-1)@v
  # Relative evidence vs other candidate families. No condition codes or query IDs.
  h=self.fusion(torch.cat([atom+ir,graph,z-cross,keep.float().unsqueeze(-1)],-1))
  two=h[:,:,:2]+self.skip(x)
  return torch.where(keep,two[:,:,0]-.7,two[:,:,1]-2.3),h[:,:,2]-1.65,8*h[:,:,3].tanh()
def tensor(d,dev):
 return {k:torch.as_tensor(v,device=dev) for k,v in d.items()}
def args(a,mu,sd):
 return (((a['features']-mu)/sd).clamp(-4,4),a['local']*3,a['edge'],a['valid'],a['keep'])
def fit(t):
 names=['t'+t.replace(u,'')+'_q'+u+('_oof' if len(t)==4 else '') for u in t]
 rows=[]
 for n in names:
  with np.load(ROOT/'cache/train'/(n+'.npz')) as z:rows.append(dict(z))
 assert all(len(set(u['sp']))==22 for u in rows)
 d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
 assert len(set(d['sp']))==22*len(t)
 sp,count=np.unique(d['sp'],return_counts=True)
 w=1./count[np.searchsorted(sp,d['sp'])];w/=w.mean()
 d['w']=w.astype('f')
 a=tensor(d,'cuda')
 stats=a['features'][a['valid']]
 mu=stats.mean(0);sd=stats.std(0,unbiased=False).clamp_min(.001)
 x,ir,e,m,b=args(a,mu,sd)
 kw=a['known'];wt=a['w'][:,None]
 folder=ROOT/'fits'/t;folder.mkdir(exist_ok=True,parents=True)
 for recipe,(h,lr,epochs,rankw,smooth) in CASES.items():
  for seed in SEEDS:
   out=folder/(str(recipe)+'_'+str(seed))
   if out.with_suffix('.json').is_file():continue
   torch.manual_seed(seed);start=time.perf_counter()
   net=PeakNet(x.shape[-1],h).cuda();opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.04)
   ini={k:u.detach().clone() for k,u in net.named_parameters()};log=[]
   def mean(v,mask):return (v*wt*mask).sum()/(wt*mask).sum().clamp_min(1)
   target=a['target']
   for epoch in range(epochs):
    net.train();opt.zero_grad(set_to_none=True)
    out1,reach,delta=net(x,ir,e,m,b)
    ce=F.binary_cross_entropy_with_logits(out1,target,reduction='none')
    loss1=mean(ce,kw*b);loss2=mean(ce,kw*~b)
    reg=mean(F.smooth_l1_loss(delta/4,a['dx']/4,beta=.4,reduction='none'),a['has'])
    cover=mean(F.binary_cross_entropy_with_logits(reach,a['reach'],reduction='none'),kw*~b)
    pos=target*(~b)
    prob=out1.masked_fill(~((kw>0)&~b),-1e4).log_softmax(-1)
    rank=-(prob*pos*wt).sum()/(pos*wt).sum().clamp_min(1.)
    # VICReg-style cross-view pair consistency restricted to simulated nuisance at same peaks.
    jitter=0*reg
    if smooth:
     pert=net(x+.03*torch.randn_like(x),ir+.015*torch.randn_like(ir),e,m,b)[0]
     jitter=mean((pert.sigmoid()-out1.detach().sigmoid()).square(),kw)
    loss=loss1+1.6*loss2+.20*cover+.16*reg+rankw*rank+smooth*jitter
    loss.backward()
    grad=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    if epoch==0:
     norms={k:float(u.grad.norm()) for k,u in net.named_parameters()}
     assert grad>0 and all(np.isfinite(list(norms.values())))
    opt.step()
    log.append([float(z) for z in (loss,grad,loss1,loss2,reg,cover,rank,jitter)])
   updates={k:float((u-ini[k]).norm()) for k,u in net.named_parameters()}
   assert np.isfinite(log).all() and max(updates.values())>0
   torch.save(dict(scope=t,seed=seed,recipe=recipe,h=h,state=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),out.with_suffix('.pt'))
   item=dict(scope=t,names=names,recipe=recipe,seed=seed,device=torch.cuda.get_device_name(),species=len(sp),samples=len(x),lr=lr,steps=epochs,parameters=sum(u.numel() for u in net.parameters()),seconds=time.perf_counter()-start,grad=norms,updates=updates,trace=log)
   out.with_suffix('.json').write_text(json.dumps(item,allow_nan=False))
   print('FIT',t,recipe,seed,'n',len(x),'initial',round(log[0][0],4),'final',round(log[-1][0],4),'gradient',round(log[0][1],3),'update',round(sum(updates.values()),4),'sec',round(item['seconds'],2),flush=True)
@torch.no_grad()
def forward(t,a,r):
 z=tensor({k:a[k] for k in ('features','local','edge','valid','keep')},'cpu')
 res=[]
 for seed in SEEDS:
  s=torch.load(ROOT/'fits'/t/(str(r)+'_'+str(seed)+'.pt'),map_location='cpu',weights_only=True)
  assert (s['seed'],s['scope'],s['recipe'])==(seed,t,r)
  net=PeakNet(len(s['mu']),s['h']);net.load_state_dict(s['state']);net.eval()
  res.append(np.stack([k.numpy() for k in net(*args(z,s['mu'],s['sd']))],-1))
 return np.stack(res)
if __name__=='__main__':
 assert torch.cuda.is_available()
 for t in sys.argv[1:]:fit(t)

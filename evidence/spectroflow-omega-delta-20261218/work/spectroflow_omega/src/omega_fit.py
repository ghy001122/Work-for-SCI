"""Three finite cross-fitted rounds. GPU for all model fitting. Inference isolated from labels."""
from om import *
import torch
from torch.nn import functional as fn
from omega_kit.neural import PhysASUNet,FiveSlotArbiter,QualityModulator
from omega_kit.controls import SimpleArbiter
torch.set_num_threads(1)
def case(r):
 return {0:(32,.001,10.,1.,.05,16),1:(32,.001,10.,1.,.05,16),2:(48,.0025,5.,.60,.022,32),3:(48,.0035,18.,.38,.009,24)}[r]
def tensor(d,device):
 return {k:torch.as_tensor(a,device=device) for k,a in d.items() if a.dtype.kind in 'fiub'}
def feat(d,r):
 z={k:d[k] for k in FIELDS}
 if r<2:z['family']=z['family'][...,:22]
 n=d['support'].float()
 z['edge_weight']=z['edge_weight']*(n+10)/(n+case(r)[2])
 return z
def normalize(d,keys,stats=None):
 d=d.copy();out={}
 for k,mask in keys.items():
  x=d[k].float()
  if stats is None:
   v=x.reshape(-1,x.shape[-1]) if mask is None else x[d[mask]]
   if len(v)==0:v=torch.zeros((1,x.shape[-1]),device=x.device)
   mu=v.mean(0);std=v.std(0,unbiased=False).clamp_min(1.e-4)
  else:
   mu,std=(u.to(x) for u in stats[k])
  out[k]=(mu.detach().cpu(),std.detach().cpu())
  d[k]=((x-mu)/std).clamp(-5,5)
  if mask is not None:d[k]=d[k].masked_fill(~d[mask].unsqueeze(-1),0.)
 return d,out
FK={'ir':'ir_valid','context':None,'family':'family_valid','local_ir':'local_valid','alt':'alt_valid'}
def metric(x):return float(x.detach().norm())
def save_model(p,net,info,meta,init,start):
 u={n:metric(v.detach()-init[n]) for n,v in net.named_parameters()}
 assert all(np.isfinite(list(u.values()))) and sum(u.values())>0
 info.update(updates=u,seconds=time.perf_counter()-start,parameters=sum(v.numel() for v in net.parameters()),device=torch.cuda.get_device_name(),cuda_peak=int(torch.cuda.max_memory_allocated()))
 z=p.with_suffix('.tmp.pt')
 torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},**meta),z)
 z.replace(p.with_suffix('.pt'));write(p.with_suffix('.json'),info)
 print(p.parent.name,p.name,'loss',round(info['trace'][0][0],6),round(info['trace'][-1][0],6),'sec',round(info['seconds'],2),flush=True)
def setup(net,lr):
 torch.cuda.reset_peak_memory_stats()
 net=net.cuda()
 return net,torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01),{n:v.detach().clone() for n,v in net.named_parameters()}
def step(loss,net,opt,info,epoch):
 opt.zero_grad(set_to_none=True);loss.backward()
 v=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
 if epoch in (0,47,63):
  info['grad'+str(epoch)]={n:metric(a.grad) for n,a in net.named_parameters() if a.grad is not None}
 opt.step()
 return float(v)
def quality_fit(path,seed,x,y,w):
 torch.manual_seed(seed);start=time.perf_counter()
 dim=x['context'].shape[-1]
 net,opt,init=setup(QualityModulator(dim),.009)
 info={'trace':[]}
 data,st=normalize(x,{'context':None})
 for ep in range(48):
  a,b=net(data['context'],x['ab']).unbind(1)
  coeff=torch.stack((a,(1-a)*b,(1-a)*(1-b)),1)
  err=(torch.bmm(y['quadratic'],coeff[:,:,None]).squeeze(-1)*coeff).sum(1)
  loss=(err*w).sum()/w.sum()
  g=step(loss*100,net,opt,info,ep);info['trace'].append([float(loss),g])
 save_model(path,net,info,dict(dim=dim,stats=st),init,start)
def align(x,z):
 # A matched family must have the same donor membership centroid, not merely the same rank.
 gap=(x['mu'][:,:,None]-z['mu'][:,None]).abs()
 gap=gap.masked_fill(~z['family_valid'][:,None],1.e6)
 diff,idx=gap.min(2)
 ok=x['family_valid']&(diff<=2)&(gap.argmin(1).gather(1,idx)==torch.arange(gap.shape[1],device=gap.device))
 aok=x['alt_valid']&z['alt_valid']&(x['is_t1']==z['is_t1'])&(x['alias']==z['alias'])
 return idx,ok,aok
def consist(teacher,student,alignment,w):
 ix,valid,alt=alignment
 def loss(a,b,m):
  per=(a.detach()-b).square().masked_fill(~m,0.).sum(1)/m.sum(1).clamp_min(1)
  return (per*w).sum()/w.sum()
 u=loss(teacher.keep_risk_logits.sigmoid(),student.keep_risk_logits.sigmoid(),torch.ones_like(teacher.keep_risk_logits,dtype=torch.bool))
 for a,b in zip(teacher.alt[:4],student.alt[:4]):u=u+.25*loss(a,b,alt)
 for a,b in [(teacher.family_logit,student.family_logit),(teacher.reachable_logit,student.reachable_logit),(teacher.shift_cm/8,student.shift_cm/8)]:
  u=u+loss(a,b.gather(1,ix),valid)/3
 return u/3
def fitF(t):
 from omega_kit.supervision import first_stage_loss,_reduce
 out=W/('F'+t);out.mkdir(parents=True,exist_ok=True)
 names=train(t)
 x,j,y=[tensor(cat([read(cache(k,n+suffix)) for n in names]),'cuda') for k,suffix in [('F',''),('F','_jtrain'),('F_labels','')]]
 assert torch.equal(x['i'],j['i']) and torch.equal(x['c'],j['c'])
 _,ix,num=y['sp'].unique(return_inverse=True,return_counts=True)
 assert len(num)==22*len(t)
 w=num[ix].float().reciprocal()
 alignment=align(x,j)
 rd,rstat=normalize(y,{'renders':'render_valid'})
 lbl={k:a for k,a in y.items() if k not in ['sp','reason','renders','render_valid','quadratic']}
 for seed in SEEDS:
  path=out/('quality_'+str(seed))
  if not path.with_suffix('.json').exists():quality_fit(path,seed,x,y,w)
 for r in [1,2,3,0]:
  h,lr,*_=case(r)
  data,st=normalize(feat(x,r),FK);noise,_=normalize(feat(j,r),FK,st)
  dims={k+'_dim':int(data[k].shape[-1]) for k in ['family','alt','context','ir']}
  dims.update(render_dim=y['renders'].shape[-1],hidden=h)
  for seed in SEEDS:
   path=out/('r%d_%d'%(r,seed))
   if path.with_suffix('.json').exists():continue
   start=time.perf_counter();torch.manual_seed(seed)
   model,opt,init=setup(PhysASUNet(**dims),lr)
   info=dict(names=names,trace=[],r=r,seed=seed,lr=lr,n=len(ix),legal=float(x['family_valid'].float().mean()),aligned_family=int(alignment[1].sum()),matched_t=int(alignment[2].sum()),labels={k:int(a.sum()) for k,a in y.items() if a.dtype==torch.bool})
   for ep in range(48):
    pred=model(**data)
    rr=model.score_renders(pred.family_token,rd['renders'],y['render_valid'])
    terms=first_stage_loss(pred,rr,weight=w,**lbl)
    loss=terms.loss
    if r>=2:
     # Focus family discrimination, lift the rare positives. All negative views retain BCE.
     scale=1. if r==2 else 1.6
     bonus=_reduce(fn.softplus(-pred.family_logit)*y['family_safe'],y['family_known'],w)
     event=_reduce(fn.softplus(-pred.alt.loss_logit)*(y['alt_lost']>0),y['alt_known'],w)
     delta=_reduce(fn.smooth_l1_loss(pred.alt.delta_tp,y['alt_gained']-y['alt_lost'],reduction='none'),y['alt_known'],w)
     loss=loss+scale*(.33*terms.terms['rank']+.85*bonus+.35*event+.6*delta)+.13*terms.terms['shift']
    consistency=consist(pred,model(**noise),alignment,w) if r else loss.new_zeros(())
    loss=loss+.05*consistency
    g=step(loss,model,opt,info,ep)
    info['trace'].append([float(loss),g,float(terms.keep),float(terms.alt),float(terms.add),float(consistency)])
   save_model(path,model,info,dict(dims=dims,stats=st,rstat=rstat,r=r,scope=t,seed=seed),init,start)
 write(out/'DONE.json',dict(scope=t,names=names,seeds=SEEDS,rounds=[1,2,3,0]))
def main():
 assert torch.cuda.is_available()
 op,*scopes_=sys.argv[1:]
 if op=='H':
  from htrain import fitH
 for t in scopes_:
  assert t in scopes(len(t))
  (fitF if op=='F' else fitH)(t)
if __name__=='__main__':main()


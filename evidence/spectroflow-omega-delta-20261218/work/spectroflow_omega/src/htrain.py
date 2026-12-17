"""All candidate counts in this file are training labels, never forwarded."""
from omega_fit import *
from omega_kit.budget_dp import Panel,CONDITIONS,dual_step
HF={'context':None,'alt':'tmask','add':'amask'}
def inputs(a):
 return {k:a[k] for k in ('context','alt','add','valid')}
def prep(data):
 return dict(**inputs(data),tmask=data['valid'][:,1],amask=data['valid'][:,2:])
def getpanel(d,device):
 roster=dict(zip(d['i'].tolist(),d['sp'].tolist()))
 return Panel(d['sp'].tolist(),d['i'].tolist(),[CONDITIONS[k] for k in d['c']],d['nref'],d['tp'],d['fp'],d['lost'],d['valid'],roster=roster,device=device)
def retrieval_weight(data,device):
 ids=data['sp'];ok=(data['c']==0)&np.any(data['gallery']!=0,axis=1)
 idx,cnt=np.unique(ids[ok],return_counts=True)
 w={i:1./(c*len(idx)) for i,c in zip(idx,cnt)}
 return torch.tensor([w.get(i,0) if a else 0 for i,a in zip(ids,ok)],device=device,dtype=torch.float64)
def fitH(t):
 out=W/('H'+t);out.mkdir(parents=True,exist_ok=True)
 names=train(t);allrows=cat([read(cache('H',n)) for n in names])
 for group in ['1','2','3','0','q']:
  r=1 if group=='q' else int(group);_,lr,_,temp,step_dual,hidden=case(r)
  data={k[2:]:v for k,v in allrows.items() if k.startswith(group+'_')}
  assert len(np.unique(data['sp']))==22*len(t)
  p=getpanel(data,'cuda')
  raw=tensor(data,'cuda');a,st=normalize(prep(raw),HF)
  a=inputs(a);wt=retrieval_weight(data,'cuda')
  floor=p.minimum_rates().tolist()
  dims={k+'_dim':a[k].shape[-1] for k in ['context','add','alt']}
  costs={1:(.05,.05,.01,.01),0:(.05,.05,.01,.01),2:(.056,.05,.015,.006),3:(.028,.035,.025,.004)}[r]
  # Round 2 and 3 add a smooth alignment term for budgets at hard deployment.
  for arch in (['H','Simple'] if group in ['1','2','3'] else ['H']):
   for seed in SEEDS:
    path=out/(arch+group+'_'+str(seed))
    if path.with_suffix('.json').exists():continue
    start=time.perf_counter();torch.manual_seed(seed)
    net=FiveSlotArbiter(hidden=hidden,**dims) if arch=='H' else SimpleArbiter(**dims)
    net,opt,init=setup(net,{0:.001,1:.001,2:.004,3:.007}[r])
    dual=torch.zeros(3,device='cuda',dtype=torch.float64)
    info=dict(trace=[],names=names,floor=floor,group=group,arch=arch,temp=temp,step=step_dual,costs=list(costs),n=len(raw['i']),valid=p.valid.sum(0).tolist(),seed=seed)
    for ep in range(64):
     z=net(**a);report=p.objective(z.logits,dual,temperature=temp,costs=costs)
     prob=(z.logits.double()/temp).softmax(1)
     retrieval=(wt*(prob*raw['gallery']).sum(1)).sum()
     loss=report.loss-.02*retrieval
     if r>=2:
      loss=loss+(.035 if r==2 else .015)*report.gap.relu().square().sum()
     g=step(loss,net,opt,info,ep)
     pre=dual;dual=dual_step(dual,report.gap,step_dual)
     with torch.no_grad():
      freq=torch.bincount(prob.argmax(1),minlength=5)
      entropy=-(prob*prob.clamp_min(1.e-30).log()).sum(1).mean()
      info['trace'].append([float(loss),g,float(entropy),*report.condition_f1.tolist(),*report.rates.tolist(),*report.gap.tolist(),*pre.tolist(),*dual.tolist(),*freq.tolist(),float(retrieval)])
    save_model(path,net,info,dict(dims=dims,hidden=hidden,arch=arch,stats=st,scope=t,group=group,seed=seed),init,start)
 write(out/'DONE.json',dict(scope=t,names=names,seeds=SEEDS,groups=['1','2','3','0','q']))


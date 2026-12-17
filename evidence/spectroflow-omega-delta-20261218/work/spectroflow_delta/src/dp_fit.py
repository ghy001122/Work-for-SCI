"""GPU inner calibration, same feasible actions for every deterministic decision."""
from pathlib import Path
import numpy as np
import torch,json,time
from budget_dp import Panel,dual_step,CONDITIONS
from affine import SimpleArbiter,projected
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'calibration'
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
def main(f):
 with np.load(ROOT/'cache/dp'/('f%d.npz'%f)) as z:d=dict(z)
 sp=d['sp'];i=d['i'];c=d['c']
 assert len(np.unique(sp))==(88 if f==4 else 66)
 roster=dict(zip(i.tolist(),sp.tolist()))
 for r in range(4):
  path=out/('f%dr%d.json'%(f,r))
  if path.exists():continue
  m={k[2:]:v for k,v in d.items() if k.startswith(str(r)+'_')}
  p=Panel(sp.tolist(),i.tolist(),[CONDITIONS[k] for k in c],d['nref'],m['tp'],m['fp'],m['lost'],m['valid'],roster=roster,device='cuda')
  p1,p2,delp,count=torch.as_tensor(m['value'],device='cuda',dtype=torch.float64).T
  raw=torch.nn.Parameter(torch.tensor([.32,.2,.08],device='cuda',dtype=torch.float64))
  opt=torch.optim.Adam([raw],lr=.009)
  start=time.perf_counter();trace=[];dual=raw.new_zeros(3)
  for step in range(75):
   opt.zero_grad(set_to_none=True)
   ap,dp,swap=raw.unbind()
   charge=ap+.045*(count>=2)+.025*(count>=3)-.026*(count==0)
   logit=torch.stack([p1*0,dp-delp,p1-charge,p1-delp-swap,p1+p2-2*charge-.04],-1)
   report=p.objective(logit,dual,temperature=.06-.045*step/75,costs=(.018,.04,.006,.003))
   loss=report.loss+.06*report.gap.relu().square().sum()
   loss.backward();g=torch.nn.utils.clip_grad_norm_([raw],1.,error_if_nonfinite=True);opt.step()
   dual=dual_step(dual,report.gap,.016)
   with torch.no_grad():raw.clamp_(0,.95)
   trace.append([float(loss),float(g),*raw.tolist(),*dual.tolist(),*report.rates.tolist()])
  assert np.isfinite(trace).all() and max(u[1] for u in trace)>0
  arms=[]
  if r:
   inputs=projected(torch.as_tensor(m['value'],device='cuda'),p.valid)
   for seed in (2026,2027,2028):
    torch.manual_seed(seed)
    net=SimpleArbiter(4,2,4).cuda()
    op=torch.optim.AdamW(net.parameters(),lr=.018)
    dual=raw.new_zeros(3);tr=[]
    for step in range(75):
     op.zero_grad(set_to_none=True)
     logits=net(*inputs).logits
     rep=p.objective(logits,dual,temperature=.55-.4*step/75,costs=(.018,.04,.006,.003))
     loss=rep.loss+.06*rep.gap.relu().square().sum()
     loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
     op.step();dual=dual_step(dual,rep.gap,.016)
     tr.append([float(loss),float(g),*rep.rates.tolist()])
    arms.append(dict(seed=seed,state={k:v.tolist() for k,v in net.state_dict().items()},trace=tr))
  path.write_text(json.dumps(dict(f=f,r=r,trace=trace,param=raw.tolist(),seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(),arms=arms),allow_nan=False))
  print('DP',f,r,raw.tolist(),flush=True)
for f in range(5):main(f)

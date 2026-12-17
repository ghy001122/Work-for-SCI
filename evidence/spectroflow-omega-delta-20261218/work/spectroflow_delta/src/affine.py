"""Unmodified Omega SimpleArbiter on the same five emitted spectra as Delta."""
import numpy as np,torch,itertools
from controls import SimpleArbiter
def projected(value,valid):
 p,q,r,k=value.T
 a=torch.stack([p,q,r,k/3],1)
 i=torch.ones_like(p);z=0*p
 t=torch.stack([r,i],1)
 items=torch.stack([torch.stack(u,1) for u in ((p,z,i,z),(p,r,i,i),(p+q,z,2*i,z))],1)
 return a,t,items,valid
def offsets():
 return [(0.,0.,0.)]+list(itertools.product([-.75,-.4,-.2,0.,.2,.4],[-.6,-.3,-.15,0.,.15,.3,.6],[-.20,0.,.2]))
def decide(x,valid,k):
 t,a,e=offsets()[k]
 logits=x+np.array([0,t,a,e+a,a*2])
 return np.where(valid,logits,-1.e6).argmax(1)
def run(models,value,valid):
 args=projected(torch.as_tensor(value),torch.as_tensor(valid));results=[]
 with torch.no_grad():
  for model in models:
   net=SimpleArbiter(4,2,4)
   net.load_state_dict({k:torch.tensor(u) for k,u in model['state'].items()})
   results.append(net(*args).logits.numpy())
 return np.stack(results).astype('d').mean(0)

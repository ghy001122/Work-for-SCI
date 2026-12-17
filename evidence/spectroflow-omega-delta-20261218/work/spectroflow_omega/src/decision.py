"""Five-slot inference without supervision."""
from omega_fit import *
from omega_kit.controls import OFFSETS
from htrain import prep,inputs
@torch.no_grad()
def logits(t,g,z,arch='H'):
 out=[];raw=prep(tensor({k:z[k] for k in ['context','alt','add','valid']},'cpu'))
 for seed in SEEDS:
  model=torch.load(W/('H'+t)/(arch+g+'_'+str(seed)+'.pt'),map_location='cpu',weights_only=True)
  assert model['scope']==t and model['group']==g and model['seed']==seed
  net=FiveSlotArbiter(**model['dims'],hidden=model['hidden']) if arch=='H' else SimpleArbiter(**model['dims'])
  net.load_state_dict(model['state']);net.eval()
  data=normalize(raw,{'context':None,'alt':'tmask','add':'amask'},model['stats'])[0]
  out.append(net(**inputs(data)).logits.numpy())
 return np.stack(out)
def choose(raw,z,bias):
 score=raw.mean(0,dtype='d')
 t,extra,add=OFFSETS[bias]
 score[:,1]+=t+extra*z['is_t1']
 score[:,2:]+=add
 assert np.isfinite(score[z['valid']]).all() and np.all(score[:,0]==0)
 score[~z['valid']]=-1.e9
 a=score.argmax(1)
 a[(score==score.max(1,keepdims=True)).sum(1)>1]=0
 assert np.all(z['valid'][np.arange(len(a)),a])
 return a,score
def hard(name,raw,z,bias):
 a,score=choose(raw,z,bias)
 j=np.arange(len(a));k=(a-2).clip(0)
 y=z['spec'][j,a]
 assert np.all((y!=z['spec'][:,0]).any(1)==(a>0))
 assert np.isfinite(y).all() and y.min()>=-1.e-6
 d=dict(i=z['i'],c=z['c'],y=y,k_risk=z['k_risk'],logits=score,name=np.array(name),action=a,
     family=np.where(a>=2,z['family'][j,k],-1),
     kind=np.where(a==0,'K',np.where(a==1,np.where(z['is_t1'],'T1','T0'),z['kind'][j,k])))
 for field in ['center','detected']:d[field]=np.where(a>=2,z[field][j,k],np.nan)
 return d


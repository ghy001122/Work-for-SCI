from choose import *
from train import ir_permutations
from types import SimpleNamespace
from datetime import datetime, timezone
import hashlib
S=R/'sealed';S.mkdir(exist_ok=True)
B=['near','strict']
def get(key,f,mode):
 z,a,first=load(key); w={};s=torch.full(a['valid'].shape,-torch.inf)
 if mode=='refit':
  w=dict(np.load(R/f'weights/f{f}/{key}.npz'));assert all(np.array_equal(w[k],z[k]) for k in ('i','half','c'));s=torch.from_numpy(w['scores'])
 return z,a,first,w,dict(F=s,Vote=a['member_ok'].sum(-1).float(),Prior=a['prior'].float())
def release(f,p):
 mode=json.loads((R/f'lock{f}.json').read_text())['mode'];pts={};log={}
 for h in range(2):
  key=f'pubcal{f}_{p}_{h}';z,a,first,_,scores=get(key,f,mode);frame=evaluator(key,z,a,first)
  for name,s in scores.items():
   m=mode if name=='F' else 'refit';d=frame(s) if m!='base' else None
   for b in B:
    r=sel.calibrate_opposite(d,h,b) if d is not None else None
    pts[b,name,h]=bridge.release_point(m,r);log[b,name,h]=r
 key=f'pub{f}_{p}';dump(R/f'cal{f}_{p}.json',dict(points=pts,calibration=log));z,a,first,w,scores=get(key,f,mode);n=len(first);D,R1,R2=z['ys'].transpose(1,0,2)
 o=dict(R=z['input_anchor'],P=z['first'],D=D,R1=R1,R2=R2,refit=np.full(n,mode=='refit'),i=z['i'],c=z['c'],half=z['half'])
 pi=np.array(list(ir_permutations(SimpleNamespace(**z),f))); joint=(z['input_mask'][None]&z['input_mask'][pi]).any(-1);o.update(permutation=pi,joint=joint)
 if w:assert np.array_equal(pi,w['permutation']) and np.array_equal(joint,w['joint'])
 for b in B:
  def apply(name,s):
   top=wiring.forecast(a,first,s,dict(mode='cascade',tau=-np.inf))[1].numpy(); points=[pts[b,name,h] for h in range(2)]
   v=[wiring.forecast(a,first,s,t) for t in points];half=z['half'];y,j,val,ok=[np.stack([x.numpy() for x in pair])[half,np.arange(n)] for pair in zip(*v)]
   assert np.isfinite(y).all() and (y>=0).all();return dict(spec=y,j=j,score=val,valid=ok,top=top,**{k:np.array([t[k] for t in points])[half] for k in ('mode','tau')})
  for name,s in scores.items():
   for k,v in apply(name,s).items():o[b+'_'+name+('' if k=='spec' else '_'+k)]=v
  o[b+'_L']=np.where((o[b+'_F_mode']=='base')[:,None],o['R'],o['P'])
  for tag in ('orig','swapped'):
   vs=[apply('F',torch.from_numpy(w[tag][q]).masked_fill(~torch.from_numpy(joint[q])[:,None],-torch.inf) if w else scores['F']) for q in range(3)]
   for k in ('spec','top','j'):o[b+'_'+tag+('' if k=='spec' else '_'+k)]=np.stack([v[k] for v in vs])
 tmp=S/(key+'.tmp.npz');np.savez_compressed(tmp,**o);tmp.replace(S/(key+'.npz'));print(key,mode,[(o[b+'_F_j']>=0).sum() for b in B],flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 if (R/'SEALS.json').exists():raise SystemExit('already sealed')
 for f in range(4):
  for p in range(2):release(f,p)
 files=[*S.glob('pub*.npz'),*R.glob('lock*.json'),*R.glob('cal*_*.json'),*R.glob('weights/f*/refit.pt'),R/'PhyExV2/run_spec.json',R/'publish.py']
 dump(R/'SEALS.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256={str(x.relative_to(R)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}))

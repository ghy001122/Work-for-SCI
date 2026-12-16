from datafeed import R,C,m1,geom,base,torch,wiring,bridge,np,sys,json
import pandas as pd
sel=bridge.v2_selection()
T=R/'tables';T.mkdir(exist_ok=True)
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return list(map(clean,x))
 if isinstance(x,np.generic):return clean(x.item())
 return '+inf' if x==np.inf else x
def dump(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(clean(x),indent=2,allow_nan=False));tmp.replace(path)
def load(key):
 with np.load(C/(key+'.npz')) as z:d=dict(z)
 return d,{k[6:]:torch.from_numpy(v) for k,v in d.items() if k.startswith('input_')},torch.from_numpy(d['first'])
def evaluator(key,z,a,first):
 assert key.startswith(('val','pubcal')); role='inner' if key.startswith('val') else 'pubcal'
 ids,inv=np.unique(z['i'],return_inverse=True);tr=[geom.Truth(y,ym) for y,ym in zip(*[m1.selected_rows(base.C/'inputs2026.npz',k,ids) for k in ('y','ym')])]
 class Memo:
  def __init__(self,t):self.t=t;self.sections=t.sections;self.cache={}
  def evaluate(self,x,details):
   b=x.tobytes()
   if b not in self.cache:self.cache[b]=self.t.evaluate(x,details=True)
   return self.cache[b]
 ts=[Memo(tr[n]) for n in inv]; meta=pd.DataFrame(dict(sample=z['i'],species=z['species'],condition=np.array(sel.COND)[z['c']],half=z['half']))
 def frame(scores):
  d=wiring.calibration_frame(role,meta,ts,z['ys'],a,first,scores)
  top,j,_,_=wiring.forecast(a,first,scores,dict(mode='cascade',tau=-np.inf));d['j']=j.numpy()
  pairs=[(wiring.counts(t,x)[0],wiring.counts(t,y)[0]) for t,x,y in zip(ts,z['input_anchor'],top.numpy())]
  d['top_gain']=[len(y-x) for x,y in pairs];d['top_lost']=[len(x-y) for x,y in pairs];return d
 return frame
def inner(f):
 key=f'val{f}';frame=evaluator(key,*load(key)); halves=None;records={};rows=[]
 with np.load(R/f'weights/f{f}/inner.npz') as w:
  for seed,lr,ep,s in zip(*(w[k] for k in ['seed','lr','epoch','scores'])):
   d=frame(torch.from_numpy(s)); halves=halves or sel.balanced_halves(d);r=sel.inner_crossfit(d,halves=halves);records[int(seed),float(lr),int(ep)]=r
   d['half']=d.species.map(halves);d['seed']=seed;d['lr']=lr;d['epoch']=ep
   for h,point in r['points'].items():
    ix=d.half==h;d.loc[ix,'mode']=point['mode'];d.loc[ix,'tau']=point['tau'];d.loc[ix,'accepted']=sel.decisions(d.score[ix],d.valid[ix],point)=='top'
   rows.append(d)
 assert len(records)==16;lock=sel.select_checkpoint(records);print(f,lock,flush=True);pd.concat(rows).to_csv(T/f'inner{f}.csv',index=False);dump(T/f'points{f}.json',records);dump(R/f'lock{f}.json',lock)
if __name__=='__main__':
 for f in sys.argv[1:]:inner(int(f))

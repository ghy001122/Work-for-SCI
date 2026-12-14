"""One protected prefix per score trajectory. Selection never receives the held-out scores."""
from roles import *
import render
import pandas as pd
BUD={'near':.05,'strict':0.}
def det(m):
 peak=render.kernels(m['mu'],m['w']).max(-1)
 return dict(mu=m['mu'],area=m['det_height']/np.maximum(peak,1e-12),score=m['det_score'])
def packstat(z,met):
 # G x N x 4
 groups=np.unique(z['species'],return_inverse=True)[1]+len(set(z['species']))*z['c'].astype(int)
 n=groups.max()+1;count=np.bincount(groups);assert n==5*len(set(z['species'])) and count.min()
 r=np.empty((len(met),n,4))
 for j in range(4):
  r[:,:,j]=[np.bincount(groups,weights=m[:,j]) for m in met]
 t,p,b,e=r.transpose(2,0,1);den=2*t+p+b
 def mean(a):return a.reshape(len(a),5,-1).mean(2)
 f1=mean(np.where(den>0,2*t/np.maximum(den,1),1))
 return dict(clean=f1[:,0],f1=f1[:,1:].mean(1),macro_fp=mean(p/count)[:,1:].mean(1),
             tp=t[:,n//5:].sum(1),fp=p[:,n//5:].sum(1),rmse=mean(e/count)[:,1:].mean(1))
def evaluate(z,m,pr,method,epoch):
 score=pr['score'];mask=m['valid'];live=score[mask]
 sup='suppress' in pr
 if sup:
  parts=render.decompose(z,m)
  live=np.r_[live,pr['suppress'][parts.sum(-1)>0]]
 ts=np.r_[np.unique(np.percentile(live,np.arange(0,101,5))) if live.size else [],np.inf]
 assert np.isfinite(live).all()
 met=np.empty((len(ts),len(score),4));ed=np.zeros(len(ts),int)
 for j,i in enumerate(z['i']):
  flags=(pr['suppress'][j,:,None]>=ts)&(parts[j].sum(-1)[:,None]>0) if sup else np.zeros((1,len(ts)),bool)
  for number in np.unique(flags.sum(0)):
   ix=np.where(flags.sum(0)==number)[0]
   anchor=z['anchor'][j];removals=0
   if number:
    anchor,acted,_=render.suppress(anchor,m['old'][j],parts[j],pr['suppress'][j],ts[ix[0]])
    removals=acted.sum()
   o,y,a,r=render.prefix(anchor,pr['mu'][j],m['w'][j],pr['area'][j],score[j],mask[j])
   n=(score[j,o,None]>=ts[ix]).sum(0)
   edits=np.r_[0,a[o].cumsum()][n];ed[ix]+=edits+removals
   for k in np.unique(edits):
    met[ix[edits==k],j]=base.measure(int(i),y[n[edits==k][0]])
 t=pd.DataFrame(dict(method=method,epoch=epoch,tau=ts,edits=ed,**packstat(z,met)))
 for key in ('clean','macro_fp','f1','tp','fp'):t['d_'+key]=t[key]-t[key].iloc[-1]
 for b,tol in BUD.items():t[b]=(t.d_clean>=-.003-1e-12)&(t.d_macro_fp<=tol+1e-12)
 return t
def choice(g,b,inner=False):
 a=g.loc[g[b]].copy()
 win=a.sort_values(['f1','tp','macro_fp']+(['epoch','edits'] if inner else ['edits'])+['tau'],ascending=[False,False,True]+([True,True] if inner else [True])+[False]).iloc[0]
 ok=bool(win.edits>0)
 why='active' if ok else ('no admissible edit' if not a.edits.any() else 'anchor wins or ties')
 return dict(epoch=int(win.epoch),tau=float(win.tau) if ok else 'inf',enabled=ok,reason=why,edits=int(win.edits),d_tp=int(win.d_tp),d_fp=int(win.d_fp),d_f1=float(win.d_f1),d_macro_fp=float(win.d_macro_fp),d_clean=float(win.d_clean))
def inner(f):
 key=f'val{f}';assert experts.cfg(K/f'gate{f}.json')['passed']
 z=load(key);m=base.read(C/f'{key}_m1.npz')
 tables=[];lock={}
 for method in ['Det','PSG','MLP']:
  trials=[]
  for epoch in ([0] if method=='Det' else [2,4,6,8]):
   pr=det(m) if method=='Det' else base.read(C/f'{key}_{method}_e{epoch}.npz')
   trials.append(evaluate(z,m,pr,method,epoch))
  g=pd.concat(trials);tables.append(g)
  best=choice(g,'near',True)
  finite=g[g.edits>0].sort_values(['f1','tp','macro_fp','epoch'],ascending=[False,False,True,True])
  best['best_finite']=None if not len(finite) else finite.iloc[0].to_dict()
  best['strict_same_epoch']=choice(g[g.epoch==best['epoch']],'strict')
  # Diagnostic check on the selected finite near-budget point only
  if best['enabled'] and method!='Det':
   pr=base.read(C/f"{key}_{method}_e{best['epoch']}.npz")
   support=lost=old=0
   for j in np.where(z['c']!=0)[0]:
    tr=base.truth(int(z['i'][j]));h=lambda y:set(render.score(tr,y)[1])
    y=render.release(z['anchor'][j],pr['mu'][j],m['w'][j],pr['area'][j],pr['score'][j],best['tau'],m['valid'][j])[0]
    a=h(z['anchor'][j]);w=h(y);old+=len(a);lost+=len(a-w)
    support+=len(w-set.union(*map(h,z['ys'][j])))
   best.update(outside=support,lost=lost,old=old,better_beyond=bool(((g.d_macro_fp>.05)&(g.d_clean>=-.003)&(g.d_f1>best['d_f1'])).any()))
  lock[method]=best
  print(f,method,{k:v for k,v in best.items() if k not in ('best_finite','strict_same_epoch')},flush=True)
 pd.concat(tables).to_csv(T/f'epochs{f}.csv',index=False)
 base.js(K/f'inner{f}.json',lock)
if __name__=='__main__':
 for f in sys.argv[1:]:inner(int(f))

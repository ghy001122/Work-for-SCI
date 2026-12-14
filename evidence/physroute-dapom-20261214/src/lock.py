from select_menu import *
import pandas as pd
TAU=[0,.05,.10,.25,np.inf]
def best(a,b,S,r,zero=False):
 legal=a[b+'_legal'].copy();row=np.arange(len(r));assert np.isfinite(S[legal]).all() and legal[row,r].all()
 if zero:legal[:,[2,3,5,6]]=False
 delta=np.maximum.reduce([abs(a[b+'_'+key]) for key in ('mA','mB')]+[abs(a[b+'_rho']-1)])
 k=np.where(legal,S,-np.inf).argmax(1)
 for i in row:
  ix=np.where(legal[i]&(S[i]==S[i,k[i]]))[0]
  if len(ix)>1:k[i]=min(ix,key=lambda j:(j!=r[i],j not in (0,1,4),[2,0,0,0,1,1,1][j],delta[i,j],j))
 return k,S[row,k]-S[row,r]
def grid(z,a,m,S,r,b,D,ref,ep,cap=1.30):
 k,d=best(a,b,S,r);return [dict(epoch=ep,rank=-j,tau=str(t),switch=int((d>t).sum()),**check(z,a,m,np.where(d>t,k,r),b,D,ref,cap)) for j,t in enumerate(TAU)]
def run():
 rows=[]
 for f in range(4):
  z,a,m=load(f,'val');cfg=ex.cfg(K/f'rule{f}.json');r=rule(z,a,np.inf if cfg['q'] is None else cfg['q']);ref=check(z,a,m,r);sc=read(C/f'fit{f}_scores.npz');menu=str(sc['menu']);assert all(np.array_equal(z[k],sc[k]) for k in ('i','c'));lock=dict(menu_gate=menu,menu=menu,p=cfg['p'],sign=cfg['sign'],seed=2026)
  for arm in ['att','mlp']:
   opts=[o for ep in range(1,7) for o in grid(z,a,m,sc[f'{arm}_e{ep}_S'],r,menu[0],cfg['D'],ref,ep)];win=min(opts,key=order);lock[arm]=dict(epoch=win['epoch'] if win['ok'] else 0,diagnostic=win);print(f,arm,win['ok'],win['epoch'],win['tau'],win['J'],win['violations'],flush=True)
   for x in opts:rows.append(dict(fold=f,menu=menu,arm=arm,chosen=x is win,**x))
  if not lock['att']['epoch']:lock['menu']='A3'
  lock.update(effective_menu=lock['menu'],graph_status='enabled' if lock['menu']!='A3' else 'legacy',mlp_status='legacy' if lock['menu']=='A3' else 'enabled' if lock['mlp']['epoch'] else 'rule',cal_status='pending' if lock['menu']!='A3' else 'legacy')
  js(K/f'lock{f}.json',lock)
 pd.DataFrame(rows).to_csv(R/'tables/train_trials.csv',index=False)
if __name__=='__main__':run()

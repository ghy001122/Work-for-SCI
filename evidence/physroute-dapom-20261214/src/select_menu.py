from stage import *
def check(z,a,m,k,b='G',D=None,ref=None,cap=1.30):
 row=np.arange(len(k));met=m[b+'_met'][row,k];g=[];s=corpus()['species'][z['i']];clean=z['c']==0
 assert np.isfinite(met).all()
 for c in range(5):
  ix=z['c']==c;v=stat(met[ix],s[ix]);v['zero_micro']=v['zero'];v['zero']=np.mean([(met[ix&(s==t),:2].sum(1)==0).mean() for t in np.unique(s[ix])]);g.append(v)
 acc=top(z['i'][clean],a[b+'_y'][row[clean],k[clean]]);pen={}
 if D:
  d=D['g'][0];x=g[0];pen=dict(f1=(d['f1']-.003-x['f1'])/.003,rmse=(x['rmse']-d['rmse']-.001)/.001,fp=(x['fp']-cap)/.1)
  if np.isfinite(acc) and D['top'] is not None:pen['top']=(D['top']-.015-acc)/.015
  if ref:
   for t,l in [('fp',.1),('zero',.05)]:pen['deg_'+t]=(np.mean([u[t]-v[t] for u,v in zip(g[1:],ref['g'][1:])])-l)/l
  pen['silent']=sum(x['zero']==1 and min(d['zero'],r['zero'])<1 for x,d,r in zip(g,D['g'],(ref or D)['g']))
 p=sum(max(0,v) for v in pen.values());return dict(g=g,top=acc if np.isfinite(acc) else None,J=mixed(g),penalty=p,violations={k:v for k,v in pen.items() if v>1e-9},fp=np.dot(JW,[a['fp'] for a in g]),ok=p<=1e-9)
def order(x):return (not x['ok'],0 if x['ok'] else x['penalty'],-x['J'],x['fp'],x.get('epoch',0),x['rank'])
def rule(z,a,q):
 ok=a['G_legal'];r=np.where(ok[:,1],1,np.where(ok[:,4],4,0));return np.where(ok[:,4]&(z['glob'][:,6]==0)&(z['glob'][:,3]>q),4,r)
def simple(z,a,r,sign,votes=None):
 b='G' if votes is None else 'H';k=r.copy()
 for i,j in enumerate(r):
  if j==0:continue
  h=actions.EXPERT[j];t=sign
  if b=='H' and a['relative'][i,h]:
   v=votes[i,h,0,0]-votes[i,h,1,0];t=1 if v>1/3 else -1 if v< -1/3 else 0
  l=j+({0:0,-1:1,1:2}[t]);y=a[b+'_y'][i]
  if l!=j and a[b+'_legal'][i,l] and (len(actions.peaks(y[l])) or not len(actions.peaks(y[j]))):k[i]=l
 return k
def gate(f):
 z,a,m=load(f,'val');t,ta,tm=load(f,'train');g=t['glob'];x=g[(t['c']==0)&(g[:,6]==0),3];D=check(z,a,m,actions.ZERO[a['G_legal'][:,actions.ZERO].argmax(1)]);opts=[];seen=set()
 for rank,p in enumerate([None,90,75,50]):
  q=np.inf if not p or not len(x) else np.percentile(x,p)
  if q in seen:continue
  seen.add(q);opts.append(dict(rank=rank,p=p,q=q if p and len(x) else None,**check(z,a,m,rule(z,a,q),D=D)))
 ref=min(opts,key=order);q=ref['q'] if ref['q'] is not None else np.inf;r=rule(z,a,q);dirs=[dict(rank=j,sign=l,**check(z,a,m,simple(z,a,r,l),D=D,ref=ref)) for j,l in enumerate([0,-1,1])];sg=min(dirs,key=order)['sign']
 for role,Z,A,M in [('val',z,a,m),('train',t,ta,tm)]:
  path=C/f'{role}{f}_votes.npz'
  if not path.exists():write(path,v=features.votes(Z,A,f,role))
  v=read(path)['v'];k=rule(Z,A,q);h=simple(Z,A,k,sg,v);pub={'Rule*':('A3',k),'G7-simple':('G7',simple(Z,A,k,sg)),'H7-simple':('H7',h)}
  if role=='val':js(K/f'rule{f}.json',dict(D=D,options=opts,directions=dirs,p=ref['p'],q=ref['q'],sign=sg,H=check(z,a,m,h,'H',D,ref)))
  out=oracle.gate(f,Z,A,M,pub,role,collect=False)
  if role=='val':
   print(out,flush=True)
   with (R/'progress.md').open('a',encoding='utf8') as file:file.write(f"\nS1 fold {f}: {out['menu_gate']}, Rule* percentile={ref['p']}, G sign={sg}\n")
 oracle.merge()
if __name__=='__main__':
 for f in map(int,sys.argv[1:]):gate(f)

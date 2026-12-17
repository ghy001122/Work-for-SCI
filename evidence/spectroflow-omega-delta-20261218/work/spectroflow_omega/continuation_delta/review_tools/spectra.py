"""Reconstruct G1-G4 from the two sealed spectral releases without importing their result reducers."""
from collections import defaultdict,Counter
from pathlib import Path
import os,sys,csv,math
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
R=Path(__file__).resolve().parents[1];O=R.parent;W=O.parent;D=W/'spectroflow_delta';T=R/'score_inputs'
sys.path.insert(0,str(O/'src/omega_kit'))
from physics import render_line
from paired_wave import analyze_pairs
COND=['clean','mask10','mask25','snr20','snr10']
UNITS=['Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20']
WEIGHT=[1/12]*3+[1/8]*2+[1/4]*2
AX=np.arange(180,1430,2)
def read(f,keys=''):
 with np.load(f,allow_pickle=False) as x:return {k:x[k] for k in keys.split() or x.files}
def df(f):return pd.read_csv(f,float_precision='round_trip',dtype={'observation_id':str})
def peaks(y,start):
 a=find_peaks(np.asarray(y,dtype='d'),prominence=.10)[0]
 chosen=[]
 for k in sorted(a,key=lambda k:(-float(y[k]),k)):
  if all(abs(k-p)>=4 for p in chosen):chosen.append(k)
 return np.array(sorted(chosen),int)+start
class Ref:
 def __init__(self,y,m):
  self.m=m;self.y=y
  spans=np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2)
  self.parts=[(l,r,peaks(y[l:r],l)) for l,r in spans]
  self.true={int(AX[k]) for l,r,u in self.parts for k in u};self.n=len(self.true)
 def score(self,x):
  hit={};fp=0
  for l,r,u in self.parts:
   p=peaks(x[l:r],l);fp+=len(p)
   if not u.size or not p.size:continue
   gap=abs(u[:,None]-p[None,:])
   a,b=linear_sum_assignment(np.where(gap<=4,gap/4.,min(gap.shape)+1.))
   for i,j in zip(a,b):
    if gap[i,j]<=4:
     hit[int(AX[u[i]])]=int(AX[p[j]]);fp-=1
  return hit,fp
def macro(cells):
 a=np.asarray(list(cells.values()),float)
 t,b,n,size,empty,mislead=a.T
 den=t+b+n
 return np.asarray([np.divide(2*t,den,out=np.ones(len(t)),where=den>0).mean(),(b/size).mean(),(empty/size).mean(),(mislead/size).mean()])
def push(group,key,tp,fp,n):
 group[key]+=np.array([tp,fp,n,1,tp+fp==0,tp==0 and fp>0],int)
def pred(track,f):
 p=O/'predictions'/track/('f%d.npz'%f)
 a=read(p,'i c axis S W R2 Simple y'+(' mu valid width height shift family_logit family kind action' if track=='core' else ''))
 b=read(D/'predictions'/track/p.name,'i c axis y Simple'+(' fixed0 fixed1 mu0 mu1 no_shift Rule' if track=='core' else ''))
 for k in ('i','c','axis'):np.testing.assert_array_equal(a[k],b[k])
 np.testing.assert_array_equal(a['axis'],AX)
 z={'S':a['S'],'Omega':a['y'],'Delta':b['y']}
 if track!='external':z['W']=a['W']
 if track=='core':z.update(OmegaSimple=a['Simple'],DeltaSimple=b['Simple'],Rule=b['Rule'])
 if track=='stress':z['R2']=a['R2']
 assert all(t.shape==(len(a['i']),625) and np.isfinite(t).all() for t in z.values())
 return a,b,z
def fixed(arm,a,b,j,tr,hit,parent,cap):
 s=a['S'][j]
 if arm=='Omega':
  valid=np.flatnonzero(a['valid'][j])
  k=int(valid[np.argmax(a['family_logit'][j,valid])])
  def make(h,dx):
   mu=float(np.clip(a['mu'][j,h]+np.clip(dx,-8.,8.),180.,1428.))
   line=render_line(s,mu,float(a['width'][j,h]),float(a['height'][j,h]),cap)
   return mu,line
  m0,l0=make(k,0.);m1,l1=make(k,a['shift'][j,k])
  assert l0 is not None
  y0=l0[0];y1=s if l1 is None else l1[0]
  if l1 is None:m1=m0
  other=hit
  if a['action'][j]>=2 and a['kind'][j]=='reg':
   other=tr.score(make(a['family'][j],0.)[1][0])[0]
 else:
  m0,m1=[float(b[k][j]) for k in ('mu0','mu1')]
  y0,y1=b['fixed0'][j],b['fixed1'][j]
  other=tr.score(b['no_shift'][j])[0]
 angle=None
 if np.isfinite(m0) and tr.m[int(np.rint((m0-180)/2))]:
  candidates=[x for x in tr.true-parent.keys() if abs(x-m0)<=16.]
  if len(candidates)==1:
   angle=abs(m1-candidates[0])-abs(m0-candidates[0])
 return angle,len(tr.score(y1)[0])-len(tr.score(y0)[0]),hit.keys()-other.keys()
def internal(info,truth,metrics):
 caps=read(T/'render.npz')['cap']
 with (T/'historical.csv').open(encoding='utf-8-sig') as h:historic={(r['specimen'],int(r['nu'])) for r in csv.DictReader(h)}
 assert len(historic)==537
 assert historic<={(sid,nu) for sid,t in zip(info['ids'],truth) for nu in t.true}
 stores=defaultdict(lambda:defaultdict(lambda:np.zeros(6,int)));top=defaultdict(list)
 changes=defaultdict(list);nets=Counter();hist=defaultdict(set);unique=defaultdict(set)
 view={};diagnostic=[]
 for f in range(4):
  a,b,z=pred('core',f)
  assert len(a['i'])==200 and set(zip(a['i'],a['c']))=={(k,c) for k in np.flatnonzero(info['fold']==f) for c in range(5)}
  lib=sorted(np.flatnonzero((info['fold']==f)&~info['gallery_query']),key=lambda k:info['species'][k])
  common=np.all(info['ym'][lib],axis=0);v=info['y'][lib][:,common].astype(float);v/=np.linalg.norm(v,axis=1)[:,None]
  assert len(lib)==22
  for j,(i,c) in enumerate(zip(a['i'],a['c'])):
   t=truth[i];sid=info['ids'][i];sp=info['species'][i]
   for arm,y in z.items():
    hit,fp=t.score(y[j]);tp=len(hit)
    if arm=='S':base=hit
    push(stores[arm,c],sp,tp,fp,t.n)
    if arm not in metrics:continue
    view[arm,sid,COND[c]]=tp,fp,t.n
    if c==0 and info['gallery_query'][i]:
     q=y[j,common].astype(float)
     idx=lib[int((v@q).argmax())]
     top[arm,sp].append(int(np.linalg.norm(q)>0 and sp==info['species'][idx]))
    if c:
     err,net,keys=fixed(arm,a,b,j,t,hit,base,caps[f])
     if err is not None:changes[arm].append(err)
     nets[arm]+=net
     hist[arm].update((sid,h) for h in hit if (sid,h) in historic)
     unique[arm].update((sid,h) for h in keys)
 for arm,root in [('Omega',O),('Delta',D)]:
  m=metrics[arm]
  for r in df(root/'scores/voi_views.csv').itertuples():
   assert view[arm,r.specimen,r.condition]==(r.initial_tp,r.initial_fp,r.ref_count)
   assert view[arm,r.specimen,'clean'][:2]==(r.restored_tp,r.restored_fp)
  for name,idx in [('clean',[0]),('deg',[1,2,3,4])]:
   def mean(k):return np.mean([macro(stores[k,c]) for c in idx],axis=0)
   m[name+'_f1'],m[name+'_mfp']=mean(arm)[:2]
   for key in ['S','W','Simple']:m[name+'_vs_'+key]=m[name+'_f1']-mean(arm+key if key=='Simple' else key)[0]
  subset=[t for (k,sp),t in top.items() if k==arm]
  assert len(subset)==38 and sum(map(len,subset))==72
  m['top1']=np.mean([np.mean(v) for v in subset])
  def total(k,field):return sum(x[field] for c in range(1,5) for x in stores[k,c].values())
  m.update(deg_fp=total(arm,1),net_tp=total(arm,0)-total('S',0),mask25=macro(stores[arm,2])[0],
   snr10=macro(stores[arm,4])[0],hard537=len(hist[arm]),shift_release_unique=len(unique[arm]),
   shift_mae_diff=np.mean(changes[arm]),shift_net_tp=nets[arm])
  diagnostic.append(dict(model=arm,queries=72,n_species=38,correct=sum(map(sum,subset)),localization_n=len(changes[arm]),voi_views=640))
 return diagnostic
def pressure(info,truth,metrics):
 groups=defaultdict(lambda:defaultdict(lambda:np.zeros(6,int)))
 for f in range(4):
  a,_,z=pred('stress',f)
  rep=Counter()
  for j,(i,c) in enumerate(zip(a['i'],a['c'])):
   if c>6:continue
   assert info['fold'][i]==f
   u=rep[i,c];rep[i,c]+=1
   for arm,y in z.items():
    hit,fp=truth[i].score(y[j])
    push(groups[arm,c,u],info['species'][i],len(hit),fp,truth[i].n)
  assert len(rep)==280 and all(n==(3 if c in (5,6) else 1) for (i,c),n in rep.items())
 def mean(arm):
  rows=[(WEIGHT[c]/(3 if c in (5,6) else 1))*macro(g) for (k,c,u),g in groups.items() if k==arm]
  assert len(rows)==11
  return np.sum(rows,axis=0)
 for arm,m in metrics.items():
  z=mean(arm)
  assert sum(x[3] for (k,c,u),g in groups.items() if k==arm for x in g.values())==1760
  m.update(stress_f1=z[0],stress_empty=z[2],stress_mislead_vs_R2=z[3]-mean('R2')[3],
   stress_fp=sum(x[1] for (k,c,u),g in groups.items() if k==arm for x in g.values()))
  for ctrl in ['S','W','R2']:m['stress_vs_'+ctrl]=z[0]-mean(ctrl)[0]
def external(metrics):
 a,_,z=pred('external',4)
 e=read(T/'archive.npz')
 np.testing.assert_array_equal(e['axis'],AX)
 ix={s:k for k,s in enumerate(e['order'])}
 assert len(ix)==394 and len(set(e['observation']))==736 and set(ix)==set(e['ids'])
 obs=[];groups=defaultdict(lambda:defaultdict(lambda:np.zeros(6,int)));edits=defaultdict(set)
 for j,sid in enumerate(e['ids']):
  sp=str(e['species'][j]);w=int(e['wave'][j]);i=ix[sid];test=Ref(e['raman'][j],e['mask'][j])
  obs.append(dict(specimen_id=str(sid),species=sp,observation_id=str(e['observation'][j]),wave=w,y=test.y,mask=test.m))
  for key,p in z.items():
   hit,fp=test.score(p[i])
   for n in ([305] if sid in ('R250003','R250132') else [303,305]):
    push(groups[key,n],(sp,w),len(hit),fp,test.n)
    if not np.array_equal(p[i],z['S'][i]):edits[key,n].add(sid)
 wave=[]
 for arm,root in [('Omega',O),('Delta',D)]:
  x=df(root/'tables/paired_wave.csv')
  for n in [303,305]:
   def summary(k):
    g=groups[k,n];b=defaultdict(list)
    for (sp,w),t in g.items():b[sp].append(macro({w:t})[0])
    assert len(b)==n and sum(t[3] for t in g.values())==(734 if n==303 else 736)
    return np.mean([np.mean(t) for t in b.values()]),sum(t[0] for t in g.values())
   val,hits=summary(arm);base,h0=summary('S')
   for k,v in dict(f1=val,vs_S=val-base,net_tp=hits-h0,edits=len(edits[arm,n])).items():metrics[arm]['ext'+str(n)+'_'+k]=v
   used=[i for i in obs if n==305 or i['specimen_id'] not in ('R250003','R250132')]
   byid={k:z[arm][j] for k,j in ix.items()}
   result=analyze_pairs(used,byid,n_boot=10000,seed=2026)
   for rec in result['macro']:
    row=x[(x.wave==rec['wave'])&(x.metric==rec['metric'])&(x.cohort==n)]
    assert len(row)==1
    for field in ['n_species','n_total_species','estimate','lo95','hi95','n_boot_valid']:
     ref=row[field].iloc[0]
     val=rec[field]
     if val is None:assert pd.isna(ref);continue
     assert abs(val-ref)<1e-12,(arm,n,rec['wave'],rec['metric'],field,val,ref)
    wave.append(dict(arm=arm,cohort=n,**rec))
 assert len(wave)==144
 return wave
def score():
 a=read(T/'development.npz');truth=[Ref(y,m) for y,m in zip(a['y'],a['ym'])]
 m={'Omega':{},'Delta':{}}
 diag=internal(a,truth,m);print('G1/G3',diag,flush=True)
 pressure(a,truth,m)
 wave=external(m);print('Paired-wave rows verified',len(wave),flush=True)
 for v in m.values():assert len(v)==34
 return m,diag,wave
if __name__=='__main__':
 for arm,vals in score()[0].items():
  orig=df((O if arm=='Omega' else D)/'tables/endpoints.csv').set_index('metric').value
  diff={k:float(u-orig[k]) for k,u in vals.items()}
  print(arm,max(map(abs,diff.values())),{k:v for k,v in diff.items() if abs(v)>=1e-12})

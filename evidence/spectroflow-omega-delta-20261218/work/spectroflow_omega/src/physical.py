"""Forward-only physics features on the authorized roster. No query targets."""
from om import *
from bank.bank_features import adapt_bank,scope_mask
from anchor.anchor import smooth_base
from omega_kit import physics as ph
from scipy.signal import find_peaks,peak_prominences
from scipy.special import expit
def patches(x,m):
 n=len(x);x=np.where(m,x,0.)
 def chunk(a):
  return np.pad(a,((0,0),(1814-a.shape[1],10))).reshape(n,57,32)
 seen=chunk(m);num=seen.sum(2);full=chunk(np.ones_like(x)).sum(2)
 def avg(v,ok=m):return chunk(np.where(ok,v,0)).sum(2)/chunk(ok).sum(2).clip(1)
 pair=m[:,1:]&m[:,:-1];tri=pair[:,1:]&pair[:,:-1];dx=np.diff(x)
 pos=chunk(np.broadcast_to(ph.IR,x.shape)).sum(2)/full/4000.
 return np.stack((num/full,avg(x),chunk(x).max(2),avg(x*x),avg(dx,pair),avg(abs(dx),pair),avg(abs(np.diff(dx)),tri),pos,np.log(pos)),-1).astype('f'),num>0

def quality(x,m,b,s,ct):
 x=np.where(m,x,0)
 ok=m[:-2]&m[1:-1]&m[2:];d=abs(np.diff(x,n=2))
 h=np.median(d[ok]) if ok.any() else 1.
 c=m.mean();r=ct[0]
 a=expit((c-.95)/.018)*expit((.008-h)/.002)
 g=expit((c-.80)/.018)*expit((.95-c)/.018)*expit((r-.25)/.05)*expit((.75-r)/.05)
 starts=np.flatnonzero(np.diff(np.r_[0,~m,0])==1);ends=np.flatnonzero(np.diff(np.r_[0,~m,0])==-1)
 j=(ends-starts).argmax() if len(starts) else 0
 gap=[(ends[j]-starts[j])/len(m),(ends[j]+starts[j])/(2*len(m))] if len(starts) else [0,0]
 band=[]
 for sl in np.array_split(np.arange(len(d)),5):
  z=d[sl][ok[sl]]
  band.extend([ok[sl].mean(),np.median(z) if len(z) else 0])
 cnt=[len(ph.peak_indices(z)) for z in b]
 return np.r_[ct,c,h,a,g,gap,band,len(ph.peak_indices(s)),s.sum(),s.max(),np.std(b,0).mean(),np.std(cnt),np.mean(cnt),np.mean(abs(b-s),1)],np.array([a,g])
def alter(a,b,s,m,mu,family,active):
 old=ph.peak_indices(s);new=ph.peak_indices(a.y)
 def describe(ix,y):
  if not len(ix):return [0.]*9
  ix=np.array(ix);pp=peak_prominences(y,ix)[0]
  near=(abs(ph.AXIS[ix,None]-mu[None])<=8)&active[None]
  k=np.rint((ph.AXIS[ix]-374.)/2).astype(int)
  return [np.mean(ix),np.mean(y[ix]),np.max(pp),np.mean(pp),np.min(pp),np.mean(np.sum(b[:,ix]>=.1,0)),np.max(np.where(near,family[None,:,7],0)),np.mean((k>=0)&m[k.clip(0)]),np.mean(b[:,ix].std(0))]
 return np.r_[len(new),len(new)-len(old),len(a.added),len(a.removed),a.lost_prominence,abs(a.y-s).mean(),abs(a.y-s).max(),(a.y-s).sum(),np.linalg.norm(a.y-s),describe(a.added,a.y),describe(a.removed,s),describe(new,a.y),describe(old,s)]
def alt_arrays(b,s,m,mu,fam,active,residual=None):
 t=np.zeros((9,45),'f');ok=np.zeros(9,bool);flag=ok.copy();codes=np.zeros(9,np.int16)
 alts=ph.alt_pool(s,b,residual)
 for a in alts:
  j=(*ph.EXPERTS,'Sprime').index(a.source)
  ok[j]=True;flag[j]=a.pool=='T1';t[j]=alter(a,b,s,m,mu,fam,active)
  codes[j]=sum(2**(*ph.EXPERTS,'Sprime').index(alias) for alias in a.aliases)
 return dict(alt=t,alt_valid=ok,is_t1=flag,alias=codes),alts
def geometry(mu,center,pos,w,h,s,b):
 k=int((pos-180)/2);p=max(0,k-4);q=min(k+5,625);a=b[[6,7,4],p:q]
 peak=a.argmax(1)+p
 return (center-mu,abs(center-mu),pos-center,pos-mu,h,w,s[k],s[p:q].max(),a.max(),a.mean(),b[:,k].std(),b[:,k].mean(),np.mean((peak-k)*2),np.mean(abs(peak-k)*2),np.mean(peak==k),*a.max(1),*b[[6,7,4],k])
def build(name,raw):
 d=raw;fit=read(paths(name)['upstream'],'fit')['fit'];sp=meta()['sp']
 mask=scope_mask(sp[fit],88,excluded=[] if name=='t0123_q4' else sp[d['i']])
 assert np.isin(d['source'][d['source']>=0],fit).all()
 rawf=adapt_bank(d,mask)['family'][:,0]
 bases=d['bases'];ss=d['smooth'];cap=float(d['amp'])
 np.testing.assert_allclose(ss,smooth_base(d['x'],d['m'],bases,d['context'][:,0]),atol=2.e-6)
 tok,seen=patches(d['x'],d['m'])
 rows=[];all_lines=[]
 for j,(x,m,b,s,f,mu,v,w) in enumerate(zip(d['x'],d['m'],bases,ss,rawf,d['nu'][:,0],d['valid'][:,0],d['width'])):
  ctx,ab=quality(x,m,b,s,d['context'][j])
  g=ph.cooccurrence(d['panel'][j],mask,mu,valid=v)
  loc=ph.ir_windows(x,m,mu,valid=v)
  lines=ph.legacy_lines(s,b,mu,w,v,cap)
  height=np.zeros(24);weak=np.zeros(24)
  for l in lines:
   height[l.family]=l.height
   if l.source=='full':weak[l.family]=l.center-mu[l.family]
   if l.source=='half':weak[l.family]=2*(l.center-mu[l.family])
  ok=height>0
  bins=np.rint((2*np.where(v,mu,180)-374)/2).astype(int)[:,None]+np.arange(-4,5)
  complete=v&(bins>=0).all(1)&(bins<len(x)).all(1)&m[bins.clip(0,len(x)-1)].all(1)
  subs=ph.IRWindows(np.where(complete[:,None],x[bins.clip(0,len(x)-1)],0),complete,None)
  kk=np.rint((np.where(v,mu,180)-180)/2).astype(int).clip(0,624)
  grids=(kk[:,None]+np.arange(-4,5)).clip(0,624);near=b[[6,7,4]][:,grids]
  pe=near.argmax(2)-4
  ext=np.column_stack([g.unknown.mean(1),g.support.sum(1)/mask.sum()/24,g.allowed.mean(1),weak,loc.valid,
      subs.valid,subs.windows.mean(1),subs.windows.max(1),near.max(2).T,near.std(2).T,pe.T,near[:,:,4].T,
      np.max(near,2).mean(0),np.std(pe,0),np.mean(np.abs(pe),0),s[kk],s[grids].max(1),height,
      (np.minimum(abs(mu[:,None]-ph.AXIS[ph.peak_indices(s)]),100)).min(1,initial=100)])
  alt,_=alt_arrays(b,s,m,mu,f,v)
  rows.append(dict(context=ctx,ab=ab,family=np.column_stack([f,ext]),family_valid=ok,local_ir=loc.windows,local_valid=loc.valid,
     edge_weight=g.weight,edge_known=g.allowed,edge_unknown=g.unknown,support=g.support,shift_bounds=ph.shift_bounds(mu,v),
     height=height,mu=mu,width=w,base_valid=v,**alt))
  all_lines.append(lines)
 out={k:np.stack([r[k] for r in rows]) for k in rows[0]}
 for k,a in out.items():
  if a.dtype.kind=='f' and k not in ['mu','height']:out[k]=a.astype('f')
 out.update(ir=tok,ir_valid=seen,i=d['i'],c=d['c'])
 return out,all_lines


"""At no time are target spectra or target masks available here."""
from common import *
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import maximum_filter1d
def evidence(z):
 fit=z['fit'].astype(int);assert np.isin(z['donor'][z['donor']>=0],fit).all()
 y,m,occ,cap=getbank(fit);s=SP[fit];mu=z['input_mu'].astype(float)
 active=z['input_valid'];nu=mu[active];shape=(*mu.shape,88)
 panel=np.zeros(shape,'b');ht=np.zeros(shape,'f')
 left=np.searchsorted(ax,nu-8,'right')-1;right=np.searchsorted(ax,nu+8)+1
 missing=np.pad(np.cumsum(~m,1),((0,0),(1,0)))
 covered=((missing[:,right.clip(0,625)]==missing[:,left.clip(0,625)])&(left>=0)&(right<=625))
 near=np.searchsorted(ax,nu-8)[:,None]+np.arange(9)
 h=np.where(occ,y,0.)[:,near.clip(0,624)]
 h=np.where(np.abs(ax[near.clip(0,624)]-nu[:,None])<=8,h,0.).max(-1)*covered
 ph=ht[active];pp=panel[active]
 for k in set(s):
  v=h[s==k];n=(v>0).sum(0);b=np.sort(v,axis=0);jj=np.arange(len(n))
  ph[:,k]=(b[-((n+1)//2),jj]+b[-(n//2+1),jj])*.5
  pp[:,k]=np.where(n,1,-covered[s==k].any(0).astype('b'))
 panel[active]=pp;ht[active]=ph
 return panel,ht,float(z.get('cap',cap))
def weaklines(ys):
 out=[]
 for y in ys:
  p,d=find_peaks(y,prominence=0.);v=d['prominences'];w=2*peak_widths(y,p)[0]
  keep=(v<.1)&(v>0)&(w>0)
  out.append((ax[p[keep]],v[keep],w[keep]))
 return out
def weak(lines,nu):
 return np.mean([np.max(np.where(abs(nu[...,None]-x)<=8,v,0.),axis=-1,initial=0.) for x,v,_ in lines],axis=0)
def transport(nu,w,lines,mask):
 # KL-UOT from virtual proposal centres to subthreshold expert lines with a single shared area scale.
 # One local transport problem per family; no degree of freedom can move outside the same IR segment.
 x,y,b,t=[np.concatenate(r) for r in zip(*[(a,a,b,c) for a,b,c in lines])]
 seg=np.zeros(625,int)-1
 for j,(l,r) in enumerate(geo.spans(mask),1):seg[(ax>=374+2*l)&(ax<374+2*r)&(ax>374)]=j
 def at(pos):return seg[np.round((pos-180)*.5).astype(int).clip(0,624)]
 shift=np.zeros_like(nu);err=0.
 if not len(y):return shift,err
 src=at(nu);d=y[None,:]-nu[:,None]
 ok=(np.abs(d)<=8)&(src[:,None]>0)&(src[:,None]==at(y))&(nu[:,None]>374)&(w[:,None]>0)
 if not ok.any():return shift,err
 # mass = height times width, normalized only once; balance the three matched experts
 a=.12*w/20.;b=b*t/(3*20.)
 cost=(d/8)**2+.05*np.log(w.clip(1e-4)[:,None]/t)**2
 kern=ok*(a[:,None]*b)*np.exp(-cost/.08);tau=.5/.58
 u=np.ones_like(a);v=np.ones_like(b)
 for _ in range(48):
  u=(a/np.where(ok.any(1),(kern@v).clip(1e-30),1))**tau
  v=(b/np.where(ok.any(0),(u@kern).clip(1e-30),1))**tau
 plan=u[:,None]*kern*v
 resid=np.abs(tau*np.log(a.clip(1e-30)/(kern@v).clip(1e-30))-np.log(u.clip(1e-30)))
 shift=np.where(ok.any(1)&(resid<1e-3),.5*(plan*d).sum(-1)/np.maximum(plan.sum(1),a).clip(1e-12),0.)
 return shift,resid[ok.any(1)].max()
def makebase(z,j):
 x=z['input_x'][j];m=z['input_mask'][j];r=z['risk'][j];a=z['input_anchor'][j];ys=z['ys'][j];g=z['G'][j];p=z['first'][j]
 C,h=quality(x,m);clean=C>=.95 and h<=.008
 def qpair(medium):
  mid=medium and .25<r<.75
  q=g if clean else ys[2] if mid else p
  q2=second_line(q,ys,z['idx'][j]) if not clean and not mid and .25<r<=.5 else q
  return q,q2
 q,t=qpair(.8<=C<.95);plus=qpair(.8<=C<.95 and h<=.008)[1]
 # soft alternative: continuous visibility/conflict weights, later calibrated on inner rows.
 sm=lambda a:1/(1+np.exp(-np.clip(a,-50,50)))
 good=sm((C-.95)/.018)*sm((.008-h)/.002)
 mid=sm((C-.80)/.018)*sm((.95-C)/.018)*sm((r-.25)/.05)*sm((.75-r)/.05)
 smooth=good*g+(1-good)*(mid*ys[2]+(1-mid)*p)
 return np.stack([q,t,a,p,ys[2],g,ys[0],ys[1]]).astype('f'),plus.astype('f'),smooth.astype('f'),clean,C,h
def templates(y,mu,w,valid,cap):
 old=set(peaks(y,.1)[0]);kern=render.kernels(mu,w)
 scale=np.max(kern,-1);k=scale>0
 out={};ha=np.zeros(K,float);pos=np.zeros(K,'f')
 for idx in np.flatnonzero(valid&k):
  for h in (.12,.18):
   height=min(cap,h);trial=(y+(height/scale[idx])*kern[idx]).astype('f')
   p=peaks(trial,.1)[0]
   if len(p)!=len(old)+1 or not old.issubset(p):continue
   centre=ax[next(a for a in p if a not in old)]
   if abs(centre-mu[idx])<=8:
    out[idx]=trial;ha[idx]=height;pos[idx]=centre;break
 return out,ha,pos
def prepare(z):
 panel,ht,amp=evidence(z);n=len(z['i']);assert amp>0
 x,m=z['input_x'],z['input_mask'].astype(bool)
 ctx=np.stack([z['risk'],np.asarray(z['margin']).reshape(n,-1).mean(-1)],1).astype('f')
 out=dict(i=z['i'],c=z['c'],x=x,m=m,context=ctx,panel=panel,heights=ht,width=z['input_w'],amp=np.array(amp))
 versions=[[] for _ in range(3)];raw=[]
 for j in range(n):
  bases,plus,smooth,good,C,h=makebase(z,j);r=ctx[j,0];ys=z['ys'][j]
  w=z['input_w'][j].astype(float);mu=z['input_mu'][j].astype(float)
  valid=z['input_valid'][j]&z['input_member_ok'][j].any(-1)&m[j].any()&(w>0)&np.isfinite(w)
  assert np.all(np.isfinite(bases)) and bases.min()>=-1.e-6
  keys=[a.tobytes() for a in bases];alias=np.array([keys.index(k) for k in keys])
  parents=np.flatnonzero(alias==np.arange(H));ridx=alias[2]
  lines=weaklines(ys);shift,err=transport(mu,w,lines,m[j])
  votes=np.zeros(K);others=np.zeros(K);meas=np.zeros(K)
  src=z['donor'][j];ex=z['expert_ids'][j];se=set(SP[ex[ex>=0]])
  for k in np.flatnonzero(valid):
   sel=z['input_member_ok'][j,k]&(src>=0);ids=SP[src[sel]]
   votes[k]=len(set(ids));others[k]=len(set(ids)-se)
   heights=z['input_members'][j,k,sel,3]
   meas[k]=np.median([np.median(heights[ids==v]) for v in set(ids)]) if len(ids) else 0
  ref={}
  for l in parents:ref[l]=templates(bases[l],mu,w,valid,amp)
  rt,_,pos=ref[ridx];rw=weak(lines,pos)
  ranked=sorted(rt,key=lambda k:(-rw[k],mu[k],k));best=ranked[0] if ranked else -1
  def route(a,cut,thr):
   if np.array_equal(a,bases[ridx]) and not good and best>=0 and r<=cut and rw[best]>=thr:return rt[best],int(ridx*25+best+1)
   return a,-1
  W,wi=route(bases[1],.5,.06);lo,li=route(bases[1],1.,.04);wp,_=route(plus,.5,.06)
  raw.append(dict(bases=bases,alias=alias,W=W,Loose=lo,Wplus=wp,smooth=smooth,wi=wi,li=li,original=mu,quality=[C,h],shift=shift,residual=err,source=z['donor'][j],member=z['input_member_ok'][j]))
  bf=np.zeros((H,18),'f')
  for l in parents:
   b=bases[l];p=peaks(b,.1)[0]
   bf[l]=np.r_[alias==l,C,h,r,ctx[j,1],len(p),b.sum(),np.linalg.norm(b),b.max(),np.mean(abs(b-ys)),np.mean(abs(b-bases[0]))]
  for f,cap in enumerate([0,2,4]):
   nu=np.tile(mu,(H,1));ha=np.zeros_like(nu);pos=np.zeros_like(nu);legal=np.zeros((H,K+1),bool);legal[parents,0]=True
   trialset=set(keys);fam=np.zeros((H,K,16),'f');anc=np.zeros_like(nu);mv=np.zeros_like(nu)
   for l in parents:
    t,hh,pp=ref[l];tt=t.copy();ha[l]=hh;pos[l]=pp
    if cap:
     new=mu+shift.clip(-cap,cap)
     changed=valid&(hh>0)&(new!=mu)
     if changed.any():
      up,uh,uc=templates(bases[l],new,w,changed,amp)
      for k,trial in up.items():
       tt[k]=trial;nu[l,k]=new[k];ha[l,k]=uh[k];pos[l,k]=uc[k]
    for k,trial in tt.items():
     key=trial.tobytes()
     if key in trialset:continue
     trialset.add(key);legal[l,k+1]=True
    idx=np.rint((nu[l]-180)/2).astype(int).clip(0,624)
    anc[l]=bases[l,idx];mv[l]=np.where(meas>0,meas,anc[l])
    fam[l]=np.stack([nu[l],w,anc[l],mv[l],votes,others,weak(lines,pos[l]),(panel[j]>0).sum(-1),(panel[j]!=0).sum(-1),ha[l],np.where(ha[l]>0,pos[l]-nu[l],0.),nu[l]-mu,ys[:,idx].max(0),ys[:,idx].std(0),np.mean(z['input_members'][j,:,:,5],-1),np.mean(z['input_members'][j,:,:,8],-1)],-1)
   va=np.broadcast_to(valid,(H,K))&legal[:,0,None]
   versions[f].append(dict(base=bf,nu=nu,valid=va,height=ha,detected=pos,legal=legal,family=fam,anchor=anc.astype('f'),measured=mv.astype('f'),cap=np.maximum(amp,anc).astype('f')))
 def stack(d):return {k:np.asarray([a[k] for a in d]) for k in d[0]}
 out.update(stack(raw))
 return out,[stack(d) for d in versions]

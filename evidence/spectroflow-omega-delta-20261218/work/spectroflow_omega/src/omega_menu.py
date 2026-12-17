"""Prediction-only. Frozen first-stage networks generate, rerender and rank the five slots."""
from physical import *
from omega_fit import torch,QualityModulator,PhysASUNet,feat,normalize,FK,tensor
from dataclasses import replace
from functools import lru_cache
def checkpoint(t,k):
 return torch.load(W/('F'+t)/(k+'.pt'),weights_only=True,map_location='cpu')
@torch.no_grad()
def residual(t,x,d):
 mods=[]
 for seed in SEEDS:
  z=checkpoint(t,'quality_'+str(seed))
  net=QualityModulator(z['dim']);net.load_state_dict(z['state'])
  ctx=normalize({'context':torch.from_numpy(x['context'])},{'context':None},z['stats'])[0]
  mods.append(net(ctx['context'],torch.from_numpy(x['ab'])).numpy())
 a,b=np.mean(mods,0).T
 y=a[:,None]*d['bases'][:,5]+(1-a[:,None])*(b[:,None]*d['bases'][:,4]+(1-b[:,None])*d['bases'][:,3])
 return y.astype('f')
def source_at(k):
 return (*ph.EXPERTS,'Sprime')[k]
def ingredients(name):
 d=diskdata(name)
 x,ll=build(name,d)
 t=fitgrp(name);res=residual(t,x,d);b=d['bases'];s=d['smooth'];cap=float(d['amp'])
 alt=[];geom=[];legacy=[]
 for j in range(len(b)):
  z,choices=alt_arrays(b[j],s[j],d['m'][j],x['mu'][j],x['family'][j],x['base_valid'][j],res[j])
  alt.append(z)
  entries={};old=set(ph.peak_indices(s[j]))
  for line in ll[j]:
   k=line.family
   y,det=ph._single(s[j],old,line.center,line.width,line.height,cap)
   entries.setdefault(k,[]).append((line,geometry(x['mu'][j,k],line.center,det,line.width,line.height,s[j],b[j]),y.tobytes()))
  legacy.append((entries,old,choices))
 for k in alt[0]:x[k]=np.stack([v[k] for v in alt])
 return d,x,res,legacy
def fscore(t,r,inputs):
 data=feat(tensor(inputs,'cpu'),r)
 nets=[];outs=[]
 for seed in SEEDS:
  z=checkpoint(t,'r%d_%d'%(r,seed))
  assert z['scope']==t and z['r']==r and z['seed']==seed
  net=PhysASUNet(**z['dims']);net.load_state_dict(z['state']);net.eval()
  pred=net(**normalize(data,FK,z['stats'])[0])
  nets.append((net,z['rstat'],pred.family_token))
  outs.append(dict(risk=pred.keep_risk_logits.sigmoid().numpy(),altout=torch.stack(pred.alt[:4],-1).numpy(),fam=pred.family_logit.numpy(),reach=pred.reachable_logit.numpy(),shift=pred.shift_cm.numpy()))
 return nets,{k:np.stack([u[k] for u in outs]) for k in outs[0]}
def render(d,x,legacy,nets,shift):
 n=len(shift);g=np.zeros((n,24,4,21),'f');ok=np.zeros(g.shape[:-1],bool)
 lines=[];aliases=np.zeros((n,24,4),np.uint8)
 for j,(data,old,_) in enumerate(legacy):
  one={}
  for k,ll in data.items():
   tpl=ll[0][0];cen=tpl.center+float(shift[j,k])
   test=ph._single(d['smooth'][j],old,cen,tpl.width,tpl.height,float(d['amp']))
   available=ll.copy()
   if test is not None:
    y,det=test;dup=next((i for i,v in enumerate(ll) if v[2]==y.tobytes()),None)
    if dup is None:
     available.append((replace(tpl,center=cen,source='reg'),geometry(tpl.center,cen,det,tpl.width,tpl.height,d['smooth'][j],d['bases'][j]),None))
    else:aliases[j,k,dup]=1
   one[k]=[]
   for a,(line,geo,_) in enumerate(available):
    g[j,k,a]=geo;ok[j,k,a]=True;one[k].append(line)
  lines.append(one)
 rd={'renders':torch.from_numpy(g),'render_valid':torch.from_numpy(ok)}
 scores=[]
 for net,st,h in nets:
  v=normalize(rd,{'renders':'render_valid'},st)[0]
  scores.append(net.score_renders(h,v['renders'],rd['render_valid']).numpy())
 score=np.mean(scores,0,dtype='d')
 best=np.where(ok,score,-1e9).argmax(2)
 return lines,g,score,best,aliases,ok
@torch.no_grad()
def proposal(name,bundle,r,mode='main',extra=False,shared=None):
 d,x,res,legacy=bundle;t=fitgrp(name);n=len(res)
 if shared is None:
  nets,out=fscore(t,r,x)
  mean={k:v.mean(0,dtype='d') for k,v in out.items()}
  shift=np.clip(mean['shift'],x['shift_bounds'][:,:,0],x['shift_bounds'][:,:,1])
  parts=render(d,x,legacy,nets,shift)
  shared=(out,mean,shift,parts)
 out,mean,shift,parts=shared
 lines,g,score,best,aliases,ok=parts
 useq=mode=='quality' or (r==3 and mode!='noquality')
 ml=mean['altout'];u=ml[:,:,1]-1.5*ml[:,:,2]-.35*ml[:,:,3]
 if r==2:u-=.17*expit(ml[:,:,0])
 if r==3:u+=.14*np.maximum(-ml[:,:,3],0)-.10*expit(ml[:,:,0])
 sd={k:v.std(0) for k,v in out.items()}
 rows=[];ys=[];acts=[];pad=np.zeros((n,3,24),'f')
 for j,((_,old,options),byk) in enumerate(zip(legacy,lines)):
  winners=[replace(ll[best[j,k]],score=float(mean['fam'][j,k])) for k,ll in byk.items()]
  lookup={source_at(k):v for k,v in enumerate(u[j])}
  s=d['smooth'][j];b=d['bases'][j]
  menu=ph.build_menu(s,b,winners,float(d['amp']),lambda a:lookup[a.source],residual=res[j] if useq else None,pair=mode=='AB',allow_t1=mode!='T0')
  ys.append(menu.spectra)
  ta=menu.actions[1];idx=(*ph.EXPERTS,'Sprime').index(ta.alt.source) if ta else 0
  is1=bool(ta and ta.alt.pool=='T1')
  tvec=np.r_[u[j,idx],ml[j,idx],sd['altout'][j,idx],is1,x['alt'][j,idx,:9],x['alt'][j,idx,9:27],idx==8]
  add=[];families=np.full(3,-1);center=np.zeros(3);det=np.zeros(3);kind=np.full(3,'',dtype='U10')
  for a in range(3):
   act=menu.actions[a+2];k=act.lines[0].family if act else 0;z=best[j,k]
   if act:
    families[a]=k;center[a]=act.lines[0].center;det[a]=act.detected[0];kind[a]='AB' if len(act.lines)==2 else act.lines[0].source
    pad[j,a,k]=1
   add.append(np.r_[mean['fam'][j,k],sd['fam'][j,k],mean['reach'][j,k],sd['reach'][j,k],shift[j,k],sd['shift'][j,k],score[j,k,z],x['family'][j,k,[0,1,3,4,5,6,7,8,16,17,18,20,21]],g[j,k,z],kind[a]=='reg'])
  ctx=np.r_[mean['risk'][j],sd['risk'][j],x['context'][j,:7],x['context'][j,18:24]]
  rows.append(dict(context=ctx,alt=tvec,add=np.stack(add),valid=menu.valid,is_t1=is1,family=families,center=center,detected=det,kind=kind,tsource=idx if ta else -1,talias=int(x['alias'][j,idx]) if ta else 0,t1_count=int(x['is_t1'][j,:9 if useq else 8].sum()),t0_count=int((x['alt_valid'][j,:9 if useq else 8]&~x['is_t1'][j,:9 if useq else 8]).sum())))
 z={k:np.stack([v[k] for v in rows]) for k in rows[0]}
 for k in ['context','alt','add']:z[k]=z[k].astype('f')
 z.update(spec=np.array(ys),i=x['i'],c=x['c'],k_risk=mean['risk'][:,0],family_logit=mean['fam'],shift=shift,template_valid=x['family_valid'])
 if extra:z.update(render_score=score,render_valid=ok,reg_alias=aliases,render_pick=best,alt_score=u,alt_valid=x['alt_valid'],alt_T1=x['is_t1'],reach=mean['reach'],mu=x['mu'],height=x['height'],width=x['width'],source=d['source'],member=d['member'])
 return z,shared


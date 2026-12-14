"""Score deduplicated hard spectra only after both points are sealed."""
from roles import *
import render,pandas as pd,csv
from scipy.optimize import linear_sum_assignment
from physpec_bridge.geometry import segment_indices,peak_records
from collections import Counter
AX=base.RAMAN
def detections(h,u):return set(h.values()).union(u)
def extra(tr,old,new):
 added=new.copy()
 for l,r,_ in tr.sections:
  a=np.array(sorted(x for x in old if AX[l]<=x<=AX[r-1]))
  b=np.array(sorted(x for x in new if AX[l]<=x<=AX[r-1]))
  d=abs(a[:,None]-b[None,:]);ii,jj=linear_sum_assignment(np.where(d<=8,d,10000))
  added-=set(b[jj[d[ii,jj]<=8]])
 return added
def top(f,z,y,d):
 g=np.flatnonzero((d['fold']==f)&~d['gallery_query']);g=g[np.argsort(d['species'][g],kind='stable')]
 m=d['ym'][g].all(0);lib=d['y'][g][:,m].astype(float);lib/=np.linalg.norm(lib,axis=1)[:,None]
 q=y[:,m].astype(float);hits=(np.linalg.norm(q,axis=1)>0)&(d['species'][g[(q@lib.T).argmax(1)]]==z['species'])
 return np.where(d['gallery_query'][z['i']],hits.astype(float),np.nan)
def peaks(y,tr):
 out={}
 for l,r,t in tr.sections:
  idx,pr=segment_indices(y[l:r],1.e-10)
  out.update(zip(AX[idx+l].astype(int),pr['prominences']))
 return out
def nearest(values,x):return min(values,key=lambda k:(abs(k-x),k)) if len(values) else None
def writer(path):
 fp=path.open('w',encoding='utf-8',newline='');gen=None
 def push(rec):
  nonlocal gen
  if gen is None:
   gen=csv.DictWriter(fp,fieldnames=list(rec));gen.writeheader()
  gen.writerow(rec)
 return push,fp
def run():
 manifest=experts.cfg(K/'SEALS.json');assert len(manifest['files'])==8
 d=base.corpus();samples=[];undo=[];suppressed=[]
 emit,f1=writer(T/'peak_changes.csv');emit2,f2=writer(T/'peak_actions.csv')
 for p,pt in enumerate(['fp130','fp100']):
  for f in range(4):
   key=f'pub{f}_{p}';z=base.read(R/f'sealed/{key}.npz')
   N=len(z['i']);expertscores=[];hist=Counter();cache=[{} for _ in range(N)]
   def examine(j,y):
    code=np.asarray(y,float).tobytes()
    if code not in cache[j]:cache[j][code]=render.score(base.truth(int(z['i'][j])),y)
    return cache[j][code]
   for j,i in enumerate(z['i']):
    e=[examine(j,v)[1] for v in z['ys'][j]]
    u=set.union(*map(set,e));expertscores.append((e,u))
    if z['c'][j]:hist.update((i,t) for t in u)
   for b in ['near','strict']:
    for method in ['D','R1','R2','PhysRoute','Det','MLP','PSG','Swap0','Swap1','Swap2']:
     tag=method+'_'+b;new=method not in ['D','R1','R2','PhysRoute']
     y=z[tag+'_y'] if new else z['anchor'] if method=='PhysRoute' else z['ys'][:,['D','R1','R2'].index(method)]
     tops=top(f,z,y,d)
     for j,(i,c) in enumerate(zip(z['i'],z['c'])):
      meta=dict(point=pt,budget=b,model=method,sample_id=d['ids'][i],species=d['species'][i],condition=base.COND[c],fold=f,half=int(z['half'][j]))
      a=z['anchor'][j];tr=base.truth(int(i))
      (tp,fp,fn,rm),h,miss=examine(j,y[j]);(t0,p0,_,_),h0,miss0=examine(j,a)
      e,u=expertscores[j];assert set(h0)<=u
      old=detections(h0,miss0);newpeaks=detections(h,miss);added=extra(tr,old,newpeaks) if old!=newpeaks else set()
      gains=h.keys()-h0.keys();losses=h0.keys()-h.keys();shared=h.keys()&h0.keys();outside=h.keys()-u
      assert len(gains)-len(losses)==tp-t0
      impacted=(y[j]!=a).any()
      accepted=np.flatnonzero(z[tag+'_accepted'][j]) if new else []
      common_delta=sum(abs(h[t]-t)-abs(h0[t]-t) for t in shared)
      initial=z[tag+'_initial'][j] if tag+'_initial' in z else a
      if tag+'_sup' in z:
       for ix in np.flatnonzero(z['parts'][j].sum(-1)>0):
        after=examine(j,initial)
        suppressed.append(dict(**meta,old_id=ix,center=z['old'][j,ix,0],score=z[method+'_suppress'][j,ix],accepted=int(z[tag+'_sup'][j,ix]),reason=z[tag+'_sup_reason'][j,ix],removed_tp=len(h0.keys()-after[1].keys()),removed_fp=len(set(miss0)-set(after[2]))))
      sample=dict(**meta,hit_map=json.dumps(h),tp=int(tp),fp=int(fp),fn=int(fn),rmse=rm,zero=int(tp+fp==0),edits=len(accepted),changed=int(impacted),top1=tops[j],
                  gained=len(gains),lost=len(losses),keep=len(shared),outside=len(outside),d_tp=int(tp-t0),d_fp=int(fp-p0),added=len(added),added_hits=len(added&set(h.values())),common_error_delta=common_delta,total_error=sum(abs(h[t]-t) for t in h))
      samples.append(sample)
      if not new or method.startswith('Swap'):continue
      valid=z['valid'][j];mu=z[method+'_mu'][j];w=z['w'][j];area=z[method+'_area'][j];prob=z[method+'_score'][j];tau=z[tag+'_tau'][j]
      reason=z[tag+'_reason'][j];m0=z['mu'][j];live=np.flatnonzero(valid);family=z['families'][j]
      oldpk=peaks(a,tr);targets={int(AX[k]):(seg,k) for seg,(_,_,arr) in enumerate(tr.sections) for k in arr}
      def info(q):
       return dict(family=q,initial=float(m0[q]),mu=float(mu[q]),w=float(w[q]),area=float(area[q]),score=float(prob[q]),tau=tau,reason=reason[q],donor_count=int(family[q,2]),dispersion=family[q,-1],visibility=family[q,9]) if q is not None else dict.fromkeys('family initial mu w area score tau reason donor_count dispersion visibility'.split())
      attributed={}
      for t in outside:
       loc=h[t];kind='joint';who=None;prev=nearest(old,loc);weak=nearest(oldpk,t)
       for q in accepted:
        if abs(mu[q]-loc)>3*w[q]+8:continue
        keep=[k for k in accepted if k!=q]
        red=initial.astype(float)+render.components(mu[keep],w[keep],area[keep]).sum(0)
        _,r,un=render.score(tr,red);pk=detections(r,un)
        gone=t not in r;absent=not any(abs(x-loc)<=8 for x in pk)
        label='joint'
        if gone:
         if loc in added and absent:
          label='weak' if weak is not None and abs(weak-t)<=8 and oldpk[weak]<.10 else 'direct'
         elif prev is not None and abs(prev-t)>8 and abs(prev-loc)<=8:label='shift'
         elif len(pk)==len(newpeaks) and len(h)==len(r):label='reassigned'
        undo.append(dict(**meta,ref=t,family=q,detected=loc,without_match=r.get(t),gone=gone,absent=absent,category=label))
        if who is None or (kind=='joint' and label!='joint'):kind,who=label,q
       attributed[t]=(kind,who)
      ea=np.array(sorted(added))
      sources={}
      for v in ea:
       pool=[q for q in accepted if abs(mu[q]-v)<=3*w[q]]
       if pool:
        q=max(pool,key=lambda q:render.components(mu[q],w[q],area[q])[int((v-180)//2)])
        sources.setdefault(q,[]).append(v)
      for q in live:
       touched=sources.get(q,[])
       src=np.flatnonzero(z['member_ok'][j,q])
       donors=';'.join(d['ids'][z['donor'][j,src]].tolist())
       emit2(dict(**meta,**info(q),accepted=int(q in accepted),donors=donors,local_added=int((src>=z['g_count'][j]).sum()),
                 width_source='family' if z['members'][j,q,src,12].any() else 'fit_band',
                 detected=';'.join(str(int(v)) for v in touched),independent=int(bool(touched)),
                 ref=next((t for t in h if h[t] in touched),None),blind=int(family[q,9]==0)))
      for t,(seg,k) in targets.items():
       l,r,_=tr.sections[seg];ids=[q for q in live if abs(m0[q]-t)<=20 and AX[l]<=m0[q]<=AX[r-1]]
       kind,who=attributed.get(t,('',None))
       q=who if who is not None else min(ids,key=lambda q:(q not in accepted,abs(mu[q]-t),-prob[q]),default=None)
       near=nearest([v for v in oldpk if AX[l]<=v<=AX[r-1]],t)
       miss_reason=''
       if t not in h:
        if not ids:miss_reason='no_edge'
        elif any(x in accepted for x in ids):
         miss_reason='generated_unmatched' if any(abs(v-t)<=8 for v in newpeaks) else 'generated_not_detected'
        elif any(reason[x]=='protect' for x in ids):miss_reason='veto'
        elif any(reason[x]=='merged' for x in ids):miss_reason='merged'
        else:miss_reason='reachable_not_generated'
       emit(dict(**meta,ref=t,segment=seg,index=k,anchor_pos=h0.get(t),pred_pos=h.get(t),
        D=int(t in e[0]),R1=int(t in e[1]),R2=int(t in e[2]),history=hist[i,t],
        gained=int(t in gains),lost=int(t in losses),keep=int(t in shared),outside=int(t in outside),
        category=kind,miss_reason=miss_reason,old_local=near,old_prom=oldpk.get(near),
        d_tp=int(tp-t0),d_fp=int(fp-p0),error=abs(h[t]-t) if t in h else None,
        **info(q)))
   print(pt,f,'scored',flush=True)
 f1.close();f2.close()
 if suppressed:pd.DataFrame(suppressed).to_csv(T/'suppression.csv',index=False)
 pd.DataFrame(samples).to_csv(T/'samples.csv',index=False)
 pd.DataFrame(undo,columns='point budget model sample_id species condition fold half ref family detected without_match gone absent category'.split()).to_csv(T/'withdrawals.csv',index=False)
if __name__=='__main__':run()

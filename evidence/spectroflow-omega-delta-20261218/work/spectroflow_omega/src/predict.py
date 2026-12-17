"""Post-lock inference. No scoring imports, targets or parameter updates."""
from decision import *
from omega_menu import ingredients,proposal,ph
def consensus(d):
 from scipy.signal import find_peaks
 vals=[]
 for b,s,w in zip(d['bases'],d['smooth'],d['W']):
  ix=np.setdiff1d(ph.peak_indices(w),ph.peak_indices(s))
  if not len(ix):vals.append(-1.);continue
  terms=[]
  for y in b[[6,7,4]]:
   jj,h=find_peaks(y,prominence=0.);v=h['prominences']
   terms.append(np.max(np.where((abs(ix[:,None]-jj)<=4)&(v<.1),v,0.),axis=1,initial=0.))
  vals.append(max(np.mean(terms,0)))
 return np.array(vals)
def destination(name):
 t=fitgrp(name);q=int(name.split('_')[1][1])
 if '_j' in name:return P/'jitter'/f'f{q}_{name[-1]}.npz'
 return P/('external' if q==4 else 'stress' if name.endswith('_stress') else 'core')/f'f{q}.npz'
def predict(name):
 assert (L/'GENERATOR.json').exists()
 dest=destination(name)
 if dest.is_file():return
 assert not (L/'SEALED.json').exists()
 t=fitgrp(name);q=int(name.split('_')[1][1]);lock=load(L/f'f{q}.json')
 assert lock['scope']==t
 assert name in (role(t,q,'strict'),role(t,q,'stress'),role(t,q)) or name.startswith(role(t,q,'strict')+'_j')
 g=lock['main']['group'];bias=lock['main']['bias']
 start=time.perf_counter();bundle=ingredients(name);d=bundle[0]
 z,shared=proposal(name,bundle,int(g),extra=True)
 raw=logits(t,g,z)
 out=hard(name,raw,z,bias)
 elapsed=time.perf_counter()-start
 out.update(elapsed=elapsed,axis=ph.AXIS,prebias=raw,slot_valid=z['valid'],slots=z['spec'],tsource=z['tsource'],talias=z['talias'],slot_family=z['family'],slot_center=z['center'],slot_detected=z['detected'],slot_kind=z['kind'],valid=z['template_valid'],S=d['smooth'])
 for k in 'source member family_logit shift mu height width render_pick render_score render_valid reg_alias reach alt_score alt_valid alt_T1 is_t1'.split():out[k]=z[k]
 if '_j' not in name:
  from omega_repair import repair,joint
  out.update(W=d['W'],D=d['bases'][:,6],R1=d['bases'][:,7],R2=d['bases'][:,4],Repair=repair(name))
  simple=logits(t,g,z,'Simple')
  out.update(Simple=hard(name,simple,z,lock['Simple']['bias'])['y'],simple_logits=simple)
  r1=z if g=='1' else proposal(name,bundle,1)[0]
  out.update(r1_logit=r1['family_logit'],r1_valid=r1['template_valid'])
 if dest.parent.name=='core':
  out.update(direct=hard(name,raw,z,'direct')['y'],Joint=joint(name))
  out['Wbudget']=np.where((consensus(d)>=lock['controls']['cut'])[:,None],d['W'],d['smooth'])
  for j,s in enumerate(SEEDS):out['seed'+str(s)]=hard(name,raw[j:j+1],z,bias)['y']
  for mode in ['T0','AB']:
   other,_=proposal(name,bundle,int(g),mode,shared=shared)
   out[mode]=hard(name,logits(t,g,other),other,bias)['y']
   out[mode+'_valid']=other['valid'];out[mode+'_slots']=other['spec']
  for key,group in [('NoConsistency','0'),('Qres','q')]:
   other,_=proposal(name,bundle,0 if group=='0' else 1,'main' if group=='0' else 'quality',shared=shared if group=='q' and g=='1' else None)
   diff=hard(name,logits(t,group,other),other,lock[group]['bias'])
   out[key]=diff['y'];out[key+'_action']=diff['action'];out[key+'_source']=other['tsource']
  own=lock['SimpleOwn'];key=own['group'];other=z if key==g else proposal(name,bundle,int(key))[0]
  out['SimpleOwn']=hard(name,logits(t,key,other,'Simple'),other,own['bias'])['y']
 save(dest,**out)
 print(name,'wall',round(time.perf_counter()-start,1),'Omega forward',round(elapsed,1),'actions',np.bincount(out['action'],minlength=5),flush=True)
if __name__=='__main__':
 local_process(predict,sys.argv[1:],3)


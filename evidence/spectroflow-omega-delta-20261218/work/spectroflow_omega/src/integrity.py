"""Check a training panel at the physical, differentiable and release boundaries."""
from om import *
from omega_kit import physics as ph
from omega_kit.shift_targets import shift_targets
from supervise import reference
def test():
 from decision import choose,logits
 from calibrate import loadblock
 from htrain import getpanel
 from omega_kit.budget_dp import hard_select
 import torch
 name='t0_q1';d=diskdata(name);x=read(cache('F',name));y=read(cache('F_labels',name))
 ref=reference(d['i'][:7]);num=0
 for j in range(7):
  v=d['valid'][j,0];s=d['smooth'][j];cap=float(d['amp'])
  lines=[l for l in ph.legacy_lines(s,d['bases'][j],x['mu'][j],x['width'][j],v,cap) if l.source=='template']
  result=shift_targets(s,lines,cap,ref[d['i'][j]])
  for k in ('reachable','reach_known','shift_target','shift_known'):
   np.testing.assert_allclose(y[k][j,[l.family for l in lines]],getattr(result,k),atol=1e-6)
  num+=len(lines)
 z=loadblock('t01_q2','1');raw=logits('01','1',z);a,_=choose(raw,z,'direct')
 h=hard_select(dict(zip(SEEDS,torch.tensor(raw))),torch.tensor(z['valid']))
 np.testing.assert_array_equal(h.numpy(),a)
 panel=getpanel(z,'cpu')
 hard=panel.hard_score(h)
 tied=np.zeros((1,5));ok=np.ones((1,5),bool);ko=ok.copy();ko[:,1:]=False
 for valid in (ok,ko):assert choose(tied[None],dict(valid=valid,is_t1=np.array([False])),'direct')[0][0]==0
 zz=np.zeros(625,'f')
 blank=ph.build_menu(zz,np.tile(zz,(8,1)),[],.2,lambda _:0)
 assert blank.valid.sum()==1 and not blank.valid[1:].any()
 assert np.all(~x['local_valid'][x['mu']<374])
 assert y['shift_known'].any() and x['is_t1'].any() and len(set(a))>=2
 write(O/'evidence/pilot.json',dict(panel=name,checked_template_count=num,cross_check='official shift_targets vs combined-label implementation, official hard_select vs NumPy, blank and tie retain zero-spectrum K',t1=int(x['is_t1'].sum()),masked=int((~d['m']).any(1).sum()),no_local=int((~x['local_valid']&x['family_valid']).sum()),slot_histogram=np.bincount(a,minlength=5).tolist(),hard_rates=hard.rates.tolist()))
 print('pilot verified',num)
if __name__=='__main__':test()


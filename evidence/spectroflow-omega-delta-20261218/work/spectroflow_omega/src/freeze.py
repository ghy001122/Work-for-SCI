"""Create immutable protocol records before official generation and before scoring."""
from om import *
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def authorize():
 p=L/'GENERATOR.json'
 if p.exists():return
 for f in range(5):
  a=load(L/f'f{f}.json');assert len(a['grid'])==48 and a['names']==train(fold(f))
  assert len(a['main']['conditions'])==5
 for n in range(1,5):
  for t in scopes(n):
   for stage in (['F','H'] if n>1 else ['F']):
    assert load(W/(stage+t)/'DONE.json')['names']==train(t)
 assert (L/'g3_uq/complete.json').exists()
 write(p,dict(locked=now(),seeds=SEEDS,three_rounds='1 reference, 2 evidence and higher capacity, 3 bidirectional T and quality residual. H0 and Hq controls only.',readout='lexicographic positive excess, summed relative excess, negative OOF composite, negative degraded TP, declared order',rounds={'1':[32,.001,10,16,.001,1,.05],'2':[48,.0025,5,32,.004,.6,.022],'3':[48,.0035,18,24,.007,.38,.009]},order='F width, F lr, graph shrinkage, H width, H lr, DP temperature, dual lr',architecture='K, one T0/T1 winner and three distinct single-atom edits. Independent experts and signed graph. tied argmax returns K.',controls='Same-menu Simple with its own selected bias. T0, AB fixed-menu interventions under main H. Quality and no consistency controls own OOF H and offsets. Wbudget uses consensus of subthreshold support within 8. Seed arms condition on common ensemble proposals.',timing='CPU wall times, excluding comparisons. Replayed frozen upstream separately.',scope='protocol/scope.csv',calibration='locks/g3_uq/complete.json',selected=[load(L/f'f{f}.json')['main'] for f in range(5)]))
def seal():
 assert (L/'GENERATOR.json').exists() and (L/'voi/priorities.json').exists()
 records=[]
 for name in [*(f'core/f{f}' for f in range(4)),*(f'stress/f{f}' for f in range(4)),*(f'jitter/f{f}_{j}' for f in range(4) for j in range(3)),'external/f4']:
  z=read(P/(name+'.npz'),'y name action logits i c')
  n=len(z['i']);assert z['y'].shape==(n,625) and np.isfinite(z['y']).all() and len(set(zip(z['i'],z['c'])))>0
  assert n==(394 if 'external' in name else 560 if 'stress' in name else 200)
  records.append(dict(name=name,n=n,role=str(z['name']),slots=np.bincount(z['action'],minlength=5).tolist()))
 if not (L/'SEALED.json').exists():write(L/'SEALED.json',dict(utc=now(),scope=records,voi='locks/voi/priorities.json',freeze='locks/GENERATOR.json',note='All predictions and rankings fixed. This is retrospective evaluation.'))
if __name__=='__main__':(authorize if sys.argv[1]=='generator' else seal)()


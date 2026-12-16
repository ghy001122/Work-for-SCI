"""Read-only reconstruction from fitted checkpoints. No fit or selection calls."""
import sys,os,time,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import torch
from driver import data,scope,S
from decide import decide
import numpy as np
import stagea,stageb
def check(f,device='cpu',stress=False):
 name=scope(set(range(4))-{f},f)+('_stress' if stress else '')
 lock=json.loads((S/'locks'/f'f{f}.json').read_text())
 with np.load(S/'sealed'/('external.npz' if f==4 else f'stress{f}.npz' if stress else f'f{f}.npz')) as z:
  val={k:z[k] for k in ['i','c','y','StageA','act','prob','final_act','MLP','generated']}
 result={}
 for tag,a in [('StageA',lock),('MLP',lock['mlp'])]:
  d=data([name],a['move'],False,True)
  assert np.array_equal(val['i'],d['i'])
  outs=[stagea.predict(S/'models'/f'refit{f}'/f"{a['tag']}_{seed}.pt",d,device) for seed in (2026,2027,2028)]
  prob=np.mean([v['prob'] for v in outs],axis=0,dtype=float)
  acts=decide(prob,a);spectra=stageb._original(d,acts)
  result[tag+'_max_abs_error']=float(abs(val[tag]-spectra).max())
  if tag=='StageA':
   result.update(probability_error=float(abs(val['prob']-prob).max()),action_disagreements=int((val['act']!=acts).sum()))
   b=stageb.predict(f,name,a['move'],prob,acts,device)
   result.update(release_action_disagreements=int((val['final_act']!=b['action']).sum()),edited_disagreement=int((val['generated']!=b['generated']).sum()),released_max_error=float(abs(b['y']-val['y']).max()),n=len(acts))
  stagea.clear_cache()
 print(name,result,flush=True)
 return result
if __name__=='__main__':
 start=time.perf_counter()
 records={f:check(f) for f in (map(int,sys.argv[1:]) if sys.argv[1:] else range(5))}
 if not sys.argv[1:]:records.update({f'stress{f}':check(f,stress=True) for f in range(4)})
 exact=all(not any(v[k] for k in ['action_disagreements','release_action_disagreements','edited_disagreement']) and max(v['probability_error'],v['StageA_max_abs_error'],v['MLP_max_abs_error'],v['released_max_error'])<1.e-5 for v in records.values())
 report=dict(device='cpu',torch=str(torch.__version__),elapsed=time.perf_counter()-start,source='scoped predictive inputs + fitted weights + locks',predictions_reproduced=exact,folds=records)
 print('CPU replay', exact, 'rows', sum(r['n'] for r in records.values()))
 if not exact:sys.exit(2)

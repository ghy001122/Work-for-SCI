"""Run from any working directory. Does not fit networks or change any frozen prediction."""
import sys,subprocess,os,time,json,csv,math
from pathlib import Path
O=Path(__file__).resolve().parents[1]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
def values():
 with (O/'tables/endpoints.csv').open(encoding='utf-8-sig') as f:
  return {r['metric']:float(r['value']) for r in csv.DictReader(f)}
def main():
 assert (O/'locks/SEALED.json').is_file()
 before=values()
 assert len(before)==46
 cmds=['omega_validation.py','omega_g24_check.py','omega_transfer.py','omega_core.py score',
       'omega_g3.py score','omega_g3_replay.py','omega_g3_bank.py '+('score' if '--bank-from-scratch' in sys.argv else 'replay'),
       'omega_voi.py score','omega_voi.py replay','records.py','fig1.py','endpoints.py','legacy_map.py']
 extra=['replay_selection.py','bg_score.py']
 supplement='--supplement-only' in sys.argv
 if supplement and ('--scores-only' in sys.argv or '--bank-from-scratch' in sys.argv):
  raise ValueError('Use --supplement-only on its own.')
 cmds=extra if supplement else cmds+extra
 log=[];start=time.perf_counter()
 for cmd in cmds:
  t=time.perf_counter()
  print('Recomputing',cmd,flush=True)
  with (O/'logs'/'reproduction.log').open('ab') as f:
   code=subprocess.call([sys.executable,'-BuX','utf8','src/'+cmd.split()[0],*cmd.split()[1:]],cwd=O,stdout=f,stderr=subprocess.STDOUT)
  log.append(dict(command=cmd,exit=code,seconds=time.perf_counter()-t))
  if code:raise RuntimeError(f'{cmd} failed. See logs/reproduction.log')
 after=values()
 assert set(before)==set(after)
 differences={k:after[k]-v for k,v in before.items()}
 err=max(map(abs,differences.values()));assert err<1.e-12
 if supplement:
  assert not err
  subprocess.run([sys.executable,'-B','-X','utf8',str(O/'src/paper.py'),'check'],cwd=O,check=True)
  info=dict(scope='Supplemental replay only. Original primary endpoints unchanged, not regenerated.',
            seconds=time.perf_counter()-start,commands=log,primary_max_change=err,
            selection=json.loads((O/'evidence/selection_check.json').read_text(encoding='utf-8')),
            gaussian=json.loads((O/'evidence/bg_replay.json').read_text(encoding='utf-8')),
            paper=json.loads((O/'evidence/numeric_check.json').read_text(encoding='utf-8')))
  (O/'evidence/supplement_reproduction.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
  print('Supplementary replay complete, primary endpoints unchanged')
  return
 info=dict(rebuilt=True,from_locked_spectra=True,seconds=time.perf_counter()-start,commands=log,
    metrics=len(after),max_unrounded_error=err,exact=sum(x==0. for x in differences.values()),unrounded_differences=differences,
    numeric_goal_check=json.loads((O/'evidence/checker.json').read_text()))
 (O/'evidence/reproduction.json').write_text(json.dumps(info,indent=2))
 if '--scores-only' not in sys.argv:
  subprocess.run([sys.executable,'-B','-X','utf8',str(O/'src/paper.py'),'check'],cwd=O,check=True)
 print('Reconstruction complete',len(after),err,'Numerical goal',info['numeric_goal_check'])
if __name__=='__main__':main()


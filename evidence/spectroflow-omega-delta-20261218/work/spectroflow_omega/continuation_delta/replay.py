"""Offline, read-only with respect to both locked studies. Rebuild anonymous supplementary results."""
from pathlib import Path
import sys,subprocess,os,time,json,re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
D=R.parents[1]/'spectroflow_delta'
O=R.parent
def immutable():
 return {str(p.relative_to(O.parent)):p.read_bytes() for p in
      [root/file for root in (D,O) for file in ('locks/GENERATOR.json','locks/SEALED.json','scores/goal_report.csv')]+
      [D/'independent/UNBLIND_EVENT.json',D/'independent/SEAL.json']}
def run(file):
 cmd=[sys.executable,'-B','-X','utf8','-u',str(R/file)]
 p=subprocess.run(cmd,cwd=O.parents[1],encoding='utf8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
  env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL'))
 if p.returncode:
  raise RuntimeError(file+'\n'+p.stdout[-2400:])
 print('verified',file,flush=True)
 return file
if __name__=='__main__':
 t=time.perf_counter();guard=immutable()
 assert all(guard.values())
 stages=['inside.py','ranks.py','gallery_limits.py','diagnostics.py','gallery_check/verify.py','readout.py',
         'capacity/capacity.py','transfer/bounds.py','voi/oracle.py']
 with ThreadPoolExecutor(3) as ex:complete=list(ex.map(run,stages))
 for file in ['transfer/rarity.py','figure.py','report.py']:complete.append(run(file))
 assert immutable()==guard
 summary=dict(utc=datetime.now(timezone.utc).isoformat(),seconds=round(time.perf_counter()-t,2),verified=complete,
  unchanged=list(guard),supplement_replay='PASS',training_runs=0,new_unblind_events=0,new_sealed_predictions=0,
  performance_check='Existing adjudication retained. No score or policy changes.')
 (R/'replay.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 for file in ['README.md','SUPPLEMENT.md']:
  for dest in re.findall(r'\]\(([^)]+)\)',(R/file).read_text(encoding='utf8')):
   assert (R/dest.split('#')[0]).is_file(),dest
 print('Supplement reproduced. Locked records unchanged.')

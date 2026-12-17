"""Local, post-event replay. Never train, change selections, create events or read raw ZIPs."""
from pathlib import Path
import os,sys,subprocess,argparse,json
D=Path(__file__).resolve().parents[1]
def run(s):
 print('REPLAY',s,flush=True)
 p,*args=s.split()
 subprocess.run([sys.executable,'-B','-X','utf8','-u',str(D/(p+'.py')),*args],check=True,cwd=D.parents[1])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--from-spectra',action='store_true');a=p.parse_args()
 assert (D/'locks/SEALED.json').is_file() and (D/'independent/UNBLIND_EVENT.json').is_file()
 event=(D/'independent/UNBLIND_EVENT.json').read_bytes()
 assert json.loads(event)['sequence']==1 and (D/'independent/RESULT.json').is_file()
 if a.from_spectra:
  for s in ['src/eval_delta','src/eval_exchange','src/uq_delta score','src/triage_score','src/probe']:run(s)
 else:
  for s in ['src/eval_replay','src/triage_check']:run(s)
 for s in ['src/eval_identities','src/provenance','independent/paired replay','independent/verify','src/combine','src/check_selection','src/receipt','src/report']:run(s)
 assert event==(D/'independent/UNBLIND_EVENT.json').read_bytes()
 print('Reconstruction passed. See evidence/checker.json for the separate performance test.')

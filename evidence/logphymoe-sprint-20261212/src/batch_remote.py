"""Run the fixed list of CUDA stages and collect their recorded outputs."""
import argparse,time,subprocess,sys,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
RUN=BASE.parent
def command(args,tries=1):
    for n in range(tries):
        result=subprocess.run([sys.executable,'-B',str(BASE/'remote_job.py'),*args],capture_output=True,text=True,encoding='utf8',errors='replace')
        if result.returncode==0:return result.stdout.strip()
        if n+1==tries:raise RuntimeError(result.stdout+'\n'+result.stderr)
        time.sleep(4*(n+1))
def main():
    p=argparse.ArgumentParser();p.add_argument('job',choices=('fit','confirm','predict','full','stress','external','bench'));p.add_argument('--seed',type=int,default=2026);p.add_argument('--fold',nargs='+',type=int,default=[0,1,2,3]);p.add_argument('--tag',default='');a=p.parse_args()
    print(command(['code'],3),flush=True)
    for f in a.fold:
        tail=[a.job,str(a.seed),str(f),'--tag',a.tag]
        job=f'{a.job}_s{a.seed}_f{f}'+('_'+a.tag if a.tag else '')
        if (RUN/'tables'/f'{job}.json').is_file() and (RUN/'logs'/f'{job}.exit').is_file():continue
        print(command(['data',*tail],3),job,flush=True)
        print(command(['start',*tail],3),flush=True)
        while True:
            state=command(['status',*tail],4);print(job,state,flush=True)
            if state.startswith('SUCCESS'):break
            if not state.startswith('PENDING'):raise RuntimeError('GPU job failed: '+state)
            time.sleep(10)
        print(command(['fetch',*tail],3),job,'collected',flush=True)
if __name__=='__main__':main()

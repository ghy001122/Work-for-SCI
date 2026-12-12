"""Dispatch this study's allowlisted CUDA jobs on the confirmed AutoDL instance."""
import argparse,os,shlex,subprocess,sys,tarfile,time,uuid
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]; ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from scripts.autodl_v2 import remote,copy,HOST
TARGET='/root/autodl-tmp/Work_for_SCI/runs/LogPhyMoE-Sprint'
PY='/root/miniconda3/bin/python'
def remote_here(command):
    return remote('mkdir -p '+TARGET+'; cd '+TARGET+'; '+command,capture=True).stdout
def upload(files):
    token=uuid.uuid4().hex[:12]
    local=RUN/'cache'/('transfer_'+token+'.tar.gz')
    try:
        with tarfile.open(local,'w:gz',compresslevel=3) as tar:
            for path in files:
                path=path.resolve()
                if RUN.resolve() not in path.parents or not path.is_file():raise ValueError(path)
                tar.add(path,arcname=path.relative_to(RUN).as_posix(),recursive=False)
        remote_here('mkdir -p incoming logs checkpoints cache configs tables')
        dest=f'{TARGET}/incoming/{token}.tgz'
        copy(local,HOST+':'+dest)
        print(remote_here(f'tar -xzf incoming/{token}.tgz; echo uploaded_{token}'))
    finally:
        if local.is_file():local.unlink()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['environment','code','data','start','status','fetch'])
    p.add_argument('job',nargs='?',default='fit');p.add_argument('seed',type=int,nargs='?',default=2026)
    p.add_argument('fold',type=int,nargs='?',default=0);p.add_argument('--tag',default='')
    a=p.parse_args();seed=a.seed;fold=a.fold
    if a.job not in ('fit','confirm','predict','lite','full','stress','external','bench'):raise ValueError(a.job)
    if not a.tag.replace('_','').isalnum() and a.tag!='':raise ValueError(a.tag)
    job=f'{a.job}_s{seed}_f{fold}'+('_'+a.tag if a.tag else '')
    if a.action=='environment':
        print(remote_here("hostname; nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader; "+PY+" -c "+shlex.quote("import torch; print(torch.__version__,torch.cuda.is_available());print(float(torch.ones(1,device='cuda').sum()))")))
    elif a.action=='code':
        files=[RUN/'src'/x for x in ('network.py','fit.py')]+[RUN/'configs/design.json']
        if (RUN/'src/apply_locked.py').exists():
            files += [RUN/'src/apply_locked.py',RUN/'src/physics.py']+list((RUN/'src/original').rglob('*.py'))
        if (RUN/'src/bench_arms.py').is_file():files.append(RUN/'src/bench_arms.py')
        upload(files)
    elif a.action=='data':
        if a.job=='bench':
            print(remote_here(f'test -s cache/stress_s{seed}_f{fold}_library.npz && test -s cache/stress_s{seed}_f{fold}.npz && echo registered_stress_inputs_available'))
            return
        files=[RUN/'cache'/f'{job}.npz']
        if a.job in ('fit','full','confirm','lite'):files.append(RUN/'cache/internal_corpus.npz')
        for suffix in ('_corpus.npz','_schedule.json','_library.npz'):
            extra=RUN/'cache'/f'{job}{suffix}'
            if extra.is_file():files.append(extra)
        upload(files)
    elif a.action=='start':
        cmd=[PY,'-u','src/fit.py',a.job,str(seed),str(fold),'--tag',a.tag]
        command=' '.join(map(shlex.quote,cmd))
        # Per-job flock prevents a reconnect from duplicating a live or finished job.
        env='export PYTHONPATH=/root/autodl-tmp/Work_for_SCI/.envs/s0-v32-py38; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; ' if a.job in ('stress','external','bench') else ''
        runner=f'test ! -f logs/{job}.ok || exit 0; if test -e logs/{job}.exit; then mv logs/{job}.exit logs/{job}.previous_exit; fi; {env}{command}; rc=$?; echo "$rc" >logs/{job}.exit; if test "$rc" -eq 0; then touch logs/{job}.ok; fi; exit "$rc"'
        tail=f'nohup flock -n logs/{job}.lock bash -c {shlex.quote(runner)} >>logs/{job}.log 2>&1 </dev/null & echo $!'
        print(remote_here(tail))
    elif a.action=='status':
        print(remote_here(f'if test -e logs/{job}.ok; then echo SUCCESS; elif test -e logs/{job}.exit; then cat logs/{job}.exit; else echo PENDING; fi; tail -6 logs/{job}.log 2>/dev/null || true'))
    elif a.action=='fetch':
        names=[f'logs/{job}.log',f'logs/{job}.exit',f'tables/{job}.json']
        print(remote_here(f'test -f logs/{job}.ok; echo finished'))
        other=remote_here(f'find checkpoints cache -maxdepth 1 -type f \\( -name "{job}*.pt" -o -name "{job}_output.npz" \\) ! -name "*_resume.pt"')
        names.extend(other.strip().splitlines() if other.strip() else [])
        if any(n.startswith('/') or '..' in Path(n).parts for n in names):raise ValueError(names)
        remote_here(f'tar -czf incoming/{job}_results.tgz '+ ' '.join(map(shlex.quote,names)))
        local=RUN/'cache'/f'{job}_results.tgz'
        copy(HOST+':'+TARGET+f'/incoming/{job}_results.tgz',local)
        with tarfile.open(local) as arc:
            for m in arc:
                if not m.isfile() or m.name not in names:raise ValueError(m.name)
                dest=(RUN/m.name).resolve();assert RUN.resolve() in dest.parents
                dest.parent.mkdir(parents=True,exist_ok=True)
                with arc.extractfile(m) as src,dest.open('wb') as out:
                    import shutil
                    shutil.copyfileobj(src,out)
if __name__=='__main__':main()

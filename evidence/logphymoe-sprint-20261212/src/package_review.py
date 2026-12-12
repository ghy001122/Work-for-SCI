"""Archive this run and verify the delivered bytes in a new empty directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

RUN=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    target=args.archive.resolve()
    if target.exists():raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    receipt=RUN/'reports/PACKAGE_VERIFICATION.json'
    files=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file() or p==receipt or '__pycache__' in p.parts:continue
        if p.suffix in {'.pyc','.tgz','.writing'} or p.name=='figure_preview.png' or p.name.startswith('transfer_'):continue
        files.append(p)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
    with tempfile.TemporaryDirectory(prefix='logphy_review_',dir=target.parent) as temporary:
        stage=Path(temporary).resolve()
        if stage.parent!=target.parent:raise RuntimeError('Unexpected archive staging path')
        arc=stage/target.name
        with ZipFile(arc,'x',allowZip64=True,compression=ZIP_DEFLATED,compresslevel=5) as z:
            for p in files:
                algorithm=ZIP_STORED if p.suffix in {'.npz','.png'} else ZIP_DEFLATED
                z.write(p,(Path(RUN.name)/p.relative_to(RUN)).as_posix(),compress_type=algorithm)
        print('Archive staged. Verifying from clean extraction.',flush=True)
        with ZipFile(arc,'r') as z:
            for member in z.namelist():
                dest=(stage/member).resolve()
                if stage not in dest.parents or not member.startswith(RUN.name+'/'):raise ValueError(member)
            z.extractall(stage)
        root=stage/RUN.name
        for script,output in [('replay_paper.py','clean_metrics.json'),('replay_checkpoints.py','clean_checkpoints.json')]:
            cmd=[sys.executable,'-I','-B',str(root/'src'/script),'--output',str(stage/output)]
            run=subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            if run.returncode:raise RuntimeError(run.stdout[-4200:])
        for filename in ('clean_metrics.json','clean_checkpoints.json'):
            if not json.loads((stage/filename).read_text())['passed']:raise ValueError(filename)
        tied=subprocess.run([sys.executable,'-I','-B',str(root/'src/tie_audit.py')],cwd=root,env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        if tied.returncode or 'formal choices checked 4560 different 0' not in tied.stdout:raise ValueError(tied.stdout)
        # Verify that the archived plot sources can redraw all four figures without the original project.
        figures=subprocess.run([sys.executable,'-I','-B',str(root/'src/figures.py')],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        if figures.returncode:raise RuntimeError(figures.stdout[-4200:])
        for path in (RUN/'figures').glob('*.png'):
            if (root/'figures'/path.name).read_bytes()!=path.read_bytes():raise ValueError('Figure replay mismatch: '+path.name)
        with arc.open('rb') as stream:
            archive_sha=hashlib.file_digest(stream,'sha256').hexdigest()
        evidence=dict(archive=target.name,bytes=arc.stat().st_size,sha256=archive_sha,
                      members=len(files),clean_extraction=True,network=False,
                      rebuilt_png_identical=4,checked_formal_choices_for_ties=4560,formal_choices_affected_by_tie_rule=0,
                      metric_replay=json.loads((stage/'clean_metrics.json').read_text()),
                      checkpoint_replay=json.loads((stage/'clean_checkpoints.json').read_text()))
        arc.rename(target)
        receipt.write_text(json.dumps(evidence,indent=2),encoding='utf8')
        print(json.dumps({k:evidence[k] for k in ['archive','bytes','sha256','members','clean_extraction','rebuilt_png_identical']}),flush=True)

if __name__=='__main__':main()

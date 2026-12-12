"""Run an indicated local CPU stage and retain console output."""
import os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
args=sys.argv[2:];name=sys.argv[1]
with (here.parent/'logs'/f'{name}.log').open('a',encoding='utf8') as f:
    status=subprocess.run([sys.executable,'-B','-u',str(here/args[0]),*args[1:]],stdout=f,stderr=subprocess.STDOUT,env=env)
sys.exit(status.returncode)

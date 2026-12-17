"""Produce print-ready rasters from the saved Delta chart source without touching either study."""
from pathlib import Path
import os,sys,shutil,json
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
R=Path(__file__).resolve().parent.parent
D=R.parents[1]/'spectroflow_delta'
sys.path.insert(0,str(D/'src'))
import eval_figures as ef
from PIL import Image
from datetime import datetime,timezone
ef.F=R/'receipts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')/'print'
ef.F.mkdir(exist_ok=False,parents=True)
read=ef.npz
def portable(path,keys):
 data=R/'score_inputs'
 if path.name=='inputs2026.npz':return read(data/'development.npz',keys)
 if path.name=='external_truth.npz':return read(data/'archive.npz',keys)
 if path.name=='t0123_q4.npz':
  assert keys=='ids i'
  return dict(ids=read(data/'archive.npz','order')['order'],i=read(D/'predictions/external/f4.npz','i')['i'])
 return read(path,keys)
ef.npz=portable
def export(fig,name):
 fig.savefig(ef.F/(name+'.png'),dpi=335)
 ef.plt.close(fig)
ef.export=export
ef.figures()
shutil.copyfile(D/'figures/Fig5_voi.png',ef.F/'Fig5_voi.png')
details={}
for chart in sorted(ef.F.glob('Fig[1-5]*.png')):
 with Image.open(chart) as im:
  assert min(im.info['dpi'])>=300
  details[chart.name]=dict(pixels=list(im.size),dpi=list(im.info['dpi']))
for path in ef.F.glob('*.csv'):
 assert path.read_bytes()==(D/'figures'/path.name).read_bytes(),path
assert len(details)==5
(ef.F/'print.json').write_text(json.dumps(details,indent=2),encoding='utf8')
print(ef.F,details)

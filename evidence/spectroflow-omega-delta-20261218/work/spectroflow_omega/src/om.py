"""Shared paths and constants. No labels."""
import os,sys,time,itertools,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
O=Path(__file__).resolve().parents[1]; S=O.parent/'spectroflow_final'; V=O.parent/'spectroflow_repair'
sys.path.extend([str(V/'src'),str(S/'src/frozen'),str(S/'src')])
from omega_upstream import paths,train,role,training_names
def read(p,fields=None):
 with np.load(p,allow_pickle=False) as d:return {k:d[k] for k in (fields.split() if isinstance(fields,str) else fields or d.files)}
def save(p,**d):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**d);tmp.replace(p)
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.temp');tmp.write_text(json.dumps(d,indent=1,allow_nan=False),encoding='utf8');tmp.replace(p)
def load(p):return json.loads(p.read_text(encoding='utf8'))
def cat(rows):return {k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
def scopes(n):return [''.join(t) for t in itertools.combinations('0123',n)]
def fold(f):return '0123'.replace(str(f),'')
def fitgrp(name):return name.split('_')[0][1:]
C=O/'cache';P=O/'predictions';W=O/'fits';T=O/'tables';L=O/'locks'
def cache(task,name):return C/task/(name+'.npz')
SEEDS=(2026,2027,2028)
FIELDS='ir ir_valid context family family_valid local_ir local_valid edge_weight edge_known edge_unknown shift_bounds alt alt_valid is_t1'.split()
def diskdata(name):
 d=read(paths(name)['shared'],'i c x m bases smooth context panel width amp source member W')
 d.update(read(paths(name)['a0'],'nu family valid'))
 return d
def meta():
 path=O.parents[1]/'runs/RPA-Former-Final/cache/inputs2026.npz'
 d=read(path,'species fold ids gallery_query')
 d['sp']=np.unique(d['species'],return_inverse=True)[1]
 return d
def local_process(worker,names,workers=5):
 import multiprocessing as mp
 if len(names)<2:
  for n in names:worker(n)
 else:
  with mp.Pool(min(workers,len(names))) as p:
   for _ in p.imap_unordered(worker,names,chunksize=1):pass


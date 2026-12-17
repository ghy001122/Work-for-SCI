"""Diagnostic only. Check batch shape against existing fold 0 observable inputs after inference."""
import measure as m
import numpy as np
from unittest.mock import patch
from datetime import datetime,timezone
def run():
 d=m.up.m1.obs()
 i=np.flatnonzero(d['fold']==0)[:8];c=np.zeros(len(i),int)
 x,y=d['x'][3,c,i].copy(),d['mask'][c,i].copy()
 lib=m.library(d);ref=m.up.reference(lib)
 with patch.object(m.up,'reference',lambda _:ref):
    u=m.up.custom(lib,0,x,y,i,c,proxy=True)
 sh,a0=m.a0_inputs(m.can,u)
 o=m.build_delta(sh,a0,u)
 conf=m.load(m.D/'locks/GENERATOR.json')['choices'][0]['Delta']
 def predict(z):
    menu=m.dm.menu(m.NAME,conf['recipe'],z)
    act,_=m.dm.hard(menu,[conf[k] for k in ('add','drop','swap')])
    return dict(action=act,score=menu['score'],y=menu['specs'][np.arange(len(act)),act],mu1=menu['cent'][:,1])
 def padded(z):return {k:(np.tile(v,(25,)+(1,)*(v.ndim-1)) if v.ndim and len(v)==8 else v) for k,v in z.items()}
 out=predict(o)
 pp=predict(padded(o))
 orig=m.di.sim
 def sim(x,m,b,bm):
    return orig(np.tile(x,(25,1)),np.tile(m,(25,1)),b,bm)[:8]
 with patch.object(m.di,'sim',sim):
    o2=m.build_delta(sh,a0,u)
 out2=predict(o2);pp2=predict(padded(o2))
 cache=m.read(m.D/'cache/obs'/(m.NAME+'.npz'))
 archive=m.read(m.D/'predictions/core/f0.npz','action score y mu1')
 ss=predict({k:v[:8] if v.ndim else v for k,v in cache.items()})
 records=[]
 for lbl,z in [('eight',o),('archive_similarity',o2)]:
    for k,v in z.items():
        if not v.ndim:continue
        a=cache[k][:8].astype(float);b=v.astype(float);err=abs(a-b)
        records.append(dict(role='observable_input',case=lbl,field=k,elements=err.size,differences=int(np.sum(err!=0)),max_abs=float(err.max())))
        if lbl=='archive_similarity':assert err.max()==0
 for lbl,z in [('natural',out),('netpad',pp),('simpad',out2),('both',pp2),('saved_obs',ss)]:
    for k,v in z.items():
        a=archive[k][:8].astype(float);b=v[:8].astype(float);err=abs(a-b)
        records.append(dict(role='forward',case=lbl,field=k,elements=err.size,differences=int(np.sum(err!=0)),max_abs=float(err.max())))
        if lbl in ('simpad','both','saved_obs') or k=='action':assert err.max()==0
        if k=='y':print(lbl,k,np.sum(err!=0),err.max())
 path=m.R/'batch_check.csv'
 if path.is_file():path=m.R/('batch_check_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.csv')
 m.save(path,records)
 print(path)
if __name__=='__main__':run()

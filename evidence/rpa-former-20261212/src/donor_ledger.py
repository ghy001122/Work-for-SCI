"""Write ranked donor amplitudes and their seven contributions on the registered formal inputs."""
import csv
import numpy as np
from base import *
from front import getlib
def run(f):
    d=corpus();rows=[]
    for fold in range(4):
        l=getlib(fold,"outer");l.fit_all()
        for arm in ("R0","neutral","R0a","R1","R2"):
            for c,cond in enumerate(COND):
                for i in l.scope["query"]:
                    p=l.query(3,c,i,arm)
                    for rank,(j,raw,amp,z,b) in enumerate(zip(p["j"],p["raw"],p["amp"],p["z"],p["terms"]),1):
                        r=dict(fold=fold,arm=arm,condition=cond,sample_id=d["ids"][i],rank=rank,donor=d["ids"][j],donor_species=d["species"][j],raw_log_amp=raw,amplitude=amp,floor=raw<=np.log(.025),ceiling=raw>=np.log(2),sparse_density=p["sparse"],fallback=p["fallback"])
                        r.update({"z"+str(k+1):v for k,v in enumerate(z)});r.update({"term"+str(k+1):v for k,v in enumerate(b)});rows.append(r)
    with (T/"ranked_donor_amplitudes.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print("ranked donors",len(rows),flush=True)

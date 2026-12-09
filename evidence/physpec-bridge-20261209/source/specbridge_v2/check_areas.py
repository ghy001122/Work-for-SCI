"""Verify the equal-total-area comparison on each saved release without touching model weights."""
import argparse
from pathlib import Path
import numpy as np
from .scoring import write_table

def check(base):
    for f in range(4):
        dest=base/f"fold{f}";results=[]
        for pt in ("fp130","fp100","raw050"):
            def load(condition):
                with np.load(dest/pt/(condition+".npz"),allow_pickle=False) as z:
                    return z["sample_id"],z["pred"].astype(float)
            ids,gains=load("gain_only");ids_flat,flat=load("equal_area")
            assert np.array_equal(ids,ids_flat)
            delta=2*abs((gains-flat).sum(1));tolerance=2e-5+4e-6*abs(gains).sum(1)
            if np.any(delta>tolerance):raise ValueError(f"Unequal total retained area {f} {pt}, maximum {delta.max()}")
            results.extend(dict(sample_id=s,point=pt,abs_area_difference=e) for s,e in zip(ids,delta))
        write_table(dest/"equal_area_checks.csv",results)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);check(p.parse_args().base)

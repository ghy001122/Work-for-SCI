"""Deterministic release wiring checks on measured development support; never trains."""
from pathlib import Path
import argparse
import numpy as np
from .release import Composer,OFF,scan_path,GRID
from .scoring import write_json


def run():
    x=np.zeros((1,3,625));x[0,0,75:78]=[.1,.5,.2];x[0,1,90:93]=[.25,.4,.25];x[0,2,110:113]=[.3,.7,.4]
    gains=np.array([[.8,1.3,.2]])
    b=np.zeros((1,2,625));b[0,0,91]=.5;b[0,1,111]=.7
    d=dict(sample_id=np.array(["sanity"]),original_parts=x,base=np.zeros((1,625)),gain=gains,donor_parts=x*gains[:,:,None],
           donor_prob=np.array([[.6,.7,.65]]),donor_valid=np.ones((1,3),bool),donor_cm=np.array([[332.,362.,402.]]),
           birth_parts=b,birth_cm=np.array([[362.,402.]]),birth_prob=np.array([[.99,.95]]),birth_valid=np.ones((1,2),bool))
    # Move the fixture into the default birth band while keeping all competing positions distinct.
    d["birth_cm"]+=100;d["donor_cm"]+=100
    cp=Composer(d)
    gain=cp.render(.5,OFF,"gain_only");flat=cp.render(.5,OFF,"equal_area")
    area=float(abs(gain.sum()-flat.sum())*2)
    assert area<1e-12 and np.max(abs(gain-flat))>.05
    no_pub,trace=cp.render(OFF,OFF,"equal_area",details=True)
    assert trace[0]["empty_retain_mask"] and np.array_equal(no_pub,x.sum(1))
    assert np.array_equal(no_pub,cp.render(OFF,OFF,"gain_only"))
    _,trace=cp.render(.5,.5,details=True)
    assert trace[0]["exchange"] and len(trace[0]["birth_indices"])==1 and len(trace[0]["donor_indices"])==2
    for td in GRID:
        for tb in GRID:
            pairs=list(scan_path(td,tb))
            assert pairs[0]==(OFF,OFF) and pairs[42]==(td,tb) and len(pairs)==64
    return dict(equal_area_total_difference=area,nonuniform_shape_peak_abs=float(np.max(abs(gain-flat))),empty_mask_reverts_both=True,
                exchange_max_one=True,all_484_threshold_pairs_pass_frozen_point=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    result=run();write_json(a.out,result);print(result)

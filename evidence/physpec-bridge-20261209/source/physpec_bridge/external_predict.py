"""Seal all ten registered predictions using only whitelisted external IR and metadata."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from specbridge_v2.data import Cohort, distance, amplitude
from specbridge_v2.scoring import write_json
from specbridge_v2.train import put_npz
from .asset import Assets,FastDonors
from .calibration import contexts
from .classic_deploy import predict_deploy
from .external import corrected
from .training import Predictor


def ir_only(path,registry,training):
    with np.load(path,allow_pickle=False) as z:
        allowed={"sample_id","species","ir","ir_mask","ir_axis","src_params_raw"}
        if set(z.files)-allowed:raise ValueError("IR-only inference input schema mismatch")
        if not {"sample_id","species","ir","ir_mask","ir_axis"}.issubset(z.files):raise ValueError("Missing IR inputs")
        ids,species,x,m=(z[k] for k in ("sample_id","species","ir","ir_mask"))
        if not np.array_equal(z["ir_axis"],training.ir_axis):raise ValueError("IR grid mismatch")
    if (x.shape!=(len(ids),1814) or x.shape!=m.shape or m.dtype!=bool or not m.any(1).all() or
            not np.isfinite(x[m]).all() or set(ids)&set(training.ids) or set(species)&set(training.species)):
        raise ValueError("External IR observations invalid or overlapping the training library")
    admitted=registry.loc[registry.tier.isin(["Tier-1","Tier-2"])]
    if len(set(ids))!=len(ids) or set(ids)!=set(admitted.specimen_id):
        raise ValueError("External inference roster differs from the admission ledger")
    return ids,np.where(m,x,0),m


def predict_action(dest,training,x,m,b,device):
    meta=json.loads((dest/"deploy.json").read_text())
    assets=Assets.load(training,dest/"library.npz")
    model=Predictor(dest/meta["checkpoint"],device)
    fi=[assets.external_input(v,obs,spec) for v,obs,spec in zip(x,m,b)]
    full,off={},{}
    for point,p in meta["release"].items():
        items=[f.build(p["g"],p["c_base"],reserve=meta["reserve"]) for f in fi]
        ranked=contexts(items,model(items),p["w_mse"])
        tau=np.inf if p["tau"]=="ALL_OFF" else p["tau"]
        full[point]=np.stack([a.item.render(a.choose(tau)) for a in ranked])
        off[point]=np.stack([item.base for item in items])
    return full,off


def predict_simple(dest,d,ids,x,m,b):
    meta=json.loads((dest/"deploy.json").read_text())
    query=copy.copy(d)
    query.distance=np.vstack((d.distance,[distance(v,k,d.ir,d.ir_mask) for v,k in zip(x,m)]))
    query.ids=np.concatenate((d.ids,ids))
    query.species=np.concatenate((d.species,np.repeat("__external__",len(ids))))
    query.ir=np.concatenate((d.ir,x))
    query.ir_mask=np.concatenate((d.ir_mask,m))
    with np.load(dest/"library.npz",allow_pickle=False) as z:
        if not np.array_equal(z["fit_ids"],d.ids[z["fit_rows"]]):raise ValueError("Simple library identity mismatch")
        ranker={k[7:]:z[k] for k in z.files if k.startswith("ranker_")}
        bank=FastDonors(query,z["fit_rows"],str(z["method"]),ranker or None)
        pars={k[6:]:z[k] for k in z.files if k.startswith("scale_")}
        lp=z["background"]*float(z["B_area"])/max(z["background"].sum(),1e-12)
    drafts=[]
    for i in range(len(d.ids),len(query.ids)):
        j,fs,mu,_=bank.lookup(i)
        drafts.append(float(amplitude(pars,fs))*np.where(d.mask[j],d.raman[j],mu))
    drafts=np.asarray(drafts)
    result={}
    for point,p in meta["release"].items():
        donor=drafts*p["g"]*p["c_base"]
        result[point]=donor if meta["arm"] in ("S0","S0p") else .9*donor+.1*(b if meta["arm"].endswith("B10") else lp)
    return result


def seal_predictions(run,bundle,panel,device):
    registry=pd.read_csv(run/"external_registry.csv",dtype=str)
    path=run/"external/eligible_ir.npz"
    data=Cohort(bundle,2026)
    ids,x,m=ir_only(path,registry,data)
    dest=run/"external/sealed"
    dest.mkdir(parents=True,exist_ok=True)
    static={}
    for role in ("B","B_G"):
        # Use the exact full-fit codec and native two source parameters stored with the IR observation.
        script=bundle/"dec07audit/work/s0-v32-20261202/SpectroGen_S0/gpu_predict_ir.py"
        target=dest/(role+"-raw.npz")
        args=[sys.executable,str(script),"--model",str(panel[role]),"--query",str(path),"--out",str(target),"--codec","stripe"]
        subprocess.run(args,check=True)
        with np.load(target,allow_pickle=False) as z:
            if not np.array_equal(ids,z["sample_id"]):raise ValueError("Frozen B result identities changed")
            static[role]=z["pred"]
    results={role:{p:s for p in ("fp130","fp100")} for role,s in static.items()}
    results["locked_neural"],results["no_action_same_c_g"]=predict_action(Path(panel["locked_neural"]),data,x,m,static["B"],device)
    results["no_query_same_capacity"],_=predict_action(Path(panel["no_query_same_capacity"]),data,x,m,static["B"],device)
    results["locked_simple"]=predict_simple(Path(panel["locked_simple"]),data,ids,x,m,static["B"])
    for role in ("PLS2","1D-CNN-Bridge","1D-VAE","1D-ResUNet"):
        results[role]=predict_deploy(Path(panel[role]),x,m,device if role!="PLS2" else "cpu")
    if set(results)!=set(panel):raise ValueError("Missing an external role")
    for role,spectra in results.items():
        for point in ("fp130","fp100"):
            s=spectra[point]
            put_npz(dest/role/(point+".npz"),dict(sample_id=ids,raman_axis=data.axis,pred=s,
                    corrected_780=corrected(s,780),corrected_785=corrected(s,785)))
    write_json(dest/"SEALS.json",dict(roles=sorted(results),registered_observations=list(map(str,ids)),
               points=["fp130","fp100"],near_infrared=[780,785],target_values_accessed=False))

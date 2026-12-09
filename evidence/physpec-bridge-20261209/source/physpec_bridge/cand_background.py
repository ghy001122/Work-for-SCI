"""Same-checkpoint, same-calibration B/lowpass transfer contrast on held-out spectra."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster,summarize,write_table
from specbridge_v2.train import put_npz
from .asset import Assets
from .efficiency import head_release
from .training import Predictor


def transfer_summary(df):
    keys=["arm","seed","point"]
    measures=[k for k in df if k.endswith(("_B","_LP"))]
    grouped=df.groupby(keys,as_index=False)
    stats=grouped[measures].mean()
    for suffix in ("B","LP","B_minus_LP"):
        field="hard341_hits_"+suffix
        stats[field+"_mean_per_species"]=stats[field]
        stats[field]=grouped[field].sum()[field]
    stats["hard_true_peaks"]=341
    stats["species"]=grouped.species.nunique().species
    budget=stats.point.map({"fp100":1.,"fp130":1.30})
    stats["score_B_over_budget"]=stats.actual_fp_B>budget
    stats["score_LP_over_budget"]=stats.actual_fp_LP>budget
    return stats


def replay(bundle,run,arm,seed=2026,device="cpu"):
    run=Path(run)
    d=Cohort(bundle,seed)
    r=Roster(bundle)
    method="S4" if "_S4_" in arm else "S0p"
    reserve=2 if arm.endswith("reserve2") else 1
    dest=run/"background_transfer"/f"seed-{seed}"/arm
    species_rows=[]
    ledger=[]
    for fold in range(4):
        train=np.flatnonzero(d.folds!=fold)
        held=np.flatnonzero(d.folds==fold)
        bank=Assets(d,train,method,seed,run/"asset_cache")
        fit=run/f"training/seed-{seed}"/arm/f"fold{fold}"
        step=json.loads((fit/"selected.json").read_text())["step"]
        model=Predictor(fit/"outer"/f"step{step}.pt",device)
        for point,limit in (("fp130",1.30),("fp100",1.)):
            released=run/f"releases/seed-{seed}"/arm/f"fold{fold}"/f"{point}.npz"
            with np.load(released,allow_pickle=False) as z:
                if not np.array_equal(z["sample_id"],d.ids[held]):raise ValueError("Transfer release roster differs")
                params={i:[float(z[k][j]) for k in ["g","c_base","w_mse","tau"]] for j,i in enumerate(held)}
                real=z["pred"]
            proxy=np.empty((len(held),625))
            for h in (0,1):
                adapt=held[d.halves[held]!=h]
                s=d.species[adapt]
                area=np.mean([d.b[adapt[s==name]].sum(1,dtype=float).mean() for name in np.unique(s)])
                bg=bank.background*area/max(bank.background.sum(),1e-12)
                for j,i in enumerate(held):
                    if d.halves[i]!=h:continue
                    g,c,w,tau=params[i]
                    fi=bank.base_input(i,bg)
                    bfi=bank.base_input(i,d.b[i])
                    assert fi.donor_index==bfi.donor_index and fi.amplitude==bfi.amplitude
                    correct=head_release(model,bfi.build(g,c,reserve=reserve),w,tau)
                    np.testing.assert_allclose(correct,real[j],rtol=1e-5,atol=2e-5)
                    proxy[j]=head_release(model,fi.build(g,c,reserve=reserve),w,tau)
                    ledger.append(dict(seed=seed,method=arm,point=point,fold=fold,score_half=h,sample_id=d.ids[i],
                                       species=d.species[i],donor=d.ids[fi.donor_index],g=g,c_base=c,w_mse=w,tau=tau,
                                       lowpass_area=bg.sum(),area_fit_species="|".join(sorted(set(s)))))
            put_npz(dest/f"fold{fold}"/f"{point}.npz",dict(sample_id=d.ids[held],species=d.species[held],
                   raman_axis=d.axis,with_B=real,with_equal_area_lowpass=proxy))
            scores=[]
            for label,pred in (("B",real),("LP",proxy)):
                ss,truth,fp=r.measure(held,pred)
                sp,_=summarize(ss)
                sp["hard341_hits"]=sp.species.map(truth[truth.hit&truth.hard341].groupby("species").size()).fillna(0)
                ranks,_=r.ranks(held,pred)
                sp["top1"]=sp.species.map(ranks.groupby("species").top1.mean())
                scores.append(sp.set_index("species")[["rmse","macro_f1","actual_fp","recall","hard341_hits","top1"]])
            rows=scores[0].add_suffix("_B").join(scores[1].add_suffix("_LP")).join((scores[0]-scores[1]).add_suffix("_B_minus_LP"))
            species_rows.append(rows.reset_index().assign(arm=arm,seed=seed,point=point,fold=fold,budget=limit))
    write_table(dest/"parameter_pairs.csv",ledger)
    df=pd.concat(species_rows,ignore_index=True)
    write_table(dest/"paired_species.csv",df)
    stats=transfer_summary(df)
    write_table(dest/"paired_summary.csv",stats)
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        print(replay(a.bundle,a.run,a.arm,a.seed,a.device).to_string(index=False))

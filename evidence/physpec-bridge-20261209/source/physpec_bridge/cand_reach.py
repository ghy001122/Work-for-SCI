"""Build lawful inner-holdout reach and intervention ledgers from rendered spectra."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
from specbridge_v2.data import Cohort
from specbridge_v2.scoring import Roster, write_table
from specbridgex.a_data import random_groups
from .geometry import RAMAN, Truth
from .asset import Assets, fit_g


def store_parquet(path,df):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(suffix=".parquet",dir=path.parent,delete=False) as f:
        name=f.name
    df.to_parquet(name,index=False)
    os.replace(name,path)


def encode(values):
    return "|".join(map(str,sorted(values)))


def item_reach(fi,g,c,truth,hard,identity):
    full=fi.build(g,c,uncapped=True)
    one=fi.build(g,c,reserve=1)
    two=fi.build(g,c,reserve=2)
    cap1={a.uid for a in one.atoms}
    cap2={a.uid for a in two.atoms}
    ref,ref_hits,ref_fp=truth.evaluate(full.base,True)
    hit0={x for x,_ in ref_hits}
    truth_all={int(RAMAN[i]) for _,_,tt in truth.sections for i in tt}
    rows=[]
    for a in full.atoms:
        actual,hits,unmatched=truth.evaluate(full.base+a.delta,True)
        now={x for x,_ in hits}
        gained=now-hit0
        lost=hit0-now
        bd=lambda x: 800<=x<1200
        rows.append(dict(atom_id=a.uid,action=a.kind,level=a.level,center_cm=a.center,component=a.component,
                         enhancement=(a.height>0 and a.kind=="Adjust"),sources=encode(a.sources),
                         delta_tp=int(actual[0]-ref[0]),delta_fp=int(actual[1]-ref[1]),delta_mse=actual[2]-ref[2],
                         true_gained=encode(gained),true_lost=encode(lost),hard_gained=len(gained&hard),
                         hard_lost=len(lost&hard),fp_new_centers=encode(set(unmatched)-set(ref_fp)),
                         fp_lost_centers=encode(set(ref_fp)-set(unmatched)),
                         band_tp_gained=sum(map(bd,gained)),band_tp_lost=sum(map(bd,lost)),
                         band_fp_delta=sum(map(bd,unmatched))-sum(map(bd,ref_fp)),
                         kept_cap1=a.uid in cap1,kept_cap2=a.uid in cap2))
    useful={r["atom_id"] for r in rows if r["delta_tp"]>0 and r["delta_fp"]<=0}
    counts=dict(truth_peaks=len(truth_all),base_tp=int(ref[0]),base_fp=int(ref[1]),
                missing=len(truth_all-hit0),centers_before=len(full.proposals["before"]),
                centers_cap1=len(one.proposals["after"]),centers_cap2=len(two.proposals["after"]),
                atoms_before=len(rows),atoms_cap1=len(cap1),atoms_cap2=len(cap2),
                useful_before=len(useful),useful_cap1=len(useful&cap1),useful_cap2=len(useful&cap2),
                reachable_before=bool(useful),reachable_cap1=bool(useful&cap1),reachable_cap2=bool(useful&cap2))
    for tag,which in (("before",full),("cap1",one),("cap2",two)):
        proposed=which.proposals["after"]
        missed=truth_all-hit0
        for source in ("primary","weak","dictionary","other"):
            def covering(x):
                return [set(sources) for idx,_,sources in proposed if abs(RAMAN[idx]-x)<=8]
            cov=[set().union(*covering(x)) for x in missed]
            counts[f"{tag}_{source}_covered"]=sum(source in v for v in cov)
            counts[f"{tag}_{source}_unique"]=sum(v=={source} for v in cov)
        counts[f"{tag}_covered_missing"]=sum(any(abs(RAMAN[idx]-x)<=8 for idx,_,_ in proposed) for x in missed)
    return {**identity,**counts},[{**identity,**row} for row in rows]


def run_group(data,roster,root,seed,fold,inner,method,train,held):
    track=root/"candidate_partitions"/method/f"fold{fold}_inner{inner}"
    marker=track/"COMPLETE.csv"
    if (marker.is_file() and (track/"atomic_actions.parquet").is_file() and
            "direction_protocol" in pd.read_csv(marker,nrows=0).columns):
        return
    assets=Assets(data,train,method,seed,root/"asset_cache")
    fi=[assets.base_input(i) for i in held]
    fit_names=sorted(assets.fit_species)
    if set(fit_names)&set(data.species[held]):
        raise RuntimeError("Candidate heldout overlaps fit species")
    groups={s:k%2 for k,s in enumerate(sorted(set(data.species[held])))}
    gp=np.array([groups[s] for s in data.species[held]])
    summary=[]
    atoms=[]
    for k in (0,1):
        sel=np.flatnonzero(gp!=k)
        used=[fi[j] for j in sel]
        gains={pt:fit_g(used,held[sel],roster,pt) for pt in ("fp130","fp100")}
        for j in np.flatnonzero(gp==k):
            i=held[j]
            target=Truth(data.raman[i],data.mask[i])
            hard={int(x) for s,x in roster.hard if s==data.ids[i]}
            for g in set(gains.values()):
                for c in (.92,1.):
                    ident=dict(seed=seed,fold=fold,inner=inner,fit_scope=f"inner_{inner}",score_half=k,
                               g_source="opposite_11_species_c1_fit",g_fit_species=encode(set(data.species[held[sel]])),
                               sample_id=data.ids[i],species=data.species[i],foundation=f"{method}_B10",
                               origin="training_inner_heldout",background="inner_proxy",c_base=c,g=g,
                               donor_id=data.ids[fi[j].donor_index],
                               extra_donors=encode(data.ids[fi[j].other_rows]))
                    row,labels=item_reach(fi[j],g,c,target,hard,ident)
                    for pt,value in gains.items():
                        if value==g:
                            summary.append(dict(row,point=pt))
                            atoms.extend(dict(v,point=pt) for v in labels)
    store_parquet(track/"atomic_actions.parquet",pd.DataFrame(atoms))
    write_table(track/"candidate_reach.csv",summary)
    write_table(track/"COMPLETE.csv",[dict(seed=seed,fold=fold,inner=inner,method=method,direction_protocol="bidirectional_11_refit_g",
                                          species_held=len(set(data.species[held])),
                                          fit_species=encode(fit_names),scope="training_inner_heldout")])


def publish(root):
    ready=sorted((root/"candidate_partitions").glob("*/*/COMPLETE.csv"))
    if not ready:
        return
    allrows=pd.concat([pd.read_csv(marker.with_name("candidate_reach.csv")) for marker in ready],ignore_index=True)
    allrows["completed_partitions"]=len(ready)
    allrows["expected_partitions"]=24
    write_table(root/"candidate_reach.csv",allrows)
    key=["seed","foundation","fold","inner","point","c_base"]
    ratios=allrows.groupby(key+["species"],as_index=False)[["reachable_before","reachable_cap1","reachable_cap2"]].mean()
    out=ratios.groupby(key,as_index=False)[["reachable_before","reachable_cap1","reachable_cap2"]].mean()
    out["delta_cap2_cap1"]=out.reachable_cap2-out.reachable_cap1
    write_table(root/"candidate_reach_species_equal.csv",out)
    if len(ready)==24:
        import pyarrow.parquet as pq
        with NamedTemporaryFile(dir=root,suffix=".parquet",delete=False) as f:
            name=f.name
        writer=None
        try:
            for marker in ready:
                table=pq.read_table(marker.with_name("atomic_actions.parquet"))
                if writer is None:
                    writer=pq.ParquetWriter(name,table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        os.replace(name,root/"atomic_actions.parquet")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--baseline-map",type=Path)
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--inner",type=int,choices=range(3))
    p.add_argument("--method",choices=["S0p","S4"])
    a=p.parse_args()
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        data=Cohort(a.bundle,a.seed,a.baseline_map)
        roster=Roster(a.bundle)
        for f in (range(4) if a.fold is None else [a.fold]):
            tr=np.flatnonzero(data.folds!=f)
            groups=random_groups(data,tr,a.seed+f)
            for method in ([a.method] if a.method else ["S0p","S4"]):
                for j,held in enumerate(groups):
                    if a.inner is None or a.inner==j:
                        run_group(data,roster,a.output,a.seed,f,j,method,np.setdiff1d(tr,held),held)
                        publish(a.output)
                        print(f"candidate_reach ready {method} fold{f} inner{j}",flush=True)


if __name__=="__main__":
    main()

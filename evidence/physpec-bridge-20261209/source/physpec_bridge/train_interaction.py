"""After publication, score selected combinations and the same frozen singleton rerenders."""
import numpy as np
import pandas as pd
from specbridge_v2.scoring import write_table


def measure_interactions(roster,release,point):
    if not (release/"complete.json").exists():
        raise RuntimeError("Combination truth audit requires an already frozen release")
    with np.load(release/f"{point}.npz",allow_pickle=False) as full:
        index=roster.indices(full["sample_id"])
        off=roster.measure(index,full["no_action_same_cg"],ledger=False)[0].set_index("sample_id")
        combinations={}
        for condition,key in (("correct","pred"),("swap","swap")):
            combinations[condition]=roster.measure(index,full[key],ledger=False)[0].set_index("sample_id")
    events=pd.read_csv(release/f"{point}_events.csv")
    with np.load(release/f"{point}_single_atoms.npz",allow_pickle=False) as singles:
        for key in ("sample_id","atom_id","ir_condition"):
            if not np.array_equal(singles[key],events[key].to_numpy(str)):
                raise ValueError("Singletons do not match the frozen selected-action ledger")
        rows=np.array([roster.lookup[i] for i in singles["sample_id"]],int)
        if len(rows):
            scores=roster.measure(rows,singles["pred"],ledger=False)[0]
            ref=off.loc[singles["sample_id"]]
            for k in ("tp","fp"): events["true_delta_"+k]=scores[k].to_numpy()-ref[k].to_numpy()
            events["true_delta_mse"]=scores.rmse.to_numpy()**2-ref.rmse.to_numpy()**2
    rows=[]
    for condition,frame in combinations.items():
        for sid,row in frame.iterrows():
            group=events[(events.sample_id==sid)&(events.ir_condition==condition)]
            ref=off.loc[sid]
            record=dict(sample_id=sid,species=row.species,fold=int(row.fold),point=point,
                        ir_condition=condition,n_atoms=len(group),atom_ids="|".join(group.atom_id.astype(str)))
            for k in ("tp","fp","mse"):
                real=row[k]-ref[k] if k!="mse" else row.rmse**2-ref.rmse**2
                additive=group["true_delta_"+k].sum() if len(group) else 0.
                record.update({f"combination_delta_{k}":real,f"sum_single_delta_{k}":additive,
                               f"nonadditive_delta_{k}":real-additive})
            rows.append(record)
    write_table(release/f"{point}_interaction.csv",rows)
    write_table(release/f"{point}_single_atom_scores.csv",events)


def backfill(bundle,run,seed,arm):
    """Recover frozen singles from event IDs without running or reselecting an action model."""
    from pathlib import Path
    from specbridge_v2.scoring import Roster
    from specbridge_v2.data import Cohort
    from specbridge_v2.train import put_npz
    from .asset import Assets
    run=Path(run)
    r,d=Roster(bundle),Cohort(bundle,seed)
    foundation=next(b for b in ("S0p_B10","S4_B10") if "_"+b+"_" in arm)
    reserve=2 if "reserve2" in arm else 1
    for fold in range(4):
        dest=run/"releases"/f"seed-{seed}"/arm/f"fold{fold}"
        if not (dest/"complete.json").exists():
            continue
        todo=[pt for pt in ("fp130","fp100") if not (dest/f"{pt}_interaction.csv").exists()]
        if not todo:
            continue
        assets=Assets(d,np.flatnonzero(d.folds!=fold),foundation,seed,cache_dir=run/"asset_cache")
        for pt in todo:
            binary=dest/f"{pt}_single_atoms.npz"
            if not binary.exists():
                events=pd.read_csv(dest/f"{pt}_events.csv")
                with np.load(dest/f"{pt}.npz",allow_pickle=False) as frozen:
                    lookup={sid:i for i,sid in enumerate(frozen["sample_id"])}
                    cache={}
                    singles=[]
                    selected={}
                    for e in events.itertuples(index=False):
                        sid=e.sample_id
                        if sid not in cache:
                            i=r.lookup[sid]
                            j=lookup[sid]
                            part=assets.base_input(i,d.b[i]).build(frozen["g"][j],frozen["c_base"][j],reserve=reserve)
                            if not np.array_equal(part.base,frozen["no_action_same_cg"][j]):
                                raise ValueError("Recovered singleton baseline does not equal the frozen baseline")
                            cache[sid]=(part,{a.uid:k for k,a in enumerate(part.atoms)})
                        part,ids=cache[sid]
                        ix=ids[e.atom_id]
                        singles.append(part.render((ix,)))
                        selected.setdefault((sid,e.ir_condition),[]).append(ix)
                    for (sid,condition),ix in selected.items():
                        arr=frozen["pred" if condition=="correct" else "swap"][lookup[sid]]
                        if not np.allclose(cache[sid][0].render(ix),arr,rtol=0,atol=1e-12):
                            raise ValueError("Recovered combination differs from its frozen release")
                    put_npz(binary,dict(sample_id=events.sample_id.to_numpy(str),atom_id=events.atom_id.to_numpy(str),
                                ir_condition=events.ir_condition.to_numpy(str),raman_axis=d.axis,
                                pred=np.stack(singles) if singles else np.empty((0,625))))
            measure_interactions(r,dest,pt)


if __name__=="__main__":
    import argparse
    import torch
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    p.add_argument("--bundle",required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args()
    torch.set_num_threads(1)
    backfill(a.bundle,a.run,a.seed,a.arm)

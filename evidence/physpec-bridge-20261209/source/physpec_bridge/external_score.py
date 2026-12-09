"""One-time scoring of a qualifying sealed panel. Input must be a preregistered target registry."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .external import eligibility
from .geometry import RAMAN,Truth
from specbridge_v2.scoring import write_json,write_table


def ratio_error(signal,truth,mask,matched_a,matched_b):
    from scipy.signal import peak_prominences
    from .geometry import spans
    a=dict(matched_a); b=dict(matched_b)
    points=sorted(a.keys() & b.keys())
    heights=[]
    for cm in points:
        i=int((cm-180)/2)
        j=int((a[cm]-180)/2)
        lo,hi=next((lo,hi) for lo,hi in spans(mask) if lo<=i<hi)
        if not (lo<=j<hi):raise ValueError("Cross-segment peak match")
        u=peak_prominences(truth[lo:hi],np.array([i-lo]))[0][0]
        v=peak_prominences(signal[lo:hi],np.array([j-lo]))[0][0]
        heights.append((np.log(v+1e-6),np.log(u+1e-6)))
    diffs=[abs((x1-x2)-(y1-y2)) for (x1,y1),(x2,y2) in itertools.combinations(heights,2)]
    return (np.median(diffs) if diffs else np.nan),len(points)


def release(run):
    from filelock import FileLock
    with FileLock(str(run/"external/unblind.lock")):
        _score(run)


def _score(run):
    root=run/"external"
    state=json.loads((root/"registration_status.json").read_text())
    tab=pd.read_csv(run/"external_registry.csv",dtype=str).fillna("")
    groups={t:set(tab.loc[tab.tier==t,"species"]) for t in ("Tier-1","Tier-2")}
    gate=eligibility(groups["Tier-1"],groups["Tier-2"])
    if gate!=state["eligibility"] or gate=="remain_sealed":raise ValueError("External blind remains sealed")
    chosen=["Tier-1"] if gate.startswith("strict_") else ["Tier-1","Tier-2"]
    eligible=tab[tab.tier.isin(chosen)].set_index("specimen_id",verify_integrity=True)
    seals=json.loads((root/"sealed/SEALS.json").read_text())
    if len(set(seals["roles"]))!=10 or not set(eligible.index)<=set(seals["registered_observations"]):
        raise ValueError("Incomplete prediction seals")
    observations=pd.read_csv(root/"eligible_raman_files.csv",dtype=str,keep_default_na=False)
    observations=observations[observations.specimen_id.isin(eligible.index)]
    required=["specimen_id","wavelength_nm","orientation","target_file"]
    if observations.duplicated(required[:-1]).any() or set(observations.specimen_id)!=set(eligible.index):
        raise ValueError("Ambiguous or missing registered spectrum")
    if not set(observations.wavelength_nm)<=set(["532","780","785"]):raise ValueError("Unregistered wavelength")
    paths={}
    for obs in observations.itertuples():
        candidate=(root/"quarantine"/obs.target_file).resolve()
        if (root/"quarantine").resolve() not in candidate.parents or not candidate.is_file():
            raise ValueError("Missing registered quarantined target")
        paths[obs.target_file]=candidate
    if (run/"external_blind.csv").is_file() and state.get("unblind_events")==1:return
    # Commit the single blind event before reading any measured Raman channels.
    event=root/"UNBLIND_EVENT.json"
    protocol=dict(mode=gate,observations=observations[required].to_dict("records"),roles=seals["roles"])
    if event.exists():
        if json.loads(event.read_text())!=protocol:raise RuntimeError("The once-opened roster or panel changed")
    else:write_json(event,protocol)
    detail=[]
    for obs in observations.itertuples():
        with np.load(paths[obs.target_file],allow_pickle=False) as z:
            y,mask=z["raman"],z["raman_mask"]
            if not np.array_equal(z["raman_axis"],RAMAN) or y.shape!=(625,) or mask.shape!=y.shape or mask.dtype!=bool:
                raise ValueError("External measured spectrum differs from the registered evaluation grid")
        t=Truth(y,mask)
        for role,point in itertools.product(seals["roles"],["fp130","fp100"]):
            with np.load(root/"sealed"/role/(point+".npz"),allow_pickle=False) as z:
                rows=np.flatnonzero(z["sample_id"]==obs.specimen_id)
                if len(rows)!=1:raise ValueError("Missing frozen IR-only prediction")
                spectra={"direct":z["pred"][rows[0]]}
                if obs.wavelength_nm in ("780","785"):spectra["placzek"]=z["corrected_"+obs.wavelength_nm][rows[0]]
            hits={k:t.evaluate(v,True) for k,v in spectra.items()}
            for k,s in spectra.items():
                counts,match,_=hits[k]
                common=hits["direct" if k=="placzek" or len(hits)==1 else "placzek"][1]
                height,n=ratio_error(s,y,mask,match,common)
                detail.append(dict(specimen_id=obs.specimen_id,species=eligible.at[obs.specimen_id,"species"],
                     tier=eligible.at[obs.specimen_id,"tier"],wavelength_nm=obs.wavelength_nm,orientation=obs.orientation,
                     role=role,point=point,readout=k,tp=int(counts[0]),fp=int(counts[1]),fn=sum(len(a) for _,_,a in t.sections)-int(counts[0]),
                     rmse=np.sqrt(counts[2]),height_logratio_error=height,common_peaks=n))
    cols=["tier","wavelength_nm","role","point","readout"]
    details=pd.DataFrame(detail)
    write_table(root/"external_specimens.csv",details)
    samples=details.groupby(cols+["species","specimen_id"],as_index=False)[["tp","fp","fn","rmse","height_logratio_error"]].mean()
    out=[];species_rows=[]
    for key,g in samples.groupby(cols):
        group=g.groupby("species")
        totals=group[["tp","fp","fn"]].sum()
        den=2*totals.tp+totals.fp+totals.fn
        f1=(2*totals.tp/den).fillna(1)
        rec=totals.tp/(totals.tp+totals.fn)
        row=dict(zip(cols,key))
        row.update(n_species=len(totals),n_specimens=len(g),macro_f1=f1.mean(),recall=rec.mean(),
                   actual_fp=group.fp.mean().mean(),rmse=group.rmse.mean().mean(),
                   height_logratio_error=group.height_logratio_error.mean().mean(),
                   valid_height_specimens=g.height_logratio_error.notna().sum(),
                   valid_height_species=group.height_logratio_error.mean().notna().sum(),hard341=np.nan,top1=np.nan)
        out.append(row)
        sm=pd.DataFrame(dict(macro_f1=f1,recall=rec,actual_fp=group.fp.mean(),rmse=group.rmse.mean(),
                             height_logratio_error=group.height_logratio_error.mean())).reset_index()
        species_rows.append(sm.assign(**dict(zip(cols,key))))
    species=pd.concat(species_rows,ignore_index=True)
    write_table(root/"external_species.csv",species)
    contrasts=[]
    for key,g in species.groupby(cols[:-1]):
        a=g[g.readout=="direct"].set_index("species")
        b=g[g.readout=="placzek"].set_index("species")
        if b.empty:continue
        for m in ["macro_f1","rmse","actual_fp","recall","height_logratio_error"]:
            v=(b[m]-a[m]).dropna().to_numpy()
            if not len(v):continue
            ci=[np.nan,np.nan] if len(v)<2 else np.quantile(np.random.default_rng(2026).choice(v,(10000,len(v))).mean(1),[.025,.975])
            contrasts.append(dict(**dict(zip(cols[:-1],key)),endpoint=m,n_species=len(v),delta_placzek_direct=v.mean(),
                                  lower=ci[0],upper=ci[1],scope="individual" if len(v)==1 else "descriptive_species_paired"))
    write_table(root/"external_wavelength_pairs.csv",contrasts)
    write_table(run/"external_blind.csv",out)
    write_json(root/"registration_status.json",dict(state,unblind_events=1,primary_prediction_seals=10))

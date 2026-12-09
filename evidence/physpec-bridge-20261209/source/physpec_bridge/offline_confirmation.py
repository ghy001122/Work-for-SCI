"""Independent paired bootstrap, sign-flip and multiple-testing verification."""
from itertools import product

import numpy as np
import pandas as pd

from .offline_calibration import check, one_row
from .report import BUDGETS


def verify_confirmation(frame, data, lock, verify_rows):
    seeds=(2026,2027,2028)
    neural=lock["neural_arm"]
    for seed,point in product(seeds,BUDGETS):
        rows=frame[(frame.seed==seed)&(frame.arm==neural)&(frame.point==point)]
        verify_rows(data[seed,neural,point],rows,point,check_swap=False)
    known=frame[frame.scope=="contrast"]
    if len(frame[frame.scope=="macro"])!=6 or len(frame[frame.scope=="species"])!=6*88:
        raise ValueError("Wrong seed/budget confirmation denominator")
    checks=[]
    for point,budget in BUDGETS.items():
        expected={"B","B_G","no_action_same_cg","no_action_c1_same_g","no_query","simple"}
        if any((s,"archive_B200plus50","original") in data for s in seeds):
            expected.add("B200plus50")
        role_arms={neural,lock["simple_arm"],lock["no_query_arm"],"archive_B","archive_B_G","archive_B200plus50"}
        expected.update(a for s,a,p in data if p==point and a not in role_arms)
        part=known[known.point==point]
        slots=set(product(expected,["rmse","macro_f1"]))
        if len(part)!=len(slots) or set(zip(part.comparator,part.endpoint))!=slots:
            raise ValueError(f"Wrong confirmation comparator roster at {point}: {slots-set(zip(part.comparator,part.endpoint))}")
        for (alias,endpoint),group in part.groupby(["comparator","endpoint"]):
            row=one_row(group,"confirmation contrast")
            variant=alias if alias.startswith("no_action") else "pred"
            if variant!="pred": arm,src=neural,point
            elif alias in ("B","B_G","B200plus50"): arm,src="archive_"+alias,"original"
            else: arm,src={"no_query":lock["no_query_arm"],"simple":lock["simple_arm"]}.get(alias,alias),point
            shared=[s for s in seeds if (s,arm,src) in data]
            if str(row.seeds)!="|".join(map(str,shared)) or row.n_species!=88:
                raise ValueError(f"Wrong registry for {point}/{alias}/{endpoint}")
            family="panorama"
            if point=="fp130":
                if alias in ("B","B_G"): family="primary"
                if alias in ("no_action_same_cg","no_query"): family="mechanism"
            level=.9875 if family=="primary" else .95
            if row.family!=family or row.level!=level:
                raise ValueError("Incorrect assigned family or confidence level")
            diffs=[];ref_fp=[];cand_fp=[]
            for s in shared:
                main=data[s,neural,point]["pred"][0]
                ref=data[s,arm,src][variant][0].loc[main.index]
                diffs.append(pd.DataFrame(dict(fold=main.fold,species=main.index,delta=(main[endpoint]-ref[endpoint]).to_numpy())).reset_index(drop=True))
                ref_fp.append(ref.actual_fp.mean());cand_fp.append(main.actual_fp.mean())
            pair=pd.concat(diffs).groupby(["fold","species"],as_index=False).delta.mean()
            if len(pair)!=88 or not (pair.groupby("fold").size()==22).all():raise ValueError("Wrong species pairing")
            rng=np.random.default_rng(2026);draws=np.zeros(10000)
            for _,block in pair.groupby("fold"):
                values=block.sort_values("species").delta.to_numpy()
                draws+=rng.choice(values,size=(10000,len(values)),replace=True).sum(axis=1)
            lo,hi=np.quantile(draws/len(pair),[(1-level)/2,1-(1-level)/2])
            vals=pair.delta.to_numpy();delta=vals.mean();rf=np.mean(ref_fp);cf=np.mean(cand_fp)
            check([row.delta,row.lower,row.upper,row.actual_fp_candidate,row.actual_fp_reference,row.delta_actual_fp],
                  [delta,lo,hi,cf,rf,cf-rf],f"confirmation {alias}/{endpoint}/{point}")
            if row.ref_macro_budget_status!=("compliant" if rf<=budget else "over_budget"):
                raise ValueError("Incorrect reference feasibility in confirmation")
            receipt=dict(comparator=alias,endpoint=endpoint,point=point,family=family,delta=delta,lower=lo,upper=hi)
            if family=="mechanism":
                rng=np.random.default_rng(2026)
                null=abs((rng.choice([-1.,1.],(10000,len(vals)))*vals).mean(axis=1))
                p=(1+np.count_nonzero(null>=abs(delta)-1e-15))/10001
                check(p,row.raw_p,"independent paired sign-flip p")
                receipt.update(raw_p=p,report_holm=row.p_holm)
            checks.append(receipt)
    mechanisms=sorted((c for c in checks if c["family"]=="mechanism"),key=lambda c:c["raw_p"])
    if len(mechanisms)!=4 or sum(c["family"]=="primary" for c in checks)!=4:
        raise ValueError("Confirmatory families must each contain four contrasts")
    running=0.
    for i,row in enumerate(mechanisms):
        running=min(1.,max(running,(4-i)*row["raw_p"]))
        check(running,row["report_holm"],"Holm-adjusted mechanism p")
        row["p_holm"]=running
    return checks

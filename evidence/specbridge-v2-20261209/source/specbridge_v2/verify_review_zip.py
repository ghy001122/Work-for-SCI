"""Re-run the packaged confirmation scorer in isolation using archived inputs only."""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def verify(archive,out):
    archive,out=Path(archive),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    prefix="kit/inputs/anchor_only/dec07audit/work/s0-v32-20261202/SpectroGen_S0/"
    runroot="execution/"
    with ZipFile(archive) as z,tempfile.TemporaryDirectory(dir=archive.parent,prefix="review-offline-") as tmp:
        package=Path(tmp)
        lock=json.loads(z.read(runroot+"lock.json").decode("utf-8-sig"))
        arm=lock["neural_arm"];variant=lock["neural_variant"]
        if arm not in ("S1a","S1b","S2","birth-off","S3a","S3b","S4") or variant not in ("registered","guard_repair","event_repair","swap_repair"):
            raise ValueError("Unrecognized locked neural arm or variant")
        selections=[runroot+"lock.json",runroot+"reports/confirmation_contrasts.csv","source/specbridge_v2/offline_confirmation.py"]
        selections.extend(prefix+n for n in ("train_with_source_params.npz","score_s0.py","stage0_common.py","reference_metrics.py"))
        names=set(z.namelist())
        manifest_name=runroot+"provenance/frozen_baselines/index.csv"
        manifest=pd.read_csv(io.BytesIO(z.read(manifest_name)))
        baselines={}
        for seed in (2026,2027,2028):
            folder=runroot+f"reports/seed-{seed}/"+("" if variant=="registered" else variant+"/")
            selections.append(folder+arm+"/fp130/correct/published.npz")
            for branch in ("B","B_G"):
                method="b" if branch=="B" else "bg"
                selected=manifest[(manifest.seed==seed)&(manifest.method==method)&(manifest.state=="available")]
                prefix_dir=f"provenance/frozen_baselines/seed-{seed}/"
                aliases=("B.npz","b.npz","b_oof.npz") if branch=="B" else ("B_G.npz","BG.npz","bg.npz","bg_oof.npz")
                if len(selected)!=1 or selected.iloc[0].path not in {prefix_dir+leaf for leaf in aliases}:
                    raise ValueError(f"Invalid archived baseline index for {seed}/{branch}")
                name=runroot+selected.iloc[0].path
                if name not in names:raise ValueError("Missing indexed portable baseline "+name)
                with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as b:
                    if "seed" in b and not np.all(b["seed"]==seed):
                        raise ValueError("Seed mismatch at "+name)
                    if "variant" in b and not set(np.asarray(b["variant"]).astype(str).ravel())<=({"B"} if branch=="B" else {"BG","B_G"}):
                        raise ValueError("Baseline label mismatch at "+name)
                selections.append(name)
                baselines[f"{seed}/{branch}"]=name
        for name in selections:
            file=package/name
            file.parent.mkdir(exist_ok=True,parents=True)
            with z.open(name) as src,file.open("wb") as dst:
                shutil.copyfileobj(src,dst)
        cmd=[sys.executable,"-I","-B",str(package/"source/specbridge_v2/offline_confirmation.py"),
             "--package",str(package),"--out",str(package/"replay.csv")]
        runtime=subprocess.run(cmd,cwd=package,check=True,capture_output=True,text=True)
        rows=pd.read_csv(package/"replay.csv")
        if set(zip(rows.comparator,rows.endpoint))!={(b,k) for b in ("B","B_G") for k in ("rmse","macro_f1")} or len(rows)!=4:
            raise ValueError("Wrong replayed family")
        if not np.isfinite(rows[[f+t for f in ("delta","lower","upper")
                                 for t in ("_replay","_archived")]].to_numpy()).all():
            raise ValueError("Nonfinite point estimate or confidence limit")
        if not np.allclose(rows.level,.9875,rtol=0,atol=1e-12):
            raise ValueError("Archived confidence level differs from pre-registration")
        discrepancy={field:float(abs(rows[field+"_replay"]-rows[field+"_archived"]).max()) for field in ("delta","lower","upper")}
        if max(discrepancy.values())>1e-10:raise ValueError(discrepancy)
        tmpcsv=out/"offline_confirmation_replay.pending"
        shutil.copyfile(package/"replay.csv",tmpcsv)
        os.replace(tmpcsv,out/"offline_confirmation_replay.csv")
        receipt=dict(archive=archive.name,verified=True,neural_arm=arm,variant=variant,
                     seeds=[2026,2027,2028],primary="fp130",species=88,
                     portable_baseline_index=manifest_name,portable_baselines=baselines,
                     confidence_level=.9875,contrasts=4,observed_maximum_absolute_discrepancy=discrepancy,
                     fixed_development_cohort=True,external_targets_accessed=False,
                     packaged_scorer_output=runtime.stdout.strip())
        receipt_path=out/"offline_package_check.pending"
        receipt_path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")
        os.replace(receipt_path,out/"offline_package_check.json")
        return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--await-archive",action="store_true",help="Wait for atomic publication of this run's evaluation archive")
    a=p.parse_args()
    if a.await_archive:
        while not a.archive.is_file():
            time.sleep(30)
        os.execv(sys.executable,[sys.executable,"-X","utf8","-m","specbridge_v2.verify_review_zip",
                                "--archive",str(a.archive),"--out",str(a.out)])
    print(json.dumps(verify(a.archive.resolve(),a.out.resolve()),ensure_ascii=False))

"""Build local evaluation bundle from confirmed results, without blind targets or duplicate transports."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
from .scoring import write_json,write_table


def data_source(run,name):
    return run/"reports"/name


def conclusions(run):
    rows=[]
    for source in sorted((run/"reports").glob("seed-*/*/summary.csv")):
        score=pd.read_csv(source)
        if not {"condition","point","fold","arm"}.issubset(score):continue
        for _,r in score[(score.condition=="correct")&(score.fold.astype(str)=="pooled")].iterrows():
            row={k:r.get(k) for k in ("arm","seed","point","rmse","macro_f1","actual_fp","recall","hard341","top1","delta_f1","fixed_delta_f1","score_over_budget")}
            row["source"]=str(source.relative_to(run))
            rows.append(row)
    write_table(run/"reports/arm_results.csv",rows)


def package(run):
    base=Path(__file__).resolve().parent.parent
    kit=base/"work/specbridge_v2_next/SpecBridge-V2"
    lock=json.loads((run/"lock.json").read_text())
    for needed in ["reports/confirmation_contrasts.csv","reports/froc_source.csv","reports/matrix_2x2.csv",
                   "reports/birth_paired.csv","reports/seed-2026/unmatched_predictions.csv","SHARED_GATE_PASS.json","ANCHORS_PASS.json",
                   "reports/ablation_paired.csv","reports/paired_data_curve.csv","queue/final/done.json",
                   "reports/review/research_review.md","reports/review/review_state.json"]:
        if not (run/needed).is_file():raise FileNotFoundError(needed)
    if not json.loads((run/"reports/review/review_state.json").read_text()).get("ready_for_evaluation"):
        raise ValueError("Run the scientific audit on all experimental products before packaging")
    for arm in ("S1a","S1b","S2","birth-off","S3a","S3b","S4"):
        if not (run/f"reports/seed-2026/{arm}/summary.csv").is_file():raise FileNotFoundError(arm)
    top=run.parent
    final=top/(run.name+"-evaluation.zip")
    serial=1
    while final.exists():
        serial+=1
        final=top/(run.name+f"-evaluation-r{serial}.zip")
    temp=final.with_suffix(".partial")
    conclusions(run)
    receipts=("offline_confirmation_replay.csv","offline_package_check.json")
    with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        def add(item,arc):
            if item.is_file() and arc.as_posix() not in z.NameToInfo:z.write(item,arc.as_posix())
        for directory in ["reports","anchors_2026","matched_anchors","peak_example","old_f3_regression","aux","queue","deployment","provenance","superseded"]:
            folder=run/directory
            if not folder.exists():continue
            for p in sorted(folder.rglob("*")):
                if not p.is_file() or p.suffix.lower() in (".pyc",".lock"):continue
                if p.parent==run/"reports/review" and p.name in receipts:continue
                add(p,Path("execution")/p.relative_to(run))
        for p in run.glob("*.json"):add(p,Path("execution")/p.name)
        for p in run.glob("*.md"):add(p,Path("execution")/p.name)
        add(run/"dependencies.log", Path("execution/dependencies.log"))
        smoke=Path("main/seed-2026/smoke/fold0/smoke.json")
        if not (run/smoke).is_file():raise FileNotFoundError(smoke)
        add(run/smoke,Path("execution")/smoke)
        # Parent weights and full source are accessible via the retained instance run and actual step commands.
        for module in ["specbridge_v2","specbridgex","report"]:
            for p in (base/module).rglob("*.py"):add(p,Path("source")/p.relative_to(base))
        dependencies=[*(base/"scripts").glob("autodl_v2*.py"),*(base/"scripts").glob("sbx_*.py")]
        for p in dependencies:add(p,Path("source")/p.relative_to(base))
        for p in [*kit.glob("*.md"),*kit.glob("configs/*.yaml"),*kit.glob("checks/*"),*kit.glob("tools/*.py")]:
            add(p,Path("kit")/p.relative_to(kit))
        add(kit/"evidence/SpecBridge-V2_CPU复算与重放包.zip",Path("kit/evidence")/"SpecBridge-V2_CPU复算与重放包.zip")
        for part in ("inputs/anchor_only","evidence/peak_example"):
            for p in (kit/part).rglob("*"):add(p,Path("kit")/p.relative_to(kit))
        bundle=base/"work/specbridgex_s1_inputs"
        # The source anchor kit is intentionally minimal. Complete its offline
        # scoring roster with the exact model-independent inputs used on the V100.
        for name in ("s0-v32-seed2026-20261202-oof/donor_comparison/expanded_strata.csv",
                     "s3-ablations-20261202/retrieval/query_ranks.csv",
                     "s1-r1-seed2026-20261202/first_round/assignments.csv"):
            rel=Path("dec07audit/runs/autodl")/name
            src=bundle/rel
            if not src.is_file():raise FileNotFoundError(src)
            if not (kit/"inputs/anchor_only"/rel).exists():add(src,Path("kit/inputs/anchor_only")/rel)
        for nm in ("raw_train_ir.npz","raman_train.npy","raman_mask_train.npy","dec7work/verification/check_mixtures.py","physics_identity.csv"):
            add(bundle/nm,Path("kit/inputs/anchor_only")/nm)
        bundle_arc=Path("kit/inputs/anchor_only")
        for p in (bundle/"dec07_physics_check").iterdir():
            if p.suffix in (".py",".json"):add(p,bundle_arc/p.relative_to(bundle))
        meta=Path("dec07audit/runs/v32_independent_preflight/metadata_disposition.csv")
        add(bundle/meta,bundle_arc/meta)
        ids=Path("dec07audit/data/pairs.csv")
        z.writestr((bundle_arc/ids).as_posix(),pd.read_csv(bundle/ids,usecols=["mineral_species","specimen_id","split"]).to_csv(index=False))
        history=base/"runs/autodl/sbx-sprint1-v2-20261208-evidence/sprint1"
        for part in ["observation/measured_window/cost_scores.csv","observation/measured_window/specimen_scores.csv"]:
            add(history/part,Path("execution/provenance/sprint1_inputs")/part)
        for fold in range(4):
            part=f"observation/measured_window/fold{fold}/proxy.npz"
            add(history/part,Path("execution/provenance/sprint1_inputs")/part)
            part=f"A/seed-2026/F3/fold{fold}/static_event_beta.npy"
            add(history/part,Path("execution/provenance/sprint1_inputs")/part)
    with ZipFile(temp) as z:
        evidence=json.loads(z.read("execution/lock.json"))
        assert evidence["neural_arm"]==lock["neural_arm"]
        assert len(pd.read_csv(z.open("execution/reports/confirmation_contrasts.csv")))==6
    from .verify_review_zip import verify
    review=run/"reports/review"
    receipt=verify(temp,review)
    receipt["archive"]=final.name
    write_json(review/"offline_package_check.json",receipt)
    with ZipFile(temp,"a",ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for name in receipts:z.write(review/name,"execution/reports/review/"+name)
    os.replace(temp,final)
    return final


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args()
    print(package(a.run))

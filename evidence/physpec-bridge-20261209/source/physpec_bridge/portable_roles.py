"""Resolve the real ten-role deployment against the files actually included in a review package."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile

import numpy as np


DEPLOY = "result/deployment"
MANIFEST = DEPLOY + "/portable_roles.json"
KIT = "inputs/dec07audit/work/s0-v32-20261202/SpectroGen_S0"
TRAIN = KIT + "/train_with_source_params.npz"
ASSIGNMENTS = "inputs/dec07audit/runs/autodl/s1-r1-seed2026-20261202/first_round/assignments.csv"
OOF_B = "archive/provenance/frozen_baselines/seed-2026/b.npz"
WEIGHT_RECEIPTS = "result/final_side/frozen_weight_receipts.csv"
IR_REPLAY = "result/final_side/full88_ir_only_replay.csv"
CLASSIC = ("PLS2", "1D-CNN-Bridge", "1D-VAE", "1D-ResUNet")
ACTION = ("locked_neural", "no_action_same_c_g", "no_query_same_capacity")
ROLES = ("locked_neural", "locked_simple", "B", "B_G", "no_action_same_c_g",
         "no_query_same_capacity") + CLASSIC
RUNTIME = ["physpec_bridge/"+name+".py" for name in
           ("external_predict","external","models","training","calibration","classic_deploy",
            "classic","classic_neural","report","asset","geometry","features","actions","candidates")]
RUNTIME += ["specbridge_v2/"+name+".py" for name in ("data","scoring","train","training","model")]
RUNTIME += ["specbridgex/"+name+".py" for name in ("shared","a_data","a_dictionary","a_release")]
RUNTIME += ["scripts/sbx_training_ops.py"]


def archive_name(value):
    s = str(value).replace("\\", "/")
    p = PurePosixPath(s)
    if not s or p.is_absolute() or PureWindowsPath(s).drive or ".." in p.parts or str(p) == ".":
        raise ValueError(f"Expected an archive-root-relative file name, got {s!r}")
    return p.as_posix()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def assert_source_suffix(raw, suffix):
    parts = PurePosixPath(str(raw).replace("\\", "/")).parts
    need = PurePosixPath(suffix).parts
    if ".." in parts or tuple(parts[-len(need):]) != need:
        raise ValueError(f"Registered role path {raw!r} disagrees with expected identity {suffix!r}")


def input_identity(path):
    with np.load(path, allow_pickle=False) as z:
        ids, species = z["sample_id"].astype(str), z["species"].astype(str)
        if (len(ids) != 160 or len(set(ids)) != 160 or len(set(species)) != 88
                or set(z["split"]) != {"train"} or not np.array_equal(z["ir_axis"], np.arange(374,4002,2))
                or not np.array_equal(z["raman_axis"], np.arange(180,1430,2))):
            raise ValueError("Training-library identity or axis is inconsistent with the 88-species deployment")
    return ids, species


def check_frozen(path, variant, ids, species):
    meta = load_json(path)
    if (meta["variant"] != variant or meta["seed"] != 2026 or meta["codec"] != "stripe"
            or meta["checkpoint"] != "epoch_200/model.pth" or set(meta["train_ids"]) != set(ids)
            or set(meta["train_species"]) != set(species)
            or not np.array_equal(meta["ir_axis"], np.arange(374,4002,2))
            or not np.array_equal(meta["raman_axis"], np.arange(180,1430,2))):
        raise ValueError(f"Frozen {variant} contract disagrees with its role or training library")
    return meta


def check_library(path, ids, method, action):
    with np.load(path, allow_pickle=False) as z:
        rows = z["fit_rows"]
        if (not np.issubdtype(rows.dtype,np.integer) or not np.array_equal(np.sort(rows),np.arange(len(ids)))
                or not np.array_equal(z["fit_ids"],ids[rows]) or str(z["method"]) != method):
            raise ValueError(f"Mismatched donor library at {path}")
        shapes = {"background":(625,), "scale_mu":(7,), "scale_sd":(7,), "scale_b":(8,)}
        if method == "S4":
            shapes.update(ranker_mu=(7,),ranker_sd=(7,),ranker_coef=(7,),ranker_intercept=())
        if action:
            if int(z["format"]) != 1 or int(z["seed"]) != 2026:
                raise ValueError(f"Unregistered fitted library at {path}")
            shapes.update(basis=(20,1814),proto=(48,4))
        else:
            shapes["B_area"] = ()
        for key,shape in shapes.items():
            arr = z[key]
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Malformed {key} in {path}")


def check_pls(path):
    with np.load(path,allow_pickle=False) as z:
        active, ys = z["active"],z["ysupport"]
        nx, ny = int(np.count_nonzero(active)),int(np.count_nonzero(ys))
        fields = {"active":(1814,), "fill":(1814,), "background":(625,), "ysupport":(625,),
                  "xmean":(nx,), "xscale":(nx,), "linear":(nx,ny), "bias":(ny,)}
        for k,shape in fields.items():
            if z[k].shape!=shape or not np.isfinite(z[k]).all():
                raise ValueError(f"Malformed portable PLS2 coefficient {k}")
        if int(z["rank"]) not in (2,4,8,12,16) or nx==0 or ny==0 or np.any(z["xscale"]<=0):
            raise ValueError("Invalid PLS2 rank, support or input scale")
        return int(z["rank"])


def build_manifest(resolve):
    # Resolve through the packaging membership map, never through the training host.
    roles_file = DEPLOY + "/roles.json"
    contract = load_json(resolve(roles_file))
    lock_file = "result/lock_physpec.json"
    lock = load_json(resolve(lock_file))
    registered = contract["roles"]
    if set(registered)!=set(ROLES) or contract["seed"]!=2026 or contract["fit_species"]!=88:
        raise ValueError(f"Invalid deployment registration: roles={sorted(registered)}")
    shared = [roles_file, lock_file, "configs/physpec_bridge_final.yaml",
              "physpec_bridge/external_predict.py", "result/external_registry.csv",
              "result/external/registration_status.json"]
    ids, species = input_identity(resolve(TRAIN))
    model_names = {"locked_neural":lock["neural_arm"], "no_action_same_c_g":lock["neural_arm"],
                   "no_query_same_capacity":lock["no_query_arm"], "locked_simple":lock["simple_arm"]}
    roles = {}
    for role in ROLES:
        files, evidence, needs = {}, [], []
        if role in ("B","B_G"):
            variant = "BG" if role=="B_G" else "B"
            prefix = f"archive/full_baselines/{variant}"
            name = prefix + "/frozen.json"
            raw = str(registered[role]).replace("\\","/")
            if not raw.endswith(name):
                assert_source_suffix(raw,f"{variant}_full/full/frozen.json")
            frozen = check_frozen(resolve(name),variant,ids,species)
            files.update(contract=name,checkpoint=prefix+"/"+frozen["checkpoint"],
                         predict_script=KIT+"/gpu_predict_ir.py",raster_codec=KIT+"/gpu_codec.py",
                         architecture=KIT+"/stage0_gpu.py",pinned_source=KIT+"/gpu_upstream_74869bf.py")
            evidence.extend([WEIGHT_RECEIPTS,IR_REPLAY])
            entry=name
        elif role in CLASSIC:
            assert_source_suffix(registered[role],"deployment/classic/"+role)
            entry=f"{DEPLOY}/classic/{role}"
            files.update(contract=entry+"/deploy.json",static_publisher_beta=entry+"/beta.npy",
                         inference_source="physpec_bridge/classic_deploy.py",release_source="physpec_bridge/classic.py")
            meta=load_json(resolve(files["contract"]))
            if (meta["model"]!=role or meta["seed"]!=2026 or meta["train_species"]!=88
                    or meta["train_specimens"]!=len(ids) or meta["external_adaptation"] is not False
                    or set(meta["static_slots"])!={"fp100","fp130"}
                    or any(type(i)!=int or not 0<=i<22 for i in meta["static_slots"].values())):
                raise ValueError(f"Invalid 88-species static publication contract for {role}")
            beta=np.load(resolve(files["static_publisher_beta"]),allow_pickle=False)
            if not np.isfinite(beta).all() or beta.size==0:
                raise ValueError(f"Invalid calibrated static publisher coefficients for {role}")
            evidence.extend([entry+"/selection.csv",entry+"/static_selection.csv"])
            if role=="PLS2":
                files["regression_coefficients"]=entry+"/pls_coefficients.npz"
                if check_pls(resolve(files["regression_coefficients"]))!=meta["rank"]:
                    raise ValueError("PLS2 selection and fitted coefficients disagree")
            else:
                files.update(checkpoint=entry+"/model.pt",architecture="physpec_bridge/classic_neural.py")
                evidence.append(entry+"/deploy_curve.csv")
        else:
            arm=model_names[role]
            if archive_name(arm)!=arm or "/" in arm:raise ValueError(f"Unsafe arm name: {arm!r}")
            assert_source_suffix(registered[role],"deployment/"+arm)
            entry=DEPLOY+"/"+arm
            files.update(contract=entry+"/deploy.json",library=entry+"/library.npz",
                         training_library=TRAIN,training_assignments=ASSIGNMENTS,development_oof_B=OOF_B)
            meta=load_json(resolve(files["contract"]))
            if (meta["arm"]!=arm or meta["fit_species"]!=88 or meta["external_adaptation"] is not False
                    or set(meta["release"])!={"fp100","fp130"}):
                raise ValueError(f"Invalid registered donor deployment for {role}")
            for point, workpoint in meta["release"].items():
                if workpoint["c_base"] not in (.92,1.) or not np.isfinite(workpoint["g"]) or workpoint["g"]<=0:
                    raise ValueError(f"Invalid frozen donor amplitude in {role}/{point}")
            if role in ACTION:
                query = "none" if role=="no_query_same_capacity" else "full"
                if (meta["query"]!=query or set(meta["fit_ids"])!=set(ids)
                        or meta["checkpoint"]!=f"step{meta['step']}.pt" or meta["step"] not in (250,500,750)):
                    raise ValueError(f"Invalid action-head identity: {role}")
                method=lock["neural"]["foundation"].split("_")[0]
                for point,workpoint in meta["release"].items():
                    tau=workpoint["tau"]
                    if (workpoint["w_mse"] not in (.25,.75) or not 0<=int(workpoint["slot"])<24
                            or (tau!="ALL_OFF" and (not np.isfinite(float(tau)) or float(tau)<0))):
                        raise ValueError(f"Invalid calibrated action gate for {role}/{point}")
                files.update(checkpoint=entry+"/"+meta["checkpoint"],architecture="physpec_bridge/models.py",
                             scorer="physpec_bridge/training.py",assets="physpec_bridge/asset.py",
                             calibration="physpec_bridge/calibration.py",renderer="physpec_bridge/actions.py")
                evidence.extend([entry+"/training_step_choice.csv",entry+"/training_curve.csv",
                                 entry+"/fp100_oof_grid.csv",entry+"/fp130_oof_grid.csv"])
                needs=["B"]
            else:
                method=arm.split("_")[0]
                files["assets"]="physpec_bridge/asset.py"
                if arm.endswith("_B10"):needs=["B"]
            check_library(resolve(files["library"]),ids,method,role in ACTION)
        roles[role]=dict(entry=entry,files=files,evidence=evidence,requires_roles=needs,
                         action_policy="all_off" if role=="no_action_same_c_g" else "registered")
        for name in list(files.values())+evidence:resolve(name)
    if roles["no_action_same_c_g"]["entry"]!=roles["locked_neural"]["entry"]:
        raise ValueError("No-action readout references a different neural deployment")
    check_baseline_receipts(resolve(WEIGHT_RECEIPTS),resolve(IR_REPLAY))
    for name in shared + RUNTIME:resolve(name)
    return dict(schema="physpec-portable-deployment-1.1",paths_relative_to="extracted_package_root",
                seed=2026,fit_species=88,fit_specimens=len(ids),shared_evidence=shared,roles=roles,
                inference_sources=RUNTIME,seeds={"2026":{"b":OOF_B}},cohort_bundle="inputs")


def check_baseline_receipts(checkpoints,replay):
    with Path(checkpoints).open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["fold"]=="full88"]
    if ({r["arm"] for r in rows}!={"B","BG"} or len(rows)!=2 or
            any(r["state"]!="verified_checkpoint_roster_and_shape" or int(r["fit_species"])!=88
                or int(r["fit_specimens"])!=160 or int(r["seed"])!=2026 for r in rows)):
        raise ValueError("Full-cohort frozen checkpoint receipts incomplete")
    with Path(replay).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    groups={r:{x["sample_id"] for x in rows if x["variant"]==r} for r in ("B","BG")}
    if (not groups["B"] or groups["B"]!=groups["BG"] or len(rows)!=2*len(groups["B"])
            or any(int(r["bins"])!=625 or int(r["training_species"])!=88 or int(r["seed"])!=2026
                   or r["external_Raman_access"].lower()!="false" or not np.isfinite(float(r["max_abs_error"])) for r in rows)):
        raise ValueError("Paired B/B_G IR-only replay receipts incomplete")


def write_portable_roles(run,members):
    """Validate source and archive membership before creating result/deployment/portable_roles.json."""
    mapping={}
    for source,name in members:
        key=archive_name(name)
        path=Path(source)
        if key in mapping and mapping[key].resolve()!=path.resolve():
            raise ValueError(f"Two different source files claim {key}")
        mapping[key]=path
    def resolve(name):
        key=archive_name(name)
        if key not in mapping or not mapping[key].is_file() or mapping[key].stat().st_size==0:
            raise FileNotFoundError(f"Deployment dependency absent from package: {key}")
        return mapping[key]
    manifest=build_manifest(resolve)
    dest=Path(run)/"deployment/portable_roles.json"
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=dest.parent,delete=False) as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
        temp=f.name
    os.replace(temp,dest)
    return dest


def verify_portable_roles(package_root):
    """Verify moved assets against their real registry, fit identities and calibration receipts."""
    root=Path(package_root).resolve()
    def resolve(name):
        p=(root/archive_name(name)).resolve()
        if root not in p.parents or not p.is_file():
            raise FileNotFoundError(f"Missing in-package deployment dependency: {name}")
        return p
    manifest=load_json(resolve(MANIFEST))
    if build_manifest(resolve)!=manifest:
        raise ValueError("Portable deployment manifest differs from reconstructed role registrations")
    return {role:str((root/info["entry"]).resolve()) for role,info in manifest["roles"].items()}


def verify_zip_roles(archive):
    """Verify named dependencies against the ZIP directory without loading multi-GB weights."""
    with ZipFile(archive) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError("Duplicate package member name")
        data=json.loads(z.read(MANIFEST))
        if set(data["roles"])!=set(ROLES):raise ValueError("Incomplete portable deployment panel")
        for path in data["shared_evidence"]+data["inference_sources"]+[p for role in data["roles"].values()
                                                for p in list(role["files"].values())+role["evidence"]]:
            info=z.getinfo(archive_name(path))
            if info.is_dir() or not info.file_size:raise ValueError(f"Empty deployment dependency {path}")
    return len(data["roles"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    kind=p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--package-root",type=Path)
    kind.add_argument("--zip",type=Path)
    a=p.parse_args()
    print(verify_zip_roles(a.zip) if a.zip else json.dumps(verify_portable_roles(a.package_root),indent=2))

#!/usr/bin/env python3
"""SpectroGen Stage 0. Sample invocation: python stage0_gpu.py --help.

Use train-only numeric NPZ, the fixed public repository checkout, and the shared fold
function. B uses the actual upstream model and loss. BG reconstructs SI §6.1.
No repository top-level code, network requests or training are run at import time.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
import tempfile

import numpy as np

from gpu_codec import HEIGHT, WIDTH, CODEC_VERSION, read_codec, render_codec

COMMIT = "74869bf8c0db0a0178c769650efff4640b17b198"
BUDGET = {"B":(150,50), "BG":(200,), "B250":(200,50), "B200plus50":(50,)}
COUNTS = {"B":405267203, "BG":404216065, "B250":405267203,"B200plus50":405267203}
LR = 1e-5
BATCH = 8

def get_upstream(repo):
    if repo is None:
        source=Path(__file__).with_name("gpu_upstream_74869bf.py").read_text()
    else:
        source=subprocess.run(["git","-C",str(repo),"show",COMMIT+":train_paras.py"],
                              check=True, capture_output=True, text=True).stdout
    nodes = [node for node in ast.parse(source).body if
             isinstance(node,(ast.ClassDef,ast.FunctionDef))
             and node.name in ("SpectroGen","loss_function")]
    if [node.name for node in nodes] != ["SpectroGen","loss_function"]:
        raise ValueError("Fixed upstream definitions unavailable")
    return compile(ast.Module(body=nodes,type_ignores=[]), "upstream/train_paras.py", "exec")

def make_models(torch, compiled):
    nn,F = torch.nn,torch.nn.functional
    env = {"torch":torch,"nn":nn,"F":F}
    exec(compiled,env)

    class Gaussian(nn.Module):
        """SI §6.1 Gaussian image-only topology, with BCE plus standard normal KL."""
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1,32,3,2,1)
            self.conv2 = nn.Conv2d(32,64,3,2,1)
            self.conv3 = nn.Conv2d(64,128,3,2,1)
            self.conv4 = nn.Conv2d(128,256,3,2,1)
            self.fc1 = nn.Linear(524288,512)
            self.fc_mu = nn.Linear(512,256)
            self.fc_logvar = nn.Linear(512,256)
            self.fc2 = nn.Linear(256,524288)
            self.dropout6 = nn.Dropout(0.25)
            self.deconv1 = nn.ConvTranspose2d(256,128,3,2,1,output_padding=1)
            self.deconv2 = nn.ConvTranspose2d(128,64,3,2,1,output_padding=1)
            self.deconv3 = nn.ConvTranspose2d(64,32,3,2,1,output_padding=1)
            self.deconv4 = nn.ConvTranspose2d(32,1,3,2,1,output_padding=1)

        def forward(self,x):
            for convolution in (self.conv1,self.conv2,self.conv3,self.conv4):
                x = F.relu(convolution(x))
            hidden = F.relu(self.fc1(x.flatten(1)))
            mu,logvar = self.fc_mu(hidden),self.fc_logvar(hidden)
            z = mu + torch.exp(logvar*0.5)*torch.randn_like(mu)
            x = self.dropout6(F.relu(self.fc2(z))).reshape(-1,256,16,128)
            for deconvolution in (self.deconv1,self.deconv2,self.deconv3):
                x = F.relu(deconvolution(x))
            return torch.sigmoid(self.deconv4(x)),mu,logvar

    return {"B":env["SpectroGen"],"B250":env["SpectroGen"],"B200plus50":env["SpectroGen"],"BG":Gaussian},env["loss_function"]

def load_data(path):
    from stage0_common import resolve_folds
    with np.load(path, allow_pickle=False) as stream:
        data = {k: stream[k] for k in stream.files}
    ids = data["sample_id"]
    species = data["species"]
    if ids.ndim!=1 or species.shape!=ids.shape or ids.dtype.kind!="U" or species.dtype.kind!="U":
        raise ValueError("Expected Unicode sample_id and species, one of each per row")
    if len(set(ids))!=len(ids) or any(not v.strip() for v in [*ids,*species]):
        raise ValueError("Duplicate ID or empty ID/species")
    if "split" in data and not np.all(data["split"]=="train"):
        raise ValueError("Stage 0 accepts a training-only cohort")
    data["fold"] = resolve_folds(ids,species,data.get("fold"))
    if set(data["fold"])!=set(range(4)):
        raise ValueError("Need four nonempty, species-disjoint folds numbered 0..3")
    for sp in set(species):
        if len(set(data["fold"][species==sp]))!=1:
            raise ValueError(f"Species crosses folds: {sp}")
    for name in ("ir","raman"):
        axis = data[name+"_axis"]
        arr = data[name]
        if axis.ndim!=1 or axis.size<2 or not np.isfinite(axis).all() or not (np.diff(axis)>0).all():
            raise ValueError(name+" axis must be finite, strictly increasing")
        if arr.shape!=(len(ids),axis.size):
            raise ValueError("Invalid array shape: "+name)
        mask = data.get(name+"_mask",np.isfinite(arr))
        if mask.dtype!=np.dtype(bool) or mask.shape!=arr.shape or not mask.any(1).all() or not np.isfinite(arr[mask]).all():
            raise ValueError("Invalid coverage or measurements: "+name)
        data[name+"_mask"] = mask
    return data

def read_manifest(path,keys,ids):
    if path is None: return None
    with path.open(encoding="utf-8-sig",newline="") as inp:
        rows = list(csv.DictReader(inp))
    table={r["sample_id"]:r for r in rows}
    if len(table)!=len(rows) or set(table)!=set(ids):
        raise ValueError(f"{path}: expect exactly one row per training ID")
    return {k:[(path.parent/table[i][k]).resolve() for i in ids] for k in keys}

def modality_images(data,mod,indices,manifest,codec):
    from PIL import Image
    result = []
    for i in indices:
        if manifest is None:
            result.append(render_codec(codec,data[mod+"_axis"],data[mod][i],data[mod+"_mask"][i]))
        else:
            with Image.open(manifest[mod+"_png"][i]) as im:
                if im.size!=(WIDTH,HEIGHT):
                    raise ValueError("Calibrated image expected at exactly 2048x256")
                pixels=np.array(im.convert("L"))
                repeated=np.all(pixels==pixels[0])
                if codec=="stripe" and not repeated:
                    raise ValueError("Source/training stripe PNG must tile a single row vertically")
                if codec=="curve" and repeated and np.ptp(pixels):
                    raise ValueError("Source/training PNG contains a stripe but curve codec was selected")
                result.append(pixels)
    return np.stack(result)[:,None,:,:]

def with_boundary_adapter(data, modalities):
    """Project-only reconstruction of axis-end features on resampled grids, not author TXT."""
    from scipy.signal import find_peaks, peak_widths
    for mod in modalities:
        axis=data[mod+"_axis"]
        key={"ir":"src_params_raw","raman":"tgt_params_raw"}[mod]
        rows=[]
        for m in data[mod+"_mask"]:
            if np.count_nonzero(m)<2 or not np.all(axis[m]>0):
                raise ValueError("Boundary adapter needs >=2 positive, ascending grid coordinates")
            # Use the observed coordinates only, then one explicit zero after the end.
            # The width is expressed in RESAMPLED observed-point indices.
            col=np.r_[axis[m],0.]
            peak=find_peaks(col,prominence=.02)[0]
            if len(peak)!=1: raise ValueError("Boundary-adapter coordinate peak is not unique")
            rows.append([col[peak[0]],peak_widths(col,peak,rel_height=.5)[0][0]])
        data[key]=np.asarray(rows)
    return data

def feature_mode(args):
    if args.variant=="BG": return "not used"
    if args.adapt_boundary: return "observed-grid boundary adapter"
    return "first column TXT" if args.feature_column_manifest else "provided raw features"

def training_file_identity(args):
    # The orchestrated S0 job reuses one identity across sequential arms and full fits.
    if not hasattr(args,"_data_digest"):
        cache_env = os.environ.get("SPECTROGEN_DATA_IDENTITY_FILE")
        cache = Path(cache_env) if cache_env else None
        identity = {"path": str(args.data.resolve()), "mtime_ns": args.data.stat().st_mtime_ns}
        if cache is not None and cache.exists():
            prior = json.loads(cache.read_text(encoding="utf-8"))
            if any(prior.get(k) != v for k, v in identity.items()):
                raise ValueError("Training input changed since this run was started")
            args._data_digest = prior["digest"]
        else:
            digest = hashlib.sha256()
            with args.data.open("rb") as src:
                for part in iter(lambda:src.read(1024*1024), b""):
                    digest.update(part)
            args._data_digest = digest.hexdigest()
            if cache is not None:
                temporary = cache.with_suffix(".partial")
                temporary.write_text(json.dumps(dict(identity, digest=args._data_digest)), encoding="utf-8")
                os.replace(temporary, cache)
    return args._data_digest

def predecessor(args,data,fold):
    """Manifest check on exactly the trained prophase, never a fresh 200-epoch run."""
    root=args.base_run
    if root is None: raise ValueError("B200plus50 requires --base-run pointing to a completed B run")
    spec=json.loads((root/"protocol.json").read_text())
    expected={"variant":"B","seed":args.seed,"repo_commit":COMMIT,
              "image_manifest":str(args.image_manifest.resolve()) if args.image_manifest else None,
              "feature_manifest":str(args.feature_column_manifest.resolve()) if args.feature_column_manifest else None}
    if "data_identity" in spec:
        expected["data_identity"]=training_file_identity(args)
    else:
        expected.update(data=str(args.data.resolve()),data_mtime_ns=args.data.stat().st_mtime_ns)
    for k,v in expected.items():
        if spec.get(k)!=v: raise ValueError(f"Parent B protocol differs at {k}")
    # An older contract without codec recorded the original project curve adapter.
    if spec.get("codec","curve")!=args.codec or spec.get("raster")!=CODEC_VERSION[args.codec]:
        raise ValueError("Parent checkpoint uses a different image encoding/readout")
    if bool(spec.get("adapt_boundary",False))!=args.adapt_boundary:
        raise ValueError("Parent B used a different feature adapter")
    name="full" if fold is None else f"fold_{fold}"
    loc=root/name
    record=json.loads((loc/"run.json").read_text())
    train=(np.arange(len(data["sample_id"])) if fold is None else np.flatnonzero(data["fold"]!=fold))
    if (record.get("variant")!="B" or record.get("epoch_blocks")!=[150,50] or
        record.get("seed")!=args.seed or record.get("fold")!=fold or
        record.get("train_ids")!=data["sample_id"][train].tolist() or
        record.get("updates")!=200*math.ceil(len(train)/BATCH)):
        raise ValueError("Parent checkpoint provenance disagrees with this fold / seed / sample IDs")
    ck=loc/"epoch_200"/"model.pth"
    if not ck.is_file(): raise FileNotFoundError(ck)
    return ck,record

INFER_RULE="one stochastic forward per query; Blake2b(ID) XOR experiment seed"

def seed_for_query(torch, sample_id, seed):
    key=int.from_bytes(hashlib.blake2b(str(sample_id).encode(),digest_size=8).digest(),"little")
    torch.cuda.manual_seed_all((key ^ int(seed)) % (2**63-1))

def raw_features(data,mod,indices,manifest):
    from scipy.signal import find_peaks,peak_widths
    if manifest is None:
        key = {"ir":"src_params_raw","raman":"tgt_params_raw"}[mod]
        if key not in data or data[key].shape!=(len(data["sample_id"]),2):
            raise ValueError(f"Need {key}[N,2] or --feature-column-manifest (see --help)")
        raw = data[key][indices]
    else:
        rows=[]
        for idx in indices:
            path = manifest[mod+"_txt"][idx]
            col = np.loadtxt(path,delimiter=",",ndmin=2)[:,0]
            peaks,_ = find_peaks(col,prominence=.02)
            if len(peaks)!=1:
                raise ValueError(f"{path}: upstream returns {2*len(peaks)} features; two are required. Verify source representation.")
            rows.append((col[peaks[0]],peak_widths(col,peaks,rel_height=.5)[0][0]))
        raw=np.asarray(rows)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite upstream features")
    low=np.array([700.0332,168.96417954190701])
    high=np.array([4001.569,941.4534680476987])
    return ((raw-low)/(high-low)).astype(np.float32)

def save_state(torch,model,path):
    tmp=path.with_suffix(".partial")
    torch.save(model.state_dict(),tmp)
    os.replace(tmp,path)

def fit_block(torch,model,loss_b,variant,dataset,device,epochs,shuffle_rng,loss_log):
    # No optimizer is shared across calls. Data order advances via one dedicated RNG.
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    loader=torch.utils.data.DataLoader(dataset,batch_size=BATCH,shuffle=True,generator=shuffle_rng)
    for _ in range(epochs):
        model.train()
        loss_sum=0.
        for batch in loader:
            x,y = [v.to(device,dtype=torch.float32)/255 for v in batch[:2]]
            optimizer.zero_grad(set_to_none=True)
            if variant=="BG":
                pred,mu,logvar=model(x)
                loss=torch.nn.functional.binary_cross_entropy(pred,y,reduction="sum")-0.5*torch.sum(
                    1+logvar-mu.square()-logvar.exp())
            else:
                src,tgt = [v.to(device) for v in batch[2:]]
                pred,vec,mu,logvar,seq=model(x,src)
                loss=loss_b(pred,vec,y,tgt,mu,logvar,seq)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training objective")
            loss.backward()
            optimizer.step()
            loss_sum+=loss.detach().item()
        loss_log.append(loss_sum/len(dataset))
    model.zero_grad(set_to_none=True)

def write_npz(path,**fields):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial", delete=False) as out:
        tmp=Path(out.name)
        try:
            np.savez_compressed(out,**fields)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,path)

def fold_run(args,torch,classes,loss_b,data,fold,image_paths,feature_paths):
    variant = args.variant
    full=fold is None
    dest=args.out/("full" if full else f"fold_{fold}")
    train=np.arange(len(data["sample_id"])) if full else np.flatnonzero(data["fold"]!=fold)
    valid=np.array([],dtype=int) if full else np.flatnonzero(data["fold"]==fold)
    inherited=predecessor(args,data,fold) if variant=="B200plus50" else None
    dest.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda")
    seed=args.seed+(9091 if full else 1009*fold)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model=classes[variant]().to(device)
    params=sum(p.numel() for p in model.parameters())
    if params!=COUNTS[variant]:
        raise ValueError(f"Architecture mismatch: {params}")
    inputs=[modality_images(data,mod,train,image_paths,args.codec) for mod in ("ir","raman")]
    if variant!="BG":
        inputs.extend(raw_features(data,mod,train,feature_paths) for mod in ("ir","raman"))
    dataset=torch.utils.data.TensorDataset(*(torch.from_numpy(a) for a in inputs))
    if inherited:
        state=torch.load(inherited[0],map_location="cpu",weights_only=True)
        model.load_state_dict(state,strict=True)
        del state
        # Separate, documented stream for the added phase. Parent Adam is reset.
        torch.cuda.manual_seed_all(seed+200001)
    shuffle_rng=torch.Generator().manual_seed(seed+(200001 if inherited else 0))
    epochs=BUDGET[variant]
    loss_log=[]
    state_files=[]
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    for phase,count in enumerate(epochs):
        if phase:
            # Strict load from the predecessor trained in this very fold on this branch.
            # Release the old module before allocation. Optimizer state is not loaded.
            del model
            model=classes[variant]().to(device)
            state=torch.load(state_files[-1],map_location="cpu",weights_only=True)
            model.load_state_dict(state,strict=True)
            del state
        fit_block(torch,model,loss_b,variant,dataset,device,count,shuffle_rng,loss_log)
        total=(200 if inherited else 0)+sum(epochs[:phase+1])
        snapshot=dest/f"epoch_{total}"
        snapshot.mkdir()
        state_files.append(snapshot/"model.pth")
        save_state(torch,model,state_files[-1])
    torch.cuda.synchronize()
    training_seconds=time.monotonic()-t0
    t0=time.monotonic()
    torch.cuda.manual_seed_all(seed+100000)
    model.eval()
    out=[]
    readability=[]
    if not full:
        ir_valid=modality_images(data,"ir",valid,image_paths,args.codec)
        if variant!="BG":
            src=raw_features(data,"ir",valid,feature_paths)
        with torch.inference_mode():
            for j,idx in enumerate(valid):
                seed_for_query(torch,data["sample_id"][idx],args.seed)
                x=torch.from_numpy(ir_valid[j:j+1]).to(device,dtype=torch.float32)/255
                if variant=="BG":
                    prediction=model(x)[0]
                else:
                    query=torch.from_numpy(src[j:j+1]).to(device)
                    prediction=model(x,query)[0]
                y,flag=read_codec(args.codec,data["raman_axis"],prediction[0,0].cpu().numpy())
                out.append(y)
                readability.append(flag)
    torch.cuda.synchronize()
    infer_seconds=time.monotonic()-t0
    record={"variant":variant,"epoch_blocks":epochs,"updates":sum(epochs)*math.ceil(len(train)/BATCH),
            "seed":args.seed,"fold_seed":seed,"fold":fold,"parameters":params,"batch":BATCH,"lr":LR,
            "train_ids":data["sample_id"][train].tolist(),"heldout_ids":data["sample_id"][valid].tolist(),
            "optimizer":"fresh Adam per block","inference":INFER_RULE,
            "source_commit":COMMIT,"codec":args.codec,"codec_version":CODEC_VERSION[args.codec],
            "image_mode":"calibrated PNG" if image_paths else "project "+args.codec+" raster",
            "feature_mode":feature_mode(args),
            "loss_per_sample":loss_log,"train_seconds_incl_checkpoints":training_seconds,
            "inference_and_read_seconds":infer_seconds,"peak_allocated_GPU_bytes":torch.cuda.max_memory_allocated(),
            "gpu":torch.cuda.get_device_name(),"pytorch":str(torch.__version__),"cuda":torch.version.cuda,
            "python":platform.python_version(),"checkpoints":[str(p.relative_to(dest)) for p in state_files]}
    record.update(parent_checkpoint=str(inherited[0].resolve()) if inherited else None,
                  total_epoch_blocks=([150,50] if inherited else [])+list(epochs),
                  total_updates=(inherited[1]["updates"] if inherited else 0)+record["updates"],
                  inherited_train_seconds=(inherited[1]["train_seconds_incl_checkpoints"] if inherited else 0.0))
    (dest/"run.json").write_text(json.dumps(record,ensure_ascii=False,indent=2))
    if full:
        # No evaluation spectra are present. Save the exact model/input contract alongside it.
        contract=dict(variant=variant,seed=args.seed,source_commit=COMMIT,
            checkpoint=str(state_files[-1].relative_to(dest)),feature_mode=feature_mode(args),
            image_mode=record["image_mode"],codec=args.codec,codec_version=CODEC_VERSION[args.codec],ir_axis=data["ir_axis"].tolist(),
            raman_axis=data["raman_axis"].tolist(),train_ids=record["train_ids"],
            train_species=sorted(set(map(str,data["species"]))),total_updates=record["total_updates"],inference=INFER_RULE)
        (dest/"frozen.json").write_text(json.dumps(contract,ensure_ascii=False,indent=2))
        print(f"{variant}: full refit frozen at {dest}",flush=True)
        return
    write_npz(dest/"pred.npz",sample_id=data["sample_id"][valid],species=data["species"][valid],
              fold=data["fold"][valid],raman_axis=data["raman_axis"],pred=np.stack(out),
              raman_mask=data["raman_mask"][valid],readable=np.stack(readability),missing_fraction=0.,
              variant=variant,seed=args.seed,inference_rule=INFER_RULE,codec=args.codec,codec_version=CODEC_VERSION[args.codec])
    print(f"{variant} fold {fold}: {len(valid)} held-out predictions",flush=True)

def collect(args,data):
    parts=[]
    for fold in range(4):
        with np.load(args.out/f"fold_{fold}"/"pred.npz",allow_pickle=False) as f:
            part={k:f[k] for k in f.files}
        expected=np.flatnonzero(data["fold"]==fold)
        if (part["variant"].item()!=args.variant or part["seed"].item()!=args.seed or
            not np.array_equal(part["sample_id"],data["sample_id"][expected]) or
            not np.array_equal(part["species"],data["species"][expected]) or
            not np.array_equal(part["fold"],data["fold"][expected]) or
            not np.array_equal(part["raman_axis"],data["raman_axis"]) or
            not np.array_equal(part["raman_mask"],data["raman_mask"][expected]) or
            part["pred"].shape!=data["raman_mask"][expected].shape or
            not np.isfinite(part["pred"]).all()):
            raise ValueError(f"Cannot combine incompatible export from fold {fold}")
        parts.append(part)
    codecs={p["codec"].item() if "codec" in p else "curve" for p in parts}
    versions={p["codec_version"].item() if "codec_version" in p else CODEC_VERSION["curve"] for p in parts}
    if codecs!={args.codec} or versions!={CODEC_VERSION[args.codec]}:
        raise ValueError("Cannot merge folds using a different image codec or version")
    rules={str(p["inference_rule"].item()) if "inference_rule" in p else "legacy batch sequence" for p in parts}
    if len(rules)!=1:raise ValueError("Cannot merge folds using different random-draw protocols")
    ids=np.concatenate([p["sample_id"] for p in parts])
    lookup={key:i for i,key in enumerate(ids)}
    order=[lookup[key] for key in data["sample_id"]]
    merged={k:np.concatenate([p[k] for p in parts])[order] for k in
            ("sample_id","species","fold","pred","raman_mask","readable")}
    out=args.out/{"B":"b_oof.npz","BG":"bg_oof.npz","B250":"b250_oof.npz","B200plus50":"b200plus50_oof.npz"}[args.variant]
    write_npz(out,**merged,raman_axis=data["raman_axis"],missing_fraction=0.,
              variant=args.variant,seed=args.seed,inference_rule=rules.pop(),codec=args.codec,codec_version=CODEC_VERSION[args.codec])
    print(out)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data",required=True,type=Path,help="Training-only NPZ (see kit README)")
    p.add_argument("--repo",type=Path,help="Optional local allthingsraman/Raman-generation checkout; default uses bundled verbatim declarations at the pinned commit")
    p.add_argument("--out",required=True,type=Path,help="One new or resumable directory per branch/dataset/seed")
    p.add_argument("--variant",choices=BUDGET,default="B",help="B=150+50; BG=200; B250=independent 200+50; B200plus50=existing trained B then 50")
    p.add_argument("--codec",choices=CODEC_VERSION,default="stripe",help="stripe=historical row tiling on common-axis spectra; curve=project line-chart comparator.")
    p.add_argument("--base-run",type=Path,help="Completed, matching B run for B200plus50 only.")
    p.add_argument("--full-fit",action="store_true",help="Refit all training species; produce full/frozen.json, without evaluation.")
    p.add_argument("--adapt-boundary",action="store_true",help="Project adapter: two endpoint features on observed common-grid coordinates with terminal zero.")
    p.add_argument("--fold",type=int,choices=range(4),help="Process only this fold, else all four")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--feature-column-manifest",type=Path,help="CSV sample_id,ir_txt,raman_txt; relative to CSV. Alternative to unnormalized src_params_raw,tgt_params_raw[N,2].")
    p.add_argument("--image-manifest",type=Path,help="CSV sample_id,ir_png,raman_png; 256x2048 grayscale images calibrated to the selected codec and common physical axes")
    p.add_argument("--preflight",action="store_true",help="Check data, fold disjointness, render/reader and pinned source; no torch import or training")
    p.add_argument("--collect",action="store_true",help="Merge four existing complete fold exports; no torch or repo required")
    args=p.parse_args()
    if args.full_fit and (args.fold is not None or args.collect):
        p.error("--full-fit is incompatible with --fold and --collect")
    if args.adapt_boundary and (args.variant=="BG" or args.feature_column_manifest is not None):
        p.error("Choose only one B feature representation; BG uses none.")
    if args.variant=="B200plus50" and not args.collect and args.base_run is None:
        p.error("B200plus50 needs --base-run")
    if args.base_run and args.variant!="B200plus50":p.error("--base-run is for B200plus50 only")
    data=load_data(args.data)
    if args.adapt_boundary:with_boundary_adapter(data,("ir","raman"))
    if args.collect:
        collect(args,data)
        return
    compiled=get_upstream(args.repo)
    imgs=read_manifest(args.image_manifest,("ir_png","raman_png"),data["sample_id"])
    feats=read_manifest(args.feature_column_manifest,("ir_txt","raman_txt"),data["sample_id"])
    if args.variant!="BG" and feats is None:
        for k in ("src_params_raw","tgt_params_raw"):
            if k not in data or data[k].shape!=(len(data["sample_id"]),2):
                raise ValueError(f"Missing {k}[N,2] and original-column TXT manifest; current data can run BG.")
    if args.preflight:
        if args.variant=="B200plus50":
            for fid in ([None] if args.full_fit else ([args.fold] if args.fold is not None else range(4))):
                predecessor(args,data,fid)
        for mod in ("ir","raman"):
            for i in range(len(data["sample_id"])):
                pix=modality_images(data,mod,[i],imgs,args.codec)[0,0]/255.
                read_codec(args.codec,data[mod+"_axis"],pix)
            if args.variant!="BG":
                raw_features(data,mod,np.arange(len(data["sample_id"])),feats)
        print(f"Preflight passed: {len(data['sample_id'])} rows; species per fold:",
              [len(set(data["species"][data["fold"]==f])) for f in range(4)])
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for full training. Use --preflight on CPU.")
    classes,loss_b=make_models(torch,compiled)
    args.out.mkdir(parents=True,exist_ok=True)
    provenance={"data":str(args.data.resolve()),"data_identity":training_file_identity(args),"variant":args.variant,"seed":args.seed,
                "data_mtime_ns":args.data.stat().st_mtime_ns,"repo_commit":COMMIT,
                "full_fit":args.full_fit,"inference_rule":INFER_RULE,"base_run":str(args.base_run.resolve()) if args.base_run else None,
                "adapt_boundary":args.adapt_boundary,"image_manifest":str(args.image_manifest.resolve()) if args.image_manifest else None,
                "feature_manifest":str(args.feature_column_manifest.resolve()) if args.feature_column_manifest else None,
                "codec":args.codec,"raster":CODEC_VERSION[args.codec],"missing_fraction":0}
    run_spec=args.out/"protocol.json"
    # Publish complete metadata atomically even when folds are launched simultaneously.
    with tempfile.NamedTemporaryFile(mode="w",dir=args.out,delete=False) as f:
        json.dump(provenance,f,indent=2)
        temporary_spec=Path(f.name)
    try:
        os.link(temporary_spec,run_spec)
    except FileExistsError:
        if json.loads(run_spec.read_text())!=provenance:
            raise ValueError("Output directory contains a different protocol; select a new --out")
    finally:
        temporary_spec.unlink(missing_ok=True)
    for fold in ([None] if args.full_fit else ([args.fold] if args.fold is not None else range(4))):
        path=args.out/("full" if fold is None else f"fold_{fold}")
        if (path/("frozen.json" if fold is None else "pred.npz")).exists():
            print("Already exported",path,flush=True)
            continue
        if path.exists():
            raise FileExistsError(f"Incomplete or concurrent fold at {path}; after the prior process exits, move its directory aside to retry this fold")
        fold_run(args,torch,classes,loss_b,data,fold,imgs,feats)
    if not args.full_fit and all((args.out/f"fold_{f}"/"pred.npz").is_file() for f in range(4)):
        collect(args,data)

if __name__=="__main__":
    main()

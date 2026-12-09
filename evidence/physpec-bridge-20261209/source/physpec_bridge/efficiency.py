"""Live end-to-end and cached inference timing using the frozen fold-0 publication rules."""
import argparse
import gc
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from specbridge_v2.scoring import write_table


def frozen_checkpoint(bundle,variant,seed=2026,fold=0):
    project=Path(os.environ.get("PHYSPEC_PROJECT","/root/autodl-tmp/Work_for_SCI"))
    env={"B":"SBX_B_WEIGHTS","BG":"SBX_BG_WEIGHTS","B200plus50":"SBX_B250_WEIGHTS"}
    roots=[Path.cwd()/"runs/autodl",project/"runs/autodl",Path(bundle)/"dec07audit/runs/autodl"]
    if variant=="B200plus50":
        for root in list(roots):
            for pointer in root.glob("s0-b200plus50-*/checkpoint_root.txt"):
                store=Path(pointer.read_text(encoding="utf8").strip())
                if store.is_absolute():
                    roots.append(store/"stripe"/f"seed-{seed}"/variant)
        roots.append(project/"weights")
    if os.environ.get(env[variant]):
        roots.insert(0,Path(os.environ[env[variant]]))
    scope="full" if fold is None else f"fold_{fold}"
    token=variant+("_full" if fold is None else "")
    suffix=Path(scope)/("epoch_250" if variant=="B200plus50" else "epoch_200")/"model.pth"
    for root in roots:
        for loc in [root/suffix,root/token/suffix,*root.glob(f"s0-*/stripe/seed-{seed}/{token}/{suffix.as_posix()}")]:
            if not loc.is_file():
                continue
            manifest=loc.parents[1]/"run.json"
            if not manifest.is_file():
                continue
            rec=json.loads(manifest.read_text(encoding="utf8"))
            if rec["variant"]==variant and rec["fold"]==fold and rec["seed"]==seed and rec["codec"]=="stripe":
                return loc
    raise FileNotFoundError(f"Frozen {variant} seed {seed} {scope} epoch checkpoint is unavailable")


class FrozenRaster:
    """Preload only the registered net. A timed call includes stripe encoding/decoding."""
    def __init__(self,kit,checkpoint,variant,device,seed=2026):
        if str(kit) not in sys.path:
            sys.path.insert(0,str(kit))
        from stage0_gpu import get_upstream, make_models, COUNTS
        classes,_=make_models(torch,get_upstream(None))
        self.net=classes[variant]().to(device)
        self.net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
        self.net.eval().requires_grad_(False)
        self.variant,self.device,self.seed=variant,device,seed
        self.params=sum(p.numel() for p in self.net.parameters())
        assert self.params==COUNTS[variant]

    @torch.inference_mode()
    def __call__(self,x,m,raw,sid):
        from stage0_gpu import seed_for_query,raw_features
        from gpu_codec import render_codec,read_codec
        from .geometry import IR,RAMAN
        seed_for_query(torch,sid,self.seed)
        pixels=render_codec("stripe",IR,x,m)
        inp=torch.from_numpy(pixels[None,None]).to(self.device,dtype=torch.float32)/255.
        if self.variant=="BG":
            output=self.net(inp)
        else:
            meta=dict(sample_id=np.asarray([sid]),src_params_raw=np.asarray(raw).reshape(1,2))
            src=torch.from_numpy(raw_features(meta,"ir",[0],None)).to(self.device)
            output=self.net(inp,src)
        return read_codec("stripe",RAMAN,output[0][0,0].cpu().numpy())[0]


def size_of_library(d,fit):
    return sum(a[fit].nbytes for a in (d.ir,d.ir_mask,d.raman,d.mask,d.ids,d.species))


def head_release(model,item,w,tau,raw=None):
    from .training import expected_utility
    raw=model([item])[0] if raw is None else raw
    u=expected_utility(raw,w)
    indices=item.choose(item.best_by_k(u,raw[:,1]),u,raw[:,1],tau,3)
    return item.render(indices)


class Benchmark:
    def __init__(self,bundle,run,device):
        from specbridge_v2.data import Cohort
        self.d=Cohort(bundle,2026)
        self.fit=np.flatnonzero(self.d.folds!=0)
        self.rows=np.flatnonzero(self.d.folds==0)
        self.bundle,self.run,self.device=Path(bundle),Path(run),device
        with np.load(self.d.kit/"train_with_source_params.npz",allow_pickle=False) as z:
            self.src=z["src_params_raw"]
        self.results={}
        self.evidence=self.run/'efficiency'/'seed-2026'
        self.evidence.mkdir(exist_ok=True,parents=True)
        self.gpu=torch.cuda.get_device_name(device)
        if "V100" not in self.gpu:
            raise ValueError(f"Expected a V100, got {self.gpu}")
        self.assets={}
        self.raster=None

    def measure(self,method,view,fn,loaded,learned,library,cpu=False,coefficients=0,trace=None):
        from .audit_efficiency import bench
        row=dict(arm=method,mode=view,seed=2026,fold=0,point="original" if view.endswith("_original") else "fp130",dtype="fp32" if not cpu else "CPU reference",
                 loaded_parameters=loaded,trainable_parameters=learned,frozen_parameters=loaded-learned,
                 nonneural_coefficients=coefficients,training_library_bytes=library,blas_threads=1,status="measured")
        self.results.setdefault(method,[]).append(dict(row,**bench(fn,self.rows,"cpu" if cpu else self.device,trace)))
        self.flush(method)

    def flush(self,name):
        write_table(self.evidence/name/"fold0.csv",self.results[name])
        from filelock import FileLock
        with FileLock(str(self.run/".efficiency.lock"),timeout=120):
            tables=[pd.read_csv(p) for p in sorted((self.run/"efficiency").glob("seed-*/*/fold*.csv"))]
            write_table(self.run/"efficiency.csv",pd.concat(tables,ignore_index=True))

    def unavailable(self,name,reason):
        self.results.setdefault(name,[]).append(dict(arm=name,mode="end_to_end",seed=2026,fold=0,
                                                    status="asset_unavailable",reason=str(reason)))
        self.flush(name)

    def online(self,i):
        d=self.d
        return self.raster(d.ir[i],d.ir_mask[i],self.src[i],d.ids[i])

    def base_model(self,key):
        gc.collect()
        torch.cuda.empty_cache()
        return FrozenRaster(self.d.kit,frozen_checkpoint(self.bundle,key),key,self.device)

    @torch.inference_mode()
    def timed_b250(self):
        from specbridge_v2.scoring import write_json
        name="B200plus50"
        ck=frozen_checkpoint(self.bundle,name)
        self.raster=FrozenRaster(self.d.kit,ck,name,self.device)
        manifest=json.loads((ck.parents[1]/"run.json").read_text())
        assert set(manifest["train_ids"])==set(self.d.ids[self.fit])
        archives=[self.d.runs/"s0-b200plus50-20261207/stripe/seed-2026/B200plus50/b200plus50_oof.npz",
                  ck.parents[2]/"b200plus50_oof.npz"]
        archived=next(p for p in archives if p.is_file())
        with np.load(archived,allow_pickle=False) as z:
            m={s:k for k,s in enumerate(z["sample_id"])}
            order=[m[self.d.ids[i]] for i in self.rows]
            assert np.array_equal(z["raman_axis"],self.d.axis) and np.all(z["fold"][order]==0)
            expected=z["pred"][order]
        actual=np.stack([self.online(i) for i in self.rows])
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
        elapsed=[]
        self.measure(name,"end_to_end_original",self.online,self.raster.params,0,0,trace=elapsed)
        write_table(self.run/"final_side/b250_timing_samples.csv",[
            dict(repeat=j+1,sample_id=self.d.ids[self.rows[j%len(self.rows)]],elapsed_ms=t)
            for j,t in enumerate(elapsed)])
        assert len(elapsed)==200
        metric=self.results[name][-1]
        write_json(self.run/"final_side/efficiency_availability_final.json",dict(
            status="measured",arm=name,seed=2026,fold=0,checkpoint=str(ck),archived_predictions=str(archived),
            compared_specimens=len(self.rows),bins=625,max_abs_error=float(np.max(abs(actual-expected))),
            source_pointer="s0-b200plus50-20261207/checkpoint_root.txt",timing_samples="b250_timing_samples.csv",
            device=self.gpu,mode=metric["mode"],warmup=30,repeats=200,p50_ms=metric["p50_ms"],p95_ms=metric["p95_ms"]))

    def neural(self,arm):
        from .asset import Assets
        from .training import Predictor, pack_items, expected_utility
        directory=self.run/"training/seed-2026"/arm/"fold0"
        selected=json.loads((directory/"selected.json").read_text(encoding="utf8"))
        checkpoint=directory/"outer"/f"step{selected['step']}.pt"
        model=Predictor(checkpoint,self.device)
        foundation="S4" if "_S4_" in arm else "S0p"
        if foundation not in self.assets:
            self.assets[foundation]=Assets(self.d,self.fit,foundation,2026,self.run/"asset_cache")
        library=self.assets[foundation]
        release=self.run/"releases/seed-2026"/arm/"fold0/fp130.npz"
        with np.load(release,allow_pickle=False) as z:
            if not np.array_equal(z["sample_id"],self.d.ids[self.rows]):
                raise ValueError(f"Timing chemical roster disagrees for {arm}")
            p={i:(float(z["g"][j]),float(z["c_base"][j]),float(z["w_mse"][j]),float(z["tau"][j])) for j,i in enumerate(self.rows)}
            official=z["pred"]
        reserved=2 if arm.endswith("reserve2") else 1
        def cached_base(fi,i):
            g,c,w,t=p[i]
            return head_release(model,fi.build(g,c,reserve=reserved),w,t)
        d=self.d
        def full(i):
            query=library.external_input(d.ir[i],d.ir_mask[i],self.online(i))
            return cached_base(query,i)
        def validate(x,pred):
            if not np.allclose(x,pred,atol=1e-5,rtol=1e-5):
                raise ValueError(f"Timing service differs from registered prediction for {arm}: {np.max(np.abs(x-pred))}")
        fixture=library.external_input(d.ir[self.rows[0]],d.ir_mask[self.rows[0]],d.b[self.rows[0]])
        validate(cached_base(fixture,self.rows[0]),official[0])
        cached={i:library.external_input(d.ir[i],d.ir_mask[i],d.b[i]) for i in self.rows}
        for fi in cached.values():fi._qfeat=None
        trained=sum(t.numel() for t in model.net.parameters())
        libsize=size_of_library(d,self.fit)+library.basis.nbytes+library.proto.nbytes
        ncoef=sum(v.size for v in library.scale.values())+library.basis.size+library.proto.size
        if library.bank.ranker:ncoef+=sum(np.size(v) for v in library.bank.ranker.values())
        if self.raster is not None:
            validate(full(self.rows[0]),official[0])
            self.measure(arm,"end_to_end",full,trained+self.raster.params,trained,libsize,coefficients=ncoef)
            # Keep a dormant 2D backbone out of the cached and head memory measurements.
            self.raster.net.to("cpu")
            torch.cuda.empty_cache()
        else:
            self.unavailable(arm,"frozen online B unavailable; head and cached foundation measured separately")
        def from_cached(i):
            cached[i]._qfeat=None
            return cached_base(cached[i],i)
        self.measure(arm,"cached_foundation",from_cached,trained,trained,libsize,coefficients=ncoef)
        # Pure GPU head forward on resident packed query/feature tensors, batch 1.
        batches={i:[torch.as_tensor(x,device=self.device) for x in pack_items([fi.build(*p[i][:2],reserve=reserved)],model.state["normalizer"])]
                 for i,fi in cached.items()}
        self.measure(arm,"action_head",lambda i:model.net(*batches[i]),trained,trained,0)
        if self.raster is not None:
            self.raster.net.to(self.device)

    def surgery(self,name):
        import copy
        from specbridge_v2.aux_surgery import fold_geometry,PhysicalRenderer
        root=self.archive/"aux/seed-2026/surgery"/name/"fold0"
        state=torch.load(root/"resume.pt",map_location="cpu",weights_only=False)
        if state["seed"]!=2026 or state["fold"]!=0 or state["step"]!=750:
            raise ValueError("Archived physics checkpoint does not match its protocol")
        d=self.d
        dictionary=dict(raman=d.raman,raman_mask=d.mask,raman_axis=d.axis)
        geom=fold_geometry(dictionary,self.fit)
        torch.manual_seed(2026)
        model=PhysicalRenderer(d.axis,geom).to(self.device)
        need_B=(name=="B-PhysEvo-V2")
        if need_B and self.raster is None:raise FileNotFoundError("Online B unavailable")
        ref=copy.deepcopy(model).requires_grad_(False).eval() if need_B else None
        model.load_state_dict(state["model"],strict=True)
        model.eval().requires_grad_(False)
        with np.load(root/"predictions.npz",allow_pickle=False) as z:
            check=dict(zip(z["sample_id"],z["pred"]))
        def forward(i):
            x=torch.as_tensor(d.ir[i:i+1],device=self.device)
            mask=torch.as_tensor(d.ir_mask[i:i+1],device=self.device)
            result=model(x,mask)
            if need_B:
                base=torch.as_tensor(self.online(i),device=self.device)
                result=(base+float(state["alpha"])*(result-ref(x,mask))).relu()
            return result[0].detach().cpu().numpy()
        with torch.inference_mode():
            i=self.rows[0]
            np.testing.assert_allclose(forward(i),check[d.ids[i]],rtol=3e-5,atol=4e-5)
        n=sum(t.numel() for t in model.parameters())
        self.measure(name,"end_to_end_original",forward,2*n+1+self.raster.params if need_B else n,0,0)

    @torch.inference_mode()
    def execute(self,archive):
        from .classic import MODELS
        self.archive=Path(archive)
        def measured(name,expected):
            path=self.evidence/name/"fold0.csv"
            if not path.is_file():return False
            old=pd.read_csv(path)
            if not {"mode","device","repeats","warmup","p50_ms","p95_ms"}<=set(old):return False
            valid=old[(old.device==self.gpu)&(old.repeats==200)&(old.warmup==30)&old.p50_ms.notna()&old.p95_ms.notna()]
            return set(expected)<=set(valid["mode"])
        def attempt(name,fn,*args,modes=("end_to_end",)):
            if measured(name,modes):return
            try:
                fn(*args)
            except FileNotFoundError as e:
                self.unavailable(name,str(e))
        from .audit_efficiency import benchmark
        os.environ["PHYSPEC_ARCHIVE"]=str(self.archive.resolve())
        # CPU-only methods have their own workstation suite. The GPU suite also
        # retains each device identity when its tables are merged with that run.
        for name in MODELS:
            if name!="PLS2":
                attempt(name,benchmark,self.run,name,self.bundle,self.device,modes=("end_to_end","network_or_regression_only"))
        for method in ("S0","S0p","S4"):
            for control in ("B10","equal","M3"):
                name=f"archive_{method}_{control}"
                attempt(name,benchmark,self.run,name,self.bundle,self.device)
        for name in ("S0p_B10","S4_B10","archive_S4_legacy"):
            attempt(name,benchmark,self.run,name,self.bundle,self.device)
        for key in ("BG","B200plus50","B"):
            name="B_G" if key=="BG" else key
            try:
                self.raster=self.base_model(key)
                if not measured(name,["end_to_end_original"]):
                    self.measure(name,"end_to_end_original",self.online,self.raster.params,0,0)
            except FileNotFoundError as e:
                self.raster=None
                self.unavailable(name,str(e))
            if key!="B":
                self.raster=None
                gc.collect()
                torch.cuda.empty_cache()
        for directory in sorted((self.run/"training/seed-2026").glob("*")):
            if (directory/"fold0/outer").is_dir():
                attempt(directory.name,self.neural,directory.name,modes=("end_to_end","action_head","cached_foundation"))
        for name in ("Pure-1D-Phys","B-PhysEvo-V2"):
            attempt(name,self.surgery,name,modes=("end_to_end_original",))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--archive",type=Path,default=os.environ.get("PHYSPEC_ARCHIVE","temp/SpecBridge-V2-next/sbv2-next-20261209"))
    a=parser.parse_args()
    if not (a.run/"lock_physpec.json").is_file():
        parser.error("Benchmark requires frozen representatives")
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        Benchmark(a.bundle,a.run,a.device).execute(a.archive)

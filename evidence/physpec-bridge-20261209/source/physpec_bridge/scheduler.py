"""Single-device queue with distinct CPU reporting. Every completed step has an exit receipt."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

from specbridge_v2.scoring import write_json


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sprint(run,archive,bundle,config,seed,device):
    if seed!=2026 or device!="cuda:0":
        raise ValueError("Registered development queue requires seed 2026 on cuda:0")
    from .smoke import check
    q=run/"queue"
    q.mkdir(exist_ok=True,parents=True)
    executor=ThreadPoolExecutor(max_workers=1)
    futures=[]
    def step(name,module,arguments,lane="gpu"):
        sub=q/name
        done=sub/"done.json"
        if done.is_file():
            return
        sub.mkdir(exist_ok=True)
        code_dir=(run/"current").resolve() if (run/"current").is_dir() else Path(__file__).resolve().parents[1]
        command=[sys.executable,"-u","-m",module]+list(map(str,arguments))
        env=os.environ.copy()
        env["PYTHONPATH"]=os.pathsep.join([str(code_dir),env.get("PYTHONPATH","")])
        if lane=="cpu": env["CUDA_VISIBLE_DEVICES"]=""
        receipt=dict(step=name,started=now(),source=str(code_dir),argv=command,lane=lane)
        write_json(sub/"start.json",receipt)
        write_json(q/(lane+"_current.json"),receipt)
        if lane=="gpu": write_json(q/"current.json",receipt)
        print(name,"started",flush=True)
        with (sub/"console.log").open("a",encoding="utf8") as stream:
            code=subprocess.call(command,cwd=code_dir,env=env,stdout=stream,stderr=subprocess.STDOUT)
        receipt.update(finished=now(),exit_code=code)
        write_json(sub/("failed.json" if code else "done.json"),receipt)
        if code: raise RuntimeError(f"Step {name} exited {code}: {sub/'console.log'}")
        print(name,"finished",flush=True)
    def arm(m,b,query,s=2026,repair="original",harmonic=True):
        arm_id=f"{m}_{b}_{query}"+("" if harmonic else "_no_harmonic")+("" if repair=="original" else "_"+repair)
        args=["--run",run,"--bundle",bundle,"--model",m,"--foundation",b,"--query",query,
              "--seed",s,"--device",device,"--repair",repair]+([] if harmonic else ["--no-harmonic"])
        step(f"train-{s}-{arm_id}","physpec_bridge.train_worker",args)
        futures.append(executor.submit(step,f"report-{s}-{arm_id}","physpec_bridge.report",
                              ["arm","--run",run,"--bundle",bundle,"--arm",arm_id,"--seed",s],"cpu"))
    def decoded(name):
        m,b,query=name.split("_",1)[0],None,None
        for base in ["S0p_B10","S4_B10"]:
            if ("_"+base+"_") in name:
                b=base;query=name.split("_"+base+"_")[1].split("_")[0];break
        if b is None:raise ValueError(name)
        return m,b,query,next((x for x in ("reserve2","cross050") if name.endswith(x)),"original")
    def join_reports():
        for task in futures:task.result()
        futures.clear()
    def aux(name,mod,args):
        step(name,mod,args,"cpu")

    with (q/"single_v100.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not (run/"smoke/SIX_PASS.json").is_file():
                write_json(q/"current.json",dict(step="six_smoke",started=now(),device=device))
                check(bundle,run,device)
            for b in ("S0p_B10","S4_B10"): arm("PhyPeak-Net",b,"full")
            for b in ("S0p_B10","S4_B10"): arm("PhyPeak-Net",b,"none")
            for variant in ("full","none"): arm("PeakAct-Attn","S0p_B10",variant)
            for m in ("1D-CNN-Bridge","1D-VAE","1D-ResUNet"):
                step("classic-"+m,"physpec_bridge.classic",["--run",run,"--bundle",bundle,"--model",m,"--device",device])
            from .selection import science_repair, select_representatives
            repair=science_repair(run)
            if repair!="original":
                for b in ("S0p_B10","S4_B10"): arm("PhyPeak-Net",b,"full",repair=repair)
            aux("simple-2026","physpec_bridge.simple_worker",["--run",run,"--bundle",bundle,"--seed",2026])
            join_reports()
            select_representatives(run)
            labels=json.loads((run/"lock_physpec.json").read_text())
            m,b,query,variant=decoded(labels["neural_arm"])
            if variant!="original":arm(m,b,"none",repair=variant)
            arm(m,b,query,repair=variant,harmonic=False)
            for s in (2027,2028):
                arm(m,b,query,s,variant)
                arm(m,b,"none",s,variant)
                aux("simple-"+str(s),"physpec_bridge.simple_worker",["--run",run,"--bundle",bundle,"--seed",s,"--mode","outer","--arm",labels["simple_arm"]])
            join_reports()
            aux("confirmation","physpec_bridge.stats",["--bundle",bundle,"--run",run,"--archive",archive,
                "--neural",labels["neural_arm"],"--simple",labels["simple_arm"],"--no-query",labels["no_query_arm"]])
            step("deployment","physpec_bridge.deployment",["--bundle",bundle,"--run",run,"--device",device])
            write_json(q/"gpu_complete.json",dict(finished=now(),status="completed"))
        except Exception:
            write_json(q/"last_error.json",dict(utc=now(),traceback=traceback.format_exc()))
            raise
        finally:
            executor.shutdown(wait=True)

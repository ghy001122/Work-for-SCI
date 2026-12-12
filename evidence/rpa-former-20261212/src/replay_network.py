"""CPU checkpoint replay from the archived target-free candidate menus."""
import json
import numpy as np
import torch
from base import *
from model import AnchorDelta
def main(report_path=RUN/"reports/CPU_REPLAY.json"):
    torch.set_num_threads(3);d=corpus()
    dc=torch.from_numpy(np.stack([log_channels(x,m) for x,m in zip(d["ir"],d["im"])]));ram=torch.as_tensor(d["y"]).float();rm=torch.as_tensor(d["ym"]).float()
    report=[]
    with torch.inference_mode():
        for f in range(4):
            for arm in ("F","MLP"):
                state=torch.load(CK/f"locked_{f}_{arm}.pt",map_location="cpu",weights_only=True)
                net=AnchorDelta(arm=="F").eval();net.load_state_dict(state["state"]);mu=state["mu"];sd=state["sd"]
                for p in range(2):
                    e=read(C/f"evidence_f{f}_p{p}.npz");n=len(e["i"]);maprow={(int(c),int(i)):k for k,(i,c) in enumerate(zip(e["i"],e["c"]))}
                    for s in (range(4) if arm=="F" else range(1)):
                        a=arm if s==0 else "perm"+str(s)
                        q=e["x"] if s==0 else np.stack([e["x"][maprow[int(c),int(i)]] for c,i in zip(e["c"],e["perm"][:,s-1])])
                        out=[]
                        for start in range(0,n,8):
                            sl=slice(start,start+8);j=torch.from_numpy(e["donor"][sl]).long()
                            us,_=net(torch.from_numpy(q[sl]),dc[j],ram[j],rm[j],torch.from_numpy(e["slots"][sl]),torch.from_numpy(e["meta"][sl]).long(),torch.from_numpy(e["feat"][sl,s]),mu,sd,torch.from_numpy(e["ys"][sl]),torch.from_numpy(e["w"][sl]))
                            out.append(us.numpy())
                        now=np.concatenate(out);old=e["score_"+a];mask=e["legal"]
                        diff=float(np.max(abs(now[mask]-old[mask])));ix=np.arange(n);cut=e["cut_"+a]
                        def pick(v):
                            j=np.where(mask,v,-np.inf).argmax(1);return np.where(v[ix,j]>cut,j,0)
                        j,k=pick(now),pick(old)
                        report.append(dict(fold=f,point=p,arm=a,n=n,different=int((j!=k).sum()),score_max_error=diff,spectrum_max_error=float(np.max(abs(e["ys"][ix,j]-e["ys"][ix,k])))))
                print("CPU checkpoint replay",f,arm,flush=True)
    js(report_path,dict(rows=report,total_decisions=sum(r["n"] for r in report),different=sum(r["different"] for r in report),max_score_error=max(r["score_max_error"] for r in report),max_spectrum_error=max(r["spectrum_max_error"] for r in report),torch=torch.__version__))
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN / "reports/CPU_REPLAY.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    main(args.out)

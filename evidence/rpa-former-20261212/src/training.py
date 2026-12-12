"""Fit the two matched-information readouts under the same nested species split."""
import copy,json,math,os,sys
import numpy as np
import torch
from torch.nn import functional as F
from base import *
from model import AnchorDelta
from examples import make_scope,combine,labels
from selection import choose_cut
@lru_cache(1)
def bank_gpu():
    d=corpus();out=[]
    for a in (np.stack([log_channels(x,m) for x,m in zip(d["ir"],d["im"])]),d["y"],d["ym"]):
        out.append(torch.as_tensor(a,dtype=torch.float32,device="cuda"))
    return out
def fixed(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
def torchdata(ex):
    a={}
    for k in ("x","donor","slots","legal","meta","feat","ys","w"):
        dt=torch.long if k in ("donor","meta") else torch.bool if k in ("slots","legal") else torch.float32
        a[k]=torch.as_tensor(ex[k],device="cuda",dtype=dt)
    return a
def forward(net,t,ix,mu,sd,perm=0,pq=None,drop=0):
    dc,ram,rm=bank_gpu();j=t["donor"][ix];s=t["slots"][ix];valid=t["legal"][ix]
    meta=t["meta"][ix];q=t["x"][ix] if pq is None else pq[ix]
    if drop:
        keep=torch.rand(s.shape,device=s.device)>=drop;keep[:,0]=True;s=s&keep
        valid=valid&s.gather(1,meta[:,:,0])
    pred,logit=net(q,dc[j],ram[j],rm[j],s,meta,t["feat"][ix,perm],mu,sd,t["ys"][ix],t["w"][ix])
    return pred,logit,valid
def scores(net,td,mu,sd,perm=0,pq=None):
    net.eval();result=[]
    with torch.no_grad():
        for idx in np.array_split(np.arange(len(td["x"])),max(1,math.ceil(len(td["x"])/12))):
            u,_,legal=forward(net,td,idx,mu,sd,perm,pq)
            result.append(u.masked_fill(~legal,-np.inf).cpu().numpy())
    return np.concatenate(result)
def choice(values,allowed,threshold):
    sc=np.where(allowed,values,-np.inf);idx=sc.argmax(1)
    return np.where(sc[np.arange(len(idx)),idx]>threshold,idx,0)
def assess(ex,met,values,grid,budget):
    baseline=[];all_stats=[];ii=ex["i"];c=ex["c"];sp=corpus()["species"][ii]
    for k in range(5):
        keep=c==k;baseline.append(stat(met[keep,0],sp[keep]))
    for cut in grid:
        picks=choice(values,ex["legal"],cut);ms=met[np.arange(len(ii)),picks]
        all_stats.append([stat(ms[c==k],sp[c==k]) for k in range(5)])
    cut,g,feasible=choose_cut(grid,all_stats,baseline,budget);chosen=choice(values,ex["legal"],cut)
    return dict(cut=cut,J=mixed(g),delta_J=mixed(g)-mixed(baseline),groups=g,feasible=feasible,n_edit=int(np.sum(chosen!=0)),key=[int(feasible),mixed(g),sum(w*z["recall"] for w,z in zip(JW,g)),-sum(w*z["fp"] for w,z in zip(JW,g))])
def fit_model(f,arm,recipe,ex,supervision,val=None,epochs=30):
    seed=2026+f*17;fixed(seed)
    cfg={"A":(.0002,.01),"B":(.0001,.05)}[recipe];att=arm=="F";net=AnchorDelta(att).cuda()
    td=torchdata(ex);M,U,W=supervision
    vv=ex["feat"][:,:, :, :]
    valid=ex["legal"];features=vv[:,0][valid].astype(float)
    mw=np.broadcast_to((W/valid.sum(1))[:,None],valid.shape)[valid]
    mu=np.average(features,weights=mw,axis=0)
    sd=np.sqrt(np.average((features-mu)**2,weights=mw,axis=0));sd[sd<1e-6]=1
    mu=torch.tensor(mu,device="cuda",dtype=torch.float32);sd=torch.tensor(sd,device="cuda",dtype=torch.float32)
    Y=torch.tensor(U,device="cuda");w=torch.tensor(W/W.mean(),device="cuda")
    pos=U[valid]>0;pw=min(3.,max(1.,(len(pos)-sum(pos))/max(1,sum(pos))))
    opt=torch.optim.AdamW(net.parameters(),lr=cfg[0],weight_decay=cfg[1])
    rng=np.random.default_rng(seed);history=[];best=None;best_state=None;noimprove=0
    if val:ev,vm=val;tv=torchdata(ev)
    for ep in range(1,epochs+1):
        net.train()
        rate=.5*(1+math.cos(math.pi*(ep-1)/30))
        if recipe=="B":rate*=min(ep/3,1)
        for group in opt.param_groups:group["lr"]=cfg[0]*rate
        order=rng.permutation(len(U));total=0.
        for start in range(0,len(U),8):
            ix=order[start:start+8];p,logit,mask=forward(net,td,ix,mu,sd,drop=.15 if recipe=="B" else 0)
            target=Y[ix];cnt=mask.sum(1)
            hub=(F.smooth_l1_loss(p,target,reduction="none")*mask).sum(1)/cnt
            target_dist=F.softmax((target/2).masked_fill(~mask,-1e8),1)
            ll=-(target_dist*F.log_softmax((p/2).masked_fill(~mask,-1e8),1)).sum(1)
            sign=(target>0).float();bw=torch.where(sign>0,pw,1.)*mask
            bce=(F.binary_cross_entropy_with_logits(logit,sign,reduction="none")*bw).sum(1)/bw.sum(1)
            loss=((hub+.25*ll+.2*bce)*w[ix]).mean()
            if not torch.isfinite(loss):raise ValueError("nonfinite training loss")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            total+=float(loss.detach())*len(ix)
        rec=dict(epoch=ep,loss=total/len(U))
        if val:
            sc=scores(net,tv,mu,sd);report=assess(ev,vm,sc,EG,1.3);rec.update(report)
            key=tuple(report["key"])
            if best is None or key>best:
                best=key;best_state={k:v.cpu().clone() for k,v in net.state_dict().items()};chosen=rec.copy();noimprove=0
            else:noimprove+=1
        history.append(rec)
        print("train",f,arm,recipe,ep,round(rec["loss"],4),round(rec.get("delta_J",0),5),flush=True)
        if val and noimprove>=5:break
    if val:net.load_state_dict(best_state)
    else:chosen=rec
    state=dict(state={k:v.cpu() for k,v in net.state_dict().items()},mu=mu.cpu(),sd=sd.cpu(),recipe=recipe,arm=arm,epoch=chosen["epoch"],parameters=sum(p.numel() for p in net.parameters()),fit_ids=np.unique(ex["i"]).tolist())
    del net,td
    return state,chosen,history
def run(f):
    torch.set_num_threads(1)
    config=json.loads((CFG/f"front{f}.json").read_text());arm=config["selected"]
    if config["r3_trigger"]:raise RuntimeError("R3 training-side branch required before locking this fold")
    gain=config["gain"];cut=config["align_cut"]
    def ex(scope,stream):
        path=C/f"examples_{f}_{scope}_{stream}_{arm}.npz"
        if path.exists():return read(path)
        item=make_scope(f,scope,stream,arm,gain,cut);write(path,**item);print("candidate cache",f,scope,len(item["i"]),flush=True);return item
    et=combine([ex("nested1",0),ex("nested2",0)]);ev=ex("inner0",1);mt=labels(et);mv=labels(ev)[0]
    from combprobe import probe
    probe_result=probe(f,et,mt,ev,mv)
    if probe_result["promote"]:raise RuntimeError("CombFreq physical-bias candidate qualified for fit")
    record={};schedules={};bestrecipe="A"
    for netname in ("F","MLP"):
        recipes=("A","B") if netname=="F" else (bestrecipe,)
        best=None
        for recipe in recipes:
            state,selected,hist=fit_model(f,netname,recipe,et,mt,(ev,mv))
            torch.save(state,CK/f"valid_{f}_{netname}_{recipe}.pt")
            record[netname+"_"+recipe]=dict(selected=selected,history=hist,parameters=state["parameters"])
            if best is None or tuple(selected["key"])>tuple(best[1]["key"]):best=(recipe,selected)
            if netname=="F" and recipe=="A" and selected["feasible"] and selected["n_edit"]>0 and selected["delta_J"]>0:break
        schedules[netname]=[best[0],best[1]["epoch"]]
        if netname=="F":bestrecipe=best[0]
        js(CFG/f"training{f}.json",dict(front=arm,schedules=schedules,trials=record,comb=probe_result))
    del et,ev,mt,mv
    er=combine([ex("inner"+str(g),0) for g in range(3)]);supervision=labels(er)
    for netname in ("F","MLP"):
        recipe,epochs=schedules[netname];state,_,hist=fit_model(f,netname,recipe,er,supervision,None,epochs)
        torch.save(state,CK/f"locked_{f}_{netname}.pt")
        record[netname+"_refit"]=dict(history=hist,parameters=state["parameters"],fit_species=len(set(corpus()["species"][er["i"]])))
    js(CFG/f"training{f}.json",dict(front=arm,schedules=schedules,trials=record,comb=probe_result))
    print("LOCKED",f,arm,schedules,flush=True)

"""Calibrate on the opposite half and publish immutable spectra from IR-only menus."""
import json
import numpy as np
import torch
from base import *
from front import getlib
from examples import make_scope,labels
from model import AnchorDelta
from training import assess,choice,torchdata,scores
def load_net(f,arm,validation=None):
    tag=f"locked_{f}_{arm}" if validation is None else f"valid_{f}_{arm}_{validation}"
    state=torch.load(CK/(tag+".pt"),map_location="cpu")
    net=AnchorDelta(arm=="F").cuda();net.load_state_dict(state["state"]);net.eval()
    return net,state["mu"].cuda(),state["sd"].cuda()
def values(models,ex,perm=False):
    td=torchdata(ex);out={}
    for key,(net,mu,sd) in models.items():out[key]=scores(net,td,mu,sd)
    out["det"]=ex["feat"][:,0,:,:2].mean(2)
    if perm:
        by={(int(c),int(i)):n for n,(i,c) in enumerate(zip(ex["i"],ex["c"]))};d=corpus()
        for t in range(3):
            pq=[]
            for n,(c,i) in enumerate(zip(ex["c"],ex["perm"][:,t])):
                row=by.get((int(c),int(i)))
                pq.append(ex["x"][row] if row is not None else log_channels(d["x"][3,c,i],d["mask"][c,i]))
            net,mu,sd=models["F"];out["perm"+str(t+1)]=scores(net,td,mu,sd,t+1,torch.as_tensor(np.stack(pq),device="cuda"))
    del td
    return out
def margin(scores,allowed,cut):
    out=np.full(len(scores),np.nan)
    if not np.isfinite(cut):return out
    for n,(v,ok) in enumerate(zip(scores,allowed)):
        logits=v[ok];logits=logits[np.isfinite(logits)]
        if len(logits)<2:continue
        competing=np.sort(np.r_[0.,logits[1:]-cut]);out[n]=competing[-1]-competing[-2]
    return out
def risk(ex,score,cut,scale,reference):
    gaps=margin(score,ex["legal"],cut);q=ex["quality"]
    ur=np.where(np.isfinite(gaps),1/(1+gaps/max(scale,1e-8)),.5)
    ur=np.where(q[:,5]>0,1,ur)
    ud=np.maximum(q[:,1],np.searchsorted(np.sort(reference),q[:,2],side="right")/len(reference))
    up=1-np.clip(q[:,3],0,1)*np.maximum(0,np.clip(q[:,4],-1,1))
    return np.column_stack(((ud+up+ur)/3,q[:,0],ud,up,ur,np.logical_not(np.isfinite(gaps))))
def honest_scale(f,front,config):
    recipe=config["schedules"]["F"][0];ent=config["trials"]["F_"+recipe]["selected"]
    ex=read(C/f"examples_{f}_inner0_1_{front}.npz");model=load_net(f,"F",recipe)
    vals=values({"F":model},ex)["F"];g=margin(vals,ex["legal"],ent["cut"]);g=g[np.isfinite(g)&(g>0)]
    return float(np.median(g)) if len(g) else 1.
def run(f):
    d=corpus();lc=json.loads((CFG/f"front{f}.json").read_text());training=json.loads((CFG/f"training{f}.json").read_text())
    arm=lc["selected"];l=getlib(f,"outer");ids=np.array(l.scope["query"]);net={a:load_net(f,a) for a in ("F","MLP")};scale=honest_scale(f,arm,training)
    ref=l.q["donorrough"][l.fit];receipts={};fits={}
    for p,budget in enumerate([1.3,1.0]):
        for h in (0,1):
            cal=ids[d["half"][ids]!=h]
            ex=make_scope(f,"outer",2,arm,d["gain"][f,p,h],d["cuts"][f,p,h,0],p,h,selection=cal,lib=l)
            ms=labels(ex)[0];v=values(net,ex)
            fit={a:assess(ex,ms,s,DG if a=="det" else EG,budget) for a,s in v.items()}
            ri=risk(ex,v["F"],fit["F"]["cut"],scale,ref)
            rec=dict(cut={a:t["cut"] for a,t in fit.items()},risk_cut=float(np.median(ri[ex["c"]==0,0])),cal_ids=d["ids"][cal].tolist(),fit=fit)
            receipts[str(p)+"_"+str(h)]=rec
    js(CFG/f"outer_release{f}.json",dict(front=arm,risk_scale=scale,legal_roughness=ref,adapt=receipts))
    for p in range(2):
        pieces=[]
        for h in (0,1):
            keep=ids[d["half"][ids]==h];r=receipts[str(p)+"_"+str(h)]
            ex=make_scope(f,"outer",3,arm,d["gain"][f,p,h],d["cuts"][f,p,h,0],p,h,ids=keep,with_perm=True,controls=True,lib=l)
            v=values(net,ex,True);n=len(ex["i"]);ii=np.arange(n)
            data=dict(i=ex["i"],c=ex["c"],donors=ex["donor"],A=ex["ys"][:,0],raw=ex["raw"],risk=risk(ex,v["F"],r["cut"]["F"],scale,ref),risk_cut=np.full(n,r["risk_cut"]))
            for a,s in v.items():
                cut=r["cut"][a if not a.startswith("perm") else "F"]
                which=choice(s,ex["legal"],cut);data[a]=ex["ys"][ii,which];data["action_"+a]=ex["meta"][ii,which];data["slot_"+a]=which
            for k,a in enumerate(("D","single_linear","historical27","C","D_LP","A_LP")):data[a]=ex["controls"][:,k]
            assert np.array_equal(ex["ys"][:,0],data["A"]) and np.all(data["F"][data["slot_F"]==0]==data["A"][data["slot_F"]==0])
            pieces.append(data)
        write(C/f"release_f{f}_p{p}.npz",**{k:np.concatenate([it[k] for it in pieces]) for k in pieces[0]})
        print("released fold/workpoint",f,p,flush=True)

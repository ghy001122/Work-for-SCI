"""Low-cost nested probe for frequency-sum evidence versus matched controls."""
import numpy as np
from scipy.signal import find_peaks,savgol_filter
from scipy.optimize import linear_sum_assignment
from base import *
def peaks(x,m,axis):
    out=[]
    for lo,hi in spans(m):
        if hi-lo<11:continue
        s=x[lo:hi];one=savgol_filter(s,5,2);two=savgol_filter(s,9,2)
        pa,props=find_peaks(one,prominence=0);pb=find_peaks(two)[0]
        for k,p in enumerate(pa):
            if p<4 or p>=len(s)-4 or not len(pb) or abs(pb-p).min()>2:continue
            diff=np.diff(s[max(p-12,0):p+13]);mad=np.median(np.abs(diff-np.median(diff)))/.6745
            h=props["prominences"][k]
            if h>=3*max(mad,1e-6):out.append((axis[lo+p],h))
    out=sorted(out,key=lambda z:(-z[1],z[0]))[:8]
    if not out:return np.empty(0),np.empty(0)
    pos,h=np.array(out).T;return pos,h/max(h.sum(),1e-10)
def kernel(lo,hi,pp,offset=0.):
    lp,lw=lo;hp,hw=hi;p,pw=pp
    if not(len(lp) and len(hp) and len(p)):return 0.
    delta=hp[:,None,None]-lp[None,:,None]-p[None,None,:]-offset
    weights=hw[:,None,None]*lw[None,:,None]*pw[None,None,:]
    return float((weights*np.exp(-.5*(delta/8)**2)).sum())
def stats(ex,stream):
    d=corpus();N=len(ex["i"]);feat=np.zeros((N,18,8));prior=[]
    for n,(i,c) in enumerate(zip(ex["i"],ex["c"])):
        x=d["x"][stream,c,i];m=d["mask"][c,i]
        lo=peaks(x,m&(IR<=1428),IR);hi=peaks(x,m&(IR>1428)&(IR<=2864),IR)
        prior.append((lo,hi,popcount(m&(IR>1428)&(IR<=2864))))
    swaps=np.zeros((3,N),int)
    for c in range(5):
        ix=np.flatnonzero(ex["c"]==c);s=d["species"][ex["i"][ix]]
        count=np.array([len(prior[n][1][0]) for n in ix]);support=np.array([prior[n][2] for n in ix])
        cost=(s[:,None]==s[None,:])*1e6+np.abs(count[:,None]-count)*10+np.abs(support[:,None]-support)/100
        for t in range(3):
            rng=np.random.default_rng(8701+t);a,b=linear_sum_assignment(cost+rng.random(cost.shape)*.01);swaps[t,ix[a]]=ix[b]
    for n in range(N):
        lo,hi,sm=prior[n]
        for j in np.flatnonzero(ex["legal"][n]):
            support=(RAMAN>374)&(ex["w"][n,j]>0) if j else (RAMAN>374)
            pp=peaks(ex["ys"][n,j],support,RAMAN)
            feat[n,j]=[len(hi[0])/8*(len(pp[0])/8),kernel(lo,hi,pp),float(not(len(lo[0]) and len(hi[0]) and len(pp[0]))),kernel(lo,hi,pp,48),*[kernel(lo,prior[k][1],pp) for k in swaps[:,n]],len(pp[0])/8]
    return feat
def popcount(m):return int(np.sum(m))
def probe(f,tr,lab,va,vm,review=False):
    from training import assess,choice
    p=CFG/(f"probecheck{f}.json" if review else f"comb{f}.json")
    if p.is_file():return json.loads(p.read_text())
    A=stats(tr,0);B=stats(va,1);_,target,wt=lab;legal=tr["legal"];results={};scores={}
    for tag,cols in [("none",[]),("ordinary",[0,7]),("real",[0,7,1,2]),("offset48",[0,7,3,2])]+[("foreign"+str(i),[0,7,4+i,2]) for i in range(3)]:
        def inputs(ex,features):
            x=np.concatenate((ex["feat"][:,0],features[:,:,cols]),axis=-1);return x-x[:,:1]
        xx=inputs(tr,A);xxv=inputs(va,B);x=xx[legal].astype(float)
        w=np.broadcast_to((wt/legal.sum(1))[:,None],legal.shape)[legal];w=w/w.mean()
        scale=np.sqrt(np.average(x*x,weights=w,axis=0)).clip(1e-4);x=np.clip(x/scale,-8,8)
        beta=np.linalg.solve(x.T@(w[:,None]*x)+10*np.eye(x.shape[1]),x.T@(w*target[legal]))
        scores[tag]=np.clip(xxv/scale,-8,8)@beta
        results[tag]=assess(va,vm,scores[tag],EG,1.3)
    def mf(g):return sum(w*z["f1"] for w,z in zip(JW,g["groups"]))
    opts=["none","ordinary","offset48"];foreign=[results["foreign"+str(i)] for i in range(3)]
    strong=max([mf(results[k]) for k in opts]+[np.mean([mf(v) for v in foreign])])
    real=results["real"];idx=choice(scores["real"],va["legal"],real["cut"])
    from examples import labels
    util=labels(va)[1];positive=len(set(corpus()["species"][va["i"][util[np.arange(len(idx)),idx]>0]]));dF=mf(real)-strong
    control_mixed=[mf(results[k]) for k in opts]+[np.mean([mf(v) for v in foreign])]
    control_snr=[results[k]["groups"][4]["f1"] for k in opts]+[np.mean([z["groups"][4]["f1"] for z in foreign])]
    strong_snr=control_snr[int(np.argmax(control_mixed))]
    result=dict(fold=f,delta_mixed_f1=dF,positive_species=positive,snr10_delta=real["groups"][4]["f1"]-strong_snr,promote=bool(dF>=.005 and real["groups"][4]["f1"]>=strong_snr and positive>=5),results=results)
    js(p,result);print("CombFreq probe",f,dF,positive,result["promote"],flush=True);return result
def replay(f):
    from examples import combine,labels
    arm=json.loads((CFG/f"front{f}.json").read_text())["selected"]
    t=combine([read(C/f"examples_{f}_nested{k}_0_{arm}.npz") for k in (1,2)])
    v=read(C/f"examples_{f}_inner0_1_{arm}.npz")
    measured=probe(f,t,labels(t),v,labels(v)[0],True)
    original=json.loads((CFG/f"comb{f}.json").read_text())
    assert measured["promote"]==original["promote"] and abs(measured["delta_mixed_f1"]-original["delta_mixed_f1"])<1e-12

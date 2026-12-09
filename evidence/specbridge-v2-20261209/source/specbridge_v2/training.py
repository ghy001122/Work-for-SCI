"""Training-only targets, matched fitting schedule, and ranking residual."""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
import torch
from torch.nn import functional as F

from scripts.sbx_training_ops import peak_geometry
from specbridgex.a_data import measured_peaks, species_batch
from .data import Donors


def match(centres,truth,tol=8):
    a,b=np.asarray(centres),np.asarray(truth)
    if not len(a) or not len(b):
        return np.array([],int),np.array([],int)
    distances=np.abs(a[:,None]-b)
    rows,cols=linear_sum_assignment(np.where(distances<=tol,distances,1e5))
    keep=distances[rows,cols]<=tol
    return rows[keep],cols[keep]


def learn_ranker(data,rows):
    bank=Donors(data,rows,"S0p")
    blocks=[]
    for i in rows:
        cs,_,fs,mu,_,_=bank.choices(i)
        mask=data.mask[i]
        y=data.raman[i]
        true=[180+2*p[0] for p in measured_peaks(y,mask)]
        utility=[]
        for j in cs:
            q=np.where(data.mask[j],data.raman[j],mu)
            pred=[180+2*p[0] for p in measured_peaks(q,mask)]
            n=len(match(pred,true)[0])
            utility.append(2*n/max(1,len(true)+len(pred))-np.sqrt(((q[mask]-y[mask])**2).mean()))
        blocks.append((fs,np.asarray(utility)))
    X=np.concatenate([t[0] for t in blocks])
    mu,sd=X.mean(0),X.std(0).clip(1e-6)
    differences=[]
    for fs,value in blocks:
        a,b=np.triu_indices(len(fs),1)
        sign=np.sign(value[a]-value[b])
        differences.extend(((fs[a]-fs[b])/sd*sign[:,None])[sign!=0])
    if not differences:
        return dict(mu=mu,sd=sd,coef=np.zeros(len(mu)),intercept=0.)
    pairs=np.stack(differences)
    def objective(w):
        z=pairs@w
        return np.logaddexp(0.,-z).mean()+.01*(w@w),-(pairs.T@expit(-z))/len(z)+.02*w
    res=minimize(objective,np.zeros(len(mu)),method="L-BFGS-B",jac=True)
    if not np.isfinite(res.x).all():
        raise ValueError("Nonfinite learned residual")
    return dict(mu=mu,sd=sd,coef=res.x,intercept=0.)


def as_tensors(raw,device):
    result={}
    for key,value in raw.items():
        array=np.asarray(value)
        tensor=torch.as_tensor(array,device=device)
        if np.issubdtype(array.dtype,np.floating):
            tensor=tensor.float()
        elif np.issubdtype(array.dtype,np.integer):
            tensor=tensor.long()
        result[key]=tensor
    return result


def targets(data,rows,raw,base,atoms):
    keep=np.zeros(raw["valid"].shape,"f")
    present=np.zeros_like(keep,bool)
    birth=np.zeros((len(rows),48),"f")
    height=np.zeros_like(birth)
    valid_birth=np.zeros_like(birth,bool)
    for k,i in enumerate(rows):
        m=data.mask[i]
        true=measured_peaks(data.raman[i],m)
        centres=np.asarray([180+2*t[0] for t in true])
        valid=np.flatnonzero(raw["valid"][k] & m[((raw["centres"][k]-180)/2).round().astype(int)])
        present[k,valid]=True
        h,label=match(raw["centres"][k,valid],centres)
        keep[k,valid[h]]=1.
        if atoms is None:
            continue
        base_peaks=[180+2*t[0] for t in measured_peaks(base[k],m)]
        _,explained=match(base_peaks,centres)
        uncovered=np.setdiff1d(np.arange(len(centres)),explained)
        active=np.flatnonzero(atoms[:,3].astype(bool)&m[np.rint((atoms[:,0]-180)/2).astype(int).clip(0,624)])
        valid_birth[k,active]=True
        idx,tidx=match(atoms[active,0],centres[uncovered])
        residual=data.raman[i]-base[k]
        for j,t in zip(active[idx],uncovered[tidx]):
            pos,width,prom,left,right=true[t]
            # Remove local residual background defined by this measured peak's valleys.
            floor=max(residual[left],residual[right])
            ht=max(0.,residual[pos]-floor)
            if ht>0:
                birth[k,j],height[k,j]=1.,ht
    return dict(keep=keep,keep_valid=present,birth_label=birth,height_label=height,birth_label_valid=valid_birth)


def angle(a,b,mask):
    a,b=a*mask,b*mask
    norm=torch.linalg.vector_norm(a,dim=1)*torch.linalg.vector_norm(b,dim=1)
    ok=mask.any(1)&(norm>1e-12)
    return 1-(a*b).sum(1)/norm.clamp_min(1e-12),ok


def masked(x,m):
    return (x*m).sum()/m.sum().clamp_min(1)


def loss(model,out,q,target,weights):
    pred=out["training_spectrum"]
    y,m=target["y"],target["mask"]
    geom=peak_geometry(pred,y,m,target["codes"])
    similarity,ok=angle(pred,y,m)
    original=q["residue"]+q["fill"]+q["parts"].sum(1)
    protect,ok_d=angle(pred,original,q["support"])
    event=masked(F.binary_cross_entropy_with_logits(out["keep_logits"],target["keep"],reduction="none"),
                 target["keep_valid"])
    value=(((pred-y).square()*m).sum(1)/m.sum(1).clamp_min(1)).mean()+.10*geom.maxavg+.05*geom.first_difference
    value+=weights["event"]*event+.05*masked(similarity,ok)+weights["guard"]*masked(F.relu(protect-.05),ok_d)
    if model.birth!="off":
        prob=out["birth_prob"].clamp(1e-6,1-1e-6)
        bce=F.binary_cross_entropy(prob,target["birth_label"],reduction="none")
        value+=weights["event"]*masked(bce,target["birth_label_valid"])
        value+=masked(F.smooth_l1_loss(out["birth_height"],target["height_label"],reduction="none"),
                      target["birth_label"]>0)
    return value,event,ok,ok_d


def train_steps(model,data,rows,raw,supervision,*,seed,steps,weights,device):
    q=as_tensors(raw,device)
    t=as_tensors(supervision,device)
    t.update(y=torch.as_tensor(data.raman[rows],device=device),mask=torch.as_tensor(data.mask[rows],device=device),
             codes=torch.as_tensor(data.codes[rows],device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
    batches=species_batch(data,rows,seed,count=8)
    remap={s:k for k,s in enumerate(rows)}
    logs=[]
    skipped_target,skipped_guard=0,0
    model.train()
    for step in range(steps):
        sel=[remap[i] for i in next(batches)]
        b={k:v[sel] for k,v in q.items()}
        target={k:v[sel] for k,v in t.items()}
        out=model(b)
        objective,event,ok,ok_d=loss(model,out,b,target,weights)
        opt.zero_grad(set_to_none=True)
        if step==0:
            ge=torch.autograd.grad(event,model.keep_head.weight,retain_graph=True)[0]
            event_grad=float(torch.linalg.vector_norm(ge))
        objective.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        skipped_target+=int((~ok).sum())
        skipped_guard+=int((~ok_d).sum())
        if step==0 or (step+1)%100==0 or step+1==steps:
            logs.append(dict(step=step+1,objective=float(objective.detach()),grad=float(grad),
                             event_grad_step1=event_grad,skipped_target=skipped_target,skipped_guard=skipped_guard))
    model.eval()
    return logs

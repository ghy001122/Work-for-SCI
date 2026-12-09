"""Source-only V2 models with train-fold line geometry and frozen B bypass."""
import copy
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from specbridgex.shared import DualIREncoder
from specbridgex.a_data import measured_peaks, species_batch
from specbridgex.surgery import kit_root, select_fold, load_base, DataViews
from specbridgex.surgery_models import stripe_readout
from scripts.sbx_training_ops import peak_geometry, phys_lr_factor


class PhysicalRenderer(nn.Module):
    def __init__(self, axis, geometry):
        super().__init__()
        self.register_buffer('axis',torch.as_tensor(axis,dtype=torch.float32))
        self.register_buffer('width_limits',torch.as_tensor(geometry[0],dtype=torch.float32))
        self.register_buffer('height_scale',torch.tensor(geometry[1],dtype=torch.float32))
        self.register_buffer('centers',torch.as_tensor(geometry[2],dtype=torch.float32))
        self.encoder=DualIREncoder()
        self.head=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,16*3+8))

    def forward(self,ir,mask):
        encoded=self.encoder(ir,mask)
        token=encoded.tokens.sum(1)/encoded.valid.sum(1,keepdim=True).clamp_min(1)
        offset,raw_height,width,bg=self.head(token).split([16,16,16,8],dim=1)
        center=(self.centers+60*offset.tanh()).clamp(self.axis[0],self.axis[-1])
        sigma=self.width_limits[0]+(self.width_limits[1]-self.width_limits[0])*width.sigmoid()
        profiles=torch.exp(-.5*((self.axis[None,None]-center[:,:,None])/sigma[:,:,None]).square())
        height=self.height_scale*F.softplus(raw_height)
        return (height[:,:,None]*profiles).sum(1)+F.interpolate(F.softplus(bg-3)[:,None],size=len(self.axis),mode='linear',align_corners=True)[:,0]


def fold_geometry(data,fit):
    peaks=[p for i in fit for p in measured_peaks(data['raman'][i],data['raman_mask'][i].astype(bool))]
    if not peaks:
        raise ValueError('No observed training peaks for the renderer')
    pos,w,h,_,_=np.asarray(peaks).T
    low,high=np.maximum(1,np.quantile(w*2/2.35482,[.05,.95]))
    return [float(low),float(max(low+1,high))],float(np.median(h)),np.quantile(data['raman_axis'][pos.astype(int)],(np.arange(16)+.5)/16)


def parent_path(a,data):
    from stage0_gpu import CODEC_VERSION,COMMIT
    for root in [Path(os.getenv('SBV2_B_WEIGHTS','__no_override__')),Path(os.getenv('SBX_B_WEIGHTS','__no_override__')),
                 Path('/root/autodl-tmp/Work_for_SCI/runs/autodl'),Path('runs/autodl'),a.bundle/'dec07audit/runs/autodl']:
        if not root.is_dir():
            continue
        ending=f'fold_{a.fold}/epoch_200/model.pth'
        candidates=[root/ending,root/'B'/ending,*root.glob(f's0-*/stripe/seed-{a.seed}/B/{ending}')]
        for path in candidates:
            if not path.is_file():
                continue
            rec=json.loads((path.parents[1]/'run.json').read_text(encoding='utf8'))
            expected=dict(variant='B',seed=a.seed,fold=a.fold,codec='stripe',codec_version=CODEC_VERSION['stripe'],
                          source_commit=COMMIT,epoch_blocks=[150,50],updates=3000,
                          train_ids=data['sample_id'][data['fold']!=a.fold].tolist(),
                          heldout_ids=data['sample_id'][data['fold']==a.fold].tolist())
            if all(rec.get(k)==v for k,v in expected.items()):
                return path
    raise FileNotFoundError(f'No matching B epoch_200 run.json/checkpoint, seed={a.seed}, fold={a.fold}')


def baseline_buffer(a,data,train,device):
    from stage0_gpu import seed_for_query
    parent=parent_path(a,data)
    base,_=load_base(parent,device)
    base.eval().requires_grad_(False)
    views=DataViews(data,train,'physevo','v2')
    values=[]
    torch.cuda.synchronize()
    started=time.monotonic()
    with torch.inference_mode(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i,sample in enumerate(data['sample_id']):
            seed_for_query(torch,sample,a.seed)
            _,_,img,src=views.query(np.asarray([i]))
            values.append(stripe_readout(base(img,src)[0],data['raman_axis'])[0].cpu().numpy())
    torch.cuda.synchronize()
    seconds_per_sample=(time.monotonic()-started)/len(values)
    return torch.tensor(np.asarray(values),device=device),sum(p.numel() for p in base.parameters()),str(parent),seconds_per_sample


def surgery(a):
    from specbridgex.physics import save_torch,save_npz
    from specbridgex.a_data import read_npz
    from types import SimpleNamespace
    if a.arm not in ('Pure-1D-Phys','B-PhysEvo-V2'):
        raise ValueError(a.arm)
    if not torch.cuda.is_available():
        raise RuntimeError('Official surgery needs the V100')
    device=torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    _,kit=kit_root(a.bundle)
    from stage0_gpu import load_data
    from score_s0 import score
    data=load_data(kit/'train_with_source_params.npz')
    train,test=select_fold(data,a.fold)
    cohort=SimpleNamespace(species=data['species'])
    batches=species_batch(cohort,train,a.seed+1009*a.fold+200001)
    geometry=fold_geometry(data,train)
    torch.manual_seed(a.seed+1009*a.fold)
    model=PhysicalRenderer(data['raman_axis'],geometry).to(device)
    tensor=lambda x: torch.as_tensor(x,device=device)
    ir=tensor(data['ir']).float(); mask=tensor(data['ir_mask']).bool()
    y=tensor(data['raman'][train]).float(); ym=tensor(data['raman_mask'][train]).bool()
    ints=np.zeros(len(data['sample_id']),dtype=int);ints[train]=np.arange(len(train))
    base_n=0; parent=None; initial_delta=None; reference=None; alpha=None; parent_seconds_per_sample=0.
    parent_cache=torch.zeros(len(ir),len(data['raman_axis']),device=device)
    if a.arm=='B-PhysEvo-V2':
        parent_cache,base_n,parent,parent_seconds_per_sample=baseline_buffer(a,data,train,device)
        reference=copy.deepcopy(model).requires_grad_(False).eval()
        alpha=nn.Parameter(torch.tensor(.10,device=device))
        with torch.no_grad():
            reconstructed=F.relu(parent_cache[test]+alpha*(model(ir[test],mask[test])-reference(ir[test],mask[test])))
            initial_delta=float((reconstructed-parent_cache[test]).abs().max())
            if initial_delta>1e-6:
                raise ValueError('Signed residual initial model differs from B')
            probe=copy.deepcopy(model)
            sample=train[:2]
            base_r=reference(ir[sample],mask[sample])
            probe.head[-1].bias[-8:].sub_(.05)
            negative=float((alpha*(probe(ir[sample],mask[sample])-base_r)).min())
            probe.head[-1].bias[-8:].add_(.10)
            positive=float((alpha*(probe(ir[sample],mask[sample])-base_r)).max())
            if not negative<0<positive:
                raise ValueError('Controlled renderer perturbations did not span both residual signs')
            del probe
        from specbridge_v2.data import Cohort
        frozen=Cohort(a.bundle,a.seed)
        if list(frozen.ids)!=list(data['sample_id']) or np.max(abs(frozen.b[test]-parent_cache[test].cpu().numpy()))>1e-5:
            raise ValueError('Frozen B numerical replay failed')
    trainable=list(model.parameters())+([alpha] if alpha is not None else [])
    opt=torch.optim.AdamW(trainable,lr=.0005)

    def run(ix):
        r=model(ir[ix],mask[ix])
        if reference is None:
            return r,r
        with torch.no_grad():
            r0=reference(ir[ix],mask[ix])
        signed=alpha*(r-r0)
        return F.relu(parent_cache[ix]+signed),signed

    logs=[]
    progress=a.dest/'resume.pt'
    done=0
    if progress.is_file():
        state=torch.load(progress,map_location=device,weights_only=False)
        if state['parent']!=parent or state['seed']!=a.seed or state['fold']!=a.fold:
            raise ValueError('Surgery progress provenance mismatch')
        model.load_state_dict(state['model'])
        if alpha is not None:
            with torch.no_grad():
                alpha.copy_(state['alpha'])
        opt.load_state_dict(state['optimizer']); logs=state['logs']; done=state['step']
    torch.cuda.synchronize()
    train_started=time.monotonic()
    for step in range(1,751):
        ix=next(batches)
        if step<=done:
            continue
        tr=ints[ix];truth=y[tr].masked_fill(~ym[tr],0); ok=ym[tr]
        pred,signed=run(ix)
        count=ok.sum(1,keepdim=True).clamp_min(1)
        weights=(.75+.25*count*torch.softmax((truth/.20).masked_fill(~ok,-1e30),1)).clamp(.5,3)*ok
        weights=weights*count/weights.sum(1,keepdim=True).clamp_min(1e-8)
        mse=(((pred-truth).square()*weights).sum(1)/count[:,0]).mean()
        geom=peak_geometry(pred,truth,ok,torch.arange(len(tr),device=device))
        angle=(1-F.cosine_similarity(pred*ok,truth,dim=1)).mean()
        loss=mse+.1*geom.maxavg+.05*geom.first_difference+.05*angle
        opt.zero_grad(set_to_none=True);loss.backward()
        lr=.0005*phys_lr_factor(step);opt.param_groups[0]['lr']=lr
        if step in (1,2,50,100,250,500,750):
            gn=lambda obj: float(torch.stack([p.grad.norm() for p in obj.parameters() if p.grad is not None]).norm())
            gs,gh=gn(model.encoder),gn(model.head)
            if not np.isfinite([gs,gh]).all() or (step==1 and min(gs,gh)<=0):
                raise ValueError(f'Invalid spectrum gradients at update {step}')
            values=pred.detach().cpu().numpy()
            detected=[v[p[0]] for v,m in zip(values,ok.cpu().numpy()) for p in measured_peaks(v,m)]
            logs.append(dict(step=step,lr=lr,loss=float(loss.detach()),encoder_gradient=gs,renderer_gradient=gh,
                             signed_min=float(signed.detach().min()),signed_max=float(signed.detach().max()),aux_2d_weight=0,
                             detected_peaks=len(detected),peak_height_median=float(np.median(detected)) if detected else None,
                             peak_height_p90=float(np.quantile(detected,.9)) if detected else None))
        if step==1:
            head_before=model.head[-1].weight.detach().clone()
        opt.step()
        if step==1:
            change=float((model.head[-1].weight.detach()-head_before).abs().max())
            if not change>0:
                raise ValueError('The first renderer update did not change its weights')
            logs[-1]['first_update_max_weight_change']=change
        if step%150==0:
            save_torch(progress,dict(step=step,seed=a.seed,fold=a.fold,parent=parent,model=model.state_dict(),
                                     alpha=alpha,optimizer=opt.state_dict(),logs=logs))
    torch.cuda.synchronize()
    trained_seconds=time.monotonic()-train_started
    eval_started=time.monotonic()
    model.eval()
    with torch.inference_mode():
        predictions=[]; signed_values=[]
        for ix in np.array_split(test,5):
            pred,res=run(ix);predictions.append(pred.cpu().numpy());signed_values.append(res.cpu().numpy())
        pred=np.concatenate(predictions); signed=np.concatenate(signed_values)
    torch.cuda.synchronize()
    renderer_seconds_per_sample=(time.monotonic()-eval_started)/len(test)
    if not np.isfinite(pred).all() or pred.min()<0:
        raise ValueError('Nonfinite or negative Raman spectrum')
    save_npz(a.dest/'predictions.npz',sample_id=data['sample_id'][test],species=data['species'][test],fold=data['fold'][test],
             pred=pred,raman_axis=data['raman_axis'],seed=a.seed)
    samples,groups,pooled=score(data['raman'][test],data['raman_axis'],data['raman_mask'][test],data['sample_id'][test],
                                data['species'][test],data['fold'][test],pred,dict(arm=a.arm))
    pd.DataFrame(samples).to_csv(a.dest/'sample.csv',index=False)
    pd.DataFrame(groups).to_csv(a.dest/'species.csv',index=False)
    pd.DataFrame(logs).to_csv(a.dest/'surgery_gradients.csv',index=False)
    n=sum(p.numel() for p in trainable)
    resources=dict(trainable_params=n,inference_params=n+base_n+(sum(p.numel() for p in reference.parameters()) if reference else 0),
                   inherited_B_params=base_n,seconds=time.monotonic()-t0,training_seconds_this_invocation=trained_seconds,
                   restored_updates=done,renderer_inference_ms_per_sample=1000*renderer_seconds_per_sample,
                   original_B_inference_ms_per_sample=1000*parent_seconds_per_sample,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated(),seed=a.seed,fold=a.fold,arm=a.arm)
    pd.DataFrame([resources]).to_csv(a.dest/'surgery_resources.csv',index=False)
    return dict(metrics=pooled,initial_b_delta=initial_delta,controlled_residual_bounds=[negative,positive] if reference else None,
                realized_residual_bounds=[float(signed.min()),float(signed.max())],
                updates=750,initial_reference_seed=a.seed+1009*a.fold,b_parent=parent,**resources)

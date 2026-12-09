"""Registered direct IR models. Training only uses measured Raman on the legal fit rows."""
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from specbridgex.a_data import random_groups, species_batch
from specbridge_v2.scoring import write_json, write_table
from .classic import POINTS, summary


def encoder():
    layers=[]
    for ci,co,k in [(2,32,7),(32,64,5),(64,96,3)]:
        layers.extend([nn.Conv1d(ci,co,k,stride=2,padding=k//2),nn.GroupNorm(8,co),nn.GELU()])
    return nn.Sequential(*layers,nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(96*16,128),nn.GELU())


class CNN(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=encoder();self.output=nn.Linear(128,625)
    def forward(self,x):return self.output(self.encoder(x))


class VAE(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=encoder();self.response_encoder=encoder()
        self.prior=nn.Linear(128,32);self.posterior=nn.Linear(256,32)
        self.decoder=nn.Sequential(nn.Linear(144,128),nn.GELU(),nn.Linear(128,625))
        generator=torch.Generator(device='cpu').manual_seed(2026)
        self.register_buffer('prior_draws',torch.randn(32,16,generator=generator))
    @staticmethod
    def parameters_of(out):
        mean,logvar=out.chunk(2,-1);return mean,logvar.clamp(-12,10)
    def training_step(self,x,y,mask):
        ctx=self.encoder(x); y_ctx=self.response_encoder(torch.stack((torch.where(mask,y,0.),mask.float()),1))
        pm,pl=self.parameters_of(self.prior(ctx)); qm,ql=self.parameters_of(self.posterior(torch.cat((ctx,y_ctx),1)))
        z=qm+torch.randn_like(qm)*torch.exp(.5*ql)
        kl=.5*(pl-ql+torch.exp(ql-pl)+(qm-pm).square()*torch.exp(-pl)-1).mean()
        return self.decoder(torch.cat((ctx,z),1)),kl
    def forward(self,x):
        ctx=self.encoder(x);m,lv=self.parameters_of(self.prior(ctx));z=m[:,None]+(.5*lv).exp()[:,None]*self.prior_draws
        return self.decoder(torch.cat((ctx[:,None].expand(-1,len(self.prior_draws),-1),z),-1)).mean(1)


class ResidualBlock(nn.Module):
    def __init__(self,ci,co,k,stride=1):
        super().__init__(); self.layers=nn.Sequential(nn.Conv1d(ci,co,k,stride,k//2),nn.GroupNorm(4,co),nn.GELU(),
                 nn.Conv1d(co,co,k,padding=k//2),nn.GroupNorm(4,co)); self.short=nn.Conv1d(ci,co,1,stride) if ci!=co or stride!=1 else nn.Identity()
    def forward(self,x): return F.gelu(self.layers(x)+self.short(x))


class ResUNet(nn.Module):
    def __init__(self):
        super().__init__();self.e1=ResidualBlock(2,16,7);self.e2=ResidualBlock(16,32,5,2);self.e3=ResidualBlock(32,64,3,2)
        self.d3=ResidualBlock(129,64,3);self.d2=ResidualBlock(97,32,5);self.d1=ResidualBlock(49,16,7);self.out=nn.Conv1d(16,1,1)
    @staticmethod
    def skip(x,mask,stride):
        loc=(torch.arange(180,1429,2*stride,device=x.device,dtype=x.dtype)-374)/(2*stride)
        lo=loc.floor().long().clamp(0,x.size(2)-1);hi=loc.ceil().long().clamp(0,x.size(2)-1)
        valid=(loc>=0)&(loc<=x.size(2)-1)&mask[:,lo*stride]&mask[:,hi*stride]
        mapped=x[:,:,lo]+(x[:,:,hi]-x[:,:,lo])*(loc-loc.floor())
        return torch.cat([mapped*valid[:,None],valid[:,None].float()],1)
    def forward(self,x):
        m=x[:,1].bool();e1=self.e1(x);e2=self.e2(e1);e3=self.e3(e2)
        s3=self.skip(e3,m,4); g=e3.mean(-1,keepdim=True).expand(-1,-1,s3.size(2))
        d3=self.d3(torch.cat([s3,g],1));s2=self.skip(e2,m,2);s1=self.skip(e1,m,1)
        d2=self.d2(torch.cat([F.interpolate(d3,size=s2.size(2),mode='linear',align_corners=True),s2],1))
        d1=self.d1(torch.cat([F.interpolate(d2,size=s1.size(2),mode='linear',align_corners=True),s1],1))
        return self.out(d1)[:,0]


def make_model(name):return {'1D-CNN-Bridge':CNN,'1D-VAE':VAE,'1D-ResUNet':ResUNet}[name]()


def loss_fn(pred,y,mask):
    y=torch.where(mask,y,0.);count=mask.sum(1).clamp_min(1)
    mse=torch.where(mask,(pred-y).square(),0.).sum(1)/count
    pooling=[]
    for k in (2,4,8):
        valid=mask.unfold(1,k,k).all(-1);p=pred.unfold(1,k,k);t=y.unfold(1,k,k)
        delta=.5*((p.amax(-1)-t.amax(-1)).abs()+(p.mean(-1)-t.mean(-1)).abs())
        pooling.append(torch.where(valid,delta,0.).sum(1)/valid.sum(1).clamp_min(1))
    return (mse+.1*torch.stack(pooling).mean(0)).mean()


def lr(step):
    if step<=50:return .0003*step/50
    return .0003*(1+math.cos(math.pi*(step-50)/950))/2


def tensor(x,m,device):
    safe=np.where(m,x,0.).astype('f')
    return torch.as_tensor(np.stack([safe,m.astype('f')],1),device=device)


class Predictor:
    def __init__(self,model,device):self.model=model;self.device=device
    @torch.inference_mode()
    def predict(self,x,m):
        self.model.eval();return torch.cat([self.model(t) for t in tensor(x,m,self.device).split(16)]).cpu().numpy()


def train(r,x,m,fit,val,name,seed,steps,device):
    torch.manual_seed(seed)
    model=make_model(name).to(device);opt=torch.optim.AdamW(model.parameters(),lr=lr(1),weight_decay=.01)
    batcher=species_batch(r,fit,seed+101,count=8); X=tensor(x,m,device)
    mask=torch.as_tensor(r.table['raman_mask'],device=device);y=torch.as_tensor(np.where(r.table['raman_mask'],r.table['raman'],0.).astype('f'),device=device)
    predictor=Predictor(model,device);curve=[];hist=[]
    for step in range(1,steps+1):
        model.train();ids=next(batcher);xi,yi,mi=X[ids],y[ids],mask[ids];opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=lr(step)
        if isinstance(model,VAE):
            pred,kl=model.training_step(xi,yi,mi); loss=loss_fn(pred,yi,mi)+.001*min(step/150.,1.)*kl
        else:loss=loss_fn(model(xi),yi,mi)
        if not torch.isfinite(loss):raise ValueError(f'Non-finite {name} training loss')
        loss.backward();opt.step();hist.append(loss.item())
        if step%50==0:
            row=dict(step=step,lr=lr(step),training_loss=float(np.mean(hist)),validation_n=len(val));hist=[]
            if len(val):
                published=predictor.predict(x[val],m[val]);by,metrics=summary(r,val,published);row.update(metrics)
                if step in POINTS:row['species_records']=by.assign(step=step).to_dict('records')
            curve.append(row)
    return predictor,curve


def fit_classic_net(r,x,m,fit,dest,seed,fold,name,device):
    val=random_groups(r,fit,seed+fold)[0];sub=np.setdiff1d(fit,val)
    _,curve=train(r,x,m,sub,val,name,seed+fold,1000,device)
    indiv=[v for row in curve for v in row.pop('species_records',[])]
    choices=[row for row in curve if row['step'] in POINTS]
    chosen=min(choices,key=lambda row:(row['rmse'],-row['macro_f1'],row['step']))
    previous,last=choices[-2:];budget_limited=last['rmse']<previous['rmse']
    fitted,traincurve=train(r,x,m,fit,[],name,seed+fold,chosen['step'],device)
    torch.save(dict(model=name,state=fitted.model.state_dict(),step=chosen['step'],seed=seed,fold=fold),dest/'model.pt')
    write_table(dest/'curve.csv',pd.concat([pd.DataFrame(curve).assign(phase='selection'),pd.DataFrame(traincurve).assign(phase='refit')]))
    write_table(dest/'inner_species.csv',indiv)
    write_json(dest/'selected.json',dict(step=chosen['step'],validation_species=sorted(set(r.species[val])),
               fit_species=sorted(set(r.species[fit])), delta_rmse_750_to_1000=last['rmse']-previous['rmse'],
               delta_f1_750_to_1000=last['macro_f1']-previous['macro_f1'],budget_limited=bool(budget_limited),lr_horizon=1000))
    return fitted


def smoke(x,m,y,ym,device):
    torch.manual_seed(2026); batch=tensor(x[:2],m[:2],device); target=torch.as_tensor(y[:2],device=device); mask=torch.as_tensor(ym[:2],device=device)
    # Force an interior break to exercise missing-target protection in both loss components.
    mask=mask.clone();mask[:,155:162]=False;results={}
    for name in ['1D-CNN-Bridge','1D-VAE','1D-ResUNet']:
        model=make_model(name).to(device);model.eval();t0=time.perf_counter()
        if device.startswith('cuda'):torch.cuda.synchronize()
        out=model(batch);loss=loss_fn(out,target,mask)
        if isinstance(model,VAE):
            post,kl=model.training_step(batch,target,mask);(loss_fn(post,target,mask)+.001*kl).backward()
            with torch.no_grad():torch.testing.assert_close(out,model(batch),rtol=0,atol=0)
        else:loss.backward()
        if device.startswith('cuda'):torch.cuda.synchronize()
        torch.testing.assert_close(loss,loss_fn(out,torch.where(mask,target,99999.),mask),rtol=0,atol=0)
        if out.shape!=(2,625) or not torch.isfinite(out).all():raise AssertionError(name)
        results[name]=dict(parameters=sum(p.numel() for p in model.parameters()),finite=True,masked_loss=float(loss.detach()),smoke_elapsed_s=time.perf_counter()-t0)
    if lr(1000)!=0 or not lr(750)>0 or not lr(50)==.0003:raise AssertionError('1000-step schedule')
    return dict(networks=results,vae_prior_draws=32,cnn_and_resunet_prediction_channels=625,last_lr=lr(1000),lr_750=lr(750))

"""Fit the field on scoped training panels, fit arbitration on *separate* OOF panels.
No test truth accepted by predict(). Arrays are [B,...]. See execution guide.
"""
from copy import deepcopy
import random
import numpy as np
import torch
from torch import nn
from donor_field_conformer import FieldNet,field_loss
from warp_dp_synth import candidates,ShiftHead,shift_targets,shift_loss
from spec_arbiter_v5 import SpecArbiter,arbiter_loss,hard_select,update_dual,gallery_margin,observation_context
from redetect import target,score

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def tensors(x,device):
    return {k:torch.as_tensor(a,device=device,dtype=torch.bool if np.asarray(a).dtype==bool else torch.float32)
            for k,a in x.items()}
def checkfinite(loss):
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite optimization loss; inspect input masks and scaling')
def normalized(feed,anchor):
    d=dict(feed)
    if anchor is None:
        # Base of recursion: no labels are fitted to the same row.
        a=np.clip(d['features'][...,0],1.e-3,1.-1.e-3)
        d['anchor_logit']=np.log(a/(1-a)).astype('float32')
    else:d['features'],d['anchor_logit']=anchor.transform(d['features'])
    return d
def combine(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
class Generator(nn.Module):
    def __init__(self,cfg,mode='full'):
        super().__init__()
        self.mode=mode
        self.net=FieldNet(width=cfg['width'],heads=4,layers=cfg['layers'],context=mode!='pointwise',dropout=cfg['dropout'])
        self.shift=ShiftHead(cfg['width'])
    def forward(self,feed,s):
        o=self.net(**feed);p=o['logits'].sigmoid()
        delta=self.shift(o['hidden'],p,o['reliability'],s)
        return o,delta

def field_labels(d,config):
    y=d['y'];mask=d['ym'].astype(bool)
    centers=np.zeros_like(y)
    for b in range(len(y)):
        for ix,j in target(y[b],mask[b]):centers[b,j]=1
    n=np.unique(d['species'],return_inverse=True,return_counts=True)
    sw=1/n[2][n[1]]
    aug=d.get('aug',np.zeros(len(y),bool))
    delta=[shift_targets(s,v,m,config['fp_price'],config['dominant_price']) if not a
           else (np.zeros((625,5)),np.zeros((625,5),bool)) for s,v,m,a in zip(d['s'],y,mask,aug)]
    gain,support=map(np.stack,zip(*delta))
    return dict(y=y,mask=mask,centers=centers,w=sw/sw.mean(),gain=gain,support=support)
def fit_field(d,cfg,seed,device,mode='full'):
    seed_all(seed)
    model=Generator(cfg,mode).to(device)
    o=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(o,cfg['epochs'],eta_min=cfg['lr']*.15)
    if '_labels' not in d:d['_labels']=field_labels(d,cfg)
    lab=d['_labels'].copy()
    if 'ir_clean' in d:lab.update(ir_clean=d['ir_clean'],clean_mask=d['clean_mask'])
    if 'reliability_target' in d:lab['rel']=d['reliability_target']
    lab['s']=d['s']
    lab['route_target']=d['route_target']
    if not np.isin(lab['route_target'],[-1,0,1,2]).all():raise ValueError('route supervision')
    def objective(f,l):
        out,shift=model(f,l['s'])
        loss=field_loss(out,l['y'],l['mask'],centers=l['centers'],sample_weight=l['w'],
                        ir_clean=l.get('ir_clean'),clean_mask=l.get('clean_mask'),loss_weights=cfg['loss_weights'],
                        reliability_target=l.get('rel'),route_target=l['route_target'],
                        low_band_weight=cfg.get('low_band_weight',1.))
        if mode!='no_warp':loss=loss+cfg['shift_weight']*shift_loss(shift,l['gain'],l['support'])
        return loss
    if torch.device(device).type=='cuda':
        from cuda_loop import train_field_cuda
        return train_field_cuda(model,d,lab,cfg,seed,device,mode,o,sched,tensors,objective)
    losses=[]
    for epoch in range(cfg['epochs']):
        model.train();avg=[]
        order=np.random.permutation(len(d['s']))
        for j in range(0,len(order),cfg['batch']):
            ix=order[j:j+cfg['batch']]
            f=tensors({k:x[ix] for k,x in d['feed'].items()},device)
            l=tensors({k:x[ix] for k,x in lab.items()},device)
            loss=objective(f,l)
            checkfinite(loss);o.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);o.step()
            avg.append(float(loss.detach()))
        losses.append(float(np.mean(avg)));sched.step()
    return model.cpu().eval(),losses

@torch.no_grad()
def propose(models,feed,s,cfg,device,mode='full',*,per_seed=False):
    # Average predicted quantities before nonlinear decoding. No action/index averaging.
    batches=[]
    for model in models:
        model.to(device).eval();r=[]
        for j in range(0,len(s),cfg['batch']):
            a=slice(j,j+cfg['batch'])
            out,sh=model(tensors({k:x[a] for k,x in feed.items()},device),torch.as_tensor(s[a],dtype=torch.float32,device=device))
            vals=dict(p=out['logits'].sigmoid(),center=out['center_logits'].sigmoid(),a=out['area'],w=out['width'],b=out['background'],
                      h=out['count_logits'].softmax(-1),r=out['reliability'],route=out['route'],sh=sh)
            r.append({k:v.detach().cpu().numpy() for k,v in vals.items()})
        batches.append(combine(r));model.cpu()
    u={k:np.mean([b[k] for b in batches],axis=0) for k in batches[0]}
    if not all(np.isfinite(v).all() for v in u.values()):raise ValueError('nonfinite generation')
    def decode(no_warp,u=u):
        return np.stack([candidates(x,*[u[k][i] for k in ['p','a','w','b','h','r','sh']],
            no_birth=mode=='no_birth',no_warp=no_warp,fp_cost=cfg['dp_cost'],shift_margin=cfg['shift_margin'],
            soften=cfg['soften'],min_conf=cfg['min_conf'],route=u['route'][i]) for i,x in enumerate(s)])
    paths=decode(mode=='no_warp')
    fixed=paths.copy()
    for i in np.flatnonzero((paths[:,0]!=paths[:,1]).any(-1)):
        fixed[i]=candidates(s[i],*[u[k][i] for k in ['p','a','w','b','h','r','sh']],
            no_birth=mode=='no_birth',no_warp=True,fp_cost=cfg['dp_cost'],shift_margin=cfg['shift_margin'],
            soften=cfg['soften'],min_conf=cfg['min_conf'],route=u['route'][i])
    valid=np.ones(paths.shape[:2],bool)
    for j in range(1,5):
        valid[:,j]=~np.any((paths[:,j:j+1]==paths[:,:j]).all(-1),1)
    if mode=='no_birth':valid[:,3:]=False
    if mode=='no_warp':valid[:,1]=False
    answer=dict(paths=paths,fixed=fixed,valid=valid,p=u['p'],reliability=u['r'],
                center=u['center'],area=u['a'],width=u['w'],background=u['b'],count=u['h'],shift_gain=u['sh'],
                route=u['route'],context=observation_context(feed,u['route']))
    if per_seed:
        # Diagnostic only. Individual decisions never enter the ensemble.
        singles=[]
        for b in batches:
            paths=decode(mode=='no_warp',b)
            val=np.ones(paths.shape[:2],bool)
            for j in range(1,5):
                val[:,j]=~np.any((paths[:,j:j+1]==paths[:,:j]).all(-1),1)
            if mode=='no_birth':val[:,3:]=False
            if mode=='no_warp':val[:,1]=False
            context=answer['context'].copy()
            context[:,-3:]=b['route'].astype(float).mean(1)
            singles.append(dict(paths=paths,valid=val,p=b['p'],reliability=b['r'],context=context))
        answer['_individual']=singles
    return answer

def arbiter_labels(panel,truth):
    """Only for inner cross-fitted predictions in the current authorized training scope."""
    x=panel['paths'];n=len(x);y=truth['y'];ym=truth['ym'].astype(bool)
    sp=truth['species'];ids=truth['ids'];c=truth['c'];clean=c==0
    if len(set(zip(ids,c)))!=n or n!=len(set(ids))*5:raise ValueError('need complete five-view panels')
    tp=np.zeros((n,5));fp=tp.copy();loss=tp.copy();dom=tp.copy();refs=[]
    for i in range(n):
        tr=target(y[i],ym[i]);r,h,_=score(x[i,0],tr);refs.append(len(r))
        high=max(r,key=lambda v:y[i,(v-180)//2]) if r else None
        for j,p in enumerate(x[i]):
            _,match,errors=score(p,tr);tp[i,j]=len(match);fp[i,j]=len(errors)
            lost=set(h)-set(match);loss[i,j]=len(lost);dom[i,j]=high in lost
    groups=np.unique(np.array([(s,str(k)) for s,k in zip(sp,c)]),axis=0,return_inverse=True)[1].reshape(-1)
    m=np.full((n,5),np.nan);gq=truth['gallery_query'].astype(bool)
    for b in np.unique(truth['block']):
        sub=(truth['block']==b)&clean
        a=sub&gq;bank=sub&~gq
        if not a.any() or not bank.any():continue
        m[a]=gallery_margin(torch.from_numpy(x[a]),torch.from_numpy(y[bank]),sp[a],sp[bank],
                            ids[a],ids[bank],ym[bank].all(0)).cpu().numpy()
    return dict(tp=tp,fp=fp,n_ref=np.asarray(refs),groups=groups,clean=clean,margin=m,lost=loss,dominant_lost=dom)

def fit_arbiter(panel,truth,cfg,seed,device):
    seed_all(seed)
    m=SpecArbiter(width=cfg['width'],dropout=cfg['dropout']).to(device)
    o=torch.optim.AdamW(m.parameters(),lr=cfg['rank_lr'],weight_decay=cfg['wd'])
    src=tensors({k:panel[k] for k in ['paths','p','reliability','valid','context']},device)
    labs=tensors(arbiter_labels(panel,truth),device)
    dual=torch.zeros(3,device=device);trace=[]
    for step in range(cfg['rank_epochs']):
        m.train();t=step/max(1,cfg['rank_epochs']-1)
        logits=m(src['paths'],src['p'],src['reliability'],src['valid'],context=src['context'])
        loss,gap=arbiter_loss(logits,**labs,dual=dual,valid=src['valid'],temperature=1.-.65*t,
                  hard_fraction=max(0.,(t-.65)/.35)*.6,retrieval_weight=cfg['retrieval_weight'],
                  dominant_price=cfg['dominant_price'],fp_price=cfg['fp_price'],rank_weight=cfg['rank_weight'],
                  clean_weight=cfg.get('clean_weight',.4))
        checkfinite(loss);o.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        dual=update_dual(dual,gap,step=cfg['dual_step'])
        trace.append([float(loss.detach()),*gap.tolist(),*dual.tolist()])
    return m.cpu().eval(),trace

@torch.no_grad()
def choose(arbiters,panel,device='cpu'):
    # Ranking runs only on predicted spectra and evidence, not fold, condition or truth.
    a=tensors({k:panel[k] for k in ['paths','p','reliability','valid','context']},device)
    z=[]
    for m in arbiters:
        m.to(device).eval();z.append(m(a['paths'],a['p'],a['reliability'],a['valid'],context=a['context']).cpu());m.cpu()
    logits=torch.stack(z).mean(0)
    sel=hard_select(logits,a['valid'].cpu()).numpy()
    i=np.arange(len(sel));pred=panel['paths'][i,sel];cf=panel['fixed'][i,sel]
    return dict(action=sel,logits=logits.numpy(),published=pred,no_shift=cf,arbiter_logits=torch.stack(z,1).numpy())


"""One fit of a repair head. Local runner supplies leakage-safe panels, labels and scoring.
No new data read from disk. No fold, ID, condition or target enters the forward pass.
"""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repair_net import RepairNet
from rank.edit_rank import edit_loss, targets

def _inputs(block,device):
    a=lambda k,dtype:torch.as_tensor(block[k],dtype=dtype,device=device)
    return a('features',torch.float32),a('legal',torch.bool),a('ir',torch.float32),a('mask',torch.bool)

def _norm(x,legal):
    v=x[legal]
    if not len(v) or not torch.isfinite(v).all():
        raise ValueError('no valid training actions or invalid features')
    mu=v.mean(0);sd=v.std(0,unbiased=False)
    return mu,torch.where(sd<1.e-5,torch.ones_like(sd),sd)

def _standard(x,mu,sd):
    return ((x-mu)/sd).clamp(-6.,6.)

def fit(block, labels, seed, attention=True, epochs=24, batch=32, device='cpu',lr=.001):
    """Full-panel losses with microbatch gradient accumulation and one update per epoch.
    labels: species,condition,specimen,keep_tp,keep_fp,n_ref [N]; gained,lost,
    edit_fp,known [N,K]. Only the current fitting subset is allowed.
    """
    torch.manual_seed(seed)
    x,ok,ir,mask=_inputs(block,device)
    mu,sd=_norm(x,ok);x=_standard(x,mu,sd)
    t=lambda k:torch.as_tensor(labels[k],dtype=torch.long,device=device)
    alt=torch.as_tensor(block['is_alt'],dtype=torch.bool,device=device)
    known=torch.as_tensor(labels['known'],dtype=torch.bool,device=device)
    if not (known&ok).any():raise ValueError('no supervised actions')
    delta,success,weight=targets(*[t(k) for k in ('species','condition','specimen','keep_tp','keep_fp','n_ref','gained','lost','edit_fp')])
    # A whole-spectrum alternative may also remove false positives without sacrificing a match.
    success |= alt & (t('lost')==0) & (t('edit_fp')<t('keep_fp')[:,None])
    net=RepairNet(x.shape[-1],attention=attention).to(device)
    initial={k:p.detach().clone() for k,p in net.named_parameters()}
    optim=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    trace=[]
    for epoch in range(epochs):
        net.train();optim.zero_grad(set_to_none=True)
        log=torch.zeros(2,device=device)
        for i in range(0,len(x),batch):
            j=slice(i,i+batch)
            r,g=net(x[j],ok[j],ir[j],mask[j])
            pair,bce=edit_loss(r,g,ok[j],known[j],delta[j],success[j],weight[j])
            frac=weight[j].sum()/weight.sum()
            loss=frac*(pair+bce)
            if not torch.isfinite(loss):raise ValueError('non-finite loss')
            loss.backward()
            log+=torch.stack([pair.detach(),bce.detach()])*frac
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        assert norm>0
        trace.append([epoch+1,*log.cpu().tolist(),float(norm)])
    updates={k:float((p.detach()-initial[k]).norm()) for k,p in net.named_parameters()}
    assert all(np.isfinite(list(updates.values()))) and sum(updates.values())>0
    return dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                mean=mu.cpu(),sd=sd.cpu(),attention=attention,seed=seed,trace=trace,
                epochs=epochs,lr=lr,updates=updates)

@torch.no_grad()
def infer(model,block,device='cpu',batch=32):
    x,ok,ir,mask=_inputs(block,device)
    net=RepairNet(x.shape[-1],attention=model['attention']).to(device)
    net.load_state_dict(model['state']);net.eval()
    x=_standard(x,model['mean'].to(device),model['sd'].to(device))
    scores=[]
    for i in range(0,len(x),batch):
        j=slice(i,i+batch)
        scores.append(torch.stack(net(x[j],ok[j],ir[j],mask[j]),0).cpu().numpy())
    return np.concatenate(scores,axis=1)

def ensemble(models,block,device='cpu',batch=32):
    # One common, stable candidate order across all seeds.
    return np.mean([infer(m,block,device,batch) for m in models],axis=0,dtype=np.float64)

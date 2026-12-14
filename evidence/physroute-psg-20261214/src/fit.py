"""One seeded trajectory per model. CUDA for fitting; CPU or CUDA for forward.
Only cache/nn_train{f}.npz and nn_refit{f}.npz contain fitting supervision.
"""
from pathlib import Path
import argparse,json,random,os,time,sys
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from net import PeakSet,FEATURES
R=Path(__file__).resolve().parents[1]
C=R/'cache';K=R/'checkpoints';L=R/'logs'
SEED=2026


def as_tensors(a,device):
    return {k:torch.as_tensor(v,device=device) for k,v in a.items()}


def assign(a,pred=None):
    # Discrete labels stop gradients. Invalid edges have greater cost than
    # any complete valid assignment, prioritising cardinality.
    ref,static,target,edges = a['mu'],a['fam'][...,6]*5,a['target'],a['feasible']
    source,area,logscore = (ref,static,0.) if pred is None else (
        pred['mu'],pred['nominal'],np.log(pred['score']+1.e-6)[:,:,None])
    cost = abs(source[:,:,None]-target[:,None,:,0])/8 + .25*abs(
        np.log(area[:,:,None]+1.e-6)-np.log(target[:,None,:,1]+1.e-6)) - .25*logscore
    pos=np.zeros_like(ref,dtype=bool)
    to=np.zeros_like(ref)
    mass=np.ones_like(ref)
    reliable=np.zeros_like(pos)
    for r in range(len(cost)):
        jj,ii=linear_sum_assignment(np.where(edges[r],cost[r],1.e6))
        ok=edges[r,jj,ii]
        j,t=jj[ok],ii[ok]
        pos[r,j]=True
        to[r,j]=target[r,t,0]
        mass[r,j]=target[r,t,1]
        reliable[r,j]=target[r,t,2]>0
    delta=to-ref
    nearest=ref+delta.clip(-12,12)
    eligible=a['observed'] & ~pos & (a['m_ok'].sum(-1)>=2)
    rank=np.broadcast_to(-np.arange(ref.shape[1]),ref.shape) if pred is None else pred['score']
    top=np.argsort(-np.where(eligible,rank,-1.e6),axis=1,kind='stable')[:,:3]
    hard=np.zeros_like(pos)
    np.put_along_axis(hard,top,True,axis=1)
    hard &= eligible
    return dict(pos=pos,area_target=mass,center_target=nearest,reliable=reliable,
                edge_case=pos&(abs(delta)>12),hard=hard)


def average(x,mask):
    return (x*mask).sum(-1)/mask.sum(-1).clamp_min(1)


def loss(a,p,positive_weight):
    bce=F.binary_cross_entropy_with_logits(p['logits'],a['pos'].float(),reduction='none')
    existence=average(bce*(1.+a['hard'].float())*(1.+(positive_weight-1)*a['pos'].float()),a['observed'])
    if 'sup_logit' in p:
        suppress=F.binary_cross_entropy_with_logits(p['sup_logit'],a['sup_target'].float(),reduction='none')
        existence=existence+average(suppress,a['sup_mask']&p['sup_valid'])
    position=average(F.smooth_l1_loss(p['mu']/8,a['center_target']/8,reduction='none'),a['pos'])
    mass=average(F.smooth_l1_loss((p['nominal']+1.e-6).log(),(a['area_target']+1.e-6).log(),reduction='none'),a['reliable'])
    diff=p['soft']-a['y']
    spectrum=average(diff.square(),a['ym'])
    for d in (2,4):
        # A pooled window is valid iff ALL physical samples are measured.
        pooled=diff.unfold(1,d,d).mean(-1).square()
        valid=a['ym'].unfold(1,d,d).all(-1)
        spectrum=spectrum+.125*average(pooled,valid)
    def contrast(y):
        j,l,r=a['old_peak'].unbind(-1)
        return y.gather(1,j)-torch.maximum(y.gather(1,l),y.gather(1,r))
    protect=average(F.relu(contrast(a['anchor'])-contrast(p['soft'])),a['keep'])
    protect=protect+average((p['soft']-a['anchor']).abs(),a['guard'])
    parts=torch.stack([existence,position+.25*mass,spectrum,protect],1)
    return (parts*a['weight'][:,None]).mean(0)


@torch.no_grad()
def forward(net,a,perm=None,device='cpu',batch=40):
    # Exchange only the direct query. IR visibility and local token support
    # are recomputed in net, not read from a stale feature channel.
    features={k:a[k] for k in FEATURES}
    if net.stageB: features['parts']=a['parts']
    if perm is not None:
        for k in ('x','mask'):
            features[k]=features[k][perm]
    net.eval()
    chunks=[]
    for start in range(0,len(a['mu']),batch):
        xx=as_tensors({k:v[start:start+batch] for k,v in features.items()},device)
        chunks.append({k:v.cpu().numpy() for k,v in net(xx).items()})
    out={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def restore(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=True)
    model=PeakSet(ck['method'],ck.get('stageB',False)).to(device)
    model.load_state_dict(ck['weights'])
    return model.eval()


def predict(key,method,epoch,perm=None,z=None,m=None,stageB=False):
    import re,roles,m1,inputs
    f=re.search('[0-3]',key)[0]
    suffix='B' if stageB else ''
    net=restore(K/f'refit{f}{suffix}_{method}_e{epoch}.pt')
    if z is None: z=roles.load(key)
    if m is None: m=m1.get(key,z)
    a=inputs.pack(key,z,m,stageB=stageB)
    return forward(net,a,perm=perm)


def data(key):
    with np.load(C/f'nn_{key}.npz',allow_pickle=False) as z:
        return dict(z)


def save(path,output,kind='json'):
    tmp=path.with_suffix('.tmp')
    if kind=='pt': torch.save(output,tmp)
    elif kind=='npz':
        with tmp.open('wb') as f: np.savez_compressed(f,**output)
    else: tmp.write_text(json.dumps(output,indent=2),encoding='utf8')
    os.replace(tmp,path)


def fit(key,method,nepoch,a,val,device,history):
    train=key.startswith('train')
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    gen=np.random.default_rng(SEED)
    stageB=key.endswith('B')
    net=PeakSet(method,stageB).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    count=sum(p.numel() for p in net.parameters())
    ids=np.unique(a['i'])
    groups=np.stack([np.flatnonzero(a['i']==i) for i in ids])
    assert np.array_equal(np.sort(a['c'][groups]),np.tile(np.arange(5),(len(ids),1)))
    pos=a['initial'].sum()
    ratio=float(np.clip((a['observed'].sum()-pos)/max(1,pos),1,8))
    q=dict(method=method,seed=SEED,epochs=nepoch,parameters=count,positive_weight=ratio,
           species_protocol='group 5 views; inverse specimens per species',n_specimens=len(ids),
           component_order=['existence','position_area','spectrum','protection'],trajectory=[])
    history['fits'][method]=q
    if stageB:
        q.update(stageB=True,suppression_evaluable=int(a['sup_mask'].sum()),
                 suppression_positive=int(a['sup_target'].sum()))
    log=L/f'{key}_fit.json'
    state=K/f'{key}_{method}_state.pt'
    pred=None
    first=1
    if state.exists():
        raise RuntimeError('No optimizer resume in the public snapshot.')
    tensors=as_tensors(a,device)
    print(key,method,count,'positive',int(pos),'epoch start',first,flush=True)
    for epoch in range(first,nepoch+1):
        tic=time.perf_counter()
        targets=assign(a,None if epoch<=2 else pred)
        assert targets['pos'].sum()==pos
        if epoch==2: targets['hard']=assign(a,pred)['hard'] & ~targets['pos']
        tensors.update(as_tensors(targets,device))
        net.train()
        order=gen.permutation(len(ids))
        rows=[]
        for j in range(0,len(order),8):
            idx=groups[order[j:j+8]].ravel()
            b={k:v[idx] for k,v in tensors.items()}
            opt.zero_grad(set_to_none=True)
            p=net({k:b[k] for k in FEATURES+(['parts'] if stageB else [])})
            terms=loss(b,p,ratio)
            if 'gradient' not in q and targets['pos'][idx].any():
                grad=torch.autograd.grad(terms[2],net.head[-1].weight,retain_graph=True)[0].norm(dim=1)
                assert (grad>0).all() and torch.isfinite(grad).all()
                q['gradient']=dict(existence_location_area=grad.tolist(),epoch=epoch,batch=j//8)
                print('spectrum gradient',q['gradient'],flush=True)
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rows.append(terms.detach()*len(idx))
        pred=forward(net,a,device=device)
        line=dict(epoch=epoch,loss=(torch.stack(rows).sum(0)/len(a['i'])).tolist(),
            positive=int(pos),hard=int(targets['hard'].sum()),
            reliable=int(targets['reliable'].sum()),edge=int(targets['edge_case'].sum()),
            score_quantiles=np.percentile(pred['score'][a['valid']],[0,50,95,100]).tolist(),
            seconds=time.perf_counter()-tic)
        q['trajectory'].append(line)
        print(key,method,line,flush=True)
        if epoch==nepoch or (train and epoch in (2,4,6,8)):
            save(K/f'{key}_{method}_e{epoch}.pt',dict(method=method,epoch=epoch,key=key,stageB=stageB,
                 weights=net.state_dict(),seed=SEED,parameters=count),'pt')
            if train:
                v=forward(net,val,device=device)
                save(C/f'val{key[5:]}_{method}_e{epoch}.npz',v,'npz')
        save(log,history)
        save(state,dict(method=method,epoch=epoch,nepoch=nepoch,history=q,weights=net.state_dict(),
             optimizer=opt.state_dict(),rng=gen.bit_generator.state,torch_rng=torch.get_rng_state(),
             cuda_rng=torch.cuda.get_rng_state()),'pt')
    q['complete']=True
    save(log,history)


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--key',required=True)
    arg.add_argument('--epochs',default='PSG:8,MLP:8')
    arg.add_argument('--stageB',action='store_true')
    cfg=arg.parse_args()
    key=cfg.key
    assert key[:-1] in ('train','refit') and key[-1] in '0123'
    if cfg.stageB: key+='B'
    assert torch.cuda.is_available(), 'AutoDL CUDA required for model fitting'
    for folder in (K,L): folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    a=data(key)
    val=data('val'+key[5:]) if key.startswith('train') else None
    if val is not None: assert set(val)==set(FEATURES+(['parts'] if cfg.stageB else []))
    history=dict(key=key,device=torch.cuda.get_device_name(),torch=torch.__version__,fits={})
    for spec in cfg.epochs.split(','):
        method,epochs=spec.split(':')
        assert int(epochs) in (2,4,6,8)
        if key.startswith('train'): assert int(epochs)==8
        fit(key,method,int(epochs),a,val,'cuda',history)
    history['complete']=True
    save(L/f'{key}_fit.json',history)


if __name__=='__main__': main()

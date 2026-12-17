"""G5: directional VOI training and inference, using no external observations."""
from pathlib import Path
import time,json
import omega_voi as v
import numpy as np
import torch
from omega_kit import neural,side_stats


def marginal(d,idx):
    now=d['label'][idx,:3]
    after=d['label'][idx,3:6]
    assert np.array_equal(now[:,2],after[:,2])
    # Replace only this specimen within its species and condition.
    groups=np.array([str(s)+'|'+str(c) for s,c in zip(d['sp'][idx],d['c'][idx])])
    _,inv,n=np.unique(groups,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    total=np.zeros((len(n),3));np.add.at(total,inv,now)
    state=total[inv]
    def f1(x):
        den=x.sum(1)
        return np.divide(2*x[:,0],den,out=np.ones(len(x)),where=den>0)
    return f1(state+after-now)-f1(state),1./n[inv]


@torch.no_grad()
def call(net,x,means):
    out=net.eval()(x)
    gain=neural.expected_df1(out,means)
    fields=dict(prio=out.priority(gain),risk=out.risk[:,0],states=out.risk_logits.softmax(1),
                events=out.event_probability,gain=out.gained,loss=out.lost,dt=out.delta_tp,
                dfp=out.delta_fp,df1=gain)
    assert torch.allclose(fields['events'].sum(1),torch.ones_like(gain),atol=2.e-6)
    return {k:a.detach().cpu().numpy() for k,a in fields.items()}


def run_net(d,idx,config,seed,device='cuda',steps=48):
    from omega_kit import supervision
    tic=time.perf_counter()
    if device=='cuda':
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    n=int(d['depth'][config['depth']])
    X=d['x'][idx,:n]
    mu=X.mean(0);sd=X.std(0).clip(1.e-5)
    df,w=marginal(d,idx)
    label=d['label'][idx]
    assert np.array_equal(label[:,0]+label[:,6]-label[:,7],label[:,3])
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    x=tensor(np.clip((X-mu)/sd,-5,5))
    net=neural.DirectionalVOI(n,config['hidden']).to(device)
    init={k:p.detach().clone() for k,p in net.named_parameters()}
    opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=.01)
    t=tensor(label)
    labels=dict(tp=t[:,0],fp=t[:,1],gained=t[:,6],lost=t[:,7],delta_fp=t[:,4]-t[:,1],
                valid=torch.ones(len(t),dtype=torch.bool,device=device),weight=tensor(w))
    grow=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        z=net(x)
        obj=supervision.voi_loss(z,**labels)
        if step==0:
            means=supervision.event_means(obj.event,tensor(df),labels['weight'])
            dist=torch.bincount(obj.event,minlength=6).detach().cpu().tolist()
        loss=obj.risk+obj.transition+config['count_weight']*obj.counts
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if step in (0,steps-1):
            branch=[sum(float((p.grad**2).sum()) for k,p in net.named_parameters() if k.startswith(tag))**.5
                    for tag in ('encoder','current','transition')]
            assert all(x>0 and np.isfinite(x) for x in branch)
            grow.append(dict(step=step+1,total=float(loss),risk=float(obj.risk),transition=float(obj.transition),
                             counts=float(obj.counts),norm=float(norm),branch_gradients=branch))
        opt.step()
    change={tag:sum(float(((p-init[k])**2).sum()) for k,p in net.named_parameters() if k.startswith(tag))**.5
            for tag in ('encoder','current','transition')}
    assert all(w>0 and np.isfinite(w) for w in change.values())
    ck={k:p.detach().cpu().numpy() for k,p in net.state_dict().items()}
    ck.update(mean=mu,std=sd,means=means.cpu().numpy(),names=d['names'][:n])
    stats=dict(config=config,seed=seed,training_views=len(X),species=len(set(d['sp'][idx])),
         inputs=n,steps=steps,parameters=sum(p.numel() for p in net.parameters()),
         trace=grow,event_count=dist,means=ck['means'].tolist(),updates=change,
         seconds=time.perf_counter()-tic,device='cpu' if device=='cpu' else torch.cuda.get_device_name(),
         peak_bytes=0 if device=='cpu' else int(torch.cuda.max_memory_allocated()))
    return ck,stats


def predict_one(ck,X,names):
    n=len(ck['mean'])
    assert np.array_equal(names[:n],ck['names'])
    net=neural.DirectionalVOI(n,ck['current.weight'].shape[1])
    net.load_state_dict({k:torch.from_numpy(ck[k]) for k in net.state_dict()})
    x=torch.from_numpy(np.clip((X[:,:n]-ck['mean'])/ck['std'],-5,5))
    return call(net,x,torch.from_numpy(ck['means']))


def aggregate(outs):
    p={k:np.mean([r[k] for r in outs],0,dtype=float) for k in outs[0]}
    p['seed_priority']=np.stack([o['prio'] for o in outs],1)
    assert all(np.isfinite(a).all() for a in p.values())
    expected=p['df1']+.05*(p['events'][:,0]-p['events'][:,2])+.02*p['dt']-.02*p['dfp']
    assert np.max(abs(p['prio']-expected))<1.e-6
    return p


def predict(f,x,names):
    torch.set_num_threads(1)
    a=json.loads((v.A/f'f{f}.json').read_text(encoding='utf8'))
    assert a['outer']==f and len(a['models'])==3
    return aggregate([predict_one(v.load(v.A/f'f{f}_s{seed}.npz'),x,names) for seed in v.SEEDS])


def assessment(d,priority):
    panels=[]
    for c in range(1,5):
        sel=d['c']==c
        y=d['label'][sel]
        panels.append(side_stats.voi_one(d['sp'][sel],d['fold'][sel],y[:,:3],y[:,3:6],priority[sel],
                mode='global',draws=0,seed=2026,specimen=d['i'][sel]))
    joint=side_stats.combine_voi(*panels)
    out=[];objective=0.
    for frac,w in zip(v.BUDGETS,(.25,.50,.25)):
        vals=joint[frac]
        delta=vals['delta'][0]
        delta_fp=delta[2]/len(d['x'])
        objective+=w*(delta[0]-.04*delta_fp-.08*max(0,delta_fp))
        out.append(dict(fraction=frac,macro_f1=vals['policy'][0,0],random=vals['random'][0,0],
            delta_f1=delta[0],delta_macro_fp=delta[1],delta_fp=delta[2],delta_tp=delta[3]))
    return float(objective),out


def proxy(f):
    torch.set_num_threads(1)
    lock=v.A/f'proxy{f}.json'
    if lock.is_file():return
    d=v.load(v.C/f'direct{f}.npz')
    assert f not in d['fold'] and len(set(d['sp']))==66
    rounds=[];records=[]
    for cfg in v.CONFIGS:
        rd=cfg['round']
        result=np.full((480,3),np.nan)
        for q in sorted(set(v.FOLDS)-{f}):
            for h in (0,1):
                idx=(d['fold']==q)&(d['half']!=h)
                val=(d['fold']==q)&(d['half']==h)
                assert len(set(d['sp'][idx]))==len(set(d['sp'][val]))==11
                assert set(d['sp'][idx]).isdisjoint(d['sp'][val])
                for j,seed in enumerate(v.SEEDS):
                    base=v.A/'proxy'/f'f{f}_r{rd}_q{q}_hold{h}_s{seed}'
                    if base.with_suffix('.json').exists() and base.with_suffix('.npz').exists():
                        ck=v.load(base.with_suffix('.npz'))
                        info=json.loads(base.with_suffix('.json').read_text())
                    else:
                        ck,info=run_net(d,idx,cfg,seed)
                        info.update(fold=f,q=q,hold=h,training_half=1-h,upstream=v.two(f,q))
                        v.put(base.with_suffix('.npz'),**ck)
                        v.dump(base.with_suffix('.json'),info)
                    records.append(info)
                    # The proxy validation set cannot affect normalization or the six event means.
                    result[val,j]=predict_one(ck,d['x'][val],d['names'])['prio']
                    if len(records)==1:print('VOI pilot real fit',f,info,flush=True)
        assert np.isfinite(result).all()
        score,summary=assessment(d,result.mean(1))
        v.put(v.A/f'proxy{f}_r{rd}.npz',i=d['i'],c=d['c'],seed_priority=result)
        rounds.append(dict(config=cfg,objective=score,validation=summary))
        print('VOI proxy',f,rd,round(score,7),summary[1],flush=True)
    winner=max(rounds,key=lambda a:(a['objective'],-a['config']['round']))
    v.dump(lock,dict(outer=f,version=v.VERSION,locked=v.now(),selected=winner['config'],
        rounds=rounds,n=len(records),fits=records,role='VOI feature tuning proxy only, within 66 species under direct two-group generators'))


def refit(f):
    torch.set_num_threads(1)
    path=v.A/f'f{f}.json'
    if path.exists():return
    fit=json.loads((v.A/f'proxy{f}.json').read_text())
    assert fit['outer']==f and fit['n']==54
    cfg=fit['selected']
    d=v.load(v.C/f'inner{f}.npz')
    assert f not in d['fold'] and len(set(d['sp']))==66 and len(d['x'])==480
    records=[]
    for seed in v.SEEDS:
        p=v.A/f'f{f}_s{seed}'
        if p.with_suffix('.json').exists() and p.with_suffix('.npz').exists():
            stats=json.loads(p.with_suffix('.json').read_text())
        else:
            m,stats=run_net(d,np.ones(len(d['x']),bool),cfg,seed)
            v.put(p.with_suffix('.npz'),**m)
            v.dump(p.with_suffix('.json'),stats)
        records.append(stats)
    v.dump(path,dict(outer=f,version=v.VERSION,locked=v.now(),generator_pairs='inner final policy, training only',
            selected=cfg,models=records))
    print('VOI refit',f,cfg['round'],[a['seconds'] for a in records],flush=True)


def test():
    torch.set_num_threads(1)
    rng=np.random.default_rng(2026);X=[]
    for j in range(120):
        x=rng.random(1814)
        m=rng.random(1814)>.1
        y=rng.random(625).astype('f')*.105
        z=(rng.random((3,625))*.14).astype('f')
        out,names,depth=v.features(x,m,y,z,.6,.3,[.1,.4,.8,-1.e9,.6])
        if j==0:
            x[~m]=np.nan
            out2=v.features(x,m,y,z,.6,.3,[.1,.4,.8,-1.e9,.6])[0]
            assert np.array_equal(out,out2)
        X.append(out)
    a=np.array([[0,0,3,1,0,3,1,0],[0,1,3,0,1,3,0,0],[1,2,3,0,0,3,0,1],
                [1,1,3,2,2,3,1,0],[2,0,3,1,1,3,0,1],[1,0,3,1,0,3,1,1]])
    d=dict(x=np.array(X),names=names,depth=depth,label=np.tile(a,(20,1)),sp=np.arange(120)//4,
           i=np.arange(120)//4,c=np.tile(np.arange(1,5),30),fold=np.repeat(np.arange(3),40))
    outs=[]
    for cfg in v.CONFIGS:
        model,stats=run_net(d,np.arange(120)<96,cfg,2026,'cpu',steps=2)
        outs.append(predict_one(model,d['x'],names))
        assert all(z>0 for z in stats['event_count'])
    p=aggregate(outs)
    val,summary=assessment(d,p['prio'])
    assert np.isfinite(val) and len(summary)==3
    print('Synthetic directional events, gradient/update, masked IR invariance, per-model scoring, three budgets OK',depth,flush=True)

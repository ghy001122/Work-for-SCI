"""Single-trajectory DAPOM training. No measurement access in model or prediction.

The OSA/PO-FiLM/SA-Delta/HBEGA backbone uses the original core.Router
operations with prior=False, no Prox branch, and the final 6x48 graph state.
Only the local CPU preparation calls utilities(). The two learning arms use
the same inputs, target, schedule, seed, minibatch order, and legal masks.
"""
import os, time, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import EK,ZK,NAMES,FLAGS,VOTES,QUERY

RAMAN = np.arange(180.,1430.,2.)
LOG = np.geomspace(374.,4000.,1024)
BANDS = [(RAMAN>374)&(RAMAN<=850), RAMAN>850]
MODEL_KEYS = ('op','glob','aux','x','can','edge','legal','ref','q','band','action_legal')
SEED = 2026


def utilities(metrics, features, c, sp):
    from oracle import _utility
    ref = ZK[features['ref']]
    U = np.full(metrics.shape[:2],np.nan)
    for s in np.unique(sp):
        for j in np.unique(c):
            ids = np.flatnonzero((sp==s)&(c==j))
            if len(ids):
                U[ids] = _utility(metrics[ids],ref[ids])
    U[~features['action_legal']] = np.nan
    return U


def dense(i,h,o,drop=0.,zero=False):
    a=nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,o))
    if zero:nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias)
    return a
class Router(nn.Module):
    def __init__(self,graph='att',drop=.1):
        assert graph in ('att','mlp')
        prior=False
        super().__init__();self.graph=graph;self.prior=prior;self.check=None;self.do=nn.Dropout(drop)
        self.register_buffer('pos',torch.linspace(-1,1,1024));self.register_buffer('win',torch.tensor(np.stack([np.ones_like(LOG),((LOG>=374)&(LOG<=850)),((LOG>850)&(LOG<=1428))]),dtype=torch.float).reshape(3,128,8))
        self.ms=nn.ModuleList([nn.Conv1d(5,16,k,8,k//2) for k in (3,7,15)]);self.norm=nn.ModuleList([nn.LayerNorm(48) for _ in range(8)])
        self.null=nn.Parameter(torch.zeros(3,48));self.ff=dense(48,96,48,drop);self.cv=nn.Sequential(nn.Conv1d(48,96,1),nn.GLU(1),nn.Conv1d(48,48,7,padding=3,groups=48),nn.GroupNorm(6,48),nn.SiLU(),nn.Conv1d(48,48,1))
        self.osa=dense(48,96,48,drop) if graph=='mlp' else nn.Linear(48,144);self.qout=nn.Linear(48,48)
        self.cnn=nn.Sequential(nn.Conv1d(7,24,7,padding=3),nn.SiLU(),nn.Conv1d(24,48,5,padding=2),nn.SiLU());self.register_buffer('bands',torch.tensor(np.stack(BANDS),dtype=torch.float))
        self.ex=nn.Embedding(3,8);self.bnd=nn.Embedding(2,8);self.op=dense(40,64,48);self.film=dense(40,64,96,zero=True);self.emb=nn.Linear(48*4+7+3,48)
        if graph=='mlp':self.ctx=dense(48*2+12,128,48,drop)
        else:self.qkv=nn.Linear(48,144);self.bias=dense(12,24,4,zero=True);self.proj=nn.Linear(48,48)
        self.ff2=dense(48,96,48,drop);self.local=dense(96+48+7+8+7,64,1,drop,prior);self.res=dense(96+48+7+8+7,64,1,drop,True)
        self.U = nn.Linear(48,4,bias=False)
        self.V = nn.Linear(len(NAMES),4,bias=False)
        self.g = dense(48+len(NAMES)+4,32,1,zero=True)
        self.register_buffer('expert',torch.tensor(EK,dtype=torch.long))
        self.register_buffer('zero',torch.tensor(ZK[EK],dtype=torch.long))

    def forward(self,z):
        x=z['x'];n=len(x);mask=x[:,2].reshape(n,128,8);vis=mask.mean(2);x=torch.cat((x,self.pos.expand(n,1,-1)),dim=1);a=torch.cat([layer(x) for layer in self.ms],1).transpose(1,2);a=a+.5*self.do(self.ff(self.norm[0](a)))
        def heads(u):return u.reshape(n,u.size(1),4,12).transpose(1,2)
        q=self.osa(self.norm[1](a))
        if self.graph!='mlp':
            q,k,v=map(heads,q.chunk(3,-1));logit=(q@k.transpose(-1,-2))/math.sqrt(12)+.25*(vis[:,None,None,:]+1e-6).log();att=logit.masked_fill(vis[:,None,None,:]<=0,-1e6).softmax(-1)*(vis[:,None,None,:]>0);q=(att@v).transpose(1,2).reshape(n,128,48)
        a=a+self.do(self.qout(q));a=a+self.do(self.cv(self.norm[2](a).transpose(1,2)).transpose(1,2));a=self.norm[3](a)
        w=(mask[:,None]*self.win[None]).sum(-1);den=w.sum(-1,keepdim=True);qt=torch.where(den>0,w@a/den.clamp_min(1),self.null[None]);q=qt[:,0,None].expand(-1,3,-1);gl=z['glob'][:,None].expand(-1,3,-1)
        sh=self.cnn(z['can'].flatten(0,1));cand=((sh@self.bands.T)/self.bands.sum(1)).transpose(1,2).reshape(n,3,2,48)
        ex=self.ex.weight[None].expand(n,-1,-1);op=torch.cat((z['op'],gl[:,:,None].expand(-1,-1,2,-1),ex[:,:,None].expand(-1,-1,2,-1),self.bnd.weight[None,None].expand(n,3,-1,-1)),3)
        gm,bt=(.5*self.film(op).tanh()).chunk(2,-1);cs=self.norm[4](cand)*(1+gm)+bt
        H=self.emb(torch.cat((cs,self.op(op),q[:,:,None].expand(-1,-1,2,-1),qt[:,None,1:].expand(-1,3,-1,-1),z['aux'][:,:,None].expand(-1,-1,2,-1),(den.squeeze(-1)<=0).float()[:,None,None].expand(-1,3,2,-1)),3)).reshape(n,6,48)
        valid=z['legal'].repeat_interleave(2,1);pairs=valid[:,None,:]&valid[:,:,None];h=self.norm[5](H)
        if self.graph=='mlp':
            m=(h*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None].clamp_min(1);e=(z['edge']*pairs[:,:,:,None]).sum(2)/pairs.sum(2,keepdim=True).clamp_min(1);Z=H+self.do(self.ctx(torch.cat((h,m.expand_as(h),e),-1)))
        else:
            parts=self.qkv(h).split(48,-1);qq,kk=map(heads,parts[:2]);logit=(qq@kk.transpose(-1,-2))/math.sqrt(12)+self.bias(z['edge']).tanh().permute(0,3,1,2);att=logit.masked_fill(~pairs[:,None],-1e6).softmax(-1)*pairs[:,None]
            Z=H+self.do(self.proj((att@heads(parts[2])).transpose(1,2).reshape_as(H)))
        Z=Z+self.do(self.ff2(self.norm[7](Z)));other=torch.cat((q,z['aux'],ex,gl),2)
        loc=self.local(torch.cat((H.reshape(n,3,96),other),2)).squeeze(2);ctx=self.res(torch.cat((Z.reshape(n,3,96),other),2)).squeeze(2)
        op = loc + ctx
        op = op - op.gather(1,z['ref'][:,None])
        nodes = Z.reshape(n,3,2,48)[:,self.expert]
        pooled = (nodes*z['band'][:,:,:,None]).sum(2)
        response = z['q']
        cross = self.U(pooled)*self.V(response)
        g = self.g(torch.cat((pooled,response,cross),2)).squeeze(2)
        residual = g-g[:,self.zero]
        score = op[:,self.expert]+residual
        legal = z['action_legal']
        return dict(S=score.masked_fill(~legal,-1e6),
                    S_op=op.masked_fill(~z['legal'],-1e6),
                    R=residual.masked_fill(~legal,0),patch=a,vis=vis)


def _normalize(arr,obs,flags,axes,stats,name):
    """Fit on eligible observations only. Disable unsupported columns on transfer."""
    arr = np.asarray(arr,float)
    if name not in stats:
        ok = obs & np.isfinite(arr)
        count = ok.sum(axis=axes,keepdims=True)
        mean = np.where(ok,arr,0).sum(axis=axes,keepdims=True)/np.maximum(count,1)
        var = np.where(ok,(arr-mean)**2,0).sum(axis=axes,keepdims=True)/np.maximum(count,1)
        sd = np.where(var<1e-6,1,np.sqrt(var))
        stats[name] = dict(count=count.tolist(),mean=mean.tolist(),std=sd.tolist(),flags=flags)
    cfg=stats[name]
    m,s,count = map(lambda k:np.asarray(cfg[k]),('mean','std','count'))
    v = np.clip((arr-m)/s,-4,4)
    v[...,flags] = arr[...,flags]
    return np.where(obs & np.isfinite(arr) & ((count>0) | np.isin(np.arange(arr.shape[-1]),flags)),v,0)


def transform(x,device='cpu',stats=None):
    stats = dict(q_order=NAMES) if stats is None else stats
    assert stats['q_order']==NAMES
    d={k:x[k] for k in MODEL_KEYS}
    active = d['legal']
    ok = active.any(1)
    glob = d['glob'].copy()
    glob[glob[:,6]>0,3] = np.nan
    op = d['op'].copy()
    op[:,:,:,12] = np.where(op[:,:,:,13]>0,np.nan,op[:,:,:,12])
    op[:,:,:,2:6] = np.where(op[:,:,:,15:16]>0,np.nan,op[:,:,:,2:6])
    d['op'] = _normalize(op,active[:,:,None,None],[10,11,13,15,16],(0,),stats,'op')
    d['aux'] = _normalize(d['aux'],active[:,:,None],[1,2],(0,),stats,'aux')
    d['glob'] = _normalize(glob,ok[:,None],[5,6],(0,),stats,'glob')
    d['q'] = _normalize(d['q'],d['action_legal'][:,:,None],
                        [j for j,n in enumerate(NAMES) if n in FLAGS],(0,1),stats,'q')
    assert all(np.isfinite(x).all() for x in d.values())
    return {k:torch.as_tensor(v,device=device,dtype=(
        torch.bool if k in ('legal','action_legal') else torch.long if k=='ref' else torch.float32))
        for k,v in d.items()},stats


def _target_weights(i,c,sp):
    assert len(set(zip(i,c)))==len(i)
    ix = np.lexsort((c,i)).reshape(-1,5)
    assert np.all(i[ix]==i[ix[:,:1]]) and np.all(c[ix]==np.arange(5))
    assert np.all(sp[ix]==sp[ix[:,:1]])
    _,group,number = np.unique(sp,return_inverse=True,return_counts=True)
    weight = np.where(c==0,.5,.125)/(number[group]/5)
    weight /= weight.mean()
    return ix,weight


def _loss(net,z,target,weight):
    pred = net(z)
    valid = z['legal']
    mask = z['action_legal']
    # Exclude background-only rows from categorical distributions and decisions.
    ok = valid.any(1)
    op = pred['S_op'][ok]
    t = target[ok][:,[0,1,4]]
    use = valid[ok]
    huber = F.smooth_l1_loss(op,t,reduction='none')
    huber = (huber*use).sum(1)/use.sum(1).clamp_min(1)
    t = t.masked_fill(~use,-1e6)
    logp = op.log_softmax(1)
    ce = -(t.softmax(1)*logp).sum(1)
    regret = (logp.exp()*(t.amax(1,keepdim=True)-t)).sum(1)
    op_loss = huber+.25*ce+.10*regret
    delta = pred['R']
    sub = target-target[:,net.zero]
    fit = F.smooth_l1_loss(delta,sub,reduction='none')
    dloss = torch.zeros_like(weight)
    regret = torch.zeros_like(weight)
    ne = torch.zeros_like(weight)
    for offset in (1,4):
        slots = slice(offset,offset+3)
        use = mask[:,slots]
        count = use[:,1:].sum(1)
        ne = ne+(count>0)
        dloss = dloss+(fit[:,slots][:,1:]*use[:,1:]).sum(1)/count.clamp_min(1)
        # A singleton legal zero has exactly zero regret. Only evaluate
        # nontrivial distributions; the mean below includes all legal experts.
        nonempty = count>0
        loc = delta[nonempty,slots].masked_fill(~use[nonempty],-1e6)
        teacher = sub[nonempty,slots].masked_fill(~use[nonempty],-1e6)
        reg = (loc.softmax(1)*(teacher.amax(1,keepdim=True)-teacher)).sum(1)
        regret[nonempty] = regret[nonempty]+reg
    q = F.normalize(pred['patch'],dim=-1).reshape(-1,5,128,48)
    v = pred['vis'].reshape(-1,5,128)
    w = torch.minimum(v,v[:,:1])
    visible = ((q-q[:,:1].detach()).square().sum(3)*w).sum(2)/w.sum(2).clamp_min(1)
    row = .05*visible.flatten()+dloss/ne.clamp_min(1)+.10*regret/valid.sum(1).clamp_min(1)
    return ((weight[ok]*(op_loss+row[ok])).sum()/len(weight))


def _batch(d,ix):
    return {k:v[ix] for k,v in d.items()}


@torch.no_grad()
def _predict(net,d):
    net.eval()
    scores = {k:[] for k in ('S','S_op','R')}
    for i in range(0,len(d['x']),64):
        y = net(_batch(d,slice(i,i+64)))
        for k in scores:
            scores[k].append(y[k].cpu().numpy())
    scores = {k:np.concatenate(v) for k,v in scores.items()}
    assert all(np.isfinite(v).all() for v in scores.values())
    assert not scores['R'][:,ZK].any()
    return scores


def predict(path,feature_dict,device='cpu'):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    net = Router(ck['graph']).to(device)
    net.load_state_dict(ck['weights'])
    x,_ = transform(feature_dict,device,ck['stats'])
    return _predict(net,x)


def _save(path,obj):
    temp = path.with_suffix('.partial')
    torch.save(obj,temp)
    os.replace(temp,path)


def trajectory(train,graph,epochs,out,val=None):
    """One fixed GPU trajectory. Replay committed epochs before resuming, if needed.

    Yields (1-based epoch, scores or None, log). The caller owns the checkpoint
    and threshold decision. T_max is fixed even for a shorter selected refit.
    """
    assert graph in ('att','mlp') and 1<=epochs<=6
    assert torch.cuda.is_available(), "This protocol requires AutoDL CUDA."
    feature_dict,raw,i,c,sp = train
    assert len(np.unique(sp)) in ((44,) if val is not None else (66,88))
    ids,weight = _target_weights(i,c,sp)
    out = Path(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    device = 'cuda'
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = Router(graph).to(device)
    head = list(model.U.parameters())+list(model.V.parameters())+list(model.g.parameters())
    new = {id(p) for p in head}
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in new],lr=2e-4),
                             dict(params=head,lr=1e-3)],weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6)
    params = sum(p.numel() for p in model.parameters())
    X,stats = transform(feature_dict,device)
    if val is not None:
        V,_ = transform(val,device,stats)
    legal = feature_dict['action_legal']
    assert np.isfinite(raw[legal]).all() and legal.any()
    scale = max(1.,float(np.quantile(abs(raw[legal]),.9)))
    target = torch.as_tensor(np.where(legal,raw/scale,0),device=device,dtype=torch.float32)
    wt = torch.as_tensor(weight,device=device,dtype=torch.float32)
    first,connected = None,None
    signature = dict(graph=graph,seed=SEED,n_species=len(np.unique(sp)),n_rows=len(raw),
                     purpose='inner' if val is not None else 'refit',s_U=scale,
                     sample=i.tolist(),condition=c.tolist(),legal_counts=legal.sum(0).tolist())
    for ep in range(1,epochs+1):
        path = Path(f'{out}_e{ep}.pt')
        if path.exists():
            ck = torch.load(path,map_location='cpu',weights_only=True)
            assert ck['signature']==signature and ck['epoch']==ep and ck['stats']==stats
            model.load_state_dict(ck['weights'])
            opt.load_state_dict(ck['optimizer'])
            sched.load_state_dict(ck['scheduler'])
            rng.bit_generator.state = ck['rng']
            torch.set_rng_state(ck['cpu_rng'])
            torch.cuda.set_rng_state(ck['cuda_rng'])
            log = ck['log']
            first,connected = log['first_batch'],log['connected_batch']
            yield ep,(_predict(model,V) if val is not None else None),log
            continue
        t = time.perf_counter()
        model.train()
        seq = rng.permutation(len(ids))
        losses = []
        lr = [float(g['lr']) for g in opt.param_groups]
        for b in range(0,len(seq),8):
            ix = ids[seq[b:b+8]].ravel()
            rows = torch.as_tensor(ix,device=device,dtype=torch.long)
            z = _batch(X,rows)
            y = target[rows]
            opt.zero_grad(set_to_none=True)
            loss = _loss(model,z,y,wt[rows])
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if connected is None:
                nz = z['action_legal'][:,[2,3,5,6]]
                delta = (y-y[:,model.zero])[:,[2,3,5,6]]
                if torch.any(nz & (delta!=0)):
                    norms = [float(p.grad.norm()) for p in (model.g[-1].weight,model.U.weight,model.V.weight)]
                    assert all(math.isfinite(x) for x in norms)
                    report = dict(epoch=ep,batch=b//8,loss=float(loss.detach()),norm=float(grad),
                                  n_nonzero=int(nz.sum()),lr=lr,head=norms[0],U=norms[1],V=norms[2],
                                  samples=i[ix[::5]].tolist(),shape=list(z['x'].shape))
                    if first is None:
                        first = report
                        print(out.name,'first supervised batch',first,flush=True)
                    elif min(norms)>0:
                        connected = report
                        print(out.name,'PRIB connected',connected,flush=True)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        assert np.isfinite(losses).all()
        log = dict(path=str(path),epoch=ep,graph=graph,seed=SEED,params=params,
                   lr=lr,s_U=scale,loss=float(np.mean(losses)),seconds=time.perf_counter()-t,
                   device=torch.cuda.get_device_name(),first_batch=first,connected_batch=connected)
        _save(path,dict(weights=model.state_dict(),stats=stats,graph=graph,epoch=ep,s_U=scale,
                        params=params,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                        rng=rng.bit_generator.state,cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),signature=signature,log=log))
        yield ep,(_predict(model,V) if val is not None else None),log


def permuted(feature_dict,c,sp,kind,rep,f=0):
    """Fixed legal controls. No edits to donor identities, op, spectra or reference.

    Return the modified raw input plus effective permutation coverage [N,3].
    A vote block is per expert and branch, including that expert's zero action.
    This preserves P/Q coherence across both directions.
    """
    from scipy.optimize import linear_sum_assignment
    assert rep in (0,1,2) and kind in ('query','votes')
    x = feature_dict
    rng = np.random.default_rng(SEED+int(f))
    n = len(c)
    def assignment(rows):
        s = sp[rows]
        aa,bb = linear_sum_assignment(rng.random((len(s),len(s)))+100*(s[:,None]==s[None]))
        good = s[aa]!=s[bb]
        return rows[aa[good]],rows[bb[good]]
    for _ in range(rep+1):
        source = np.tile(np.arange(n)[:,None],(1,3))
        for cond in range(5):
            ix = np.flatnonzero(c==cond)
            if kind=='query':
                to,fr = assignment(ix)
                source[to] = fr[:,None]
            else:
                for k,start in ((1,2),(2,5)):
                    branch = np.argmax(x['q'][:,start,:3],axis=1)
                    for j in (1,2):
                        to,fr = assignment(ix[(branch[ix]==j)&x['legal'][ix,k]])
                        source[to,k] = fr
    moved = source!=np.arange(n)[:,None]
    assert np.all(sp[source][moved]!=np.broadcast_to(sp[:,None],source.shape)[moved])
    qq = x['q'].copy()
    out = dict(x,q=qq)
    if kind=='query':
        rows = source[:,0]
        for name in ('x','glob'):
            out[name] = x[name][rows]
        start = NAMES.index(QUERY[0])
        qq[:,:,start:] = x['q'][rows,:,start:]
    else:
        first = NAMES.index(VOTES[0])
        last = NAMES.index(VOTES[-1])+1
        for k,sl in [(1,slice(1,4)),(2,slice(4,7))]:
            qq[:,sl,first:last] = x['q'][source[:,k],sl,first:last]
            diff = qq[:,sl,NAMES.index('P_vote')]-qq[:,sl,NAMES.index('Q_vote')]
            signed = np.where(qq[:,sl,NAMES.index('relative')]>0,diff*np.array([0,-1,1]),np.nan)
            qq[:,sl,NAMES.index('vote_difference')] = signed
            qq[:,sl,NAMES.index('vote_missing')] = ~np.isfinite(signed)
    return out,moved

from core import *
from itertools import product

def groups(z,k):
    ix=np.arange(len(k));met=z['met'][ix,k];sp=corpus()['species'][z['i']];return [stat(met[z['c']==c],sp[z['c']==c]) for c in range(5)]
def check(z,k,base=None,cap=1.3):
    g=groups(z,k);ii=np.flatnonzero(z['c']==0);acc=top(z['i'][ii],z['ys'][ii,k[ii]]);a=g[0];pen={}
    if base:
        b=base['g'];pen={'f1':(b[0]['f1']-.003-a['f1'])/.003,'rmse':(a['rmse']-b[0]['rmse']-.001)/.001,'top':(base['top']-.015-acc)/.015,'fp':(a['fp']-cap)/.1}
        for t,limit in [('fp',.10),('zero',.05)]:pen['deg_'+t]=(np.mean([i[t]-j[t] for i,j in zip(g[1:],b[1:])])-limit)/limit
        pen['silent']=sum(x['zero']==1 and y['zero']<1 for x,y in zip(g[1:],b[1:]))
    p=sum(max(0,v) for v in pen.values());return dict(g=g,top=acc,J=mixed(g),penalty=p,violations={k:v for k,v in pen.items() if v>1e-9},fp=np.dot(JW,[a['fp'] for a in g]),ok=p<=1e-9)
def order(a):return (not a['ok'],a['penalty'] if not a['ok'] else 0,-a['J'],a['fp'],a.get('epoch',0),a.get('trial',0))
def fixed(z,j):return np.where(z['legal'][:,j],j,z['legal'].argmax(1))
def lock_basics(t,v):
    base=check(v,fixed(v,0));fx=[dict(check(v,fixed(v,j),base),fixed=j) for j in range(3)];opts=[]
    for cut,q,d in product([.25,.5,.75,.9],[.8,.95],[0,1]):
        rule=[cut,float(np.quantile(t['glob'][t['c']==0,3],q)),d];opts.append(dict(check(v,ruleidx(v,rule),base),rule=rule,q=q))
    return dict(fixed_candidates=fx,rules=opts,fixed=min(fx,key=order)['fixed'],rule=min(opts,key=order)['rule'],q=min(opts,key=order)['q'],base=base)

def batch(z,ii):return {k:v[ii] for k,v in z.items() if k not in ('comp','weight')}
@torch.no_grad()
def predict(net,X):
    net.eval();vals=[net(batch(X,slice(i,i+64))) for i in range(0,len(X['x']),64)];return [torch.cat([a[j] for a in vals]).cpu().numpy() for j in [0,3,4]]

def train(t,v,basic,recipe,name,epochs=30):
    dest=K/(name+'.pt');log=R/(name+'.json')
    if log.exists() and dest.exists():return cfg(log)['best']
    assert torch.cuda.is_available();seed=recipe['seed'];torch.manual_seed(seed);gen=np.random.default_rng(seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    rule=basic['rule'];X,stats=transform(t,rule,'cuda');net=Router(**recipe).cuda();opt=torch.optim.AdamW(net.parameters(),lr=recipe['lr'],weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30);num=sum(p.numel() for p in net.parameters());ix=np.lexsort((t['c'],t['i'])).reshape(-1,5);assert (t['c'][ix]==np.arange(5)).all() and np.all(np.ptp(t['i'][ix],axis=1)==0)
    u=t['comp']@np.array([1,1,recipe['fp'],.25,.5]);scale=max(1,float(np.quantile(abs(u[t['legal']]),.9)));U=torch.tensor(u,dtype=torch.float32,device='cuda');hist=[];best=None;stamp=time.time()
    if v is not None:Y,_=transform(v,rule,'cuda',stats);v['r']=ruleidx(v,rule)
    def save(ep):
        tmp=dest.with_suffix('.tmp');torch.save(dict(weights=net.state_dict(),stats=stats,rule=rule,recipe=recipe,epoch=ep,scale=scale,params=num),tmp);os.replace(tmp,dest)
    for ep in range(1,epochs+1):
        net.train();ls=[];seq=gen.permutation(len(ix))
        for j in range(0,len(seq),8):
            ii=torch.tensor(ix[seq[j:j+8]].flatten(),device='cuda');d=batch(X,ii);d['weight']=X['weight'][ii];opt.zero_grad(set_to_none=True);first=ep==1 and j==0;loss,score=losses(net,d,U[ii],scale,recipe['temp'],first);loss.backward();grad=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();ls.append(loss.detach())
            if first:
                witness=dict(device=torch.cuda.get_device_name(),shape=list(d['x'].shape),loss=loss.item(),grad=float(grad),prox=net.check,params=num,seed=seed,log_grid_derivative='per log-grid sample',batch=t['i'][ii.cpu().numpy()].tolist());print(name,'real batch',witness,flush=True);js(R/(name+'_batch.json'),witness)
        sched.step();avg=float(torch.stack(ls).mean());assert math.isfinite(avg)
        if v is None:hist.append(dict(epoch=ep,loss=avg));continue
        s=predict(net,Y)[0];assert np.isfinite(s).all();evaluated=[]
        for tau in (None,.25,.5):
            j,k=hard(v,s,tau);res=check(v,k,basic['base']);evaluated.append(dict(res,epoch=ep,trial=recipe['trial'],recipe=recipe,tau=tau,switch=int((k!=v['r']).sum()),argmax=int((j!=v['r']).sum()),loss=avg))
        win=min(evaluated,key=order);hist.append(win)
        if best is None or order(win)<order(best):best=win;save(ep)
        if ep-best['epoch']>=5:break
    if v is None:save(ep);best=hist[-1]
    js(log,dict(history=hist,best=best,seconds=time.time()-stamp,params=num,recipe=recipe));print(name,ep,best['epoch'],best.get('J'),best.get('ok'),best.get('switch'),flush=True);return best
def run(f):
    t,v=[read(A/('%s%d.npz'%(k,f))) for k in ('train','val')];base=lock_basics(t,v);js(G/('basics%d.json'%f),base);tr=[]
    def trial(r):
        r=dict(r,trial=len(tr)+1);row=train(t,v,base,r,'f%d_t%d'%(f,r['trial']));tr.append(row);js(T/('trial_results%d.json'%f),tr)
    a=dict(graph='att',prior=True,drop=.10,lr=.0002,temp=2,fp=1.5,seed=2026);trial(a);trial(dict(a,graph='prox'));winner=min(tr,key=order);b=winner['recipe'];g=winner['g'];ref=base['base']['g'];sil=sum(x['zero']-y['zero'] for x,y in zip(g,ref));lost=sum(x['tp']-y['tp'] for x,y in zip(g,ref));adj={'fp':.5} if sil>0 and lost<0 else {'prior':False};trial(dict(b,**adj));trial(dict(min(tr,key=order)['recipe'],drop=.05,lr=.0004,temp=1));trial(dict(min(tr,key=order)['recipe'],seed=42026));winner=min(tr,key=order)
    mlp=train(t,v,base,dict(a,graph='mlp',trial=0),'f%d_mlp'%f);lock=dict(neural=winner,mlp=mlp,fixed=base['fixed'],q=base['q'],rule=base['rule'],adjustment=adj,reason='guard, normalized violation, J, FP, epoch, trial; five trials; no unqualified optional sixth',refit_species=66);js(G/('lock%d.json'%f),lock)
    del t,v
    z=read(A/('refit%d.npz'%f));assert len(set(corpus()['species'][z['i']]))==66
    for nm in ('neural','mlp'):train(z,None,lock,lock[nm]['recipe'],'f%d_%s_final'%(f,nm),lock[nm]['epoch'])
    print('locked and refit',f,winner['trial'],winner['epoch'],flush=True)

from deploy import *
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
from base import RUN,CFG,CK
def sample(f,arm):
    import torch
    from menu import menu
    from selection import obs_qual
    from geometry_cache import rough
    from base import log_channels
    from model import AnchorDelta
    def sources():return OLD.parent/'LogPhyMoE-Sprint/src'
    def native_path(f,library=False):return sources().parent/'cache'/('stress_s2026_f%d'%f+('_library' if library else '')+'.npz')
    def asset(key):return OLD.parent/'autodl/s0-v32-seed2026-20261202/stripe/seed-2026/B'/key/'epoch_200/model.pth'
    source=sources();sys.path.insert(0,str(source));sys.path.insert(0,str(source/"original"))
    from apply_locked import Application,prep_native,cuda
    from src.preprocess import grid_and_mask
    from physpec_bridge.geometry import IR
    from stage0_gpu import make_models,get_upstream
    from base import read
    start=time.perf_counter();inp=np.load(native_path(f))
    orig=read(native_path(f,True));d=dict(ir=orig["ir"],im=orig["ir_mask"],y=orig["raman"],ym=orig["mask"])
    control=json.loads((CFG/f"outer_release{f}.json").read_text());fr=json.loads((CFG/f"front{f}.json").read_text())
    # Seed 2026 fold zero is the native, common benchmark panel for all methods.
    assert control["front"]=="R0" and f==0
    conf=json.loads((CFG/"bench_control.json").read_text());key_to_half=conf["halves"];cuts=conf["align"]
    app=Application.__new__(Application);app.lib=orig;app.ranker={k[5:]:v for k,v in orig.items() if k.startswith("rank_")};app.scale={k[6:]:v for k,v in orig.items() if k.startswith("scale_")}
    use_b=arm!="D_LP";wb=0;params=0;rb=0
    if use_b:
        weight=asset(f"fold_{f}");models,_=make_models(torch,get_upstream(None));app.b=models["B"]().cuda().eval()
        app.b.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True));wb=weight.stat().st_size;params=sum(p.numel() for p in app.b.parameters())
    native=inp['native'];offset=inp['offset'];ids=inp['ids'];coeff=inp['controller'];lock=cfg(G/'lock0.json');cal=cfg(G/'cal0_0.json');new=phy=cache=0
    if arm not in ['B','D']:
        lib=scope(f,'outer');D=lib.d
        phy=sum(lib.heads[v]['b'].size for v in range(3))+sum(lib.ranks[v]['r_coef'].size+1 for v in (1,2))
        cache=sum(a.nbytes for l in [*lib.heads.values(),*lib.ranks.values()] for a in l.values())
        from front import quality,geometry
        q=quality()
        for v in (1,2):geometry(v)
    if arm in ['neural','mlp']:
        name='f0_'+arm+'_final';net,ck=load(name);rb=(K/(name+'.pt')).stat().st_size;new=sum(a.numel() for a in net.parameters())
    def one(n):
        sid=ids[n];xy=native[offset[n]:offset[n+1]];x,m,par=prep_native(xy,'clean',sid);bg=app.baseline(x,m,par,sid)
        if arm=='B':return bg
        h=key_to_half[str(sid)];gain=.9*np.prod(coeff[n,0,:2])
        if arm=='D':
            pool=app.retrieval(x,m);jj=np.array([j for j,a in pool]);pool=dict(j=jj,amp=[a for j,a in pool],mean=orig['mean'],fallback=False);qual=obs_qual(x,m,rough(x,m),fr['rough95']);return menu(x,m,pool,d,gain,bg,cuts[h],qual,False)[0][0]
        idx=np.flatnonzero(D['ids']==sid)[0];assert np.array_equal(m,D['mask'][0,idx]);lib.external_data=dict(x=x[None],mask=m[None],rough=[rough(x,m)],mid=[int(q['maskid'][0,idx])],geo={v:pairset(x[None],m[None],D['ir'],D['im'],v) for v in range(3)})
        z={k:np.asarray(val)[None] for k,val in build(lib,'outer',-1,0,0,gain,cuts[h],bg).items()};z['r']=ruleidx(z,lock['rule']);k=z['r'][0]
        if arm!='r':
            X,_=transform(z,ck['rule'],'cuda',ck['stats']);s=predict(net,X)[0];k=hard(z,s,float(cal[int(h)][arm]['tau']))[1][0]
        return z['ys'][0,k]
    took=[];out=[]
    with torch.inference_mode():
        for i in range(3):one(i)
        torch.cuda.synchronize();init=time.perf_counter()-start;torch.cuda.reset_peak_memory_stats()
        for i in range(len(ids)):
            at=time.perf_counter();out.append(one(i));torch.cuda.synchronize();took.append(1000*(time.perf_counter()-at))
    z=read(A/'pub0_0.npz');D=corpus();ii=[np.flatnonzero((D['ids'][z['i']]==a)&(z['c']==0))[0] for a in ids];ref=z['bg'][ii]*10 if arm=='B' else z['ys'][ii,0 if arm=='D' else z[arm][ii]]
    val=dict(arm=arm,backbone=params,neural=new,physical_heads=phy,parameters=params+new+phy,weights_bytes=wb+rb,library_bytes=native_path(f,True).stat().st_size if arm!='B' else 0,head_bytes=cache,device=torch.cuda.get_device_name(),n=len(ids),batch=1,warmup=3,init_seconds=init,p50_ms=np.median(took),p95_ms=np.percentile(took,95),peak_gpu_bytes=torch.cuda.max_memory_allocated(),max_abs=np.max(np.abs(ref-out)),times=took)
    js(T/('native_'+arm+'.json'),val);print(arm,val['p50_ms'],val['max_abs'],flush=True)
def run(f):
    for arm in ('B','D','r','mlp','neural'):
        if not (T/('native_'+arm+'.json')).exists():subprocess.run([sys.executable,'-Bu',__file__,str(f),arm],check=True)
if __name__=='__main__':sample(int(sys.argv[1]),sys.argv[2])

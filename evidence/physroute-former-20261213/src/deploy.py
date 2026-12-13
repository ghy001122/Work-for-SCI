from publish import *
import datetime,hashlib
from geometry_cache import rough,pairset

def external(lib,inp,old):
    policy=cfg(OLD/'configs/full_controls.json');d=lib.d
    ext=dict(x=inp['x'],mask=inp['mask'],B=old['B'],geo={},witness={},cuts=policy['cuts'],challenger='single_log')
    exmask,mid=np.unique(ext['mask'],axis=0,return_inverse=True);ext['mid']=-1-mid;ext['rough']=np.array([rough(x,m) for x,m in zip(ext['x'],ext['mask'])])
    for v in range(3):
        ext['geo'][v]=pairset(ext['x'],ext['mask'],d['ir'],d['im'],v)
        if v:ext['witness'][v]=[pairset(d['ir'],d['im']&m,d['ir'],d['im'],v) for m in exmask]
    lib.external_data=ext

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(f):
    if (G/'seal4.json').exists():return
    assert f==4 and torch.cuda.is_available()
    if not (G/'fit4.json').exists():
        locks=[cfg(G/('lock%d.json'%a)) for a in range(4)]
        def mode(v):return min(v,key=lambda a:(-v.count(a),a))
        z=labelled(cat(*(make(a,'outer',0,p=0,h=-1) for a in range(4))))
        q=mode([l['q'] for l in locks]);rule=[mode([l['rule'][0] for l in locks]),float(np.quantile(z['glob'][z['c']==0,3],q)),mode([l['rule'][2] for l in locks])];lock=dict(fixed=mode([l['fixed'] for l in locks]),q=q,rule=rule)
        for nm in NMS:
            a=[l[nm] for l in locks];trial=mode([u['recipe']['trial'] for u in a]);sel=next(u for u in a if u['recipe']['trial']==trial);lock[nm]=dict(recipe=sel['recipe'],epoch=int(np.median([u['epoch'] for u in a])),tau=None if sum(u['tau'] is None for u in a)>=2 else .25)
        js(G/'lock4.json',lock);print(lock,flush=True)
        for nm in NMS:train(z,None,lock,lock[nm]['recipe'],'f4_%s_final'%nm,lock[nm]['epoch'])
        js(G/'fit4.json',dict(complete=True));del z
    lock=cfg(G/'lock4.json');spec=cfg(OLD/'configs/deployment.json')
    for p in range(2):
        v=cat(*(read(A/('pubcal%d_%d_%d.npz'%(a,p,h))) for a in range(4) for h in range(2)));v['r']=ruleidx(v,lock['rule']);sc=scale(v,v['neural_s']);cal=calib(v,lock,p,sc);js(G/('cal4_%d.json'%p),dict(sc=sc,cal=cal));del v
    prior=OLD.parent/'LogPhyMoE-Sprint'/'cache';inp=read(prior/'external_s2026_f4.npz');old=read(prior/'external_s2026_f4_output.npz');assert np.array_equal(inp['ids'],old['ids']) and len(set(inp['ids']))==394
    lib=scope(4,'outer');external(lib,inp,old);print('external geometry ready',flush=True)
    for p,pt in enumerate(['fp130','fp100']):
        c=spec['point'][pt];q=cfg(G/('cal4_%d.json'%p));rows=[build(lib,'outer',-1,0,i,c['gain'],c['align'],old['B'][i]) for i in range(394)];z={k:np.stack([a[k] for a in rows]) for k in rows[0]};infer(z,4,lock);apply(z,[q['cal']],np.zeros(394,int),q['sc']);z.update(ids=inp['ids'],repaired=inp['repaired']);assert np.isfinite(z['risk']).all()
        for name in ['neural','mlp','r','fixed']:z['spectrum_'+name]=z['ys'][np.arange(394),z[name]]
        store(A/('pubext%d.npz'%p),z);print('sealed',pt,flush=True)
    files=[A/'pubext0.npz',A/'pubext1.npz',G/'lock4.json',G/'cal4_0.json',G/'cal4_1.json',G/'runtime.json',*K.glob('f4*final.pt')];js(G/'seal4.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),n=394,sha256={p.relative_to(P).as_posix():digest(p) for p in files}))

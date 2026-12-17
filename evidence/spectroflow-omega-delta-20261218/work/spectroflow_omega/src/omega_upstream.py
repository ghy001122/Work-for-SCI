"""Scope-safe CPU adapters to the frozen upstream libraries and the unshifted bank."""
from pathlib import Path
import sys,os,re,itertools,time,json,csv
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
O=Path(__file__).resolve().parents[1]
S=O.parent/'spectroflow_final'
U=O/'cache/upstream'
ROLES='Q1 Q2 R P R2 G7 D R1'.split()
GROUPS='0123'

def role(t,q,suffix=None):
    t=''.join(sorted(str(i) for i in t));q=str(q)
    assert len(t)==len(set(t)) and q not in t and set(t)<=set(GROUPS)
    tail=('_oof' if len(t)==3 else '') if suffix is None else ('_'+str(suffix).lstrip('_') if suffix else '')
    return f't{t}_q{q}'+tail

def train(t):
    s=''.join(sorted(str(i) for i in t))
    assert s and set(s)<=set(GROUPS) and len(s)==len(set(s))
    return [f't{s}_half{h}' for h in (0,1)] if len(s)==1 else [role(s.replace(q,''),q) for q in s]

def conformal(q):
    q=int(q);cal=(q+1)%4
    t=''.join(str(i) for i in range(4) if i not in (q,cal))
    return role(t,cal),role(t,q)

def decode(name):
    hit=re.fullmatch(r't([0-3]+)_(?:half([01])|q([0-4]))(_oof|_strict|_stress)?(_jtrain|_j[012])?',name)
    if not hit:raise ValueError(name)
    s,h,q,a,j=hit.groups()
    assert s==''.join(sorted(set(s)))
    if h is not None:
        assert len(s)==1 and not a
        return tuple(map(int,s)),int(s),int(h),'',j or ''
    assert q not in s
    if len(s)==3:assert a in ('_oof','_strict','_stress'), 'refusing old opposite-half roles'
    else:assert a is None or (a=='_strict' and len(s)==2)
    if len(s)==4:assert q=='4' and not j
    return tuple(map(int,s)),int(q),None,a or '',j or ''

def paths(name):
    _,_,_,suffix,j=decode(name)
    if j or suffix in ('_strict','_stress'):
        folder=U/name
        return {'shared':folder/'shared.npz','a0':folder/'a0.npz','upstream':folder/'upstream.npz'}
    return {'shared':S/'inputs'/name/'shared.npz','a0':S/'inputs'/name/'a0.npz','upstream':S/'upstream'/(name+'.npz')}

def training_names():
    return [u for n in [2,1,3,4] for t in itertools.combinations(GROUPS,n) for u in train(t)]

def release_names():
    return [role(GROUPS.replace(q,''),q,k) for k in ['strict','stress'] for q in GROUPS]+['t0123_q4']

def stability_names():
    return [role(GROUPS.replace(q,''),q,f'strict_j{k}') for k in range(3) for q in GROUPS]

def load_backend():
    if str(S/'src') not in sys.path:sys.path.insert(0,str(S/'src'))
    import upstream as up
    import candidates as can
    return up,can

def read(path,keys):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in keys.split()}

def check(name):
    t,q,h,suf,j=decode(name)
    p=paths(name)
    u=read(p['upstream'],'fit i c donor expert_ids')
    a=read(p['shared'],'i c m')
    data=read(S.parents[1]/'runs/RPA-Former-Final/cache/inputs2026.npz','species fold half')
    exp=np.isin(data['fold'],t)
    if h is not None:exp&=data['half']!=h
    assert np.array_equal(np.flatnonzero(exp),u['fit'])
    assert all(np.array_equal(u[k],a[k]) for k in ('i','c'))
    assert all(np.isin(u[k][u[k]>=0],u['fit']).all() for k in ('donor','expert_ids'))
    n=len(set(data['species'][u['fit']]))
    assert n==(11 if h is not None else 22*len(t))
    if q<4:
        take=data['fold']==q
        if h is not None:take&=data['half']==h
        assert np.array_equal(np.unique(u['i']),np.flatnonzero(take))
        assert not set(data['species'][u['fit']])&set(data['species'][u['i']])
        if suf!='_stress':assert len(u['i'])==int(take.sum())*5 and set(u['c'])==set(range(5))
    return n,len(a['i'])

def jitter(x,m,i,c,tag):
    """Same observed input receives the same independent perturbation across methods."""
    r=x.copy()
    code={'_jtrain':10,'_j0':20,'_j1':21,'_j2':22}[tag]
    for j,(a,b) in enumerate(zip(i,c)):
        rng=np.random.default_rng([20261217,code,int(a),int(b)])
        r[j,m[j]]=np.clip(x[j,m[j]]+rng.normal(0,.005,int(m[j].sum())),0,1)
    assert np.array_equal(r[~m],x[~m])
    return r

def a0_inputs(can,z):
    """Equivalent unshifted fields only. W always uses the R parent's trial and rank."""
    panel,_,amp=can.evidence(z)
    x,m=z['input_x'],z['input_mask'].astype(bool)
    ctx=np.stack([z['risk'],np.asarray(z['margin']).reshape(len(x),-1).mean(-1)],1).astype('f')
    raw=dict(i=z['i'],c=z['c'],x=x,m=m,context=ctx,panel=panel,width=z['input_w'],amp=np.array(amp),
             source=z['donor'],member=z['input_member_ok'])
    nu=np.broadcast_to(z['input_mu'][:,None,:],(len(x),8,24)).astype(float)
    fam=np.zeros((*nu.shape,16),'f')
    mask=np.zeros(nu.shape,bool)
    items=[]
    for j in range(len(x)):
        b,_,s,good,C,h=can.makebase(z,j)
        mu=nu[j,0];w=z['input_w'][j].astype(float);ys=z['ys'][j]
        valid=z['input_valid'][j]&z['input_member_ok'][j].any(-1)&m[j].any()&(w>0)&np.isfinite(w)
        keys=[a.tobytes() for a in b];alias=np.array([keys.index(k) for k in keys])
        parents=np.flatnonzero(alias==np.arange(8));ridx=alias[2]
        lines=can.weaklines(ys)
        votes=np.zeros(24);others=np.zeros(24);meas=np.zeros(24)
        src=z['donor'][j];ex=z['expert_ids'][j];se=set(can.SP[ex[ex>=0]])
        for k in np.flatnonzero(valid):
            sel=z['input_member_ok'][j,k]&(src>=0);ids=can.SP[src[sel]]
            votes[k]=len(set(ids));others[k]=len(set(ids)-se)
            heights=z['input_members'][j,k,sel,3]
            if len(ids):meas[k]=np.median([np.median(heights[ids==v]) for v in set(ids)])
        idx=np.rint((mu-180)/2).astype(int).clip(0,624)
        for l in parents:
            trial,ha,pos=can.templates(b[l],mu,w,valid,amp)
            weak=can.weak(lines,pos)
            if l==ridx:
                ranked=sorted(trial,key=lambda k:(-weak[k],mu[k],k))
                k=ranked[0] if ranked else -1
                emit=np.array_equal(b[1],b[ridx]) and not good and k>=0 and ctx[j,0]<=.5 and weak[k]>=.06
                W=trial[k] if emit else b[1];wi=int(ridx*25+k+1) if emit else -1
            mask[j,l]=valid
            anc=b[l,idx];mv=np.where(meas>0,meas,anc)
            fam[j,l]=np.stack([mu,w,anc,mv,votes,others,weak,(panel[j]>0).sum(-1),(panel[j]!=0).sum(-1),
                 ha,np.where(ha>0,pos-mu,0.),mu-mu,ys[:,idx].max(0),ys[:,idx].std(0),
                 np.mean(z['input_members'][j,:,:,5],-1),np.mean(z['input_members'][j,:,:,8],-1)],-1)
        items.append(dict(bases=b,alias=alias,W=W,smooth=s,wi=wi,original=mu,quality=[C,h]))
    raw.update({k:np.stack([u[k] for u in items]) for k in items[0]})
    return raw,dict(nu=nu,valid=mask,family=fam)

def test_projection():
    _,can=load_backend()
    p=paths('t123_q0_oof_jtrain')
    with np.load(p['upstream']) as f:z={k:f[k] for k in f.files}
    raw,model=a0_inputs(can,z)
    for kind,obj in [('shared',raw),('a0',model)]:
        with np.load(p[kind]) as a:
            for k,values in obj.items():np.testing.assert_array_equal(a[k],values,err_msg=k)
    print('Unshifted projection verified',len(raw['i']),flush=True)

def merge_inputs(path,computed,keep):
    out={}
    with np.load(path) as a:
        for key,rows in computed.items():
            earlier=a[key]
            if key in ('fit','amp','cap'):
                np.testing.assert_array_equal(earlier,rows)
            else:
                earlier[~keep]=rows
            out[key]=earlier
    return out

def build(name):
    t,q,h,suf,j=decode(name)
    p=paths(name)
    assert p['shared'].is_relative_to(U)
    dest=p['shared'].parent
    if (dest/'READY.json').is_file():return
    stamp=time.perf_counter()
    up,can=load_backend()
    lib=up.library(t,h)
    reuse=None;repeat=None
    if j:
        base=name[:-len(j)]
        ref=read(paths(base)['shared'],'i c x m')
        i,c,m=ref['i'],ref['c'],ref['m']
        x=jitter(ref['x'],m,i,c,j)
    elif suf=='_strict':
        d=up.m1.obs()
        ii=np.flatnonzero(d['fold']==q)
        i=np.tile(ii,5);c=np.repeat(np.arange(5),len(ii))
        x,m=d['x'][3,c,i],d['mask'][c,i]
        if len(t)==3:
            alt=paths(role(t,q))
            ref=read(alt['shared'],'i c x m')
            assert all(np.array_equal(ref[k],a) for k,a in [('i',i),('c',c)])
            keep=(x==ref['x']).all(1)&(m==ref['m']).all(1)
            if keep.any() and not keep.all():reuse=(alt,keep)
    elif suf=='_stress':
        a=read(S/f'upstream/IR_stress{q}.npz','x m i c aux')
        x,m,i,c,repeat=[a[k] for k in ['x','m','i','c','aux']]
    else:raise ValueError(name)
    sel=slice(None) if reuse is None else ~keep
    v=up.custom(lib,q,x[sel],m[sel],i[sel],c[sel],repeat=repeat,proxy=True)
    pre=time.perf_counter()
    if j=='_jtrain':
        raw,models=can.prepare(v);a0=models[0]
    else:raw,a0=a0_inputs(can,v)
    if reuse is not None:
        v,raw,a0=(merge_inputs(alt[key],obj,keep) for key,obj in [('upstream',v),('shared',raw),('a0',a0)])
    assert np.array_equal(m,raw['m']) and np.array_equal(i,raw['i'])
    assert np.array_equal(x,raw['x'])
    assert np.isfinite(raw['smooth']).all() and (raw['smooth']>=-1e-7).all()
    assert np.isin(raw['source'][raw['source']>=0],lib.fit).all()
    dest.mkdir(parents=True,exist_ok=True)
    can.save(p['upstream'],**v);can.save(p['a0'],**a0);can.save(p['shared'],**raw)
    n,rows=check(name)
    info=dict(role=name,fit_species=n,n=rows,upstream_s=pre-stamp,total_s=time.perf_counter()-stamp,
              reused_rows=int(keep.sum()) if reuse is not None else 0)
    (dest/'READY.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info,flush=True)
    up.front.Library.density.cache_clear();up.front.Library.assets.cache_clear();up.m1.ir_groups.cache_clear()

def run(names,workers):
    if workers==1:
        for name in names:build(name)
    else:
        import multiprocessing as mp
        with mp.Pool(workers) as p:
            for _ in p.imap_unordered(build,names,chunksize=1):pass

def manifest():
    d=read(S.parents[1]/'runs/RPA-Former-Final/cache/inputs2026.npz','species fold half')
    inn=training_names();rows=[]
    for name in inn+[n+'_jtrain' for n in inn]+release_names()+stability_names():
        t,q,h,suf,j=decode(name)
        fit=np.isin(d['fold'],t)
        if h is not None:fit&=d['half']!=h
        cols=np.unique(d['species'][fit])
        test=q==4 or suf in ('_strict','_stress')
        stream='RAW aligned' if q==4 else ('SF stress 3 shared noise repeats + diagnostic' if suf=='_stress' else 'stream3' if test else 'stream0')
        if j:stream+=' '+j+' gaussian sd .005 observed only'
        conformal_roles=[]
        for f in range(4):
            if name in conformal(f):conformal_roles.append(('calibration' if name==conformal(f)[0] else 'test')+f'_for_f{f}')
        rows.append(dict(block=name,stage='post-lock' if test else 'training-only',trainable=int(not test),
            fit_groups=''.join(map(str,t)),fit_half='' if h is None else 1-h,fit_n=len(cols),
            fit_species='|'.join(cols),query_group=q,query_half='' if h is None else h,
            conformal='|'.join(conformal_roles),donor='D R1 R2 scoped',background='B 88-species deployment' if q==4 else ('LP archived per fold from RPA libraries.npz' if len(cols)==66 else 'LP scoped sigma12'),
            routing='frozen deployment + modal G7 proxy' if q==4 else 'R1 R2 D priority, gain .675, cut .03, G7 donor roughness q90 and +25%',
            parents=' '.join(ROLES),anchor='S',feature='bank_rates_v1 from unscaled a0',stream=stream,
            source='reused' if not j and suf not in ('_strict','_stress') else 'rebuilt',shared=os.path.relpath(paths(name)['shared'],O)))
    with (O/'protocol/scope.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def timings():
    rows=[]
    for name in [n+'_jtrain' for n in training_names()]+release_names()[:-1]+stability_names():
        x=json.loads((paths(name)['shared'].parent/'READY.json').read_text(encoding='utf8'))
        x.setdefault('reused_rows',0)
        x['raw_recomputed']=x['n']-x['reused_rows']
        x['stage']='training jitter' if name.endswith('_jtrain') else 'stress' if name.endswith('_stress') else 'core' if name.endswith('_strict') else 'test jitter'
        x['ms_per_input']=1000*x['total_s']/x['n']
        x['seconds_after_donor_pass']=x['total_s']-x['upstream_s']
        rows.append(x)
    with (O/'tables/upstream_cpu.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    # This records elapsed time per worker and includes CPU contention and local I/O.
    # Overlapping worker times may not be summed and described as total wall time.

if __name__=='__main__':
    workers=int(os.getenv('OMEGA_CPU_UP','3'))
    if sys.argv[1]=='jtrain':run([n+'_jtrain' for n in training_names()],workers)
    elif sys.argv[1]=='manifest':manifest()
    elif sys.argv[1]=='projection':test_projection()
    elif sys.argv[1]=='timing':timings()
    elif sys.argv[1]=='formal':
        assert (O/'locks/GENERATOR.json').is_file()
        run(release_names()[:-1],workers)
        check('t0123_q4')
        run(stability_names(),workers)
    elif sys.argv[1]=='check':
        for name in training_names():print(name,check(name))
    else:run(sys.argv[1:],workers)

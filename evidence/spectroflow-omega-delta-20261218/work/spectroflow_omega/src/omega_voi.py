"""G5. Command dispatcher, infer-time features and training-side data preparation."""
import os,sys,time,json,csv,zipfile
from datetime import datetime,timezone
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode=True
import numpy as np

R=Path(__file__).resolve().parents[1]
P=R/'predictions';V=P/'voi';L=R/'locks/voi';A=R/'fits/voi'
C=R/'cache/voi';T=R/'tables';Q=R/'scores';O=R.parent/'spectroflow_final'
SRC=R.parents[1]/'runs/RPA-Former-Final/cache/inputs2026.npz'
FOLDS=range(4)
SEEDS=(2026,2027,2028)
CONDS=('clean','mask10','mask25','snr20','snr10')
BUDGETS=(.1,.25,.5)
EVENTS=('zero_to_hit','zero_to_zero','hit_to_zero','hit_more','hit_fewer','hit_same')
STATES=('empty','false_only','hit')
METHODS=('triage','distance','few','current','fixed','random','none')
CONFIGS=(
    dict(round=1,depth=0,hidden=32,lr=.001,count_weight=1.,target='basic directed risk and retrieval evidence'),
    dict(round=2,depth=1,hidden=40,lr=.002,count_weight=1.35,target='separate gap and noise burden, expert and peak disagreement'),
    dict(round=3,depth=2,hidden=48,lr=.002,count_weight=2.,target='predicted peak support, fragile evidence and residual interactions'))
VERSION='omega-voi-v1'


def load(p,keys=None):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (keys or z.files)}


def put(p,**z):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.part.npz')
    np.savez_compressed(t,**z)
    t.replace(p)


def now():return datetime.now(timezone.utc).isoformat()


def dump(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.part')
    t.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item(),ensure_ascii=False)+'\n',encoding='utf-8')
    t.replace(p)


def write(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.part')
    with t.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)


def meta():
    return load(SRC,'ids species half fold'.split())


def take(path,key,rows):
    # Read only rows corresponding to the permitted fold and intervention side.
    idx=np.array(rows,dtype=int)
    with zipfile.ZipFile(path) as z,z.open(key+'.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(f)
        assert not order and dtype.kind in 'ifbu' and idx.min()>=0 and idx.max()<shape[0]
        start=f.tell();length=int(np.prod(shape[1:]))*dtype.itemsize
        out=np.empty((len(idx),*shape[1:]),dtype)
        for j in np.argsort(idx):
            f.seek(start+int(idx[j])*length)
            out[j]=np.frombuffer(f.read(length),dtype).reshape(shape[1:])
    return out


def put_protocol():
    if (L/'protocol.json').exists():return
    d=meta()
    for f in FOLDS:
        for h in [0,1]:
            assert len(set(d['species'][(d['fold']==f)&(d['half']==h)]))==11
    old=[load(O/'voi'/f'priority{f}.npz',['i','c','risk','df','dp']) for f in FOLDS]
    history={k:np.concatenate([a[k] for a in old]) for k in old[0]}
    rank=(history['df'][:,0]-.01*history['dp'][:,0])+.02*(history['risk']-.5)
    assert np.isfinite(rank).all() and len(set(zip(history['i'],history['c'])))==640
    put(L/'historical.npz',i=history['i'],c=history['c'],priority=rank)
    dump(L/'protocol.json',dict(utc=now(),version=VERSION,seeds=SEEDS,rounds=CONFIGS,epochs=48,clip=1,weight_decay=.01,
        selection='For f, form predictions of direct F/H(T minus q) on each q in T. Cross-fit each VOI recipe on the two prespecified 11-species halves of q in both directions. No held-out VOI species enters this upstream model. Compare proxy ranks only within the 66 training species. Pooling these small heads estimates training-side ordering, not independent performance.',
        criterion='Macro F1 gain over exact random averaged with weights .25/.50/.25 over 10/25/50 percent. Subtract .04 times total FP change per view and .08 times its positive part, averaged at the same weights. Break ties by earlier round. All scores use all three seeds.',
        final='Refit only the selected head with all three seeds using paired outputs under the final fixed generator policy. These pairs may have informed upstream selection and are never treated as validation outcomes.',
        features='Current IR and mask, retrieval distance, expert disagreement, K risk, relative action probability, predicted peaks and subthreshold structure. No restored inputs or spectra, specimen/species/counts or condition labels in features.',
        ranking='For each seed use E[dF1|events] + .05(P(zero to hit)-P(hit to zero)) + .02 E[dTP] - .02 E[dFP]. Average raw seed priorities.',
        controls=METHODS,archive='spectroflow_final/voi/priority*.npz, complete arm of joint score. The fixed queue requires the historical model and head.',
        main='global 160 specimens per condition',secondary='within_fold 40 specimens each',budgets=BUDGETS,
        reference='same-specimen clean prediction from the same policy, full 1814 positions per action',
        draws=10000,seed=2026,criterion_fp='upper end of equal-tailed 95% interval for total FP difference versus random, strictly below zero'))


def features(x,m,y,b,risk,kr,logits):
    """No reference, restored measurements, labels, masks of target support or group IDs."""
    from omega_kit.physics import peak_indices
    from scipy.signal import find_peaks,peak_prominences
    from scipy.special import softmax
    x=np.asarray(x,float);m=np.asarray(m,bool);y=np.asarray(y,np.float32)
    assert x.shape==m.shape==(1814,) and y.shape==(625,) and b.shape==(3,625)
    assert np.isfinite(x[m]).all() and np.isfinite(y).all() and np.isfinite(b).all()
    p=softmax(np.asarray(logits,dtype=float));assert p.shape==(5,) and np.isfinite(p).all()
    stable=peak_indices(y)
    weak,wprops=find_peaks(y,prominence=.035)
    wvals=wprops['prominences']
    wid=weak[wvals<.10]
    mean=lambda a:float(np.mean(a)) if len(a) else 0.
    mx=lambda a:float(np.max(a)) if len(a) else 0.
    high=peak_prominences(y,stable)[0] if len(stable) else np.empty(0)
    dx=np.abs(np.diff(x))[m[:-1]&m[1:]]
    curve=np.abs(np.diff(x,2))[m[:-2]&m[1:-1]&m[2:]]
    rough=mean(curve);coverage=m.mean()
    margin=np.sort(p)[-1]-np.sort(p)[-2]
    diss=mean(np.std(b.astype(float),axis=0))
    expert=[peak_indices(a) for a in b]
    n=len(stable)
    base=dict(distance=risk,full_peaks=n,k_risk=kr,coverage=coverage,ir_rough=rough,
        amplitude=mx(y),energy=np.linalg.norm(y),mean_y=y.mean(),strongest=mx(high),
        count_weak=len(wid),expert_spread=diss,mean_abs_expert_output=np.mean(abs(b-y)),
        expert_count_spread=np.std([len(t) for t in expert]),action_margin=margin,
        action_entropy=-np.sum(p*np.log(p.clip(1e-20))),p_keep=p[0],p_T=p[1],p_ADD=p[2:].sum())
    edges=np.flatnonzero(np.diff(np.r_[False,~m,False])).reshape(-1,2)
    longest=mx(np.diff(edges,axis=1).ravel())/len(x)
    next_={'missing_longest':longest,'gap_runs':len(edges),'ir_level':mean(x[m]),
          'ir_std':float(np.std(x[m])) if m.any() else 0.,'median_curvature':float(np.median(curve)) if len(curve) else 0.,
          'variation':mean(dx),'tail_roughness':float(np.quantile(curve,.9)) if len(curve) else 0.,
          'weak_near_threshold':np.sum((wvals>=.075)&(wvals<.10)),'weak_margin':.1-mx(wvals[wvals<.1]),
          'fragile_count':np.sum(high<.16),'max_distance_to_expert':np.max(abs(b-y))}
    for k,sl in enumerate((slice(0,375),slice(375,750),slice(750,1814))):
        a=x[sl];valid=m[sl];three=valid[:-2]&valid[1:-1]&valid[2:]
        next_['coverage_'+str(k)]=valid.mean()
        next_['roughness_'+str(k)]=mean(abs(np.diff(a,2))[three])
    for tag,q,e in zip(('D','R1','R2'),b,expert):
        next_['peaks_'+tag]=len(e)
        next_['distance_'+tag]=np.linalg.norm(y-q)
    last=dict(risk_gap=kr*(1-coverage),empty_rough=(n==0)*rough,risk_diss=risk*diss,
        overconfident_gap=margin*(1-coverage),denoise_margin=rough*(1-margin),peak_gap=n*longest,
        action_diss=(1-p[0])*diss,weak_noise=len(wid)*rough)
    for nam,ix in [('strong',stable),('weak',wid)]:
        vote=[sum(np.any(abs(e-j)<=4) for e in expert) for j in ix]
        last[nam+'_avg_vote']=mean(vote)
        last[nam+'_no_vote']=sum(c==0 for c in vote)
        last[nam+'_multi_vote']=sum(c>=2 for c in vote)
        loc=ix-97 # common 2 cm-1 grid, Raman origin 180 and IR origin 374
        ok=[int(j) for j in loc if 4<=j<len(x)-4 and m[j-4:j+5].all()]
        last[nam+'_local_covered']=len(ok)/max(1,len(ix))
        last[nam+'_local_contrast']=mean([np.ptp(x[j-4:j+5]) for j in ok])
        last[nam+'_below_cutoff']=int(np.sum(loc<0))
    d={**base,**next_,**last}
    features=np.array(list(d.values()),dtype='f')
    assert np.isfinite(features).all()
    return features,np.array(list(d)),np.array([len(base),len(base)+len(next_),len(d)])


def two(f,q):
    return ''.join(map(str,sorted(set(FOLDS)-{f,q})))


def prediction(mode,f,q):
    if mode=='direct':return P/'direct'/f't{two(f,q)}_q{q}.npz'
    if mode=='inner':return P/'inner'/f'f{f}_q{q}.npz'
    assert mode=='core' and f==q
    return P/'core'/f'f{f}.npz'


def observed(mode,f,q):
    """Read only degraded predictions and their corresponding observed IR rows."""
    from omega_upstream import paths
    md=meta()
    pp=prediction(mode,f,q)
    d=load(pp,['i','c','name'])
    assert set(zip(d['i'],d['c']))=={(i,c) for i in np.flatnonzero(md['fold']==q) for c in range(5)}
    assert len(d['i'])==200
    use=np.flatnonzero(d['c']!=0)
    i=d['i'][use];c=d['c'][use]
    shared=paths(str(d['name'].item()))['shared']
    row=load(shared,['i','c'])
    rr={pair:k for k,pair in enumerate(zip(row['i'],row['c']))}
    idx=np.array([rr[key] for key in zip(i,c)])
    x,m,b,ctx=[take(shared,k,idx) for k in ('x','m','bases','context')]
    y,kr,logits=[take(pp,k,use) for k in ('y','k_risk','logits')]
    assert len(kr)==len(y)==160
    kr=kr.reshape(len(kr),-1)[:,0]
    if mode!='core':
        assert q!=f and not np.isin(md['species'][i],md['species'][md['fold']==f]).any()
    X,names,depths=zip(*(features(*t) for t in zip(x,m,y,b[:,[6,7,4]],ctx[:,0],kr,logits)))
    assert all(np.array_equal(z,names[0]) for z in names)
    return dict(x=np.array(X),i=i,c=c),names[0],depths[0]


def reference(i):
    sys.path.insert(0,str(O/'src/frozen'))
    from frozen_geometry import Truth
    unique=np.unique(i)
    return {j:Truth(y,m) for j,y,m in zip(unique,take(SRC,'y',unique),take(SRC,'ym',unique))}


def outcomes(mode,f,q,i,c):
    # Separate scoring-side access to clean responses. Never called in predict.
    assert mode!='core' or (L/'priorities.json').is_file()
    z=load(prediction(mode,f,q),['i','c','y'])
    truth=reference(i)
    loc={k:j for j,k in enumerate(zip(z['i'],z['c']))}
    def score(s,t):
        obj=truth[s];y=z['y'][loc[s,t]]
        (a,b,_),matches,_=obj.evaluate(y,True)
        ids=set(dict(matches))
        assert len(ids)==a
        return [a,b,sum(len(idx) for _,_,idx in obj.sections)],ids
    clean={s:score(s,0) for s in np.unique(i)}
    labels=[];identities=[]
    for s,t in zip(i,c):
        before,h=score(s,t);after,u=clean[s]
        labels.append([*before,*after,len(u-h),len(h-u)])
        identities.append(['|'.join(map(str,sorted(w))) for w in (h,u,u-h,h-u)])
    return np.array(labels,dtype=int),np.array(identities)


def train_data(mode,f):
    assert mode in ('direct','inner') and (L/'protocol.json').exists()
    out=C/f'{mode}{f}.npz'
    if out.is_file():return
    md=meta()
    rows=[]
    for q in sorted(set(FOLDS)-{f}):
        vals,names,depth=observed(mode,f,q)
        i,c=vals['i'],vals['c']
        label,_=outcomes(mode,f,q,i,c)
        rows.append(dict(**vals,label=label,sp=md['species'][i],fold=md['fold'][i],half=md['half'][i]))
    data={k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
    assert len(data['x'])==480 and len(set(data['sp']))==66 and f not in data['fold']
    assert np.all(data['label'][:,0]+data['label'][:,6]-data['label'][:,7]==data['label'][:,3])
    put(out,**data,names=names,depth=depth)
    print(mode,f,'OOF',data['x'].shape,depth,flush=True)


def infer():
    from omega_voi_fit import predict
    assert (L/'protocol.json').exists()
    if (L/'priorities.json').exists():return
    timer=time.perf_counter();profile=[]
    for f in FOLDS:
        read_start=time.perf_counter()
        d,names,depth=observed('core',f,f)
        middle=time.perf_counter()
        out=predict(f,d['x'],names)
        done=time.perf_counter()
        put(V/f'f{f}.npz',**d,**out)
        profile.append(dict(fold=f,views=len(d['x']),feature_seconds=middle-read_start,
          head_seconds=done-middle,total_seconds=done-read_start,ms_per_view=1000*(done-read_start)/len(d['x'])))
    dump(L/'priorities.json',dict(utc=now(),inference_s=time.perf_counter()-timer,roles='4 x 160 degraded only',
         timings=profile,timing_scope='CPU from cached current predictions and IR, includes file access and three head loads',
         heads=[str((A/f'f{f}.json').relative_to(R)) for f in FOLDS],
         rule='separate per-seed expected marginal F1 plus direction and count terms, mean priority'))
    print('VOI priorities sealed',flush=True)


def main():
    cmd=sys.argv[1]
    ff=list(map(int,sys.argv[2:])) or list(FOLDS)
    if cmd=='freeze':put_protocol()
    elif cmd in ('direct','inner'):
        for f in ff:train_data(cmd,f)
    elif cmd in ('fit','proxy','refit','test'):
        import omega_voi_fit as g
        if cmd=='test':g.test()
        else:
            for f in ff:
                if cmd in ('fit','proxy'):g.proxy(f)
                if cmd in ('fit','refit'):g.refit(f)
    elif cmd=='infer':infer()
    elif cmd=='score':
        import omega_voi_score
        omega_voi_score.score()
    elif cmd=='replay':
        import omega_voi_check,omega_voi_interval
        omega_voi_check.run()
        omega_voi_interval.interval()
    elif cmd=='plot':
        import omega_voi_plot
        omega_voi_plot.plot()
    else:raise KeyError(cmd)


if __name__=='__main__':main()

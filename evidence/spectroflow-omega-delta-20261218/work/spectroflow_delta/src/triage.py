"""VOI-Delta. Fit only from the selected generator's nested training predictions.

python -B -X utf8 src/triage.py freeze | test | fit | infer | replay
Test-time features read only current degraded views. Post-release scoring is
in triage_score.py and uses a different entry point.
"""
import os, sys, json, time
from pathlib import Path
for s in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[s]='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import __version__ as skver
import joblib
R=Path(__file__).resolve().parents[1]
OLD=R.parent/'spectroflow_omega'
sys.path.insert(0,str(OLD/'src'))
import omega_voi as legacy
from omega_voi import (meta,load,take,dump,put,write,now,FOLDS,BUDGETS,EVENTS,STATES,CONDS,SEEDS)
from omega_upstream import paths,role
from omega_kit.physics import peak_indices

V=R/'predictions/voi'
A=R/'fits/voi'
L=R/'locks/voi'
Q=R/'scores'
T=R/'tables'
VERSION='VOI-Delta-1'
TREES=dict(n_estimators=160,max_depth=8,min_samples_leaf=6,max_features=.40,
           bootstrap=False,n_jobs=1)
PRICES=[.01,.015,.02,.025,.03,.04,.05,.06,.08,.10,.12,.15,.18]
RISK_TARGET=-.3
TARGETS=['marginal_f1','gain','loss','after_count','axis_excess',*STATES,*EVENTS]
SCALE=np.array([5.,.65,.65,.28,.4,.35,.35,.35,1,.4,1,.7,.7,.4])
def config():
    return dict(version=VERSION,seeds=list(SEEDS),algorithm='ExtraTreesRegressor',settings=TREES,sklearn=skver,
        targets=TARGETS,scales=SCALE.tolist(),training='Only after generator selection. For each outer fold, pair the 480 degraded inner predictions with their 120 clean counterparts. Weight by inverse species multiplicity. Predictions derive from the same selected generator on 44 to 22 species. No target enters its own upstream donor/model fit. These pairs informed generator selection and are never called validation scores.',
        priority='Mean of three seeds. 0.75 direct predicted species-marginal F1 change + 0.25 predicted six-event expectation + .05 * [p(zero-to-hit)-p(hit-to-zero)] + .02 * predicted change in true hits - price * predicted change in false peaks. Change in false peaks = predicted restored detection count + predicted (current full-axis minus supported count) - observed full-axis count - predicted change in true hits.',
        calibration='Use pooled training predictions only. For each of the three inner groups use two opposing halves of 11 species to fit provisional heads. Compute seed-mean predicted priorities on the other half. Use the smallest listed price with expected change in false peaks at 25% at least 0.30 lower per action than random. If infeasible take minimum predicted change then smaller price. Use exact ties. Refit with all 66 species. This is a training-side cost calibration using predicted costs, never a validation estimate.',
        prices=PRICES,target_per_action=RISK_TARGET,
        features='Current released full-axis line structure, observed IR curvature and masks, distance, expert disagreement, weak-line support and IR contrast. No post-intervention inputs or labels, specimen or species information, fold, condition label, target support or true success in the score.',
        evaluation='Simulated same-specimen complete IR restoration. Global queue of 160 per condition is primary, four independent queues of 40 secondary. Uniform sampling and ties integrated exactly. Four conditions macro-averaged, counts summed. Cost is one full acquisition (1814 positions).',
        methods=['triage','distance','few','current','fixed','random','none'],budgets=list(BUDGETS),draws=10000,seed=2026,
        history='Only as comparator. Historical joint rank, complete arm, fixed before any scoring. Requires a separate archived predictor.',
        criterion='Unmodified G5 goals including 95% two-sided upper limit strictly below zero for total FP difference at 25%. No use of G1/G2/G3/G4 outcomes.')

def freeze():
    lock=L/'protocol.json'
    if not lock.exists():
        assert not (R/'locks/SEALED.json').exists()
        hist=load(OLD/'locks/voi/historical.npz',['i','c','priority'])
        assert len(set(zip(hist['i'],hist['c'])))==640 and np.isfinite(hist['priority']).all()
        put(L/'historical.npz',**hist)
        dump(lock,dict(utc=now(),**config()))
    check_protocol()
    print('VOI protocol locked',lock)

def check_protocol():
    spec=json.loads((L/'protocol.json').read_text(encoding='utf8'))
    spec.pop('utc')
    assert config()==spec,'VOI protocol changed'

def line_features(x,m,y,b,context):
    """One view at a time. The same observed inputs yield the same features."""
    x=np.asarray(x,float);m=np.asarray(m,bool);y=np.asarray(y,np.float32)
    assert x.shape==m.shape==(1814,) and y.shape==(625,) and b.shape==(4,625)
    assert np.isfinite(x[m]).all() and np.isfinite(y).all() and np.isfinite(b).all()
    x=np.where(m,x,0.)
    ma=lambda a: float(np.max(a)) if len(a) else 0.
    avg=lambda a: float(np.mean(a)) if len(a) else 0.
    s=peak_indices(y);n=len(s)
    a=peak_prominences(y,s)[0] if n else np.zeros(0)
    weak,props=find_peaks(y,prominence=.035)
    weak=weak[props['prominences']<.10]
    low=props['prominences'][props['prominences']<.10]
    danger=(a<.16)
    t=np.abs(np.diff(x,2))[m[:-2]&m[1:-1]&m[2:]]
    rough=avg(t)
    experts=[peak_indices(y0) for y0 in b]
    votes=np.array([sum(np.any(abs(k-e)<=4) for e in experts[:3]) for k in s])
    gaps=np.flatnonzero(np.diff(np.r_[False,~m,False])).reshape(-1,2)
    gap=ma(np.diff(gaps,axis=1).ravel())/len(x)
    divergence=np.linalg.norm(np.asarray(b,float)-y,axis=1)
    out=dict(distance=context[0],full_peaks=n,coverage=m.mean(),ir_rough=rough,margin=context[1],
        amplitude=ma(y),energy=np.linalg.norm(y),mean_y=y.mean(),strongest=ma(a),weakest=-ma(-a),
        strong_avg=avg(a),subthreshold=len(weak),weak_margin=.10-ma(low),near_threshold=(low>=.075).sum(),
        fragile_count=danger.sum(),strong_low=(s<97).sum(),strong_high=(s>365).sum(),
        expert_spread=b.std(0).mean(),expert_min_distance=divergence.min(),expert_max_distance=divergence.max(),
        vacancy=np.sum(votes==0),fragile_single=np.sum(danger & (votes<2)),consensus=np.sum(votes>=2),
        gap_runs=len(gaps),longest_gap=gap,ir_mean=avg(x[m]),ir_std=x[m].std() if m.any() else 0.,
        median_rough=float(np.median(t)) if len(t) else 0., high_rough=float(np.quantile(t,.9)) if len(t) else 0.,
        rough_times_peaks=rough*n,gap_times_distance=gap*context[0],distance_times_peaks=n*context[0])
    for k,tag in enumerate(('D','R1','R2','G7')):
        e=experts[k]
        out[tag+'_n']=len(e)
        out[tag+'_distance']=divergence[k]
        out[tag+'_unique']=sum(not np.any(abs(j-s)<=4) for j in e)
    for k,sl in enumerate([slice(0,375),slice(375,750),slice(750,1814)]):
        v=x[sl];ok=m[sl]
        out[f'coverage_{k}']=ok.mean()
        out[f'rough_{k}']=avg(np.abs(np.diff(v,2))[ok[:-2]&ok[1:-1]&ok[2:]])
    for width in (2.,8.):
        z=gaussian_filter1d(x,width)/gaussian_filter1d(m.astype(float),width).clip(1.e-8)
        out[f'residual_{width}']=avg(abs(z[m]-x[m]))
        for tag,ix in [('strong',s),('weak',weak)]:
            j=ix-97
            valid=[k for k in j if 6<=k<len(x)-6 and m[k-6:k+7].all()]
            v=[np.ptp(z[k-6:k+7]) for k in valid]
            out[f'{tag}_contrast_{width}']=avg(v)
            out[f'{tag}_best_contrast_{width}']=ma(v)
            out[f'{tag}_covered_{width}']=len(valid)
    features=np.asarray(list(out.values()),dtype=np.float32)
    assert np.isfinite(features).all()
    return features,np.array(list(out))

def data_path(mode,f):
    assert mode in ('inner','core') and f in FOLDS
    return R/'predictions'/mode/f'f{f}.npz'

def indices(mode,f):
    md=meta()
    cov=(md['fold']==f) if mode=='core' else (md['fold']!=f)
    pred=data_path(mode,f)
    z=load(pred,['i','c'])
    expected={(j,k) for j in np.flatnonzero(cov) for k in range(5)}
    assert len(expected)==len(z['i'])==len(z['c']) and set(zip(z['i'],z['c']))==expected
    use=np.flatnonzero(z['c']!=0)
    return z['i'][use].astype(int),z['c'][use].astype(int),use

def observed(mode,f):
    i,c,use=indices(mode,f)
    md=meta()
    qfold=md['fold'][i]
    y=take(data_path(mode,f),'y',use)
    x=[None]*len(i)
    for q in sorted(set(qfold)):
        train=''.join(map(str,sorted(set(FOLDS)-{q,f})))
        key=role(train,q,'strict' if mode=='core' else '')
        path=paths(key)['shared']
        ii=np.flatnonzero(qfold==q)
        ids=load(path,['i','c'])
        r={pair:j for j,pair in enumerate(zip(ids['i'],ids['c']))}
        rows=[r[i[j],c[j]] for j in ii]
        assert all(ids['c'][rows]>0)
        ir,m,b,ctx=[take(path,k,rows) for k in ['x','m','bases','context']]
        for j,a,mask,exp,t in zip(ii,ir,m,b[:,[6,7,4,5]],ctx):
            x[j],names=line_features(a,mask,y[j],exp,t)
    return dict(i=i,c=c,x=np.stack(x)),names

def labels(mode,f,i,c):
    assert (R/'locks/GENERATOR.json').is_file()
    if mode=='core':
        assert (R/'locks/SEALED.json').is_file() and (L/'priorities.json').is_file()
    else:
        md=meta()
        assert f not in md['fold'][i]
        assert not set(md['species'][i]) & set(md['species'][md['fold']==f])
    ii,cc,_=indices(mode,f)
    np.testing.assert_array_equal(i,ii)
    np.testing.assert_array_equal(c,cc)
    truth=legacy.reference(i)
    z=load(data_path(mode,f),['i','c','y'])
    vectors={t:y for t,y in zip(zip(z['i'],z['c']),z['y'])}
    def score(s,t):
        obj=truth[s]
        (a,b,_),matches,_=obj.evaluate(vectors[s,t],True)
        matched=set(dict(matches))
        assert len(matched)==a
        return [a,b,sum(len(seg) for _,_,seg in obj.sections)],matched
    clean={s:score(s,0) for s in np.unique(i)}
    counts=[];ids=[]
    for s,t in zip(i,c):
        before,u=score(s,t);after,w=clean[s]
        counts.append([*before,*after,len(w-u),len(u-w)])
        ids.append(['|'.join(map(str,sorted(a))) for a in (u,w,w-u,u-w)])
    return np.asarray(counts,int),np.asarray(ids)

def supervised(z,sel):
    y=z['label'][sel]
    assert np.array_equal(y[:,0]+y[:,6]-y[:,7],y[:,3]) and np.array_equal(y[:,2],y[:,5])
    grp=np.unique(np.column_stack([z['sp'][sel],z['c'][sel]]),axis=0,return_inverse=True)[1].ravel()
    total=np.zeros((grp.max()+1,3))
    np.add.at(total,grp,y[:,:3])
    total=total[grp]
    w=1./np.bincount(grp)[grp]
    def f1(a):
        den=a.sum(1)
        return np.divide(2*a[:,0],den,out=np.ones(len(a)),where=den>0)
    delta=f1(total+y[:,3:6]-y[:,:3])-f1(total)
    states=np.where(y[:,0]>0,2,np.where(y[:,1]>0,1,0))
    e=np.where(y[:,0]==0,(y[:,3]==0).astype(int),
        np.where(y[:,3]==0,2,np.where(y[:,3]>y[:,0],3,np.where(y[:,3]<y[:,0],4,5))))
    ema=np.array([np.average(delta[e==j],weights=w[e==j]) if np.any(e==j)
                  else np.average(delta,weights=w) for j in range(6)])
    response=np.column_stack([delta,y[:,6],y[:,7],y[:,3]+y[:,4],z['x'][sel,1]-y[:,0]-y[:,1],
                              np.eye(3)[states],np.eye(6)[e]])
    assert response.shape==(len(y),len(TARGETS))
    return response,w,ema

def fit_one(z,sel,seed):
    response,w,means=supervised(z,sel)
    reg=ExtraTreesRegressor(random_state=seed,**TREES)
    reg.fit(z['x'][sel],response*SCALE,sample_weight=w)
    return reg,means

def predict(models,x):
    out=[]
    for reg,means in models:
        a=reg.predict(x)/SCALE
        states=a[:,5:8];events=a[:,8:]
        gain=a[:,1];loss=a[:,2];dt=gain-loss
        dfp=a[:,3]+a[:,4]-x[:,1]-dt
        df1=.75*a[:,0]+.25*(events@means)
        base=df1+.05*(events[:,0]-events[:,2])+.02*dt
        assert np.allclose(events.sum(1),1.) and np.allclose(states.sum(1),1.)
        assert np.allclose(events[:,0]+events[:,1],1-states[:,2])
        out.append(dict(states=states,events=events,gain=gain,loss=loss,dt=dt,dfp=dfp,
                        df1=df1,base=base,restored_n=a[:,3],axis_excess=a[:,4],risk=1-states[:,2]))
    merged={k:np.mean([y[k] for y in out],axis=0) for k in out[0]}
    merged.update(seed_base=np.stack([d['base'] for d in out],1),
                  seed_dfp=np.stack([d['dfp'] for d in out],1))
    assert all(np.isfinite(a).all() for a in merged.values())
    return merged

def calibrate(base,dfp,c):
    from omega_voi_score import inclusion
    table=[]
    for price in PRICES:
        score=base-price*dfp
        diffs=[]
        for j in range(1,5):
            use=c==j
            k=int(np.sum(use)*.25+.5)
            prob=inclusion(score[use],k)
            diffs.append(float(prob@dfp[use]/k-dfp[use].mean()))
        table.append(dict(price=price,predicted_delta_per_action=float(np.mean(diffs)),
                          by_condition=diffs))
    eligible=[r for r in table if r['predicted_delta_per_action']<=RISK_TARGET]
    win=eligible[0] if eligible else min(table,key=lambda r:(r['predicted_delta_per_action'],r['price']))
    return win,table

def fit(f):
    check_protocol()
    assert (R/'locks/GENERATOR.json').is_file() and not (L/'priorities.json').exists()
    lock=L/f'f{f}.json'
    if lock.exists():
        assert (A/f'f{f}.joblib').is_file()
        return
    start=time.perf_counter()
    d,names=observed('inner',f)
    md=meta();i=d['i']
    d.update(sp=md['species'][i],fold=md['fold'][i],half=md['half'][i])
    assert (d['fold']!=f).all() and len(set(d['sp']))==66 and len(i)==480
    d['label']=labels('inner',f,d['i'],d['c'])[0]
    prep=time.perf_counter()-start
    costs=np.full((len(i),2),np.nan)
    for q in sorted(set(FOLDS)-{f}):
        for held in [0,1]:
            tr=(d['fold']==q)&(d['half']!=held)
            val=(d['fold']==q)&(d['half']==held)
            assert len(set(d['sp'][tr]))==len(set(d['sp'][val]))==11
            assert not set(d['sp'][tr]) & set(d['sp'][val])
            proxy=predict([fit_one(d,tr,s) for s in SEEDS],d['x'][val])
            costs[val,0]=proxy['base'];costs[val,1]=proxy['dfp']
    assert np.isfinite(costs).all()
    winner,candidates=calibrate(costs[:,0],costs[:,1],d['c'])
    models=[fit_one(d,np.ones(len(i),bool),s) for s in SEEDS]
    A.mkdir(exist_ok=True,parents=True)
    joblib.dump((models,names),A/f'f{f}.joblib',compress=3)
    put(A/f'proxy{f}.npz',i=d['i'],c=d['c'],fold=d['fold'],half=d['half'],base=costs[:,0],dfp=costs[:,1])
    info=dict(utc=now(),fold=f,version=VERSION,selected=winner,grid=candidates,
              species=66,pairs=480,features=names.tolist(),n_provisional=18,n_final=3,
              seconds=time.perf_counter()-start,prep_seconds=prep)
    dump(lock,info)
    print('Locked VOI-Delta',f,winner,'seconds',round(info['seconds'],3),flush=True)

def infer(replay=False):
    check_protocol()
    lock=L/'priorities.json'
    if lock.exists() and not replay:return
    assert all((L/f'f{f}.json').is_file() for f in FOLDS)
    timer=[];detail=[];err=0.
    for f in FOLDS:
        begin=time.perf_counter()
        d,names=observed('core',f)
        start=time.perf_counter()
        models,fields=joblib.load(A/f'f{f}.joblib')
        np.testing.assert_array_equal(fields,names)
        assert [a[0].random_state for a in models]==list(SEEDS)
        info=json.loads((L/f'f{f}.json').read_text(encoding='utf8'))
        assert info['fold']==f
        price=info['selected']['price']
        out=predict(models,d['x'])
        out['seed_priority']=out['seed_base']-price*out['seed_dfp']
        out['prio']=out['seed_priority'].mean(1)
        out['price']=np.full(len(out['prio']),price)
        np.testing.assert_allclose(out['prio'],out['base']-price*out['dfp'],atol=1.e-12)
        path=V/f'f{f}.npz'
        if replay or path.exists():
            data=load(path)
            for k,a in {**d,**out}.items():
                np.testing.assert_allclose(a,data[k],atol=1.e-12,rtol=1.e-12)
                err=max(err,float(np.max(abs(a-data[k]))))
        else:put(path,**d,**out)
        stop=time.perf_counter()
        timer.append(dict(fold=f,views=len(d['x']),feature_seconds=start-begin,
                          head_seconds=stop-start,total_seconds=stop-begin,
                          ms_per_view=1000*(stop-begin)/len(d['x'])))
        detail.extend(dict(fold=f,**{k:r[k] for k in ('price','predicted_delta_per_action')},
            selected=int(price==r['price'])) for r in info['grid'])
    if replay:
        dump(Q/'voi_replay.json',dict(passed=True,views=640,max_abs_error=err,source='Saved forests and current degraded inputs only'))
    else:
        write(T/'voi_selection.csv',detail)
        dump(lock,dict(utc=now(),version=VERSION,timings=timer,views=640,
             inputs='Current degraded IR, mask, expert predictions, retrieval measures and released current prediction only.',
             priorities=[str((V/f'f{f}.npz').relative_to(R)) for f in FOLDS]))
    print('Replayed VOI-Delta priorities' if replay else 'VOI-Delta priorities sealed',err,flush=True)

def test():
    rng=np.random.default_rng(2026)
    x=rng.random(1814);m=rng.random(1814)>.2;y=rng.random(625)*.2
    b=rng.random((4,625))*.2
    vals,names=line_features(x,m,y,b,[.2,.4])
    x[~m]=np.nan
    np.testing.assert_array_equal(vals,line_features(x,m,y,b,[.2,.4])[0])
    assert names[0]=='distance' and names[1]=='full_peaks'
    count=np.array([[0,0,3,1,0,3,1,0],[0,2,3,0,0,3,0,0],[1,2,3,0,0,3,0,1],
                    [1,0,3,2,1,3,1,0],[2,2,3,1,1,3,0,1],[1,0,3,1,1,3,1,1]])
    count=np.repeat(np.tile(count,(10,1)),4,axis=0)
    xx=rng.normal(size=(len(count),len(names)))
    xx[:,1]=count[:,:2].sum(1)
    d=dict(x=xx,label=count,c=np.tile(np.arange(1,5),60),sp=np.arange(len(xx))//4)
    idx=np.ones(len(xx),bool)
    a=predict([fit_one(d,idx,k) for k in SEEDS],xx)
    np.testing.assert_allclose(a['dfp'],a['restored_n']-xx[:,1]-a['dt'],atol=1.e-12)
    assert np.all(a['events'].mean(0)>0)
    w,t=calibrate(a['base'],a['dfp'],d['c'])
    assert len(t)==len(PRICES)
    print('Synthetic exposure, six events, counterfactual cost and tied quotas passed',w)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='freeze':freeze()
    elif cmd=='test':test()
    elif cmd=='fit':
        for fold in FOLDS:fit(fold)
    elif cmd in ('infer','replay'):infer(cmd=='replay')
    else:raise ValueError(cmd)

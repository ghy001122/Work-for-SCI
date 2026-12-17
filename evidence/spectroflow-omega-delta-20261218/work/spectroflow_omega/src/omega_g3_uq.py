"""Omega G3. Frozen training-side peak calibration and disjoint species UQ.

The calibrate entry has no dependency on core predictions or the historical
miss list. A fold-specific reader verifies every allowed row before opening
that fold's training references. Score is a separate, post-seal operation.
"""
import os,sys,json,math,datetime
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment,minimize
from scipy.special import expit
from scipy.signal import peak_prominences,peak_widths
from omega_kit import physics as phy,side_stats as side
O=Path(__file__).resolve().parents[1]
P=O/'predictions';A=O/'scores';T=O/'tables';L=O/'locks/g3_uq'
SF=O.parent/'spectroflow_final'
sys.path.extend([str(SF/'src/frozen'),str(SF/'src')])
from common import META, SP, read
from frozen_geometry import RAMAN as AX,segment_indices,Truth
from supervise import reference
LEVELS=(.8,.9)
CONDS=('clean','mask10','mask25','snr20','snr10')
FEATURES=('nu','height','prominence','log_width','log_gap','n','risk','top_logit','margin')
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False,
        default=lambda k:k.item()),encoding='utf8');t.replace(p)
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def direct(f):
    q=(f+1)%4
    t=''.join(str(k) for k in range(4) if k not in (f,q))
    return t,q
def group_species(t):
    return np.unique(SP[np.isin(META['fold'],list(map(int,t)))])
def read_pred(path,q):
    d=read(path,'i c y k_risk logits name'.split())
    n=len(d['i'])
    assert d['y'].shape==(n,625) and np.isfinite(d['y']).all()
    assert d['logits'].shape==(n,5) and np.isfinite(d['k_risk']).all()
    actual=set(zip(d['i'],d['c']))
    expected={(i,c) for i in np.flatnonzero(META['fold']==q) for c in range(5)}
    assert len(actual)==len(expected)==n and actual==expected
    assert str(d['name']).split('_')[1]=='q'+str(q)
    return d
def scored_refs(d,allowed):
    ids=d['i']
    if not np.isin(META['fold'][ids],list(allowed)).all():
        raise ValueError('Out-of-scope reference access')
    return reference(ids)
def assoc(y,tr,tol):
    """Same per-section scorer as Truth except for the matching radius."""
    truth=[];pred=[];matches={};graph=[];edge=[]
    for section,(l,r,ti) in enumerate(tr.sections):
        qi=segment_indices(np.asarray(y[l:r],float),.10)[0]+l
        truth.extend(AX[ti].astype(int));pred.extend(AX[qi].astype(int))
        if len(ti) and len(qi):
            dist=np.abs(AX[ti,None]-AX[qi][None])
            rr,cc=linear_sum_assignment(np.where(dist<=tol,dist/tol,min(dist.shape)+1.))
            for u,v in zip(rr,cc):
                if dist[u,v]<=tol:matches[int(AX[ti[u]])]=int(AX[qi[v]])
            ii,jj=np.nonzero(dist<=tol)
            edge.extend((section,int(i),int(j)) for i,j in zip(ii,jj))
        graph.append((len(ti),len(qi)))
    return tuple(truth),tuple(pred),matches,(tuple(graph),tuple(edge))
def peak_x(y,risk,logits):
    """Full-axis detections and only prediction-side features."""
    idx=phy.peak_indices(y)
    if not len(idx):return np.empty((0,len(FEATURES)))
    p=peak_prominences(y,idx)[0]
    w=peak_widths(y,idx,rel_height=.5)[0]*2.
    gap=np.minimum(np.diff(np.r_[-1000,idx]),np.diff(np.r_[idx,2000]))
    a=np.sort(np.clip(np.asarray(logits,dtype=float),-20,20))
    assert np.isfinite(a).all()
    rep=lambda x:np.full(len(idx),float(x))
    return np.column_stack([AX[idx],y[idx],p,np.log1p(w),np.log1p(np.minimum(2*gap,128.)),
             rep(len(idx)),rep(np.asarray(risk).item()),rep(a[-1]),rep(a[-1]-a[-2])])
def track(d,refs,only_degraded=False,position_only=False):
    records=[];pred=[]
    for j,(i,c,y) in enumerate(zip(d['i'],d['c'],d['y'])):
        if only_degraded and c==0:continue
        keys=dict(i=i,species=SP[i],c=c,fold=META['fold'][i],specimen=META['ids'][i])
        tr=refs[i]
        truth,det,hits,_=assoc(y,tr,24)
        for r in truth:
            records.append(dict(keys,nu=r,associated=hits.get(r,np.nan),
                         error=abs(hits[r]-r) if r in hits else np.inf))
        if position_only:continue
        formal=set(dict(tr.evaluate(y,True)[1]).values())
        for features in peak_x(y,d['k_risk'][j],d['logits'][j]):
            freq=int(features[0]);ok=freq in det
            pred.append(dict(keys,**dict(zip(FEATURES,features)),known=int(ok),
                             matched=int(freq in formal) if ok else np.nan))
    return pd.DataFrame(records),pd.DataFrame(pred)
def platt(raw):
    g=raw[raw.known==1]
    x=g[list(FEATURES)].to_numpy(float)
    mu=x.mean(0);sd=x.std(0).clip(1.e-6)
    z=np.column_stack([np.ones(len(g)),((x-mu)/sd).clip(-6,6)])
    y=g.matched.to_numpy(float)
    ridge=np.r_[.02,np.full(len(FEATURES),4.)]
    def objective(beta):
        t=z@beta
        return np.logaddexp(0.,t).sum()-y@t+.5*(ridge*beta)@beta,z.T@(expit(t)-y)+ridge*beta
    ans=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
    if not ans.success or not np.isfinite(ans.x).all():raise RuntimeError(ans.message)
    return dict(columns=FEATURES,mu=mu.tolist(),sd=sd.tolist(),coef=ans.x.tolist(),
                ridge=ridge.tolist(),n=len(y),positive=int(y.sum()),unknown=len(raw)-len(y))
def probability(d,params):
    x=d[params['columns']].to_numpy(float)
    z=((x-np.array(params['mu']))/np.array(params['sd'])).clip(-6,6)
    return expit(params['coef'][0]+z@np.array(params['coef'][1:]))
def thresholds(a):
    out={}
    for level,alpha in [(.8,.2),(.9,.1)]:
        rank,q=side.conformal_quantile(a,alpha)
        out[str(level)]=dict(n=len(a),rank=rank,q=float(q) if np.isfinite(q) else 'inf')
    return out
def cal_fold(f):
    """Freeze a main OOF calibration and the split-track calibration only."""
    files=[];positions=[];existence=[]
    allowed=set(range(4))-{f}
    for q in sorted(allowed):
        path=P/f'inner/f{f}_q{q}.npz'
        d=read_pred(path,q)
        assert str(d['name']).split('_')[0]=='t'+''.join(map(str,sorted(allowed-{q})))
        a,p=track(d,scored_refs(d,allowed))
        positions.append(a);existence.append(p)
        files.append(path.relative_to(O).as_posix())
    pos=pd.concat(positions,ignore_index=True);peaks=pd.concat(existence,ignore_index=True)
    assert len(np.unique(pos.species))==66 and not (pos.fold==f).any()
    empir=thresholds(pos.error[np.isfinite(pos.error)].to_numpy())
    model=platt(peaks)
    t,q=direct(f)
    path=P/f'direct/t{t}_q{q}.npz'
    frozen=read_pred(path,q)
    assert str(frozen['name'])=='t'+t+'_q'+str(q)
    cal,_=track(frozen,scored_refs(frozen,{q}),True,True)
    assert cal.species.nunique()==22
    assert not set(group_species(t)) & set(cal.species)
    maxima=cal.groupby('species').error.max()
    finite=cal[np.isfinite(cal.error)].groupby('species').error.max()
    out=dict(fold=f,policy='empirical pooled OOF at 1 cm^-1 scale, no condition-specific cut',
        nominal=LEVELS,source=files,empirical=empir,probability=model,wide_cm=24,existence_cm=8,
        split=dict(fit=t,cal=q,test=f,reader='round1_direct',source=path.relative_to(O).as_posix(),
                   matched=thresholds(finite.to_numpy()),joint=thresholds(maxima.to_numpy())),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    L.mkdir(parents=True,exist_ok=True)
    pos.to_csv(L/f'f{f}_inner_position.csv.gz',index=False,compression='gzip')
    peaks.to_csv(L/f'f{f}_inner_presence.csv.gz',index=False,compression='gzip')
    cal.to_csv(L/f'f{f}_split_cal.csv.gz',index=False,compression='gzip')
    save(L/f'f{f}.json',out)
    print('G3_UQ_LOCK',f,model['n'],empir,out['split'],flush=True)
def calibrate():
    for f in range(4):
        if not (L/f'f{f}.json').exists():cal_fold(f)
    if not (L/'complete.json').exists():
        save(L/'complete.json',dict(locked=[0,1,2,3],first_round_direct=True,confidence=LEVELS,
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
def score_uq():
    assert (O/'locks/SEALED.json').is_file() and (L/'complete.json').exists()
    empirical=[];presence=[];split=[];rec=[]
    for f in range(4):
        pars=load(L/f'f{f}.json')
        test=read_pred(P/f'core/f{f}.npz',f)
        refs=scored_refs(test,{f})
        pos,peaks=track(test,refs)
        peaks['probability']=probability(peaks,pars['probability']);presence.append(peaks)
        for level in LEVELS:
            details=pars['empirical'][str(level)]
            q=float(details['q'])
            empirical.append(pos.assign(level=level,radius=q,n_cal=details['n'],rank=details['rank'],
                detected=np.isfinite(pos.error),covered=np.isfinite(pos.error)&(pos.error<=q)))
        t,q=direct(f)
        frozen=read_pred(P/f'direct/t{t}_q{f}.npz',f)
        assert str(frozen['name'])==f't{t}_q{f}'
        held,_=track(frozen,refs,True,True);held['fit']=t;held['cal']=q
        split.append(held)
        cal=pd.read_csv(L/f'f{f}_split_cal.csv.gz')
        assert set(cal.fold)=={q} and set(held.fold)=={f}
        for level,alpha in zip(LEVELS,(.2,.1)):
            stat=side.split_conformal(cal.species,cal.error,held.species,held.error,
                fit_species=group_species(t),alpha=alpha)
            for key in ('matched','joint'):
                part=stat[key]
                frozen_q=pars['split'][key][str(level)]
                assert part['q']==float(frozen_q['q']) and part['rank']==frozen_q['rank']
                rec.append(dict(track='split_'+key,scope='degraded',fold=str(f),level=level,
                     fit=t,cal=q,rank=part['rank'],radius=part['q'],n_cal=part['n_cal'],
                     missing_cal_species=stat['n_cal_species']-part['n_cal'],n_test=part['n_test'],
                     missing_test_species=stat['n_test_species']-part['n_test'],targets=stat['n_test_targets'],
                     misses=stat['n_test_misses'],match_rate=1-stat['n_test_misses']/stat['n_test_targets'],
                     coverage=part['formal_coverage'],detected_coverage=part['detected_coverage'],
                     uninformative=float(part['full_set']),mean_width=2*part['q'],median_width=2*part['q'],
                     all_detected_at_matched=stat['joint_detected_at_matched_q']))
    joint=pd.DataFrame(rec)
    for (tr,level),g in joint.groupby(['track','level']):
        weight=lambda k:np.average(g[k],weights=g.n_test)
        radii=np.repeat(g.radius.to_numpy(),g.n_test)
        rec.append(dict(track=tr,scope='degraded',fold='all',level=level,n_test=g.n_test.sum(),
               missing_test_species=g.missing_test_species.sum(),targets=g.targets.sum(),misses=g.misses.sum(),
               match_rate=1-g.misses.sum()/g.targets.sum(),coverage=weight('coverage'),
               detected_coverage=weight('detected_coverage'),uninformative=weight('uninformative'),
               mean_width=2*np.mean(radii),median_width=2*np.median(radii),
               all_detected_at_matched=g.all_detected_at_matched.mean()))
    e=pd.concat(empirical,ignore_index=True)
    for level,a in e.groupby('level'):
        for scope,g in [('degraded',a[a.c>0]),('clean',a[a.c==0]),('all',a)]:
            for f,w in [('all',g),*list(g.groupby('fold'))]:
                ok=w[w.detected];single=f!='all'
                rec.append(dict(track='empirical',scope=scope,fold=str(f),level=level,
                    radius=w.radius.iloc[0] if single else np.nan,n_cal=w.n_cal.iloc[0] if single else np.nan,
                    rank=w['rank'].iloc[0] if single else np.nan,n_test=len(ok),targets=len(w),misses=len(w)-len(ok),
                    match_rate=len(ok)/len(w),coverage=ok.covered.mean(),detected_coverage=w.covered.mean(),
                    uninformative=np.isinf(ok.radius).mean(),mean_width=2*ok.radius.mean(),median_width=2*ok.radius.median()))
    e.to_csv(A/'g3_empirical.csv.gz',index=False,compression='gzip')
    pd.concat(split,ignore_index=True).to_csv(A/'g3_split.csv.gz',index=False,compression='gzip')
    pd.DataFrame(rec).to_csv(T/'uq.csv',index=False)
    e=pd.concat(presence,ignore_index=True)
    e.to_csv(A/'g3_presence.csv.gz',index=False,compression='gzip')
    bins=[];coverage=[]
    for scope,g in [('degraded',e[e.c>0]),('clean',e[e.c==0]),('all',e)]:
        a=g[g.known==1].copy()
        a['bin']=(10*a.probability).astype(int).clip(0,9)
        for k,w in [('all',a),*list(a.groupby('bin'))]:
            p=w.probability;y=w.matched
            bins.append(dict(scope=scope,bin=k,n=len(w),unknown=len(g)-len(a),species=w.species.nunique(),
                  predicted=p.mean(),observed=y.mean(),brier=((p-y)**2).mean(),constant=y.var(ddof=0)))
        for fraction in (.1,.2,.3,.4,.5,.6,.7,.8,.9,1.):
            cutoff=np.sort(g.probability)[::-1][math.ceil(len(g)*fraction)-1]
            keep=g[g.probability>=cutoff]
            coverage.append(dict(scope=scope,fraction=fraction,threshold=cutoff,all_detections=len(g),
                 retained=len(keep),assessable=int(keep.known.sum()),coverage=len(keep)/len(g),
                 precision=keep.matched.mean(),true=int(keep.matched.sum())))
    pd.DataFrame(bins).to_csv(T/'g3_calibration.csv',index=False)
    pd.DataFrame(coverage).to_csv(T/'g3_precision_coverage.csv',index=False)
def test():
    y=np.zeros(625,'f');r=y.copy()
    y[[22,37]]=.7;r[[15,26,48]]=.5
    tr=Truth(r,np.ones(625,bool))
    assert dict(tr.evaluate(y,True)[1])==assoc(y,tr,8)[2]
    assert len(assoc(y,tr,24)[2])==2 and len(assoc(y,tr,8)[2])==1
    assert thresholds(np.arange(22))=={'0.8':dict(n=22,rank=19,q=18.),'0.9':dict(n=22,rank=21,q=20.)}
    x=np.arange(22,dtype=float);x[15:]=np.inf
    result=side.split_conformal(np.arange(22),x,np.arange(22,44),x,fit_species=np.arange(44,88),alpha=.1)
    assert result['joint']['full_set'] and result['joint']['detected_coverage']==15/22
    assert result['matched']['n_test']==15
    y[25]=.5
    assert np.isfinite(peak_x(y,.5,[0,-np.inf,-1,0,0])).all()
    print('SYNTHETIC_G3_UQ_OK')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    elif sys.argv[1:]==['calibrate']:calibrate()
    else:raise SystemExit('Use test or calibrate. Scoring runs via omega_g3.py after sealing.')

"""One sealed association, then score derived observations without retuning."""
from evaluate import *
from physpec_bridge.geometry import Truth
import hashlib,datetime

def seal():
    s=cfg(G/'seal4.json');assert s['n']==394
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for n,h in s['sha256'].items():assert digest(P/n)==h,n
    zz=[];bg=read(OLD/'cache/history_external_BG.npz')
    for p in range(2):
        z=read(A/('pubext%d.npz'%p));old=read(OLD/('cache/release_external_p%d.npz'%p));o=release(z)
        for key,name in EXTRA.items():assert np.array_equal(o[name],z['spectrum_'+key])
        ids=z['ids'];assert len(set(ids))==394 and np.array_equal(ids,old['ids']) and np.isfinite(z['risk']).all() and z['risk'].shape==(394,4)
        assert set(ids[z['repaired']])=={'R250003','R250132'} and set(bg['ids'])==set(ids);assert np.max(np.abs(o['D']-old['D']))<=1e-6
        o.update({('old_'+k if k in ['A','F'] else k):old[k] for k in ('B','S4_B10','A','F','C','old_Transformer')});assert all(v.shape==(394,625) and np.isfinite(v).all() and v.min()>=0 for v in o.values());o['B_G']=bg['BG'+str(p)]
        zz.append((z,o))
    assert np.array_equal(zz[0][0]['ids'],zz[1][0]['ids']);path=G/'retrospective_access.json';h=digest(G/'seal4.json')
    if not path.is_file(): raise FileNotFoundError(path)
    assert cfg(path)['seal']==h
    return zz,bg['ids']

def external():
    zz,bgids=seal();sids=zz[0][0]['ids'];ii={s:i for i,s in enumerate(sids)};bi={s:i for i,s in enumerate(bgids)}
    a=read(OLD/'cache/external_truth.npz');assert len(a['ids'])==736 and set(sids)==set(a['ids']) and np.array_equal(a['axis'],RAMAN)
    rows=[]
    for j,s in enumerate(a['ids']):
        i=ii[s];tr=Truth(a['raman'][j],a['mask'][j]);nt=sum(len(t) for l,r,t in tr.sections)
        for p,(z,o) in enumerate(zz):
            for name,y in o.items():
                if name=='B_G' and s not in bi:continue
                m=tr.evaluate(y[bi[s] if name=='B_G' else i]);rows.append(dict(point=POINTS[p],model=name,sample_id=s,species=a['species'][j],wave=int(a['wave'][j]),quality=a['quality'][j],observation=a['observation'][j],index=i,repaired=bool(z['repaired'][i]),tp=m[0],fp=m[1],fn=nt-m[0],rmse=np.sqrt(m[2]),zero=m[0]+m[1]==0))
    obs=save(rows,'external_observations')
    aggregate_obs(obs)

def aggregate_obs(obs):
    out=[];allsp=[]
    for (pt,name),g in obs.groupby(['point','model']):
        for b in [303,305]:

            v=g[~g.repaired] if b==303 else g;assert (v.species.nunique(),v.sample_id.nunique(),len(v))==(b,b+89,b+431)
            for w in [532,780,785,0]:
                sm=v if not w else v[v.wave==w];k=dict(point=pt,model=name,cohort=b,wavelength=w);sp=aggregate(sm);allsp.append(sp.reset_index().assign(**k));out.append(dict(**k,**sp.mean().to_dict(),n_specimens=sm.sample_id.nunique(),n_species=len(sp),n_obs=len(sm),tp=sm.tp.sum(),zero_rate=sm.zero.mean(),top1=np.nan))
    save(allsp,'external_species');df=save(out,'external_scores');print(df.query('point=="fp130" and cohort==303 and wavelength==0')[['model','macro_f1','rmse','actual_fp']].round(5).to_string(index=False))
if __name__=='__main__':external()

from analysis_tables import *
from scipy.signal import find_peaks
from risk_report import interval

def cross_table():
    d=corpus();rows=[];summ=[];effects=[];spout=[]
    for f in range(4):
        z=read(A/('pub%d_0.npz'%f));z.update(read(A/('diag%d.npz'%f)));old=read(OLD/('cache/release_diagnostic%d.npz'%f))
        for t in np.flatnonzero(np.isin(z['c'],[1,2])):
            i=int(z['i'][t]);c=int(z['c'][t]);sid=d['ids'][i];q=list(old['ids']).index(sid);yd=old['pred'][:,c,q];ids=z['donor'][t,:2];valid=np.isfinite(z['cross_amp'][t]);tr=truth(i)
            for u,v,tag,ref in [(0,0,'X00',2),(1,1,'X11',3),(0,1,'X01',None),(1,0,'X10',None),(0,-1,'D',0),(0,-2,'neutral',1)]:
                ok=v<0 or valid[u,v];y=z['cross_y'][t,u,v] if v>=0 and ok else yd[ref if v<0 else u+2];dif=np.nan
                if ref is not None:
                    dif=np.max(abs(y-yd[ref]));assert tuple(measure(i,y)[:3])==tuple(measure(i,yd[ref])[:3]),(sid,c,tag,dif)
                tp,fp,fn,rm=measure(i,y);amp=z['cross_amp'][t,u,v] if v>=0 else (z['amp'][t,0] if v==-1 else 1.);raw=z['cross_raw'][t,u,v] if v>=0 else (z['raw'][t,0] if v==-1 else 0.);terms=z['cross_terms'][t,u,v] if v>=0 else (z['terms'][t,0] if v==-1 else np.zeros(7));j=ids[u]
                prom=max([0.]+[float(b) for l,r,_ in tr.sections for b in find_peaks(y[l:r],prominence=0)[1]['prominences']]);sh=z['shift'][t,u];w=sh[np.argmax(abs(sh))]
                rows.append(dict(point='fp130',condition=COND[c],sample_id=sid,species=d['species'][i],fold=f,half=d['half'][i],model=tag,common=valid.all(),valid=ok,fallback='' if ok else ('R0a' if not u else 'R1'),same_donor=ids[0]==ids[1],donor=d['ids'][j] if j>=0 else '',amp=amp,raw=raw,band=z['band'][t,u],shift_signed=w,low=raw<=np.log(.025),high=raw>=np.log(2),zero=tp+fp==0,prominence=prom,tp=tp,fp=fp,fn=fn,rmse=rm,diag_max_abs=dif,**{'term%d'%l:a for l,a in enumerate(terms)}))
    x=save(rows,'mechanism_cross_replay');print(x.groupby('model').diag_max_abs.max(),flush=True)
    for cond,xc in x.groupby('condition'):
        for subset,df in [('common',xc[xc.common]),('full',xc),('same',xc[xc.common&xc.same_donor]),('changed',xc[xc.common&~xc.same_donor])]:
            if df.empty:continue
            pairs={};base=dict(point='fp130',condition=cond,subset=subset)
            for model,h in df.groupby('model'):
                u=group(h.assign(top1=np.nan));pairs[model]=u;spout.append(u.reset_index().assign(**base,model=model));summ.append(dict(**base,model=model,n_specimens=len(h),n_species=len(u),macro_f1=u.macro_f1.mean(),actual_fp=u.actual_fp.mean(),tp=h.tp.sum(),fp=h.fp.sum(),fn=h.fn.sum(),rmse=u.rmse.mean(),recall=u.recall.mean(),zero_rate=u.zero_rate.mean(),low=h.low.mean(),high=h.high.mean()))
            for metric in ('macro_f1','tp','actual_fp','rmse','zero_rate','recall'):
                a,b,c,e=[pairs['X'+n][metric] for n in ('00','01','10','11')]
                for name,x1,x2 in [('X10-X00',c,a),('X11-X01',e,b),('X01-X00',b,a),('X11-X10',e,c),('interaction',e-c,b-a)]:
                    effects.append(dict(**base,metric=metric,effect=name,total_delta=(x1-x2).sum() if metric=='tp' else np.nan,**paired(x1,x2,pairs['X00'].fold)))
    save(spout,'cross_species');save(effects,'cross_effects');g=save(summ,'cross_scores');print(g[g.subset=='common'][['condition','model','n_specimens','macro_f1','tp','actual_fp']].to_string(index=False))
if __name__=='__main__' and 'cross' in sys.argv:cross_table()

def risk_tables():
    d=corpus();sets=[];inputs=[];rows=[];curves=[];cols=['distance','consensus','dual','triple']
    for pop in ('internal','external'):
        sm=pd.read_csv(T/('internal_samples.csv' if pop=='internal' else 'external_observations.csv'));sm=sm[sm.model=='PhysRoute'].copy()
        for p,pt in enumerate(POINTS):
            ext=pop=='external';z=read(A/('pubext%d.npz'%p)) if ext else loadpub(p)
            a=pd.DataFrame(z['risk'],columns=cols);a['sample_id']=z['ids'] if ext else d['ids'][z['i']];a['condition']='union' if ext else np.array(COND)[z['c']];a['point']=pt;a['population']=pop
            for j,k in enumerate(cols):a[k+'_cut']=z['risk_cut'][:,j]
            a['empty_pairs']=z['empty'].sum(1);a['margin_missing']=z['legal'].sum(1)<2;a['ir_distance']=z['dist'][:,0];a['raw_disagreement']=z['dis'].mean(1);inputs.append(a);b=sm[sm.point==pt].copy()
            if ext:b['condition']='union'
            b=b.merge(a,on=['sample_id','condition','point'],validate='many_to_one');assert len(b)==(736 if ext else 800)
            if ext:sets.extend([('common392',pt,'union',b[~b.repaired],True),('repair394',pt,'union',b,True)])
            else:sets.extend([(pop,pt,c,t,False) for c,t in b.groupby('condition')])
    save(inputs,'risk_inputs')
    for pop,pt,c,sm,ext in sets:
        for key in cols+['random']:
            k=key if key!='random' else 'distance';v=collapse(sm.assign(risk=sm[k],risk_cut=sm[k+'_cut']));n=len(v);order=v.risk.sort_values(kind='stable').index;e=v.loc[order].loss.to_numpy();r=np.cumsum(e)/np.arange(1,n+1);raw,norm=area(e)
            base=dict(population=pop,point=pt,condition=c,ranking=key,registered=n,model='PhysRoute');rand=key=='random'
            if rand:r[:]=e.mean();raw=e.mean()*.7;norm=e.mean()
            rows.append(dict(**base,section='area',raw_area=raw,paurc=norm,full_loss=e.mean()))
            if key in ['dual','triple'] and pt=='fp130' and (pop=='common392' or c=='clean'):
                ci=interval(v)
                for j,ref in enumerate(['distance','random']):rows.append(dict(**base,section='paired_area',reference=ref,delta=norm-(area(v.sort_values('distance',kind='stable').loss.to_numpy())[1] if j==0 else e.mean()),lo=ci[0,j],hi=ci[1,j]))
            curves.extend(dict(**base,coverage=(i+1)/n,specimen_loss=l) for i,l in enumerate(r))
            for frac in [.3,.5,1.,None]:
                if frac is None:
                    if rand:continue
                    keep=v.index[v.risk<=v.risk_cut];loss=v.loc[keep].loss.mean();m=len(keep)
                else:m=int(np.ceil(n*frac));keep=order[:m];loss=r[m-1]
                if rand and m<n:
                    rng=np.random.default_rng(6271);met=pd.DataFrame([metrics(sm[sm.sample_id.isin(v.index[rng.choice(n,m,replace=False)])],ext) for _ in range(64)]).mean().to_dict()
                else:met=metrics(sm[sm.sample_id.isin(keep)],ext)
                rows.append(dict(**base,section='threshold' if frac is None else 'coverage',coverage=m/n,target=.5 if frac is None else frac,specimen_loss=loss,rejected=n-m,**met))
    save(curves,'risk_curves');res=save(rows,'risk_results');print(res.query('section=="area" and point=="fp130" and (population=="common392" or condition=="clean")')[['population','ranking','paurc']].to_string(index=False))
if __name__=='__main__' and 'risk' in sys.argv:risk_tables()

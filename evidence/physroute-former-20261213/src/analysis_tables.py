from evaluate import *
from risk_report import collapse,area,metrics
from itertools import combinations

def hits(i,y):
    tr=truth(int(i));m,h,u=tr.evaluate(y,details=True);return {int(t):abs(int(t)-int(p)) for t,p in h}
def paired(x,y,fold=None):
    v=x-y;v=v.dropna();ar=v.to_numpy(float);b=np.zeros(10000);gen=np.random.default_rng(2026)
    if not len(v):return dict(delta=np.nan,n=0)
    f=fold.loc[v.index].to_numpy() if fold is not None else np.zeros(len(v),int);r={}
    for k in np.unique(f):
        a=ar[f==k];b+=gen.choice(a,(len(b),len(a))).sum(1);r['fold%d'%k]=a.mean()
    l,h=np.quantile(b/len(v),[.025,.975]);return dict(delta=ar.mean(),lo=l,hi=h,n=len(v),positive=(ar>0).sum(),tie=(ar==0).sum(),negative=(ar<0).sum(),**(r if fold is not None else {}))
def pair_tables():
    out=[];allv=[]
    for pop in ('internal','external'):
        t=pd.read_csv(T/(pop+'_species.csv'));by=['point','condition'] if pop=='internal' else ['point','cohort','wavelength']
        if pop=='internal':
            q=t[t.condition!='clean'].groupby(['point','model','fold','species'],as_index=False).mean(numeric_only=True).assign(condition='degraded_mean');t=pd.concat([t,q])
        for keys,g in t.groupby(by):
            a=g[g.model=='PhysRoute'].set_index('species');k=dict(zip(by,keys))
            if a.empty:continue
            for n,z in g.groupby('model'):
                if n=='PhysRoute':continue
                y=z.set_index('species');assert set(a.index)==set(y.index)
                v={}
                for col in ['macro_f1','actual_fp','rmse','recall']+(['zero_rate','top1'] if pop=='internal' else []):
                    v[col]=a[col]-y[col];out.append(dict(**k,population=pop,reference=n,metric=col,**paired(a[col],y[col],a.get('fold'))))
                allv.append(pd.DataFrame(v).reset_index().assign(**k,population=pop,reference=n))
    save(out,'paired');save(allv,'paired_species')
if __name__=='__main__':pair_tables()
def menu_analysis():
    d=corpus();out=[];peaks=[];cand=[];routing=[];agg=[];amp=[];comp=[];opairs=[]
    for p,pt in enumerate(POINTS):
        z=loadpub(p);old=cat(*[read(OLD/('cache/evidence_f%d_p%d.npz'%(f,p))) for f in range(4)]);old=take(old,np.lexsort((old['i'],old['c'])));assert np.array_equal(z['i'],old['i']) and np.array_equal(z['c'],old['c']);dold=assemble(p)[0]
        for bank,m in [('new3',z),('old18',old)]:
            if bank=='old18':
                s=m['score_F'];j=np.where(m['legal'],s,-np.inf).argmax(1);k=np.where(s[np.arange(len(j)),j]>m['cut_F'],j,0);assert np.max(abs(m['ys'][np.arange(len(j)),k]-dold['F'].reshape(-1,625)))<1e-6
            else:j,k=m['neural_j'],m['neural']
            labelled(m);u=m['comp']@np.array([1,1,1.5,.25,.5] if bank=='new3' else [1,1,1.5,0,0]);u[~m['legal']]=-np.inf;best=u.argmax(1);bt=np.where(m['legal'],m['met'][:,:,0],-1).argmax(1)
            for t,(i,c) in enumerate(zip(m['i'],m['c'])):
                base=dict(point=pt,bank=bank,sample_id=d['ids'][i],species=d['species'][i],fold=int(d['fold'][i]),half=int(d['half'][i]),condition=COND[c],index=int(t));ok=np.flatnonzero(m['legal'][t]);ys=m['ys'][t];h={l:hits(i,ys[l]) for l in ok};reach=set().union(*h.values());hit=set(h[k[t]]);arg=set(h[j[t]]);tr=truth(int(i));nd=len({ys[l].tobytes() for l in ok})
                for seg,(_,__,ix) in enumerate(tr.sections):
                    for pos,v in enumerate(ix):
                        w=int(RAMAN[v]);why=('hit' if w in hit else 'unreachable' if w not in reach else 'ranking' if w not in arg else 'threshold');peaks.append(dict(**base,segment=seg,idx=pos,wavenumber=w,region='blind' if w<=374 else ('masked' if (c==2 and w<=1280) or (c==1 and w<737) else 'visible'),reachable=w in reach,actual=w in hit,preferred=w in arg,rescued=w in hit-arg,reason=why))
                for name,sel in [('actual',k[t]),('argmax',j[t]),('oracle_U',best[t]),('oracle_TP',bt[t])]:
                    a,b,e,r=m['met'][t,sel];out.append(dict(**base,mode=name,selected=sel,distinct=nd,reachable=len(reach),tp=a,fp=b,fn=e,rmse=r,zero=a+b==0,regret=u[t,best[t]]-u[t,sel]))
                if bank!='new3':continue
                r=m['r'][t];v=k[t];vv=j[t];sumid=lambda l:d['ids'][m['donor'][t,l]] if m['donor'][t,l]>=0 else ''
                for l,nm in enumerate(NAMES):
                    a,b,e,rm=m['met'][t,l];cand.append(dict(**base,expert=nm,donor=sumid(l),effective=m['effective'][t,l],legal=m['legal'][t,l],amp=m['amp'][t,l],raw=m['raw'][t,l],low=m['raw'][t,l]<=np.log(.025),high=m['raw'][t,l]>=np.log(2),support=m['support'][t,l].mean(),band=m['band'][t,l],shift=np.max(abs(m['shift'][t,l])),mass_error=m['mass'][t,l],min_slope=m['slope'][t,l],score=m['neural_s'][t,l],local=m['neural_local'][t,l],ctx=m['neural_ctx'][t,l],mlp=m['mlp_s'][t,l],rule=l==r,fixed=l==z['fixed'][t],selected=l==v,raw_choice=l==vv,tau=m['neural_tau'][t],tp=a,fp=b,fn=e,rmse=rm,utility=u[t,l],**{'term%d'%q:x for q,x in enumerate(m['terms'][t,l])}))
                for l,a in combinations(ok,2):
                    opairs.append(dict(**base,pair=NAMES[l]+'-'+NAMES[a],same_donor=sumid(l)==sumid(a),same_spectrum=np.array_equal(ys[l],ys[a]),rms=np.sqrt(np.mean((ys[l]-ys[a])**2)),amp_abs=abs(m['amp'][t,l]-m['amp'][t,a]),support_iou=(m['support'][t,l]&m['support'][t,a]).sum()/max(1,(m['support'][t,l]|m['support'][t,a]).sum()),different_peaks=set(h[l])!=set(h[a])))
                for name,q in [('Rule',r),('MatchedMLP',m['mlp'][t]),('Fixed',m['fixed'][t])]+list(zip(NAMES,range(3))):
                    hr=h[q];co=hit&set(hr);routing.append(dict(**base,reference=name,selected=NAMES[v],chosen_donor=sumid(v),control=NAMES[q],control_donor=sumid(q),preferred=NAMES[vv],fallback='threshold' if v!=vv else 'reference_best' if v==r else 'switch',distinct=nd,switch=q!=v,changed=not np.array_equal(ys[q],ys[v]),gained=len(hit-set(hr)),lost=len(set(hr)-hit),net_tp=len(hit)-len(hr),net_fp=m['met'][t,v,1]-m['met'][t,q,1],common=len(co),pos_err=sum(h[v][x] for x in co),ctrl_err=sum(hr[x] for x in co),regret=u[t,best[t]]-u[t,v],regret_ref=u[t,best[t]]-u[t,q],**{'risk%d'%idx:val for idx,val in enumerate(m['risk'][t])}))
            print(pt,bank,'ok',flush=True)
        for l,nm in enumerate(NAMES):
            ids=np.flatnonzero(np.isin(z['c'],[1,2]) & z['legal'][:,l]);q=take(z,ids);amps=np.column_stack([q['amp'][:,l],np.tile(np.geomspace(.025,2,9),(len(ids),1))]);q['ys']=(q['sig'][:,l,None,:].astype(float)*(amps/amps[:,0,None])[:,:,None]+q['bg'][:,None,:]).astype('f');q['ys'][:,0]=z['ys'][ids,l];q['legal']=np.ones_like(amps,bool);labelled(q);u=q['comp']@np.array([1,1,1.5,.25,.5]);best=u.argmax(1)
            for t,i in enumerate(q['i']):
                for a,value in enumerate(amps[t]):
                    tp,fp,fn,rm=q['met'][t,a];amp.append(dict(point=pt,expert=nm,condition=COND[q['c'][t]],fold=d['fold'][i],sample_id=d['ids'][i],species=d['species'][i],donor=d['ids'][q['donor'][t,l]],level=a,amplitude=value,selected=best[t]==a,utility=u[t,a],tp=tp,fp=fp,fn=fn,rmse=rm,zero=tp+fp==0))
    sm=save(out,'menu_samples');pr=save(peaks,'truth_reachability');save(cand,'candidate_ledger');save(routing,'route_decisions');save(opairs,'expert_diversity');ad=save(amp,'amplitude_grid')
    for df,keys,n in [(sm,['point','bank','condition','mode'],'menu_scores'),(pd.concat([ad[ad.level==0].assign(mode='original'),ad[ad.selected].assign(mode='oracle_amp')]),['point','expert','condition','mode'],'amplitude_scan')]:
        save([dict(zip(keys,key),**stat(v[['tp','fp','fn','rmse']].values,v.species),n=len(v)) for key,v in df.groupby(keys)],n)
    keys=['point','bank','condition','region'];save([dict(zip(keys,key),n=len(v),reachable=v.reachable.sum(),actual=v.actual.sum(),rescued=v.rescued.sum(),**{c:(v.reason==c).sum() for c in ('unreachable','ranking','threshold')}) for key,v in pr.groupby(keys)],'reachability')
if __name__=='__main__':menu_analysis()

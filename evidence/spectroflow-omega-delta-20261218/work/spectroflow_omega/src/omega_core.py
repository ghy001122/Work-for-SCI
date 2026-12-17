"""G1 post-seal scoring, full-axis perturbation stability and paired uncertainty.
Only score() opens reference spectra. replay() audits the retained measurement ledger.
"""
import omega_voi as v
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from omega_upstream import paths,role
sys.path.insert(0,str(v.O/'src/frozen'))
from frozen_geometry import Truth,RAMAN,segment_indices
T,Q,P,R=v.T,v.Q,v.P,v.R
F=v.FOLDS
CONDS=list(v.CONDS)
ALL=CONDS+['degraded']
SEEDS=[f'seed{x}' for x in v.SEEDS]
CONTROLS='S W D R1 R2 Repair Simple SimpleOwn direct Wbudget T0 AB NoConsistency Qres Joint'.split()+SEEDS
HISTORIC=['B','B_G','S_archive','W_archive','Repair_archive']
JITTER=['jitter0','jitter1','jitter2']
METRICS=['f1','macro_fp','top1','recall','rmse','empty','zero_hit','mislead']
TOTALS='tp fp n_ref matched_S gain loss retained changed_S changed_detected reassigned d_fp'.split()
VERSION='Omega-20261217'
OBS=['queries','views']+TOTALS
SEED=2026;N_BOOT=10000


def track(k):
    if k.startswith('F_'):return 'scoped LP, first choice before arbitration'
    if k=='Joint':return 'scoped LP, original Repair joint rank before gating'
    if k=='Repair':return 'scoped LP, frozen Repair replay'
    if k in ('B','B_G'):return 'frozen baseline, historical calibration'
    if k in HISTORIC:return 'historical development, opposite-half calibration'
    if k in JITTER:return 'scoped LP, short perturbation'
    if k in SEEDS:return 'scoped LP, single-seed diagnostic'
    return 'scoped LP, species-held-out development'


def save(frame,name,folder=None):
    if folder is None:folder=T
    if not isinstance(frame,pd.DataFrame):frame=pd.DataFrame(frame)
    folder.mkdir(exist_ok=True,parents=True)
    dst=folder/(name+'.csv');temp=dst.with_suffix('.writing')
    frame.to_csv(temp,index=False,float_format='%.17g',na_rep='NA')
    temp.replace(dst)


def keys(a):
    return list(zip(map(int,a['i']),map(int,a['c'])))


def align(z,target):
    order={k:n for n,k in enumerate(keys(z))}
    assert len(order)==len(z['i'])==len(target) and set(order)==set(target)
    return [order[k] for k in target]


def sources(f,metadata,B,BG):
    k0=role('0123'.replace(str(f),''),f,'strict')
    with np.load(P/'core'/f'f{f}.npz',allow_pickle=False) as a:
        names=set(a.files)
        d={k:a[k] for k in ['i','c','y','action','kind','name',*CONTROLS,*('slots slot_valid slot_kind slot_detected slot_family tsource is_t1 alt_score family_logit AB_slots AB_valid T0_slots T0_valid Qres_action Qres_source'.split())]}
        assert str(d['name'].item())==k0
        for k in ['family','center','detected']:
            if k in names:d[k]=a[k]
    idx=d['i'];cond=d['c'];key=keys(d)
    assert len(idx)==200 and set(key)=={(i,c) for i in np.flatnonzero(metadata['fold']==f) for c in range(5)}
    assert set(d['action'])<=set(range(5))
    b=v.load(paths(k0)['shared'],['i','c','smooth','W','bases'])
    order=align(b,key)
    for k,a in [('S',b['smooth']),('W',b['W']),('D',b['bases'][:,6]),('R1',b['bases'][:,7]),('R2',b['bases'][:,4])]:
        np.testing.assert_array_equal(d[k],a[order])
    spectra=dict(Omega=d['y'],**{k:d[k] for k in CONTROLS})
    rp=v.load(R/'cache/repair'/(k0+'.npz'),'i c joint joint_index joint_kind'.split())
    order=align(rp,key)
    np.testing.assert_array_equal(rp['joint'][order],d['Joint'])
    for field in ('joint_kind','joint_index'):d[field]=rp[field][order]
    for k,slot in [('F_T',1),('F_ADD',2)]:
        spectra[k]=np.where(d['slot_valid'][:,slot,None],d['slots'][:,slot],d['S'])
    np.testing.assert_array_equal(d['slots'][:,0],d['S'])
    np.testing.assert_array_equal(d['slots'][np.arange(len(idx)),d['action']],d['y'])
    spectra['B']=B[cond,idx]
    spectra['B_G']=BG[idx]  # used for c=0 only
    old=v.load(R.parent/'spectroflow_repair/predictions'/('t'+''.join(str(i) for i in F if i!=f)+f'_q{f}.npz'),['i','c','S','Repair'])
    old_order=align(old,key)
    for k in ('S','Repair'):spectra[k+'_archive']=old[k][old_order]
    older=v.load(v.O/'sealed'/f'f{f}.npz',['i','c','W'])
    spectra['W_archive']=older['W'][align(older,key)]
    times=[];jitter={}
    for r,k in enumerate(JITTER):
        z=v.load(P/'jitter'/f'f{f}_{r}.npz','i c y action kind family center detected elapsed'.split())
        order=align(z,key)
        jitter[k]={col:z[col][order] for col in 'action kind family center detected'.split()}
        spectra[k]=z['y'][order]
        timefile=paths(k0+f'_j{r}')['shared'].parent/'READY.json'
        u=float(json.loads(timefile.read_text(encoding='utf8'))['total_s'])
        p=float(z['elapsed'].item())
        times.append(dict(fold=f,repeat=r,views=len(idx),upstream_s=u,prediction_s=p,total_s=u+p,ms_per_view=1000*(u+p)/len(idx),
             accounting='sum of recorded input preparation and prediction durations, excludes scoring and training'))
    for k,a in spectra.items():
        assert a.shape==(200,625) and np.isfinite(a).all(),(f,k)
        if k!='B_G':assert a.min()>=-1.e-6,(f,k,a.min())
    return d,spectra,jitter,times


def gallery(f,m,truth,idx,y):
    # The archived gallery uses all non-query rows of the held-out fold and the intersection of their masks.
    species=np.unique(m['species'],return_inverse=True)[1]
    g=np.flatnonzero((m['fold']==f)&~m['gallery_query'])
    g=g[np.argsort(species[g],kind='stable')]
    mask=np.logical_and.reduce([truth[i].mask for i in g])
    lib=np.array([truth[i].y[mask] for i in g],dtype='d')
    assert (np.linalg.norm(lib,axis=1)>0).all()
    lib/=np.linalg.norm(lib,axis=1)[:,None]
    query=y[:,mask].astype('d')
    nearest=g[(query@lib.T).argmax(1)]
    nearest[np.linalg.norm(query,axis=1)==0]=-1
    correct=(nearest>=0)&(species[nearest]==species[idx])
    hit=np.where(m['gallery_query'][idx],correct.astype(float),np.nan)
    return hit,nearest,int(mask.sum())


def pack(ids):
    return '|'.join(str(int(i)) for i in sorted(ids))


def evaluate(a,truth):
    (tp,fp,mse),pairs,unmatched=truth.evaluate(a,True)
    hits=dict(pairs);pred=set(hits.values())|set(unmatched)
    assert tp==len(hits) and tp+fp==len(pred)
    return hits,unmatched,pred,np.sqrt(mse)


def action(row,j,field,default=np.nan):
    if field not in row:return default
    z=np.asarray(row[field][j]).ravel()
    if len(z)==1:return z.item()
    k=int(row['action'][j])
    if len(z)==5:return z[k].item()
    if len(z)==3:return z[k-2].item() if k>=2 else default
    raise ValueError((field,len(z)))


def stability(original,alternative,j,base,perturbed):
    # Prediction-side stability on the complete 625-point axis. No reference support enters this endpoint.
    x,y=[RAMAN[segment_indices(np.asarray(a,dtype='d'),.10)[0]] for a in [base,perturbed]]
    dist=abs(x[:,None]-y[None,:])
    rr,cc=linear_sum_assignment(np.where(dist<=8,dist/8.,min(dist.shape)+1.))
    within=dist[rr,cc]<=8
    hit=int(within.sum());union=len(x)+len(y)-hit
    old,new=[int(t['action'][j]) for t in [original,alternative]]
    ka,kb=[str(t['kind'][j]) for t in [original,alternative]]
    a,b=[action(t,j,'detected') for t in [original,alternative]]
    added=old>=2 and new>=2
    aligned=int(abs(float(a)-float(b))<=8) if added and np.isfinite([a,b]).all() else np.nan
    return dict(slot_before=old,slot_after=new,kind_before=ka,kind_after=kb,
        slot_changed=int(old!=new),kind_changed=int(ka!=kb),both_add=int(added),add_within8=aligned,
        detected_before=a,detected_after=b,center_before=action(original,j,'center'),center_after=action(alternative,j,'center'),
        local_index_before=action(original,j,'family'),local_index_after=action(alternative,j,'family'),
        peaks_before=len(x),peaks_after=len(y),paired_8=hit,jaccard_8=hit/union if union else 1.,
        exact_same=int(np.array_equal(x,y)),matching_same=int(len(x)==len(y)==hit),
        paired_abs_error_cm=float(dist[rr,cc][within].sum()),peak_cm_before=pack(x),peak_cm_after=pack(y))


def route_comparison(d,j,info,truth,spectra,scores):
    """Joint first pick, separate F branches and H release on the same incoming views.
    F choices remain separate counterfactuals, with K when that branch has no legal proposal.
    """
    def peaks(y):return set(segment_indices(np.asarray(y,dtype='d'),.1)[0])
    base,fp0,_,_=scores['S'];before=peaks(spectra['S'][j])
    seen=np.flatnonzero(d['slot_valid'][j])
    rows=[]
    for method in ('Joint','F_T','F_ADD','Simple','Omega','direct','T0','AB','Qres'):
        spectrum=spectra[method][j]
        parent=(method+'_') if method in ('AB','T0') else ''
        slots=d[parent+'slots'][j];ok=d[parent+'valid' if parent else 'slot_valid'][j]
        ix=np.flatnonzero(ok&(slots==spectrum).all(1))
        if method=='Joint':
            act={'KEEP':'K','ALT':'T','ADD':'ADD'}[str(d['joint_kind'][j])]
            slot=int(d['joint_index'][j])
        else:
            if method=='Qres':
                slot=int(d['Qres_action'][j])
            else:
                assert len(ix)==1,(info,method,ix)
                slot=int(ix[0])
            act='K' if slot==0 else 'T' if slot==1 else 'ADD'
        if method=='Omega':assert slot==int(d['action'][j])
        if method=='F_T':assert slot==int(1 in seen)
        if method=='F_ADD':assert slot==2*int(2 in seen)
        assert (act=='K')==np.array_equal(spectrum,spectra['S'][j])
        hit,extra,_,_=scores[method]
        gained=set(hit)-set(base);lost=set(base)-set(hit);dfp=len(extra)-len(fp0)
        after=peaks(spectrum);new=after-before
        tsource=-1;family=-1;utility=np.nan;kind=act
        if act=='T':
            kind='T0' if before<=after else 'T1' if len(before-after)==1 else 'other_T'
            if method not in ('Joint','T0','Qres'):
                tsource=int(d['tsource'][j])
                utility=d['alt_score'][j,tsource]
            if method=='Qres':tsource=int(d['Qres_source'][j])
        if act=='ADD':
            if method not in ('Joint','AB','T0','Qres'):
                family=int(d['slot_family'][j,slot-2])
                kind=str(d['slot_kind'][j,slot-2])
                utility=d['family_logit'][j,family]
                assert new=={int(round((d['slot_detected'][j,slot-2]-180.)/2))}
            if method=='AB' and slot==4:kind='AB'
        supported=act!='ADD' or bool(new) and all(truth.mask[q] for q in new)
        safe=supported and bool(gained) and not lost and dfp<=0
        reduction=act=='T' and not lost and not gained and dfp<0
        rows.append(dict(**info,method=method,action=act,kind=kind,slot=slot,slot_scope='original_menu' if method=='Joint' else 'five_slot',
            level='branch proposal' if method in ('F_T','F_ADD') else 'ungated legacy rank' if method=='Joint' else 'hard release',
            tsource=tsource,family=family,utility=utility,same_as_Omega=int(np.array_equal(spectrum,spectra['Omega'][j])),
            new_full_axis_cm=pack(RAMAN[q] for q in new),removed_full_axis_cm=pack(RAMAN[q] for q in before-after),
            supported=int(supported),tp=len(hit),fp=len(extra),n_ref=sum(len(a) for _,_,a in truth.sections),
            gain=len(gained),loss=len(lost),retained=len(set(base)&set(hit)),net_tp=len(gained)-len(lost),d_fp=dfp,
            safe_gain=int(safe),safe_fp_reduction_only=int(reduction),safe_either=int(safe or reduction),
            eligible_add=int(2 in seen),eligible_t=int(1 in seen)))
    return rows


def summarize_routes(data):
    sums='tp fp n_ref gain loss net_tp d_fp retained safe_gain safe_fp_reduction_only safe_either same_as_Omega'.split()
    rows=[];shares=[]
    for c in ALL:
        sub=data[data.c>0] if c=='degraded' else data[data.condition==c]
        for method,group in sub.groupby('method'):
            edits=(group.action!='K').sum()
            for key in ['all','K','T','ADD']:
                h=group[group.action==key] if key!='all' else group
                stats=h[sums].sum().to_dict()
                rows.append(dict(condition=c,method=method,level=group.level.iloc[0],action=key,views=len(group),selected=len(h),
                   share_all=len(h)/len(group),share_edits=len(h)/edits if edits and key in ('ADD','T') else np.nan,
                   species=h.species.nunique(),supported=int(h.supported.sum()),**stats,
                   supported_safe_gain_rate=stats['safe_gain']/h.supported.sum() if h.supported.sum() else np.nan,
                   recall_selected_micro=stats['tp']/stats['n_ref'] if stats['n_ref'] else np.nan,
                   delta_recall_full_micro=stats['net_tp']/group.n_ref.sum(),track=track(method)))
            for kind,part in group.groupby('kind'):
                shares.append(dict(condition=c,method=method,kind=kind,n=len(part),share=len(part)/len(group),
                    species=part.species.nunique(),**part[sums].sum().to_dict()))
    save(rows,'core_routes')
    save(shares,'core_route_kinds')


def measurements(f,m,B,BG):
    d,spectra,jit,time=sources(f,m,B,BG)
    ids=d['i'];truth=v.reference(ids)
    tops={k:gallery(f,m,truth,ids,y) for k,y in spectra.items()}
    views=[];ret=[];stable=[];routes=[]
    for j,(i,c) in enumerate(keys(d)):
        info=dict(fold=f,i=i,c=c,specimen_id=m['ids'][i],species=m['species'][i],condition=CONDS[c])
        t=truth[i];ref={int(RAMAN[x]) for _,_,rr in t.sections for x in rr}
        scores={};local={}
        for k,y in spectra.items():
            if c and k=='B_G':continue
            vec=y[j];code=(vec.dtype.str,vec.tobytes())
            if code not in local:local[code]=evaluate(vec,t)
            scores[k]=local[code]
        base,fp0,pred0,_=scores['S']
        routes.extend(route_comparison(d,j,info,t,spectra,scores))
        for k,(hit,extra,pred,rmse) in scores.items():
            assert set(hit)<=ref
            tp=len(hit);fp=len(extra)
            old=set(base);new=set(hit)
            same=old&new
            views.append(dict(**info,method=k,tp=tp,fp=fp,n_ref=len(ref),rmse=rmse,valid_positions=int(t.mask.sum()),
                empty=int(not pred),zero_hit=int(not hit),mislead=int(not hit and bool(pred)),
                top1=tops[k][0][j] if not c else np.nan,changed_S=int(not np.array_equal(spectra[k][j],spectra['S'][j])),
                changed_detected=int(pred!=pred0),matched_S=len(old),gain=len(new-old),loss=len(old-new),
                retained=len(same),reassigned=sum(base[r]!=hit[r] for r in same),d_fp=fp-len(fp0),
                reference_cm=pack(ref),matched_reference_cm=pack(hit),matched_prediction_cm='|'.join(str(hit[x]) for x in sorted(hit)),
                unmatched_prediction_cm=pack(extra),new_reference_cm=pack(new-old),lost_reference_cm=pack(old-new)))
        if c==0 and m['gallery_query'][i]:
            prev,cur=[int(tops[k][0][j]) for k in ('S','Omega')]
            ia,ib=[tops[k][1][j] for k in ('S','Omega')]
            label=lambda n:'' if n<0 else m['ids'][n]
            assert ia!=i and ib!=i
            ret.append(dict(**info,action=int(d['action'][j]),kind=str(d['kind'][j]),
                common_positions=tops['Omega'][2],S_hit=prev,Omega_hit=cur,S_nearest=label(ia),Omega_nearest=label(ib),
                nearest_changed=int(ia!=ib),edited=int(not np.array_equal(d['S'][j],d['y'][j])),
                event=['still_wrong','gained','lost','retained'][2*prev+cur]))
        for r,k in enumerate(JITTER):
            stable.append(dict(**info,repeat=r,**stability(d,jit[k],j,d['y'][j],spectra[k][j])))
    print('G1 scored',f,len(views),'short perturbation comparisons',len(stable),flush=True)
    return [pd.DataFrame(rows) for rows in (views,ret,stable,time,routes)]


def by_species(all_views):
    group=['method','condition','fold','species']
    g=all_views.assign(queries=all_views.top1.notna().astype(int),views=1).groupby(group,sort=True)
    out=g[OBS].sum()
    den=out.tp+out.fp+out.n_ref
    for k in ['rmse','top1','empty','zero_hit','mislead']:out[k]=g[k].mean()
    out['f1']=(2*out.tp/den).fillna(1.)
    out['macro_fp']=out.fp/out.views
    out['recall']=out.tp/out.n_ref
    out=out.reset_index()
    sub=out[out.condition!='clean'].groupby(['method','fold','species'])
    assert (sub.size()==4).all()
    deg=sub[OBS].sum().join(sub[METRICS].mean()).reset_index().assign(condition='degraded')
    x=pd.concat([out,deg],ignore_index=True)
    assert (x.gain-x.loss==x.tp-x.matched_S).all()
    return x.sort_values(group,kind='stable').reset_index(drop=True)


def aggregate(sp,folds=False):
    group=['method','condition']+(['fold'] if folds else [])
    g=sp.groupby(group,sort=True)
    z=g[METRICS].mean().join(g[OBS].sum())
    z['species']=g.size();z['gallery_species']=g.top1.count();z['recall_species']=g.recall.count()
    z['net_tp']=z.gain-z.loss
    z['model']=z.index.get_level_values('method')
    z['track']=z.model.map(track)
    z['version']=VERSION;z['split']='internal_4fold'
    z['mfp']=z.macro_fp;z['misleading']=z.mislead;z['no_hit']=z.zero_hit
    z=z.reset_index()
    z['row_key']=z.method+'_'+z.condition
    if folds:z['row_key']+='_f'+z.fold.astype(str)
    else:
        w=z.pivot(index='method',columns='condition',values=['macro_fp','fp'])
        admissible=(w.macro_fp.clean<=1.171)&(w.macro_fp.degraded<=.960)&(w.fp.degraded<=550)
        z['all_three_budgets']=z.method.map(admissible).astype('Int64')
        z.loc[z.method=='B_G','all_three_budgets']=pd.NA
    return z


def draws(fold):
    # Fold-stratified species resampling. The same bootstrap stream as G2.
    rng=np.random.default_rng(SEED)
    w=np.zeros((N_BOOT,len(fold)))
    for f in F:
        index=np.flatnonzero(fold==f)
        b=index[rng.integers(len(index),size=(N_BOOT,len(index)))]
        np.add.at(w,(np.arange(N_BOOT)[:,None],b),1.)
    return w


def pairs(sp):
    rows=[];contrib=[]
    for cond,one in sp.groupby('condition'):
        a=one.pivot(index=['fold','species'],columns='method',values=METRICS+['fp','tp']).sort_index()
        species=a.index.get_level_values('species').to_numpy()
        fold=a.index.get_level_values('fold').to_numpy()
        assert np.array_equal(fold,np.repeat(np.arange(4),22))
        w=draws(fold)
        for metric in METRICS+['fp','tp']:
            if metric=='top1' and cond!='clean':continue
            arms=a[metric].drop(columns='Omega')
            d=arms.rsub(a[metric]['Omega'],axis=0)
            assert np.array_equal(d.notna().all(axis=1),d.notna().any(axis=1))
            keep=d.notna().all(axis=1).to_numpy()
            if not keep.any():continue
            x=d.to_numpy()[keep];ff=fold[keep]
            sum_metric=metric in ('tp','fp')
            summary=(np.sum if sum_metric else np.mean)
            draws_metric=w[:,keep]@x
            if not sum_metric:draws_metric/=w[:,keep].sum(1,keepdims=True)
            bounds=np.quantile(draws_metric,[.025,.975],axis=0)
            for k,ref in enumerate(d.columns):
                vec=x[:,k];lo,hi=bounds[:,k];delta=summary(vec)
                sign=vec if metric in ('tp','recall','top1','f1') else -vec
                peak=np.argmax(abs(vec))
                rec=dict(row_key='Omega_vs_'+ref+'_'+cond+'_'+metric,condition=cond,method='Omega',comparator=ref,
                         metric=metric,delta=delta,lo95=lo,hi95=hi,n_species=len(vec),
                         wins=int(sum(sign>1e-12)),losses=int(sum(sign< -1e-12)),ties=int(sum(abs(sign)<=1e-12)),
                         largest_species=species[keep][peak],largest_delta=vec[peak],omit_largest=summary(np.delete(vec,peak)),
                         seed=SEED,n_boot=N_BOOT,track=track(ref),version=VERSION,split='internal_4fold')
                for f in F:
                    rec[f'fold{f}']=summary(vec[ff==f])
                    rec[f'omit_fold{f}']=summary(vec[ff!=f])
                rows.append(rec)
                if metric=='f1':
                    contrib.append(pd.DataFrame(dict(condition=cond,species=species[keep],method='Omega',comparator=ref,
                        omega_f1=a[metric]['Omega'].to_numpy()[keep],control_f1=arms[ref].to_numpy()[keep],
                        delta=vec,contribution=vec/len(vec),fold=ff)))
    save(pd.concat(contrib,ignore_index=True),'core_contributions',Q)
    return pd.DataFrame(rows)


def endpoints(a,p):
    rows=[]
    def add(key,source,frame,col,n,reference=''):
        assert len(frame)==1
        r=frame.iloc[0]
        rows.append(dict(metric=key,value=r[col],source='tables/'+source+'.csv',row_key=r.row_key,column=col,
            denominator=n,track=r.track,comparator=reference))
    for cond,prefix in [('clean','clean'),('degraded','deg')]:
        n='88 species / '+('160' if cond=='clean' else '640')+' views'
        sub=a[(a.method=='Omega')&(a.condition==cond)]
        for suffix,field in [('f1','f1'),('mfp','macro_fp')]:
            add(prefix+'_'+suffix,'core',sub,field,n)
        if cond=='clean':add('top1','core',sub,'top1','38 species / 72 eligible queries')
        else:add('deg_fp','core',sub,'fp',n)
        for ref in ['S','W','Simple']:
            sub=p[(p.comparator==ref)&(p.condition==cond)&(p.metric=='f1')]
            add(prefix+'_vs_'+ref,'core_paired',sub,'delta',n,ref)
    for cond in ['mask25','snr10']:
        add(cond,'core',a[(a.method=='Omega')&(a.condition==cond)],'f1','88 species / 160 views')
    assert len(rows)==14 and len({r['metric'] for r in rows})==14
    save(rows,'core_endpoints')


def summarize(views,ret,stable,times,routes):
    sp=by_species(views)
    a=aggregate(sp)
    assert ((a.condition=='degraded')*3+1==a.views/160).all()
    assert (a.species==88).all() and (a.n_ref==a.views*794/160).all()
    assert (a.loc[a.condition=='clean','queries']==72).all() and (a.loc[a.condition=='clean','gallery_species']==38).all()
    assert len(ret)==72 and ret.species.nunique()==38
    assert len(stable)==2400 and len(times)==12
    p=pairs(sp)
    a['paired_reference']=a.method.replace({'Omega':'S'})
    q=p[p.metric=='f1'][['condition','comparator','delta','lo95','hi95']].rename(
         columns=dict(comparator='paired_reference',delta='omega_minus_reference'))
    a=a.merge(q,how='left',on=['condition','paired_reference'],validate='many_to_one')
    assert a.omega_minus_reference.notna().all()
    save(a,'core');save(sp,'core_species')
    save(aggregate(sp,True),'core_folds')
    save(p,'core_paired')
    save(a[a.method.isin(SEEDS)],'core_seeds')
    save(a[a.method.isin(HISTORIC)],'core_historical')
    save(ret,'core_retrieval')
    save(ret.groupby(['action','kind','event']).agg(queries=('i','size'),species=('species','nunique'),
        nearest_changed=('nearest_changed','sum'),edited=('edited','sum')).reset_index(),'core_retrieval_actions')
    summary=[]
    for c in ALL+['all']:
        subset=stable[stable.c>0] if c=='degraded' else stable if c=='all' else stable[stable.condition==c]
        for k in [0,1,2,'pooled']:
            y=subset if k=='pooled' else subset[subset['repeat']==k]
            report=dict(condition=c,repeat=k,views=len(y),slot_change=y.slot_changed.mean(),kind_change=y.kind_changed.mean(),
                both_add=y.both_add.sum(),add_within8=y.add_within8.mean(),peaks_before=y.peaks_before.sum(),
                peaks_after=y.peaks_after.sum(),paired_8=y.paired_8.sum(),jaccard_8=y.jaccard_8.mean(),
                exact_same=y.exact_same.mean(),matching_same=y.matching_same.mean(),
                paired_mae_cm=y.paired_abs_error_cm.sum()/max(1,y.paired_8.sum()) if y.paired_8.sum() else np.nan)
            if c!='all':
                m=a[(a.condition==c)&a.method.isin(JITTER if k=='pooled' else [JITTER[k]])]
                for col in ['f1','macro_fp','rmse','tp','fp','top1']:report[col]=m[col].mean()
            summary.append(report)
    save(summary,'core_jitter')
    save(times,'core_jitter_timing')
    summarize_routes(routes)
    endpoints(a,p)
    print(a[(a.method.isin(['Omega','S','W','Simple','R2','Wbudget','Repair']))&a.condition.isin(['clean','degraded'])]
          [['method','condition','f1','macro_fp','tp','fp','top1','gain','loss','changed_S']].to_string(index=False),flush=True)


def score():
    if not (R/'locks/SEALED.json').is_file():raise RuntimeError('The unified release lock is required before scoring.')
    m=v.load(v.SRC,['ids','fold','species','gallery_query','B'])
    B=m.pop('B')
    BG=v.load(v.SRC.parent/'history_clean_p0.npz',['B_G'])['B_G']
    views,ret,stable,times,routes=(pd.concat(w,ignore_index=True) for w in zip(*(measurements(f,m,B,BG) for f in F)))
    save(views,'core_views',Q);save(stable,'core_stability',Q)
    save(ret,'core_retrieval',Q);save(times,'core_timing',Q)
    save(routes,'core_routes',Q)
    summarize(views,ret,stable,times,routes)
    import omega_core_check,omega_core_notes
    omega_core_check.run()
    omega_core_notes.text()
    if (T/'stress_paired.csv').exists():
        import omega_core_plot
        omega_core_plot.plot()


def main():
    cmd=sys.argv[1]
    if cmd=='score':score()
    elif cmd=='replay':
        import omega_core_check
        omega_core_check.run()
    elif cmd=='plot':
        import omega_core_plot
        omega_core_plot.plot()
    elif cmd=='reduce':
        def read(name):return pd.read_csv(Q/('core_'+name+'.csv'),float_precision='round_trip',keep_default_na=False,na_values=['NA'])
        summarize(*[read(k) for k in ['views','retrieval','stability','timing','routes']])
    else:raise KeyError(cmd)


if __name__=='__main__':main()

"""Native-mask one-window experiments with independent fold-local risk calibration."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls
from specbridgex import b_observation as ob
from specbridgex.b_measured import FoldLibrary, MeasuredData, normalize_visible
from specbridgex.physics import load_transfer,save_npz
from .aux_cpu import coverage, auc, LEVELS


POLICIES=('fixed','random','disagreement','coupling','joint')


def paired_dictionary(data,rows,seed):
    """Sixteen column-normalized coupled factors, with train-only missing data and equal species."""
    x=normalize_visible(data.raw[rows],data.mask[rows])
    y,ym=data.truth(rows)
    X=np.column_stack([x,np.where(ym,y,0)]).astype('f')
    sw=np.unique(data.species[rows],return_inverse=True,return_counts=True)
    W=np.column_stack([data.mask[rows]/data.mask[rows].sum(1,keepdims=True).clip(1),ym/ym.sum(1,keepdims=True).clip(1)]).astype('f')
    W/=sw[2][sw[1]][:,None]
    rng=np.random.default_rng(seed)
    D=rng.uniform(.1,1,(16,X.shape[1])).astype('f'); H=rng.uniform(.01,.1,(len(X),16)).astype('f')
    for _ in range(200):
        H *= ((W*X)@D.T)/((W*(H@D))@D.T+1e-8)
        D *= (H.T@(W*X))/(H.T@(W*(H@D))+1e-9)
        norm=np.linalg.norm(D[:,:x.shape[1]],axis=1).clip(1e-7)
        D/=norm[:,None];H*=norm
    return D[:,:x.shape[1]].astype(float),D[:,x.shape[1]:].astype(float)


def distinct_library(lib,signal,visible):
    # No hidden query value is an input. All donor values are allowed training IR.
    common=lib.mask&visible
    query=normalize_visible(np.broadcast_to(signal,common.shape),common)
    donors=normalize_visible(lib.raw,common)
    count=common.sum(1)
    distance=np.sqrt(((query-donors)**2).sum(1)/count.clip(1))
    distance[count<max(8,visible.sum()*.5)]=np.inf
    chosen=[]; names=set()
    for i in np.lexsort((lib.ids,distance)):
        if np.isfinite(distance[i]) and lib.species[i] not in names:
            chosen.append(i);names.add(lib.species[i])
        if len(chosen)==5:
            break
    q=normalize_visible(signal[None],visible[None])[0]
    extrap=[]
    for i in chosen:
        m=common[i]
        # Predetermine nonnegative scale + intercept on the common visible support.
        raw=lib.raw[i].astype(float)
        v=raw[m]; ref=q[m]; centered=v-v.mean()
        slope=max(0.,np.dot(centered,ref-ref.mean())/max(np.dot(centered,centered),1e-12))
        extrap.append(slope*(raw-v.mean())+ref.mean())
    return np.asarray(chosen,dtype=int),np.asarray(extrap)


def windows(lib,current,legal,fixed,di,dr):
    signal,visible=current
    indices,vals=distinct_library(lib,signal,visible)
    result={k:fixed for k in ('disagreement','coupling','joint')}
    detail=[]
    if not len(legal) or len(indices)<3:
        return result,detail
    norm=normalize_visible(signal[None],visible[None])[0]
    b=nnls(di[:,visible].T,norm[visible].astype(float),maxiter=600)[0]
    gram=(dr@dr.T)*b[:,None]*b[None,:]
    for w in legal:
        ix=np.arange(w,w+ob.POINTS)
        mask=lib.mask[indices][:,ix]
        # Retain the largest jointly observed window support. Break ties by donor count and stable rank.
        best=None
        for n in range(len(indices),2,-1):
            for sub in itertools.combinations(range(len(indices)),n):
                joint=mask[list(sub)].all(0)
                key=(int(joint.sum()),n)
                if key[0] and (best is None or key>best[0]):
                    best=(key,list(sub),joint)
        if best is None: continue
        _,sub,joint=best
        coords=ix[joint]
        data=vals[sub][:,coords]
        cov=np.atleast_2d(np.cov(data,rowvar=False))
        cov=.75*cov+.25*np.diag(np.diag(cov))
        jw=di[:,coords].T@gram@di[:,coords]
        detail.append(dict(start=int(w),support=len(coords),donors=len(sub),
                           disagreement=float(np.trace(cov)/len(coords)),coupling=float(np.trace(jw)/len(coords)),
                           joint=float(np.trace(jw@cov)/len(coords))))
    for k in result:
        if detail:
            result[k]=max(detail,key=lambda x:(x[k],-x['start']))['start']
    return result,detail


def run_views(model,lib,data,rows,values,masks):
    tensor=lambda x:torch.as_tensor(x,device=lib.device)
    pred=[]; meta=[]; ent=[]
    with torch.inference_mode():
        for p in range(0,len(rows),12):
            ix=slice(p,p+12);x=values[ix];m=masks[ix]
            ds,miss,dist,margin,spread=lib.find_donors(x,m,data.species[np.asarray(rows)[ix]])
            out,_,kernel=model(tensor(normalize_visible(x,m)),tensor(m),lib,tensor(ds),tensor(miss),mode='conditional')
            e=-(kernel*kernel.clamp_min(1e-12).log()).sum(-1)
            valid=lib.peaks[tensor(ds)] & ~tensor(miss)[:,None]
            ent.extend(((e*valid).sum(1)/valid.sum(1).clamp_min(1)).cpu().tolist())
            pred.extend(out.cpu().numpy())
            meta.extend(dict(donor='' if missing else str(lib.ids[j]),distance=float(d),margin=float(g),spread=float(v),
                             no_donor=bool(missing)) for j,missing,d,g,v in zip(ds,miss,dist,margin,spread))
    return np.asarray(pred),meta,np.asarray(ent)


def fit_risk(a,data,fit,fold,device,old):
    features=[];losses=[]
    for j,sub,held in ob._split_species(data,fit,a.seed+fold):
        model=load_transfer(old/f'inner{j}/transfer.pt',device,fold,data.ids[sub])
        lib=FoldLibrary(data,sub,device)
        truth,ym=data.truth(held)
        for f in ob.FRACTIONS:
            mask=np.stack([ob._windows_for(data,i,f,a.seed)[0] for i in held])
            pred,meta,entropy=run_views(model,lib,data,held,np.where(mask,data.raw[held],0.),mask)
            for k,i in enumerate(held):
                features.append([meta[k]['spread'],0.,f])
                losses.append(ob._loss(data.score(truth[k],ym[k],pred[k])))
    return ob._ridge(np.asarray(features),np.asarray(losses))


def paired_summary(table):
    keys=['sample_id','species','fraction']
    stats=[]
    rng=np.random.default_rng(2026)
    for f,frame in table.groupby('fraction'):
        for first,second in [('before',k) for k in POLICIES]+list(itertools.combinations(POLICIES,2)):
            y=frame[frame.policy==second].set_index(keys)
            x=y if first=='before' else frame[frame.policy==first].set_index(keys).reindex(y.index)
            for metric in ('loss','f1','rmse','top1'):
                if metric=='f1':
                    def macro(z,t):
                        counts=z[[t+'_tp',t+'_fp',t+'_fn']].groupby('species').sum()
                        denom=2*counts.iloc[:,0]+counts.iloc[:,1]+counts.iloc[:,2]
                        return (2*counts.iloc[:,0]/denom).fillna(1.)
                    diff=macro(y,'after')-macro(x,'before' if first=='before' else 'after')
                else:
                    diff=(y['after_'+metric]-x[('before_' if first=='before' else 'after_')+metric]).groupby('species').mean().dropna()
                if not len(diff):continue
                boot=np.asarray(diff)[rng.integers(0,len(diff),(2000,len(diff)))].mean(1)
                stats.append(dict(fraction=f,reference=first,candidate=second,metric=metric,delta=diff.mean(),
                                  species=len(diff),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
    return pd.DataFrame(stats)


def risk_tables(table,dest,cost_only=False):
    costs=[];curves=[];aucs=[];actions=[]
    data=table[table.policy=='joint'].copy()
    for f,tab in data.groupby('fraction'):
        tab=tab.sort_values('sample_id').reset_index(drop=True)
        sp=tab.species.to_numpy(); codes,idx,n=np.unique(sp,return_inverse=True,return_counts=True)
        weights=1/n[idx];loss=tab.before_loss.to_numpy()
        rng=np.random.default_rng(2026)
        vals=[tab.old_risk.to_numpy(),tab.new_risk.to_numpy()]
        null=vals[0].copy()
        for _,grp in tab.groupby('fold'):
            null[grp.index]=rng.permutation(null[grp.index])
        vals.append(null)
        base=coverage(vals[0],weights,loss);draws=rng.integers(0,len(codes),(2000,len(codes)))
        for name,v in ([] if cost_only else zip(('historical','three_features','fold_permutation'),vals)):
            c=coverage(v,weights,loss)
            boot=[]
            for sample in draws:
                mult=np.bincount(sample,minlength=len(codes))[idx]; valid=mult>0
                w=weights[valid]*mult[valid]
                boot.append(auc(coverage(v[valid],w,loss[valid]))-auc(coverage(vals[0][valid],w,loss[valid])))
            aucs.append(dict(fraction=f,proxy=name,partial_AURC=auc(c),delta_from_frozen=auc(c)-auc(base),
                             paired_lower=np.quantile(boot,.025),paired_upper=np.quantile(boot,.975)))
            for i,risk in enumerate(c):
                order=np.argsort(v,kind='stable')
                bound=min(len(order)-1,np.searchsorted(weights[order].cumsum(),weights.sum()*LEVELS[i]))
                curves.append(dict(fraction=f,proxy=name,coverage=LEVELS[i],risk=risk,species=int(len(np.unique(sp[v<=v[order[bound]]])))))
        for policy in POLICIES:
            sub=table[(table.fraction==f)&(table.policy==policy)].sort_values('sample_id')
            # Each outer fold uses its own training-only premeasurement risk scale.
            ref=sub.cost_scale.to_numpy().clip(1e-8)
            schedules=[('historic',w,r) for w in ob.COSTS_WINDOW for r in ob.COSTS_RAMAN]
            schedules += [('relative',w,r) for w in (0,.05,.1,.25,.5,1) for r in (.1,.25,.5,1,1.5,2)]
            risk=sub.new_risk.to_numpy(); after=np.clip(risk-sub.predicted_window_gain,0,1)
            for scheme,w_param,r_param in schedules:
                unit=np.ones_like(ref) if scheme=='historic' else ref
                w,r=w_param*unit,r_param*unit
                options=np.stack((risk,np.where(sub.revealed_points>0,w+after,np.inf),r),axis=1)
                action=options.argmin(1);keep=action!=2
                actions.extend(dict(sample_id=sid,fold=int(fold),fraction=f,policy=policy,schedule=scheme,
                                    window_parameter=w_param,raman_parameter=r_param,action=('accept','reveal','send_raman')[j])
                               for sid,fold,j in zip(sub.sample_id,sub.fold,action))
                risk_real=np.where(action==1,sub.after_loss,sub.before_loss)
                paid=np.where(action==1,w,np.where(action==2,r,0))
                costs.append(dict(fraction=f,policy=policy,schedule=scheme,window_parameter=w_param,raman_parameter=r_param,
                                  mean_window_cost=np.average(w,weights=weights),mean_raman_cost=np.average(r,weights=weights),
                                  coverage=np.average(keep,weights=weights),
                                  conditional_risk=np.average(risk_real[keep],weights=weights[keep]) if np.any(keep) else np.nan,
                                  send_rate=np.average(~keep,weights=weights),reveal_rate=np.average(action==1,weights=weights),
                                  paid_cost=np.average(paid,weights=weights),total=np.average(paid+risk_real*keep,weights=weights)))
    pd.DataFrame(costs).to_csv(dest/'cost_phase.csv',index=False)
    pd.DataFrame(actions).to_csv(dest/'cost_actions.csv.gz',index=False,compression='gzip')
    if not cost_only:
        pd.DataFrame(curves).to_csv(dest/'risk_coverage.csv',index=False)
        pd.DataFrame(aucs).to_csv(dest/'risk_aurc.csv',index=False)


def cost_final(a):
    table=pd.read_csv(a.dest.parent/'risk-refresh/risk_specimens.csv')
    risk_tables(table,a.dest,cost_only=True)
    return dict(historical_cost_cells=9,relative_cost_cells=36,calibration='fold-specific inner training risk scale',
                frozen_predictions_reused=True,measured_reveals=0)


def observations(a):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _observations(a)


def risk_refresh(a):
    from threadpoolctl import threadpool_limits
    data=MeasuredData(a.bundle,raw_required=True)
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    device=torch.device('cpu')
    tables=[]
    with threadpool_limits(limits=1):
        for fold in range(4):
            parent=a.dest.parent/'observations'/f'fold{fold}'
            table=pd.read_csv(parent/'scored.csv')
            old=a.sprint1/f'observation/measured_window/fold{fold}'
            fit=np.flatnonzero(data.folds!=fold)
            params=fit_risk(a,data,fit,fold,device,old)
            lib=FoldLibrary(data,fit,device)
            lookup={(str(s),f):i for i,s in enumerate(data.ids) for f in ob.FRACTIONS}
            new={}
            for sid,f in table[['sample_id','fraction']].drop_duplicates().itertuples(index=False):
                row=lookup[sid,f]; m,_=ob._windows_for(data,row,f,a.seed)
                signal=ob.view(data.raw[row],m)[0][None]
                *_,spread=lib.find_donors(signal,m[None],data.species[[row]])
                new[sid,f]=float(np.clip(ob._ridge_eval(params,np.array([[spread[0],0,f]]))[0],0,1))
            table['new_risk']=[new[s,f] for s,f in zip(table.sample_id,table.fraction)]
            table['cost_scale']=float(params['intercept'])
            table['risk_event_entropy_input']=0.
            table['birth_entropy_unavailable']=True
            tables.append(table)
            save_npz(a.dest/f'risk_model_fold{fold}.npz',**params,fit_ids=data.ids[fit])
        full=pd.concat(tables,ignore_index=True)
        full.to_csv(a.dest/'risk_specimens.csv',index=False)
        risk_tables(full,a.dest)
    return dict(folds=4,window_choices_reused=True,reveals_replayed=0,event_entropy_when_unavailable=0)


def _observations(a):
    from .scoring import Roster
    data=MeasuredData(a.bundle,raw_required=True); official=Roster(a.bundle)
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    device=torch.device('cpu')
    all_rows=[]
    for fold in range(4):
        dest=a.dest/f'fold{fold}';dest.mkdir(exist_ok=True)
        if (dest/'scored.csv').is_file():
            all_rows.extend(pd.read_csv(dest/'scored.csv').to_dict('records'))
            continue
        fit=np.flatnonzero(data.folds!=fold);hold=np.flatnonzero(data.folds==fold)
        old=a.sprint1/f'observation/measured_window/fold{fold}'
        model=load_transfer(a.sprint1/f'B/none/off/fold{fold}/transfer.pt',device,fold,data.ids[fit])
        newrisk=fit_risk(a,data,fit,fold,device,old)
        di,dr=paired_dictionary(data,fit,a.seed+fold)
        save_npz(dest/'window_dictionary.npz',ir=di,raman=dr,fit_ids=data.ids[fit],**{'risk_'+k:v for k,v in newrisk.items()})
        with np.load(old/'proxy.npz') as z:
            fixed=dict(zip(z['fixed_fractions'],z['fixed_starts']))
            proxy={name:{k:z[name+'_'+k] for k in ('mean','scale','coef','intercept')} for name in ('gain','risk')}
        lib=FoldLibrary(data,fit,device); rows=[]; before=[];after=[]; candidate_log=[]
        with (dest/'decisions_before_reveal.jsonl').open('w',encoding='utf8',buffering=1) as journal:
            for i in hold:
                for fid,f in enumerate(ob.FRACTIONS):
                    m,legal=ob._windows_for(data,i,f,a.seed); current=ob.view(data.raw[i],m)
                    pred,meta,entr=run_views(model,lib,data,[i],current[0][None],m[None]);info=meta[0]
                    rold=np.clip(ob._ridge_eval(proxy['risk'],ob._features(current,info,f,[0]))[0],0,1)
                    rnew=np.clip(ob._ridge_eval(newrisk,np.array([[info['spread'],0.,f]]))[0],0,1)
                    startfixed=ob._fixed_candidate(legal,fixed[f]); select,detail=windows(lib,current,legal,startfixed,di,dr)
                    if i==hold[0] and f:
                        fake=np.where(m,data.raw[i],99999.)
                        if windows(lib,ob.view(fake,m),legal,startfixed,di,dr)!= (select,detail):
                            raise AssertionError('Hidden query intensity affected action')
                    choices=dict(fixed=startfixed,random=ob._pick_random(legal,[a.seed,int(i),fid,542]),**select)
                    candidate_log.extend(dict(sample_id=data.ids[i],fraction=f,**d) for d in detail)
                    actions=[]
                    for p,start in choices.items():
                        gain=float(ob._ridge_eval(proxy['gain'],ob._features(current,info,f,[start]))[0]) if start is not None else 0.
                        actions.append(dict(sample_id=str(data.ids[i]),species=str(data.species[i]),fold=fold,fraction=f,
                                            policy=p,start=None if start is None else int(start),revealed_points=0 if start is None else 8,
                                            old_risk=float(rold),new_risk=float(rnew),predicted_window_gain=gain,
                                            cost_scale=float(newrisk['intercept']),shift_kernel_entropy_diagnostic=float(entr[0]),
                                            risk_event_entropy_input=0.,birth_entropy_unavailable=True,
                                            fallback=bool(not detail and start is not None and p not in ('fixed','random')),
                                            donor_before=info['donor']))
                    # Commit all five choices before reading any candidate's withheld IR.
                    journal.write(json.dumps(actions,allow_nan=False)+'\n');journal.flush()
                    for choice in actions:
                        start=choice['start']
                        if start is None:
                            out=pred; dm=info['donor']
                        else:
                            opened=ob._mask_for_window(m,start)
                            if np.sum(opened & ~m)!=8 or np.any(opened & ~data.mask[i]):
                                raise ValueError('Invalid restored window')
                            val=ob.view(data.raw[i],opened)[0]
                            out,dc,_=run_views(model,lib,data,[i],val[None],opened[None]);dm=dc[0]['donor']
                        rows.append(dict(**choice,donor_after=dm))
                        before.append(pred[0]);after.append(out[0])
        save_npz(dest/'predictions.npz',before=before,after=after,sample_id=np.asarray([r['sample_id'] for r in rows]),
                 policy=np.asarray([r['policy'] for r in rows]),fraction=np.asarray([r['fraction'] for r in rows]))
        pd.DataFrame(candidate_log).to_csv(dest/'candidate_scores.csv',index=False)
        lookup={s:i for i,s in enumerate(data.ids)}
        frame=pd.DataFrame(rows)
        for (frac,policy),group in frame.groupby(['fraction','policy']):
            ri=group.index.to_numpy();ix=np.array([lookup[s] for s in group.sample_id])
            truth,tm=data.truth(ix)
            for key,arr in [('before',before),('after',after)]:
                vals=np.stack([arr[r] for r in ri]); r,_=official.ranks(ix,vals)
                ranks=r.set_index('sample_id').top1
                for k,j in enumerate(ri):
                    score=data.score(truth[k],tm[k],vals[k])
                    tp=score['n_matched_peaks']
                    rows[j].update({key+'_loss':ob._loss(score), key+'_rmse':score['rmse'],key+'_tp':tp,
                                    key+'_fp':score['n_pred_peaks']-tp,key+'_fn':score['n_true_peaks']-tp,
                                    key+'_top1':ranks.get(rows[j]['sample_id'],np.nan)})
        pd.DataFrame(rows).to_csv(dest/'scored.csv',index=False);all_rows.extend(rows)
    table=pd.DataFrame(all_rows);paired_summary(table).to_csv(a.dest/'window_paired.csv',index=False);risk_tables(table,a.dest)
    return dict(policies=list(POLICIES),model='Sprint1 fold-matched frozen none/off',folds=4,seed=a.seed,hidden_action_test=True,
                width_grid_points=8,zero_no_window=True,covariance_shrinkage_diagonal=.25)

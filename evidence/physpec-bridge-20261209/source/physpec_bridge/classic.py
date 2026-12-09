"""Fit and evaluate the four registered donor-free spectral baselines."""
import argparse
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from specbridge_v2.scoring import AXIS, Roster, summarize, write_json, write_table
from specbridgex.a_data import random_groups
from specbridgex.a_release import base_event_set, publish
from .report import BUDGETS


MODELS=('PLS2','1D-CNN-Bridge','1D-VAE','1D-ResUNet')
RANKS=(2,4,8,12,16)
POINTS=(250,500,750,1000)
STATIC_GRID=np.r_[np.arange(21)/20.,np.inf]
EMPTY=(np.empty((0,625)),np.empty(0),np.empty(0))


def inputs(bundle,r):
    loc=bundle/'dec07audit/work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz'
    with np.load(loc,allow_pickle=False) as z:
        if not np.array_equal(z['sample_id'],r.ids) or not np.array_equal(z['ir_axis'],np.arange(374,4002,2)):
            raise ValueError('IR identity mismatch')
        return np.where(z['ir_mask'],z['ir'],0.).astype('f'),z['ir_mask'].astype(bool)


def training_mean(arr, mask, species):
    values=[]
    for sp in np.unique(species):
        block=species==sp; n=mask[block].sum(0)
        values.append(np.divide(np.where(mask[block],arr[block],0.).sum(0,dtype=float),n,
                                out=np.full(len(n),np.nan),where=n>0))
    values=np.asarray(values); n=np.isfinite(values).sum(0)
    return np.divide(np.nansum(values,axis=0),n,out=np.zeros(len(n)),where=n>0),n>0


class PLS2:
    def fit(self,x,m,y,ym,sp,rank):
        self.fill,support=training_mean(x,m,sp)
        filled=np.where(m,x,self.fill)
        self.active=support & (np.ptp(filled,axis=0)>1e-12)
        xx=filled[:,self.active]
        self.rank_limit=int(np.linalg.matrix_rank(xx-xx.mean(0)))
        if rank>self.rank_limit: raise ValueError(f'PLS2 rank {rank} beyond {self.rank_limit}')
        self.ymean,self.ysupport=training_mean(y,ym,sp)
        if not np.any(self.ysupport): raise ValueError('No measured training response')
        known=np.flatnonzero(self.ysupport)
        self.background=np.interp(np.arange(len(self.ysupport)),known,self.ymean[known])
        observed=y[:,self.ysupport]; mask=ym[:,self.ysupport]
        provisional=np.where(mask,observed,self.ymean[self.ysupport])
        self.iteration_log=[]
        def fit_current(response):
            for limit in (500, 2000, 8000):
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter('always',ConvergenceWarning)
                    fitted=PLSRegression(n_components=rank,scale=True,max_iter=limit).fit(xx,response)
                self.iteration_log.append(dict(limit=limit,n_iter=[int(v) for v in fitted.n_iter_],
                       converged=not any(issubclass(w.category,ConvergenceWarning) for w in seen)))
                if self.iteration_log[-1]['converged']:return fitted
            raise ArithmeticError(f'PLS2 rank {rank} failed to converge within 8000 iterations')
        for _ in range(5):
            initial=fit_current(provisional)
            provisional=np.where(mask,observed,initial.predict(xx))
        self.fit_model=fit_current(provisional)
        self.rank=rank
        return self

    def predict(self,x,m):
        inp=np.where(m,x,self.fill)[:,self.active]
        out=np.broadcast_to(self.background,(len(x),len(self.background))).copy()
        if hasattr(self,'linear'):
            out[:,self.ysupport]=((inp-self.xmean)/self.xscale)@self.linear+self.bias
        else:out[:,self.ysupport]=self.fit_model.predict(inp)
        return out.astype('f')


def save_pls(dest,model):
    fit=model.fit_model; linear=np.asarray(fit.coef_)
    if linear.shape!=(len(fit._x_mean),len(fit.intercept_)):linear=linear.T
    delta=np.random.default_rng(2026).normal(size=(3,len(fit._x_mean)))
    probe=fit._x_mean+delta;target=fit.predict(probe)
    for scale in (fit._x_std,np.ones_like(fit._x_std)):
        check=(delta/scale)@linear+fit.intercept_
        if np.allclose(check,target,atol=1e-9,rtol=1e-9):break
    else:raise ValueError('Portable PLS2 coefficients disagree with fitted sklearn predictor')
    np.savez_compressed(dest/'pls_coefficients.npz',fill=model.fill,active=model.active,background=model.background,
                        ysupport=model.ysupport,xmean=fit._x_mean,xscale=scale,linear=linear,bias=fit.intercept_,rank=model.rank)


def load_pls(dest):
    model=PLS2();portable=dest/'pls_coefficients.npz'
    if portable.exists():
        with np.load(portable,allow_pickle=False) as z:model.__dict__.update({k:z[k] for k in z.files})
    else:
        state=joblib.load(dest/'pls.joblib');model.__dict__.update(state if isinstance(state,dict) else vars(state))
    return model


def summary(r,rows,pred):
    return summarize(r.measure(rows,np.maximum(pred,0.),ledger=False)[0])


def fit_pls(r,x,m,fit,output,seed,fold):
    y,ym=r.table['raman'],r.table['raman_mask']
    groups=random_groups(r,fit,seed+fold)
    fold_scores=[]
    for group,use in enumerate(groups):
        rows=np.setdiff1d(fit,use)
        print(f'PLS2 fold={fold} validation={group}',flush=True)
        for rank in RANKS:
            model=PLS2()
            try: model.fit(x[rows],m[rows],y[rows],ym[rows],r.species[rows],rank)
            except ValueError:
                if getattr(model,'rank_limit',rank)>=rank:raise
                continue
            raw=model.predict(x[use],m[use]); by,_=summary(r,use,raw)
            fold_scores.append(by.assign(group=group,rank=rank,solver_retry=any(not v['converged'] for v in model.iteration_log)))
    scores=pd.concat(fold_scores,ignore_index=True)
    ranks=scores.groupby('rank').agg(rmse=('rmse','mean'),groups=('group','nunique'))
    legal=ranks[ranks.groups==3].sort_values('rmse',kind='stable')
    if legal.empty: raise ValueError('No legal PLS2 rank in all three inner folds')
    rank=int(legal.index[0]);write_table(output/'inner_species.csv',scores)
    model=PLS2().fit(x[fit],m[fit],y[fit],ym[fit],r.species[fit],rank)
    save_pls(output,model)
    write_json(output/'selected.json',dict(rank=rank,missing_y_updates=5,backend='sklearn.PLSRegression',
                     fit_species=sorted(set(r.species[fit])),unsupported_y_indices=np.flatnonzero(~model.ysupport).tolist()))
    return model


def release_events(pred,beta):
    return [base_event_set(v,beta) for v in np.maximum(pred,0.)]


def render(events,tau): return np.stack([publish(part,EMPTY,float(tau))[0] for part in events])


def select_static(r,idx,grid_predictions):
    rows=[]
    for i,vals in enumerate(grid_predictions):
        _,metrics=summary(r,idx,vals)
        rows.append(dict(slot=i,**metrics,Q=(metrics['macro_f1']-.18)/.02+(.122-metrics['rmse'])/.002))
    selected={}
    for point,budget in BUDGETS.items():
        legal=[v for v in rows if v['actual_fp']<=budget]
        key=lambda v:(-v['Q'],-v['recall'],v['actual_fp'],-v['slot'])
        chosen=min(legal,key=key) if legal else min(rows,key=lambda v:(v['actual_fp'],*key(v)))
        selected[point]=(chosen['slot'],chosen['actual_fp'],bool(legal))
    return selected,rows


def history_beta(fold):
    folder=Path(os.environ.get('PHYSPEC_HISTORY','runs/autodl/sbx-sprint1-v2-20261208-evidence/sprint1/A/seed-2026/F3'))
    path=folder/f'fold{fold}/static_event_beta.npy'
    return np.load(path,allow_pickle=False)


def fold_publication(r,idx,pred,swap,beta,folder,point_files=True):
    events=release_events(pred,beta); sw_events=release_events(swap,beta)
    all_spectra=np.stack([render(events,cut) for cut in STATIC_GRID]); sw_spectra=np.stack([render(sw_events,cut) for cut in STATIC_GRID])
    ledger=[]; grid=[]; result={pt:{'pred':np.zeros_like(pred),'swap':np.zeros_like(swap),'tau':np.zeros(len(idx)),
            'adaptation_feasible':np.zeros(len(idx),bool),'adaptation_fp':np.zeros(len(idx))} for pt in BUDGETS}
    for half in (0,1):
        adapt=r.halves[idx]!=half; use=~adapt
        if len(set(r.species[idx[adapt]]))!=11 or set(r.species[idx[adapt]])&set(r.species[idx[use]]):raise ValueError('Illegal calibration')
        # The frozen static publisher has no group-specific trainable readout. Explicitly gather
        # the three disjoint holdouts, all predicted under the same legally fitted outer model.
        held_species=sorted(set(r.species[idx[adapt]])); groups=[held_species[k::3] for k in range(3)]
        positions=np.concatenate([np.flatnonzero(adapt & np.isin(r.species[idx],names)) for names in groups])
        selected,rows=select_static(r,idx[positions],all_spectra[:,positions,:]); grid.extend(dict(**row,score_half=half) for row in rows)
        for point,(slot,fp,feasible) in selected.items():
            tau=STATIC_GRID[slot]; p=result[point]
            p['pred'][use]=all_spectra[slot,use];p['swap'][use]=sw_spectra[slot,use]
            p['tau'][use]=tau;p['adaptation_feasible'][use]=feasible;p['adaptation_fp'][use]=fp
            ledger.append(dict(score_half=half,point=point,threshold_slot=slot,tau=tau,adaptation_fp=fp,
                       feasible=feasible,adaptation_species='|'.join(held_species),
                       calibration_groups=';'.join('|'.join(names) for names in groups)))
    folder.mkdir(parents=True,exist_ok=True)
    base=dict(sample_id=r.ids[idx],raman_axis=AXIS,fold=r.folds[idx],species=r.species[idx],score_half=r.halves[idx])
    for pt,records in result.items():np.savez_compressed(folder/(pt+'.npz'),**base,**records)
    np.savez_compressed(folder/'original.npz',**base,pred=np.maximum(pred,0.),swap=np.maximum(swap,0.),linear_preclip=pred)
    write_table(folder/'static_grid.csv',grid);write_table(folder/'selected_static.csv',ledger)


def run_classic(bundle,run,name,device,seed,folds):
    r=Roster(bundle); x,m=inputs(bundle,r)
    for fold in folds:
        dest=run/'classic'/f'seed-{seed}'/name/f'fold{fold}'
        release=run/'releases'/f'seed-{seed}'/name/f'fold{fold}'
        if (release/'complete.json').exists():continue
        dest.mkdir(parents=True,exist_ok=True)
        train=np.flatnonzero(r.folds!=fold); test=np.flatnonzero(r.folds==fold)
        swapped=r.indices(r.swap_ids[test]) if len(set(r.swap_ids[test]))==len(test) else np.asarray([r.lookup[s] for s in r.swap_ids[test]])
        if name=='PLS2': model=fit_pls(r,x,m,train,dest,seed,fold)
        else:
            from .classic_neural import fit_classic_net
            model=fit_classic_net(r,x,m,train,dest,seed,fold,name,device)
        pred=model.predict(x[test],m[test]); swap=model.predict(x[swapped],m[swapped])
        fold_publication(r,test,pred,swap,history_beta(fold),release)
        write_json(release/'complete.json',dict(arm=name,fold=fold,seed=seed,score_samples=len(test),swap='whole_query_ir_and_mask',frozen=True))
        print(name,'release complete',fold,flush=True)
    if all((run/'releases'/f'seed-{seed}'/name/f'fold{f}/complete.json').is_file() for f in range(4)):
        from .report_arm import report_arm
        report_arm(bundle,run,name,seed)


def classic_smoke(bundle,device='cpu'):
    from .classic_neural import smoke
    r=Roster(Path(bundle));x,m=inputs(Path(bundle),r)
    idx=np.flatnonzero(r.folds!=0)[:12]
    pls=PLS2().fit(x[idx],m[idx],r.table['raman'][idx],r.table['raman_mask'][idx],r.species[idx],2)
    out=pls.predict(x[idx[:2]],m[idx[:2]])
    if out.shape!=(2,625) or not np.isfinite(out).all():raise AssertionError('PLS2 smoke')
    return dict(pls_rank=2,missing_y_updates=5,**smoke(x[idx],m[idx],r.table['raman'][idx],r.table['raman_mask'][idx],device))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--fold',type=int,choices=range(4))
    a=p.parse_args()
    with threadpool_limits(limits=1):run_classic(a.bundle,a.run,a.model,a.device,a.seed,range(4) if a.fold is None else [a.fold])


if __name__=='__main__':main()

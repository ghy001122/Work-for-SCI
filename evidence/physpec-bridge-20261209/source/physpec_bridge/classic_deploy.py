"""Fit a locked, donor-free 88-species predictor and publish IR-only deployments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .classic import MODELS, PLS2, Roster, STATIC_GRID, load_pls,save_pls,history_beta, inputs, release_events, render, select_static
from .report import BUDGETS, load_registered, write_json, write_table
from specbridgex.a_release import fit_static


def load_model(dest,device='cpu'):
    meta=json.loads((dest/'deploy.json').read_text(encoding='utf-8'))
    if meta['model']=='PLS2':
        model=load_pls(dest)
    else:
        import torch
        from .classic_neural import Predictor,make_model
        net=make_model(meta['model']).to(device)
        net.load_state_dict(torch.load(dest/'model.pt',map_location=device,weights_only=True)['state'],strict=True)
        model=Predictor(net,device)
    return model,meta


def predict_deploy(dest,ir,ir_mask,device='cpu'):
    if ir.shape!=ir_mask.shape or ir.ndim!=2 or ir.shape[1]!=1814:raise ValueError('Expected measured IR on registered grid')
    model,meta=load_model(dest,device)
    raw=model.predict(ir,ir_mask);events=release_events(raw,np.load(dest/'beta.npy',allow_pickle=False))
    out={p:render(events,STATIC_GRID[meta['static_slots'][p]]) for p in BUDGETS}
    out['original']=np.maximum(raw,0.);return out


def fit_deploy(bundle,run,name,device):
    if not (run/'lock_physpec.json').is_file():raise ValueError('Deployment fitting requires the registered representative lock')
    seed=2026;r=Roster(bundle);x,m=inputs(bundle,r); all_rows=np.arange(len(x));root=run/'classic/seed-2026'/name
    dest=run/'deployment/classic'/name;dest.mkdir(parents=True,exist_ok=True)
    table=pd.concat([pd.read_csv(root/f'fold{f}/inner_species.csv').assign(outer=f) for f in range(4)])
    key='rank' if name=='PLS2' else 'step'
    # Filter hyperparameters that were legal in all original fit scopes.
    eligible=table.groupby(key).outer.nunique(); table=table[table[key].isin(eligible[eligible==4].index)]
    agg=table.groupby([key,'species'])[['rmse','macro_f1']].mean().groupby(key).mean().reset_index()
    sort_cols=['rmse',key] if name=='PLS2' else ['rmse','macro_f1',key]
    best=int(agg.sort_values(sort_cols,ascending=[True,True] if name=='PLS2' else [True,False,True]).iloc[0][key]); write_table(dest/'selection.csv',agg)
    if name=='PLS2':
        model=PLS2().fit(x,m,r.table['raman'],r.table['raman_mask'],r.species,best);save_pls(dest,model)
    else:
        import torch
        from .classic_neural import train
        model,curves=train(r,x,m,all_rows,[],name,seed,best,device)
        torch.save(dict(model=name,state=model.model.state_dict(),seed=seed,step=best),dest/'model.pt')
        write_table(dest/'deploy_curve.csv',curves)
    draft=np.zeros((160,625),dtype='f'); grid=np.zeros((len(STATIC_GRID),160,625),dtype='f')
    for f in range(4):
        path=run/'releases'/f'seed-{seed}'/name/f'fold{f}/original.npz'
        idx,z=load_registered(path,r,f); draft[idx]=z['pred']
        events=release_events(z['pred'],history_beta(f))
        for j,cut in enumerate(STATIC_GRID):grid[j,idx]=render(events,cut)
    selected,rows=select_static(r,all_rows,grid)
    beta=fit_static(draft,r.table['raman'],r.table['raman_mask']);np.save(dest/'beta.npy',beta,allow_pickle=False)
    write_table(dest/'static_selection.csv',rows)
    write_json(dest/'deploy.json',dict(model=name,seed=seed,train_species=len(set(r.species)),train_specimens=len(x),
                **{key:best},static_slots={p:selected[p][0] for p in selected},external_adaptation=False,
                regression_inputs='query_ir_and_measured_mask',publication='OOF static threshold with 88-species OOF publisher refit'))
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    with threadpool_limits(limits=1):fit_deploy(a.bundle,a.run,a.model,a.device)

"""Freeze the one retrospective neural representative using only internal OOF data."""
import datetime,json
import numpy as np
import pandas as pd
from common import RUN,OLD,DESIGN,load_npz,save_npz,save_json,cohort
from prepare import cpath,candidate_metrics
from analysis_tools import eligible,choice,compact_summary,best_calibration
from pack_jobs import make
def main():
    d,_=cohort(2026);gate=json.loads((RUN/'configs/gate_2026.json').read_text())
    br=[json.loads((RUN/'configs'/f'branch_s2026_f{f}.json').read_text()) for f in range(4)]
    # Species have three inner-fold appearances. Each such appearance receives equal weight.
    df=pd.concat([pd.read_csv(RUN/'tables'/f'diagnostic_seed2026_fold{f}.csv') for f in range(4)])
    tab=df[df.scope=='bands'].groupby(['pool','shape','policy'])[['macro_f1','rmse','Q']].mean()
    def policy(p,k,r):
        return (sum(tab.loc[(p,k,s)] for s in ['perm1','perm2','perm3'])/3) if r=='perm' else tab.loc[(p,k,r)]
    multi=any((policy(5,k,'oracle').Q>policy(1,k,'oracle').Q or policy(5,k,'oracle').macro_f1-policy(1,k,'oracle').macro_f1>=.01)
             and (policy(5,k,'real').macro_f1>policy(5,k,'perm').macro_f1 or policy(5,k,'real').Q>policy(5,k,'perm').Q) for k in ['linear','log'])
    p=5 if multi else 1;lg=policy(p,'log','real');li=policy(p,'linear','real')
    family='both' if lg.macro_f1-li.macro_f1>=-.01 or lg.rmse<li.rmse or sum(b['kind']=='both' for b in br)>2 else 'linear'
    branch=dict(seed=2026,fold=4,pool=p,kind=family,scope='all',selection='four equal-size lawful training-side diagnoses')
    save_json(RUN/'configs/branch_s2026_f4.json',branch)
    prior=json.loads((OLD/'deployment/S4_B10/deploy.json').read_text())
    schedules=[json.loads((RUN/'tables'/f'fit_s2026_f{f}.json').read_text())['Transformer'] for f in range(4)]
    epochs=int(np.floor(np.median([x['epochs'] for x in schedules])+.5))
    cfg=max([x['config'] for x in schedules],key=lambda c:sum(c==y['config'] for y in schedules))
    schedule={'Transformer':dict(epochs=epochs,config=cfg)}; save_json(RUN/'cache/full_s2026_f4_schedule.json',schedule)
    folder=cpath(2026,4,'deployment_oof'); fit_rows=[];perpoint={pt:[] for pt in DESIGN['workpoints']}
    for f in range(4):
        folder0=cpath(2026,f,'outer')
        out=load_npz(RUN/'cache'/f'predict_s2026_f{f}_output.npz')
        for n,name in enumerate(out['names']):
            filename=name.split('/')[-1];pt,h,_=filename.split('_')
            source=load_npz(folder0/'source'/filename);i=int(source['index'])
            if int(h[1:])!=int(source['half']):continue
            spectra=load_npz(folder0/'spectra'/filename)['pred'];bg=.1*source['background'].astype(float)
            coefficient=prior['release'][pt];gain=.9*coefficient['c_base']*coefficient['g']
            spectra=(spectra-bg)/source['gain']*gain+bg
            m=candidate_metrics(d.raman[i],d.mask[i],spectra)
            v=eligible(source['meta'],br[f]['pool'],br[f]['kind'],'all')
            perpoint[pt].append((i,out['Transformer'][n,:len(v),0],v,m))
            if pt=='fp130':
                key=f'i{i:03}.npz';source['gain']=np.array(gain)
                save_npz(folder/'source'/key,**source);save_npz(folder/'labels'/key,metrics=m);fit_rows.append(i)
    assert set(fit_rows)==set(range(160))
    cuts={}
    for pt,entries in perpoint.items():
        ids=[v[0] for v in entries];grid=[]
        for cut in DESIGN['thresholds']:
            m=[mm[choice(s,v,cut)] for i,s,v,mm in entries]
            grid.append(dict(cut=cut,**compact_summary(d.species[ids],m)))
        cuts[pt]=best_calibration(grid,DESIGN['workpoints'][pt])
    save_json(folder/'complete.json',dict(scopes='four original held folds',queries=160))
    make('full',2026,4)
    save_json(RUN/'configs/final_lock.json',dict(locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        neural_representative='Transformer',deployment='LogPhyMoE-Former with frozen B' if p==5 and family=='both' else 'adaptive physical Transformer with frozen B',
        promotion=gate,interpretation='one pre-specified neural representative for post-lock application; deterministic challenger has higher formal F1',
        branch=branch,selected_epoch=epochs,fit_species=88,fit_specimens=160,release=prior['release'],reject=cuts,
        comparators=['S4_B10','B'],stress=['clean','mask10','mask25','snr20','snr10'],external_comparison='one retrospective archive, direct release, no external tuning',
        missing_B='retain the two prior failures if the archived B query features are unavailable; use the original shared denominator'))
    print('full input and lock',p,family,epochs,cuts,flush=True)
if __name__=='__main__':main()

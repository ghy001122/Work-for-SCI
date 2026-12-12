"""Release with the opposite 11 species only, then measure frozen spectra and apply A/B/C."""
import argparse,json
from collections import defaultdict
import numpy as np
import pandas as pd
from common import RUN,OLD,DESIGN,cohort,load_npz,save_json,save_npz,atomic_frame
from prepare import cpath,candidate_metrics
from analysis_tools import collect,eligible,choice,compact_summary,best_calibration
from diagnostics import history

CLASSICS=['PLS2','1D-CNN-Bridge','1D-VAE','1D-ResUNet']
def archive(d,seed,fold,point,name):
    z=load_npz(OLD/'releases'/f'seed-{seed}'/name/f'fold{fold}'/f'{point}.npz')
    assert np.array_equal(z['raman_axis'],d.axis)
    return dict(zip(z['sample_id'],z['pred']))
def candidate_options(a,i,outputs,branch):
    meta=a['meta'];det=a['features'][:,:,:2].mean(-1)
    def entry(p,k,scope='bands'):
        return det[:,0],eligible(meta,p,k,scope)
    opts={'single_linear':entry(1,'linear'),'single_log':entry(1,'log'),'multi_zero':entry(5,'zero'),
          'multi_linear':entry(5,'linear'),'multi_log':entry(5,'log'),
          'samepool_det':entry(branch['pool'],branch['kind'],'all')}
    c=branch['challenger']
    if c['kind']!='historical27':opts['challenger']=entry(c['pool'],c['kind'],c['scope'])
    valid=opts['samepool_det'][1]
    for arm in ['Transformer','MLP']:
        vals=outputs[arm][i,:len(meta)]
        for p in range(4):
            opts[arm if p==0 else f'{arm}_perm{p}']=vals[:,p],valid
    return opts

def score_release(seed):
    d,r=cohort(seed); allrows=defaultdict(list);receipts=[];used=[];predlogs=[]
    tabs=RUN/'tables';locked=[]; curvelogs=[]
    for f in range(4):
        root=cpath(seed,f,'outer'); input_file=RUN/'cache'/f'predict_s{seed}_f{f}.npz'
        with np.load(input_file,allow_pickle=False) as z:names=z['names'].copy()
        outputs=load_npz(RUN/'cache'/f'predict_s{seed}_f{f}_output.npz'); assert np.array_equal(names,outputs['names'])
        bmap=json.loads((OLD/'baseline_paths.json').read_text())[str(seed)]
        bbg=load_npz(bmap['bg']);bg=dict(zip(bbg['sample_id'],bbg['pred']))
        branch=json.loads((RUN/'configs'/f'branch_s2026_f{f}.json').read_text())
        locked.append(json.loads((RUN/'tables'/f'{"fit" if seed==2026 else "confirm"}_s{seed}_f{f}.json').read_text()))
        for pt,budget in DESIGN['workpoints'].items():
            stored={a:archive(d,seed,f,pt,a) for a in ['S4_B10']+(['S4_LP10']+CLASSICS if seed==2026 else [])}
            for h in [0,1]:
                rows=[]
                for n,name in enumerate(names):
                    file=name.split('/')[-1]
                    if not file.startswith(f'{pt}_h{h}_'):continue
                    a=load_npz(root/'source'/file);v=load_npz(root/'spectra'/file)['pred'];idx=int(a['index'])
                    opts=candidate_options(a,n,outputs,branch)
                    rows.append((idx,a,v,opts,outputs['Lite'][n]))
                adapt=[z for z in rows if int(z[1]['half'])!=h]; score=[z for z in rows if int(z[1]['half'])==h]
                assert len(set(d.species[[z[0] for z in adapt]]))==11 and not set(d.species[[z[0] for z in adapt]])&set(d.species[[z[0] for z in score]])
                names0=[m for m in rows[0][3] if '_perm' not in m];thresholds={}
                counts=[candidate_metrics(d.raman[i],d.mask[i],v) for i,a,v,o,l in adapt]
                for method in names0:
                    grid=[]
                    for cut in DESIGN['thresholds']:
                        mm=[ms[choice(*entry[3][method],cut)] for ms,entry in zip(counts,adapt)]
                        grid.append(dict(cut=cut,**compact_summary(d.species[[z[0] for z in adapt]],mm)))
                    best=best_calibration(grid,budget);thresholds[method]=best['cut']
                    receipts.append(dict(seed=seed,fold=f,point=pt,score_half=h,method=method,**best,adapt_ids='|'.join(d.ids[[z[0] for z in adapt]])))
                for i,a,v,opts,lite in score:
                    anchor=stored['S4_B10'][d.ids[i]]
                    assert np.max(abs(anchor-v[0]))<1e-7
                    pred={'S4_B10':(anchor,0),'B':(d.b[i],-1),'B_G':(bg[d.ids[i]],-1),
                          'pure_donor':(a['gain']/.9*a['anchor_donor'],-1),
                          'S4-Lite10':(a['gain']*a['anchor_donor']+.1*lite,-1)}
                    for method,z in stored.items():
                        if method!='S4_B10':pred[method]=(z[d.ids[i]],-1)
                    historic,j=history(d,i,a,anchor)
                    pred['historical27']=(historic,j)
                    if branch['challenger']['kind']=='historical27':pred['challenger']=(historic,j)
                    for method,(s,valid) in opts.items():
                        j=choice(s,valid,thresholds[method.split('_perm')[0]])
                        pred[method]=(v[j],j)
                        if method in ('Transformer','MLP'):
                            m=a['meta'][j]; used.append(dict(seed=seed,fold=f,half=h,point=pt,method=method,id=d.ids[i],species=d.species[i],j=j,donor=d.ids[a['donors'][m[0]]],pool_rank=int(m[0])+1,band=int(m[1]),shape=int(m[2]),step=int(m[3]),score=float(s[j]),cut=thresholds[method]))
                    for method,(y,j) in pred.items():
                        allrows[(pt,method)].append((i,y,anchor,j))
    totals=[]; sp_all=[];sample_all=[];peak_all=[];fp_all=[]
    for (pt,method),data in allrows.items():
        data=sorted(data,key=lambda x:x[0]);assert len(data)==160
        out,sm,sp,peaks,miss=collect(d,r,data)
        key=dict(seed=seed,point=pt,method=method)
        totals.append(dict(**key,**out));sp_all.append(sp.assign(**key));sample_all.append(sm.assign(**key))
        peak_all.append(peaks.assign(**key));fp_all.append(miss.assign(**key))
        save_npz(RUN/'cache/releases'/f'seed{seed}'/pt/f'{method}.npz',sample_id=d.ids,species=d.species,fold=d.folds,
                 pred=np.stack([x[1] for x in data]),candidate=[x[3] for x in data],raman_axis=d.axis)
    for name,arr in [('main',pd.DataFrame(totals)),('species',pd.concat(sp_all)),('specimens',pd.concat(sample_all)),('peaks',pd.concat(peak_all)),('unmatched',pd.concat(fp_all)),('choices',pd.DataFrame(used)),('calibration',pd.DataFrame(receipts))]:
        atomic_frame(tabs/f'{name}_s{seed}.csv',arr)
    print('released',seed,len(totals),flush=True)
    if seed==2026:
        a=pd.DataFrame(totals).query("point=='fp130'").set_index('method');sp=pd.concat(sp_all).query("point=='fp130'");events=pd.concat(peak_all).query("point=='fp130'")
        x,ref,base=a.loc['Transformer'],a.loc['challenger'],a.loc['S4_B10']
        g=lambda m:sp[sp.method==m].set_index('species').macro_f1
        def idx(m):return events[events.method==m].set_index(['sample_id','true_cm'])
        joint=idx('Transformer')[['hit','pred_cm']].join(idx('challenger')[['hit','pred_cm']],lsuffix='_T',rsuffix='_D')
        both=joint[joint.hit_T&joint.hit_D];t=both.index.get_level_values('true_cm').to_numpy()
        dappd=float((abs(both.pred_cm_T-t)-abs(both.pred_cm_D-t)).mean())
        df1=x.macro_f1-ref.macro_f1;dr=x.rmse-ref.rmse;dt=x.top1-ref.top1
        irreductions=int((g('challenger')<g('S4_B10')).sum()-(g('Transformer')<g('S4_B10')).sum())
        extras=[bool(x.tp-ref.tp>=2),irreductions>=2,bool(dappd<=-1),bool(x.actual_fp-ref.actual_fp<=-.05)]
        acceptable=x.actual_fp<=1.30 and dt>=-.015
        paths=dict(A=bool(acceptable and df1>=.005 and dr<=.001),B=bool(acceptable and df1>=-.002 and dr<=-.001),
              C=bool(acceptable and x.macro_f1-base.macro_f1>=.015 and x.top1>=.41 and x.rmse-base.rmse<=.001 and df1>=-.003 and dr<=.001 and sum(extras)>=2))
        lt=a.loc['S4-Lite10'];lite=bool(lt.macro_f1-base.macro_f1>=-.005 and lt.rmse-base.rmse<=.001 and lt.actual_fp<=1.30 and lt.top1-base.top1>=-.015)
        verdict=dict(routes=paths,promote_transformer=any(paths.values()),promote_lite=lite,challenger_delta_f1=df1,challenger_delta_rmse=dr,
                     top1_delta=dt,common_truth_peaks=len(both),common_appd_delta=dappd,reduced_degraded_species=irreductions,
                     four_quality_improvements=extras,reference='locked separately on each outer training fold')
        save_json(RUN/'configs/gate_2026.json',verdict);print(json.dumps(verdict),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2026);score_release(p.parse_args().seed)

"""Isolated batch-one inference timing. Network timing includes work on both CPU and GPU."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from .classic import MODELS,Roster,history_beta,inputs,load_pls,release_events,render
from .report import load_registered,write_table


def bench(call, rows, device, trace=None):
    samples=[]; rss0=psutil.Process().memory_info().rss; rss=rss0
    cuda=torch.device(device).type=='cuda';sync=torch.cuda.synchronize if cuda else lambda:None
    for i in range(30):call(rows[i%len(rows)])
    sync()
    if cuda:torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i in range(200):
            sync();start=time.perf_counter_ns();call(rows[i%len(rows)]);sync();samples.append((time.perf_counter_ns()-start)/1e6)
            rss=max(rss,psutil.Process().memory_info().rss)
    if trace is not None:trace.extend(samples)
    return dict(p50_ms=float(np.percentile(samples,50)),p95_ms=float(np.percentile(samples,95)),process_peak_rss_bytes=rss,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                start_rss_bytes=rss0,cpu=platform.processor() or platform.machine(),pytorch_cpu_threads=torch.get_num_threads(),
                device=torch.cuda.get_device_name() if cuda else 'CPU',batch=1,warmup=30,repeats=200)


def b_runtime(bundle,seed,fold,variant,device):
    from .efficiency import FrozenRaster,frozen_checkpoint
    kit=bundle/'dec07audit/work/s0-v32-20261202/SpectroGen_S0'
    if not (kit/'stage0_gpu.py').is_file(): kit=Path('work/s0-v32-20261202/SpectroGen_S0')
    path=bundle/'dec07audit/work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz'
    with np.load(path,allow_pickle=False) as a: data={k:a[k] for k in ('sample_id','ir','ir_mask','src_params_raw')}
    name='BG' if variant=='B_G' else variant
    model=FrozenRaster(kit.resolve(),frozen_checkpoint(bundle,name,seed,fold),name,device,seed)
    def predict(i):
        return model(data['ir'][i],data['ir_mask'][i],data['src_params_raw'][i],data['sample_id'][i])
    return predict,model.params


def classic_bench(run,arm,seed,fold,bundle,device):
    r=Roster(bundle);x,m=inputs(bundle,r);rows=np.flatnonzero(r.folds==fold)
    folder=run/'classic'/f'seed-{seed}'/arm/f'fold{fold}'
    if arm=='PLS2':
        if torch.device(device).type!='cpu':raise ValueError('PLS2 benchmark runs on CPU')
        model=load_pls(folder);params=0;coefficients=int(model.linear.size if hasattr(model,'linear') else model.fit_model.coef_.size)
    else:
        from .classic_neural import make_model,Predictor
        st=torch.load(folder/'model.pt',map_location=device,weights_only=True);net=make_model(arm).to(device)
        net.load_state_dict(st['state'],strict=True);model=Predictor(net,device);params=sum(p.numel() for p in net.parameters());coefficients=0
    source=run/'releases'/f'seed-{seed}'/arm/f'fold{fold}'/'fp130.npz';ids,z=load_registered(source,r,fold)
    cuts=dict(zip(ids,z['tau'])); beta=history_beta(fold)
    def head(i):return model.predict(x[i:i+1],m[i:i+1])
    def end(i):return render(release_events(head(i),beta),cuts[i])[0]
    result=[dict(mode=label,**bench(call,rows,device)) for call,label in [(end,'end_to_end'),(head,'network_or_regression_only')]]
    return [dict(**v,trainable_parameters=params,frozen_parameters=0,loaded_parameters=params,nonneural_coefficients=coefficients+len(beta),training_library_bytes=0) for v in result]


def action_bench(run,arm,seed,fold,bundle,device):
    from specbridge_v2.data import Cohort,distance
    from .asset import Assets
    from .calibration import contexts
    from .training import Predictor
    r=Roster(bundle); train=np.flatnonzero(r.folds!=fold); rows=np.flatnonzero(r.folds==fold)
    archive=run/'baseline_paths.json';data=Cohort(bundle,seed,str(archive) if archive.is_file() else None)
    foundation='S4_B10' if '_S4_B10_' in arm else 'S0p_B10';reserve=2 if arm.endswith('reserve2') else 1
    fi=Assets(data,train,foundation,seed,cache_dir=run/'asset_cache');dst=run/'training'/f'seed-{seed}'/arm/f'fold{fold}'
    release=run/'releases'/f'seed-{seed}'/arm/f'fold{fold}';steps=json.loads((release/'complete.json').read_text())['steps']
    model=Predictor(dst/'outer'/f'step{steps}.pt',device)
    ids,z=load_registered(release/'fp130.npz',r,fold); p={i:(z['g'][j],z['c_base'][j],z['w_mse'][j],z['tau'][j]) for j,i in enumerate(ids)}
    cached={i:fi.base_input(i,data.b[i]) for i in rows}
    items={i:f.build(*p[i][:2],reserve=reserve) for i,f in cached.items()}
    def head(i):return model([items[i]])
    def from_item(i,item):
        ctx=contexts([item],model([item]),p[i][2])[0];return item.render(ctx.choose(p[i][3]))
    def from_base(i):return from_item(i,cached[i].build(*p[i][:2],reserve=reserve))
    count=sum(v.numel() for v in model.net.parameters());library=sum(getattr(data,k)[train].nbytes for k in ['ir','ir_mask','raman','mask'])
    results=[]
    for label,call in [('action_head',head),('cached_foundation',from_base)]:
        results.append(dict(mode=label,**bench(call,rows,device),trainable_parameters=count,frozen_parameters=0,loaded_parameters=count,training_library_bytes=library))
    try: base,n_b=b_runtime(bundle,seed,fold,'B',device)
    except FileNotFoundError as e:
        results.append(dict(mode='end_to_end',status='frozen_B_weights_unavailable',reason=str(e)));return results
    def end(i):
        b=base(i);data.distance[i]=distance(data.ir[i],data.ir_mask[i],data.ir,data.ir_mask)
        return from_item(i,fi.base_input(i,b).build(*p[i][:2],reserve=reserve))
    first=ids[0]
    if not np.allclose(base(first),data.b[first],rtol=1e-5,atol=1e-5):raise ValueError('Online B output differs from matched frozen release')
    if not np.allclose(end(first),z['pred'][0],rtol=2e-5,atol=2e-5):raise ValueError('Online end-to-end spectrum does not replay')
    results.append(dict(mode='end_to_end',**bench(end,rows,device),trainable_parameters=count,frozen_parameters=n_b,loaded_parameters=n_b+count,training_library_bytes=library))
    return results


def donor_bench(run,arm,seed,fold,bundle,device):
    from specbridge_v2.data import Cohort,amplitude,distance
    from specbridge_v2.training import learn_ranker
    from specbridgex.anchors import species_mean
    from .asset import FastDonors,training_background
    from .simple_worker import SimpleFoundation
    r=Roster(bundle);train=np.flatnonzero(r.folds!=fold);indices=np.flatnonzero(r.folds==fold)
    data=Cohort(bundle,seed,str(run/'baseline_paths.json') if (run/'baseline_paths.json').is_file() else None)
    archived=arm.startswith('archive_');short=arm[len('archive_'):] if archived else arm;method=short.split('_')[0]
    archive=Path(os.environ.get('PHYSPEC_ARCHIVE','temp/SpecBridge-V2-next/sbv2-next-20261209')); gain={};cutoff={};weights={}
    control=short[len(method)+1:]; source=archive/f'reports/seed-{seed}/controls'/method
    if archived:
        params=pd.read_csv(source/'thresholds.csv');params=params[(params.control==control)&(params.point=='fp130')&(params.fold==fold)]
        for h in (0,1):
            row=params[params.score_half==h].iloc[0];gain[h]=row.parameter;weights[h]=[row.w_b,row.w_donor,row.w_mean];cutoff[h]=row.parameter
        idx,exp=load_registered(source/control/'fp130/published.npz',r)
    else:
        src=run/'releases'/f'seed-{seed}'/arm/f'fold{fold}'/'fp130.npz';idx,exp=load_registered(src,r,fold)
    pretrained={int(v):j for j,v in enumerate(idx)}
    is_static=archived and control in ('M3','equal','pure_donor');use_b=control=='B10' or (archived and control in ('M3','equal'))
    if use_b:
        if torch.device(device).type!='cuda':raise ValueError('B mixture requires an online GPU B pass')
        bp,nb=b_runtime(bundle,seed,fold,'B',device)
    else:bp=None;nb=0;device='cpu'
    bank=FastDonors(data,train,method,learn_ranker(data,train) if method=='S4' else None);scale=bank.fit_scale()
    low=training_background(data,train); lp={}
    for h in (0,1):
        adapt=indices[data.halves[indices]!=h];areas=data.b[adapt].astype(float).sum(1)
        target=np.mean([areas[data.species[adapt]==sp].mean() for sp in np.unique(data.species[adapt])]);lp[h]=low*target/low.sum()
    beta=history_beta(fold) if is_static else None;mean=species_mean(data,train) if is_static else None
    def end(i):
        data.distance[i]=distance(data.ir[i],data.ir_mask[i],data.ir,data.ir_mask)
        j,fs,fill,_=bank.lookup(i);d=np.where(data.mask[j],data.raman[j],fill).astype(float);a=float(amplitude(scale,fs));h=data.halves[i];pos=pretrained[i]
        b=bp(i) if bp else None
        if is_static:
            if control=='M3':v=np.stack((b,d,mean),-1)@weights[h]
            elif control=='equal':v=(b+d)/2
            else:v=d
            return render(release_events(v[None,:],beta),cutoff[h])[0]
        if archived:
            return SimpleFoundation(i,d*a,b if control=='B10' else None).base(gain[h],1.)
        bg=b if control=='B10' else lp[h] if control=='LP10' else None
        return SimpleFoundation(i,d*a,bg).base(exp['g'][pos],exp['c_base'][pos])
    first=indices[0]
    np.testing.assert_allclose(end(first),exp['pred'][pretrained[first]],atol=2e-5,rtol=2e-5,err_msg='Benchmark must reproduce its archived control')
    coefficients=sum(np.asarray(v).size for v in scale.values())
    if bank.ranker is not None:coefficients+=sum(np.asarray(v).size for v in bank.ranker.values())
    return [dict(mode='end_to_end',**bench(end,indices,device),trainable_parameters=0,frozen_parameters=nb,loaded_parameters=nb,
                 nonneural_coefficients=coefficients+(4 if is_static else 0),training_library_bytes=sum(getattr(data,k)[train].nbytes for k in ('ir','ir_mask','raman','mask')))]


def old_s4_bench(run,seed,fold,bundle,device):
    from specbridge_v2.data import Cohort,distance
    from specbridge_v2.train import Predictor
    from specbridge_v2.release import Composer,adjust
    archive=Path(os.environ.get('PHYSPEC_ARCHIVE','temp/SpecBridge-V2-next/sbv2-next-20261209'));root=archive/f'reports/seed-{seed}/S4'
    d=Cohort(bundle,seed,str(run/'baseline_paths.json') if (run/'baseline_paths.json').is_file() else None);r=Roster(bundle)
    options=[archive/f'provenance/outer_weights/seed-{seed}/S4/fold{fold}/model.pt',
             archive/f'main/seed-{seed}/S4/fold{fold}/model.pt',archive/f'main/seed-{seed}/S4/fold{fold}/outer/model.pt']
    ck=next((p for p in options if p.is_file()),None)
    if ck is None:raise FileNotFoundError(f'No frozen legacy S4 fold checkpoint at {options}')
    state=torch.load(ck,map_location='cpu',weights_only=False);net=Predictor(d,state,device)
    thresholds=json.loads((root/f'fold{fold}/frozen.json').read_text(encoding='utf-8')); bp,nb=b_runtime(bundle,seed,fold,'B',device)
    idx,exp=load_registered(root/'fp130/correct/published.npz',r);lookup={int(v):j for j,v in enumerate(idx)}
    biases={v['score_half']:v['light_refit_bias'] for v in thresholds['light_fits']}
    def end(i):
        ids=np.asarray([i]);d.distance[i]=distance(d.ir[i],d.ir_mask[i],d.ir,d.ir_mask);h=int(d.halves[i]);row=thresholds['decisions'][str(h)]['fp130']
        with torch.inference_mode():out=net.predict(ids,fusion=.05,b_values=bp(i)[None,:])
        fields={k:v.detach().cpu().numpy() for k,v in out.items()};fields['sample_id']=d.ids[ids]
        return Composer(adjust(fields,biases[h])).render(*[np.inf if row[k]=='ALL_OFF' else row[k] for k in ['td','tb']],utility_floor=row.get('utility_floor',0.))[0]
    rows=np.flatnonzero(d.folds==fold);np.testing.assert_allclose(end(rows[0]),exp['pred'][lookup[rows[0]]],rtol=2e-5,atol=2e-5)
    net_params=sum(p.numel() for p in net.model.parameters())
    return [dict(mode='end_to_end',**bench(end,rows,device),trainable_parameters=net_params,frozen_parameters=nb,loaded_parameters=nb+net_params)]


def benchmark(run,arm,bundle,device,seed=2026,fold=0):
    if arm in MODELS: rows=classic_bench(run,arm,seed,fold,bundle,device)
    elif arm in ('B','B_G','B200plus50'):
        runtime,n=b_runtime(bundle,seed,fold,arm,device);r=Roster(bundle);indices=np.flatnonzero(r.folds==fold)
        rows=[dict(mode='end_to_end',**bench(runtime,indices,device),trainable_parameters=0,frozen_parameters=n,loaded_parameters=n,training_library_bytes=0)]
    elif arm=='archive_S4_legacy':rows=old_s4_bench(run,seed,fold,bundle,device)
    elif arm.startswith(('S0','S4','archive_S')):rows=donor_bench(run,arm,seed,fold,bundle,device)
    else:rows=action_bench(run,arm,seed,fold,bundle,device)
    table=pd.DataFrame(rows).assign(arm=arm,seed=seed,fold=fold,dtype='float64_regression_fp32_release' if arm=='PLS2' else 'fp32',blas_threads=1)
    dest=run/'efficiency'/f'seed-{seed}'/arm/f'fold{fold}.csv';write_table(dest,table)
    with FileLock(str(run/'.efficiency.lock'),timeout=120):
        write_table(run/'efficiency.csv',pd.concat([pd.read_csv(p) for p in sorted((run/'efficiency').glob('seed-*/*/fold*.csv'))]))
    return table


def suite(run,bundle,device,seed=2026,fold=0):
    from .simple_worker import ARMS
    neural=[p.name for p in (run/'training'/f'seed-{seed}').glob('*') if (p/f'fold{fold}/outer').is_dir()]
    archives=['archive_'+d+'_'+a for d in ['S0','S0p','S4'] for a in ['amplitude','pure_donor','equal','M3','B10']]
    cpu_methods={'PLS2','S0','S0p','S0p_LP10','S4_LP10'}|{a for a in archives if a.endswith(('_amplitude','_pure_donor'))}
    selected=sorted(cpu_methods) if torch.device(device).type=='cpu' else sorted((set(neural)|set(ARMS)|set(MODELS)|set(archives)|{'B','B_G','B200plus50','archive_S4_legacy'})-cpu_methods)
    rows=[]
    for arm in selected:
        try: benchmark(run,arm,bundle,device,seed,fold);status='timed';reason=''
        except FileNotFoundError as exc:status='missing_runtime_asset';reason=str(exc)
        rows.append(dict(arm=arm,device=device,status=status,reason=reason))
        write_table(run/'efficiency'/f'suite_{torch.device(device).type}.csv',rows);print(arm,status,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--arm',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=2026);p.add_argument('--fold',type=int,default=0)
    a=p.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if a.arm=='suite':suite(a.run,a.bundle,a.device,a.seed,a.fold)
        else:print(benchmark(a.run,a.arm,a.bundle,a.device,a.seed,a.fold).to_string(index=False))

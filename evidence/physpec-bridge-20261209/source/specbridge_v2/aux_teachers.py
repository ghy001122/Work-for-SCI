"""Matched continuing updates on the same M2, with isolated theoretical shift gradients."""
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from specbridgex.shared import make_transfer
from specbridgex.a_data import species_batch
from specbridgex import b_crd
from specbridgex.b_measured import normalize_visible
from specbridgex.physics import save_npz,save_torch
from . import training, release
from .scoring import Roster,summarize
from .train import crossfit_inputs,load_predictor


def target(case,info,method,repeat,seed):
    vals,vecs=np.linalg.eigh(info)
    basis=vecs[:,vals>=1]
    true=case.mode_jacobian@basis
    result=true.copy()
    if repeat:
        rng=np.random.default_rng(np.random.SeedSequence([seed,repeat,int(case.source_record),int(method=='schur'),931]))
        for k in range(result.shape[1]):
            v=true[:,k]
            v1=v[rng.permutation(len(v))]*rng.choice([-1,1],len(v))
            result[:,k]=-v if np.array_equal(v1,v) else v1
    diff=float(np.max(np.abs(np.linalg.norm(result,axis=0)-np.linalg.norm(true,axis=0)),initial=0))
    if diff>1e-6:
        raise AssertionError('Control lost a projected direction norm')
    return basis,result,dict(material=case.identity,rank=basis.shape[1],direction_norm_error=diff,
                             parent=method,repeat=repeat,target_change=float(np.linalg.norm(result-true)))


def endpoint(model,case,device,draw,stress):
    rng=np.random.default_rng(draw+int(case.source_record))
    x=case.endpoints.astype(np.float64).copy()
    if stress>0:
        x+=rng.normal(0,b_crd.NOISE,x.shape)
        shared=rng.normal(size=(len(x),1,case.nuisance.shape[1]))
        independent=rng.normal(size=(*x.shape[:2],case.nuisance.shape[1]))
        x+=stress*((shared+independent)/np.sqrt(2))@case.nuisance.T
    x=x.reshape(-1,len(case.reference));mask=np.broadcast_to(b_crd.HISTORICAL,x.shape).copy()
    q=torch.tensor(normalize_visible(x,mask),device=device)
    ref=torch.tensor(normalize_visible(np.broadcast_to(case.reference,x.shape),mask),device=device)
    m=torch.tensor(mask,device=device); c=torch.tensor(case.centers,dtype=torch.float32,device=device).expand(len(q),-1)
    valid=torch.ones_like(c,dtype=torch.bool)
    qt=model.encoder(q,m);dt=model.encoder(ref,m)
    # No measured donor peak graph, B draft, event probabilities or retrieval enters theory.
    feat=model.shift_head.peak_features(qt,dt,c,valid)
    _,shift=model.shift_head(feat,valid,mode='conditional')
    shift=shift.reshape(-1,2,len(case.centers))
    return shift,(shift[:,1]-shift[:,0]).T/(2*b_crd.DELTA)


def strict_transfer(model,q):
    t=make_transfer().to(q['x'].device)
    source={k:v for k,v in model.state_dict().items() if k.startswith(('encoder.','shift_head.'))}
    t.load_state_dict(source,strict=True)
    if not torch.equal(t['encoder'].axis,torch.arange(374.,4002.,2.,device=q['x'].device)) or not torch.equal(
            t['shift_head'].offsets,torch.arange(-8.,9.,2.,device=q['x'].device)):
        raise ValueError('Shift axes or units changed')
    with torch.no_grad():
        c=q['m']&q['dm']
        x=t['encoder'](q['x'],q['m'],derivative_observed=c);d=t['encoder'](q['dx'],q['dm'],derivative_observed=c)
        pair=t['shift_head'].peak_features(x,d,q['centres'],q['valid'])
        feat=pair+model.peak_graph(torch.cat((pair,q['features']),dim=-1))
        _,checked=t['shift_head'](feat,q['valid'],mode='conditional')
        actual=model(q,enable_birth=False)['shift_cm']
        delta=float((checked-actual).abs().max())
        if delta>1e-5: raise ValueError(f'Strict transfer kernel centroid discrepancy {delta}')
    return delta


def projected_update(measured,theoretical,model):
    params=tuple(p for p in model.parameters() if p.requires_grad)
    g=torch.autograd.grad(measured,params,allow_unused=True)
    h=torch.autograd.grad(theoretical,params,allow_unused=True)
    active=[i for i in range(len(params)) if h[i] is not None]
    cross=sum((g[i].double()*h[i].double()).sum() for i in active if g[i] is not None)
    norm=sum(g[i].double().square().sum() for i in active if g[i] is not None)
    projection=float(cross/norm) if norm>0 and cross<0 else 0.
    for p,gm,gt in zip(params,g,h):
        if gt is None:
            p.grad=gm
        elif gm is None:
            p.grad=gt
        else:
            p.grad=(1-projection)*gm+gt
    return projection


def component_output(model,q,override=None):
    hook=None
    if override is not None:
        hook=model.shift_head.register_forward_hook(lambda module,inputs,output:override)
    try:
        return model(q,enable_birth=False)
    finally:
        if hook is not None:hook.remove()


def transported_components(q,kernel,gain):
    """Replace just the nine-bin mass distribution, holding the stored gains bitwise fixed."""
    parts=q['parts']
    moved=torch.zeros_like(parts)
    for k in range(9):
        dest=q['shift'][:,k,None].long().expand_as(parts)
        moved.scatter_add_(2,dest,parts*kernel[:,:,k,None])
    return moved*gain[:,:,None]


def calibrate(parts,roster,point,adapt,score):
    ad=release.subset(parts,adapt)
    cf,_=release.crossfit(ad,roster)
    opts,_=release.select(cf,roster,False)
    policy=opts[point]
    off=(0.,0.) if point=='raw050' else release.offsets(ad,roster)
    sc=release.adjust(release.subset(parts,score),off)
    pred,detail=release.Composer(sc).render(policy['td'],policy['tb'],details=True)
    return pred,detail,dict(td=float(policy['td']),calibration_bias=float(off[0]),strategy=policy['strategy'],
                            adapt_feasible=policy['feasible'])


def teacher_smoke(a):
    """Exercise the measured and continuous paths on actual weights and real cases. No update."""
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    if a.m2 is None or a.fold is None:
        raise ValueError('Teacher smoke requires --m2 and --fold')
    p=load_predictor(a.bundle,a.m2,'cpu')
    data=p.data
    if (p.state['seed'],p.state['fold'])!=(a.seed,a.fold):
        raise ValueError('Teacher smoke opened a different seed or fold')
    rows=np.array(p.state['fit_rows'])
    all_raw=crossfit_inputs(data,rows,p.state['donor_method'],a.seed+23)
    ix=next(species_batch(data,rows,a.seed+a.fold,count=8))
    lut={v:k for k,v in enumerate(rows)}
    raw={k:v[[lut[i] for i in ix]] for k,v in all_raw.items()}
    base=raw['residue']+raw['fill']+raw['parts'].sum(1)
    q=training.as_tensors(raw,'cpu')
    t=training.as_tensors(training.targets(data,ix,raw,base,None),'cpu')
    t.update(y=torch.as_tensor(data.raman[ix]),mask=torch.as_tensor(data.mask[ix]),codes=torch.as_tensor(data.codes[ix]))
    model=p.model
    strict_delta=strict_transfer(model,q)
    with (a.out/'aux'/f'seed-{a.seed}'/'theory/teacher_cases.pkl').open('rb') as f:
        fit,held,info=pickle.load(f)
    if not fit:raise FileNotFoundError('No admitted CRD fit case')
    c=fit[0]
    audits=[]
    for method in ('raw','schur'):
        matched=[target(c,info[c.identity][method],method,r,a.seed) for r in range(4)]
        basis,true,_=matched[0]
        _,deriv=endpoint(model,c,'cpu',a.seed,1.)
        expected=torch.tensor(true,dtype=deriv.dtype)
        projected=deriv@torch.tensor(basis,dtype=deriv.dtype)
        theoretical=((projected-expected)/expected.square().mean().sqrt().clamp_min(1)).square().mean() if expected.numel() else deriv.sum()*0
        measured=training.loss(model,model(q,enable_birth=False),q,t,dict(event=.1,guard=.02))[0]
        value=projected_update(measured,.025*theoretical,model)
        grad=torch.linalg.vector_norm(torch.stack([v.grad.norm() for v in model.parameters() if v.grad is not None]))
        if not grad.isfinite() or grad<=0:raise ValueError('Nonfinite or zero joint gradient')
        audits.append(dict(parent=method,rank=basis.shape[1],case=c.identity,gradient=float(grad),projection=value,
                           direction_norm_errors=[v[2]['direction_norm_error'] for v in matched]))
    with torch.no_grad():
        captured=[]
        hook=model.shift_head.register_forward_hook(lambda mod,args,out:captured.append(out))
        try: orig=component_output(model,q)
        finally: hook.remove()
        weights,shift=captured[0]
        native_delta=float((transported_components(q,weights,orig['gain'])-orig['donor_parts']).abs().max())
        if native_delta>1e-6:raise ValueError('Frozen-gain recomposition changed the native measured components')
        kernel=torch.zeros_like(weights);kernel[:,:,5]=1
        changed=component_output(model,q,(kernel,torch.full_like(shift,2.)))
        fixed=max(float((orig[k]-changed[k]).abs().max()) for k in ('gain','donor_prob','base','amplitude'))
        effect=float((orig['donor_parts']-changed['donor_parts']).abs().max())
        if fixed!=0. or effect<=0:raise ValueError('Failed controlled kernel-only intervention')
    return dict(parent=str(a.m2),seed=a.seed,fold=a.fold,sample_ids=data.ids[ix].tolist(),crd_fit=len(fit),crd_hold=len(held),
                gradient_checks=audits,strict_centroid_max_difference=strict_delta,kernel_only_fixed_max_difference=fixed,
                kernel_only_component_max_difference=effect,original_kernel_recomposition_max_difference=native_delta,
                optimizer_updates=0,device='cpu')


def teachers(a):
    if not torch.cuda.is_available():
        raise RuntimeError('M2 teacher cells are scheduled on the V100 after S4')
    from .train import join_parts
    method=a.arm.split('-')[0]; repeat=int(a.arm[-1]) if '-pseudo' in a.arm else 0
    if method not in ('none','raw','schur') or repeat not in (0,1,2,3):
        raise ValueError(a.arm)
    lookup=a.out/'aux'/f'seed-{a.seed}'/'theory/teacher_cases.pkl'
    with lookup.open('rb') as f:
        train,held,info=pickle.load(f)
    if not train and method!='none':
        raise FileNotFoundError(f'No admitted CRD training case in {lookup}')
    if a.m2 is None:
        raise ValueError('The fold-matched M2 path is required')
    p=load_predictor(a.bundle,a.m2,'cuda')
    rows=np.asarray(p.state['fit_rows'])
    if (p.state['fold'],p.state['seed'])!=(a.fold,a.seed) or set(rows)!=set(np.flatnonzero(p.data.folds!=a.fold)):
        raise ValueError('Wrong M2 parent or outer fit')
    model=p.model;data=p.data; device=torch.device('cuda')
    raw=crossfit_inputs(data,rows,p.state['donor_method'],a.seed+23)
    base=raw['residue']+raw['fill']+raw['parts'].sum(1)
    supervision=training.targets(data,rows,raw,base,None)
    q=training.as_tensors(raw,device); t=training.as_tensors(supervision,device)
    t.update(y=torch.as_tensor(data.raman[rows],device=device),mask=torch.as_tensor(data.mask[rows],device=device),
             codes=torch.as_tensor(data.codes[rows],device=device))
    strict_delta=strict_transfer(model,{k:v[:2] for k,v in q.items()})
    projected=[target(c,info[c.identity][method],method,repeat,a.seed) for c in train] if method!='none' else []
    pd.DataFrame([x[2] for x in projected],columns=['material','rank','direction_norm_error','parent','repeat','target_change']).to_csv(
        a.dest/'teacher_targets.csv',index=False)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
    model.train()
    batches=species_batch(data,rows,a.seed+a.fold,count=8); remap={j:k for k,j in enumerate(rows)}
    order=np.resize(np.arange(len(train)),100) if train else np.array([],int)
    np.random.default_rng(a.seed+307*a.fold).shuffle(order)
    logs=[]; progress=a.dest/'resume.pt'; completed=0
    if progress.is_file():
        state=torch.load(progress,map_location=device,weights_only=False)
        if state['parent']!=str(a.m2) or state['arm']!=a.arm:
            raise ValueError('Wrong teacher resume data')
        model.load_state_dict(state['model']); opt.load_state_dict(state['opt'])
        completed=state['step'];logs=state['log']
    for step in range(1,401):
        idx=[remap[i] for i in next(batches)]
        if step<=completed:continue
        qb={k:v[idx] for k,v in q.items()};tb={k:v[idx] for k,v in t.items()}
        pred=model(qb,enable_birth=False)
        measured=training.loss(model,pred,qb,tb,dict(event=.1,guard=.02))[0]
        opt.zero_grad(set_to_none=True)
        projection=0.; theory_loss=None
        if step%4==0 and method!='none':
            position=order[step//4-1];case=train[position]; basis,ref,_=projected[position]
            _,der=endpoint(model,case,device,a.seed,1.)
            response=der@torch.tensor(basis,device=device,dtype=der.dtype)
            expected=torch.tensor(ref,device=device,dtype=der.dtype)
            theory_loss=((response-expected)/expected.square().mean().sqrt().clamp_min(1)).square().mean() if expected.numel() else der.sum()*0.
            projection=projected_update(measured,.025*theory_loss,model)
        else: measured.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
        opt.step()
        logs.append(dict(step=step,measured_loss=float(measured.detach()),theory_loss=float(theory_loss.detach()) if theory_loss is not None else None,
                         projection=projection,gradient_norm=grad))
        if step%100==0:
            save_torch(progress,dict(parent=str(a.m2),arm=a.arm,step=step,model=model.state_dict(),opt=opt.state_dict(),log=logs))
    pd.DataFrame(logs).to_csv(a.dest/'training.csv',index=False)
    model.eval();theory_rows=[]
    with torch.inference_mode():
        for c in held:
            for stress in (0.,.5,1.,2.):
                shifts,der=endpoint(model,c,device,a.seed+5001,stress)
                residual=shifts.cpu().numpy()-(c.endpoint_centers-c.centers)
                theory_rows.append(dict(material=c.identity,group=c.family,stress=stress,arm=a.arm,fold=a.fold,
                                        mode_shift_mae=float(np.abs(residual).mean()),
                                        derivative_mae=np.abs(der.cpu().numpy()-c.mode_jacobian).mean()))
    pd.DataFrame(theory_rows,columns=['material','group','stress','arm','fold','mode_shift_mae','derivative_mae']).to_csv(
        a.dest/'teacher_theory.csv',index=False)
    test=np.flatnonzero(data.folds==a.fold)
    roster=Roster(a.bundle)
    # Every candidate has its own full-budget donor calibration from the eligible half.
    # The controlled replay uses masks and concentrations frozen from the matched none cell.
    reference=None
    if method!='none':
        none_state=a.dest.parents[1]/'none'/f'fold{a.fold}'/'resume.pt'
        ns=torch.load(none_state,map_location=device,weights_only=False)
        if ns['parent']!=str(a.m2) or ns['step']!=400:
            raise ValueError('None comparison is not the matched 400-step M2')
        reference=release.block(none_state.parent/'reference_components.npz')
        if not np.array_equal(reference['sample_id'],data.ids[test]):
            raise ValueError('None-control components have different sample identities')
    full=[];transported=[];native_delta=0.
    keys=('base','donor_parts','donor_prob','donor_cm','donor_valid','birth_parts','birth_prob','birth_cm','birth_valid','gain',
          'amplitude','donor_id_index')
    with torch.inference_mode():
        first=0
        for ix in np.array_split(test,5):
            qq=training.as_tensors(p.prepare(ix),device)
            cache=[]
            handle=model.shift_head.register_forward_hook(lambda mod,args,output:cache.append(output))
            try:out=component_output(model,qq)
            finally:handle.remove()
            native_delta=max(native_delta,float((transported_components(qq,cache[0][0],out['gain'])-out['donor_parts']).abs().max()))
            if native_delta>1e-6:raise ValueError('Original M2 component could not be replayed with its shift kernel')
            part={k:out[k].cpu().numpy() for k in keys}
            part.update(sample_id=data.ids[ix],species=data.species[ix]);full.append(part)
            if reference is not None:
                sl=slice(first,first+len(ix))
                if not np.array_equal(reference['amplitude'][sl],part['amplitude']) or not np.array_equal(
                        reference['donor_id_index'][sl],part['donor_id_index']):
                    raise ValueError('Matched teacher changed fixed donor identity or global amplitude')
                gain=torch.as_tensor(reference['gain'][sl],device=device)
                transported.append(transported_components(qq,cache[0][0],gain).cpu().numpy())
            first+=len(ix)
    full=join_parts(full)
    if reference is None:
        reference=full
        save_npz(a.dest/'reference_components.npz',**full)
    swapped=dict(reference,donor_parts=np.concatenate(transported)) if transported else reference
    audit=[];summary=[]
    for point in ('fp130','fp100','raw050'):
        results={k:np.empty((len(test),625),dtype=float) for k in ('none','full','kernel_only')}
        for half in (0,1):
            adapt=data.halves[test]!=half; sc=~adapt
            y,_,cp=calibrate(full,roster,point,adapt,sc)
            base,kept,ncp=calibrate(reference,roster,point,adapt,sc)
            ctrl=release.subset(swapped,sc)
            moved=ctrl['base'].astype(float,copy=True)
            for i,d in enumerate(kept):
                if d['donor_indices']:
                    moved[i]+=ctrl['donor_parts'][i,d['donor_indices']].sum(0)
            results['none'][sc]=base;results['full'][sc]=y;results['kernel_only'][sc]=moved
            audit.append(dict(point=point,score_half=half,**cp,none_td=ncp['td']))
        save_npz(a.dest/(point+'.npz'),sample_id=data.ids[test],species=data.species[test],**results)
        base_sample,base_events,base_fp=roster.measure(test,results['none'],ledger=True)
        for key in ('full','kernel_only'):
            sample,events,fp=roster.measure(test,results[key],ledger=True)
            _,met=summarize(sample);_,old=summarize(base_sample)
            join=base_events.merge(events,on=['sample_id','species','fold','true_cm','hard341'],suffixes=('_none','_arm'),validate='one_to_one')
            both=join.hit_none & join.hit_arm
            idxmap={sid:i for i,sid in enumerate(data.ids[test])}
            cosines={'none':[],'arm':[]}
            for e in join[both].itertuples():
                i=idxmap[e.sample_id]; near=(np.abs(data.axis-e.true_cm)<=8)&data.mask[test[i]]
                truth=data.raman[test[i],near]
                for label,arr in [('none',results['none']),('arm',results[key])]:
                    pwin=arr[i,near];norm=np.linalg.norm(pwin)*np.linalg.norm(truth)
                    if norm:cosines[label].append(float(pwin@truth/norm))
            result=dict(arm=a.arm,readout=key,fold=a.fold,point=point,**met,common=int(both.sum()),new=int((~join.hit_none&join.hit_arm).sum()),
                        lost=int((join.hit_none&~join.hit_arm).sum()),missed=int((~join.hit_arm).sum()),
                        reference_peaks=len(join),fp_count=int(sample.fp.sum()),delta_actual_fp=met['actual_fp']-old['actual_fp'])
            for label in ('none','arm'):
                errors=(join['pred_cm_'+label]-join.true_cm).abs()
                result['common_mae_'+label]=errors[both].mean()
                result['capped_distance_'+label]=errors.fillna(8.).clip(upper=8.).mean()
                result['common_cosine_'+label]=np.mean(cosines[label]) if cosines[label] else np.nan
            summary.append(result)
            join.to_csv(a.dest/(point+'_'+key+'_events.csv'),index=False)
    pd.DataFrame(audit).to_csv(a.dest/'thresholds.csv',index=False)
    pd.DataFrame(summary).to_csv(a.dest/'teacher_measured.csv',index=False)
    return dict(parent=str(a.m2),source='same M2 checkpoint',updates=400,distinct_theoretical_updates=sum(l['theory_loss'] is not None for l in logs),
                initial_optimizer='fresh AdamW shared across all nine',strict_kernel_delta=strict_delta,
                original_kernel_recomposition_max_difference=native_delta)

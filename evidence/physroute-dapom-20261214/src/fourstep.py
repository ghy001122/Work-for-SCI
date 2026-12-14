"""§8.2 controlled replay of one locked neural policy.

prepare() sees prediction-only arrays. The CLI requires all eight sealed shards
before opening the old evaluation interface. No training, re-ranking or tuning.
SAM uses radians on unit-normalized masked signals; SAM/pi is also retained.
"""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AXIS = np.arange(180, 1430, 2)
COND = ('clean','mask10','mask25','snr20','snr10')
ZERO = np.array([0,1,1,1,4,4,4])
ORIG = np.array([0,1,4])
NAMES = ('zero-only','chosen-expert-zero','scale-shadow','released')
SHORTHAND = ('zero_only','chosen','shadow','released')
THRESHOLDS = (.06,.08,.10,.12,.15)
EPS = 1e-12


def prepare(z, a, menu, zero_only_idx, preferred_idx, released_idx, released_y):
    """Four arms share predictions, thresholds and expert identities. No truth."""
    assert menu in ('A3','H7','G7')
    b = 'H' if menu == 'H7' else 'G'
    n = len(z['i'])
    ix = np.arange(n)
    first, best, slot = [np.asarray(k, int) for k in (zero_only_idx, preferred_idx, released_idx)]
    y4 = np.asarray(released_y)
    assert y4.shape == (n,625)
    assert np.isin(first, ORIG).all()
    assert all(k.shape == (n,) and np.isin(k, np.arange(7)).all() for k in (first,best,slot))
    legal = a[b+'_legal']
    assert all(legal[ix,k].all() for k in (first, best, slot, ZERO[slot]))
    y1 = a[b+'_y'][ix, first]
    y2 = a[b+'_y'][ix, ZERO[slot]]
    assert np.array_equal(y4, a[b+'_y'][ix,slot])
    if menu == 'A3':
        assert np.array_equal(first,slot) and np.array_equal(best,slot)
    norm2 = (y2.astype(float)**2).sum(1)
    cross = (y2.astype(float)*y4).sum(1)
    scale = np.divide(cross,norm2,out=np.zeros(n),where=norm2>0)
    assert ((scale >= 0) & np.isfinite(scale)).all()
    shadow = scale[:,None]*y2
    branch = a[b+'_type'][ix,slot]
    rho = a[b+'_rho'][ix,slot]
    same = branch == 0
    assert np.array_equal(shadow[same],y2[same]) and np.array_equal(y2[same], y4[same])
    rel = (a[b+'_type'] == 2) & legal
    raw_rel = (a['H_type'] == 2) & a['H_legal']
    if menu != 'H7':
        assert not rel.any()
    rec = dict(i=z['i'], c=z['c'], menu=np.repeat(menu,n), first=first, best=best,
               slot=slot, type=branch, best_type=a[b+'_type'][ix,best],
               background=a['background'], y1=y1, y2=y2, y3=shadow, y4=y4,
               orig=z['ys'], orig_legal=legal[:, ORIG],
               scale=scale, zero_norm=norm2==0, rho=rho,
               available=rel.any(1), opportunity=(rel & ~a[b+'_any']).any(1),
               released_beyond=~a[b+'_any'][ix,slot],
               released_beyond_own=~a[b+'_own'][ix,slot],
               raw_available=raw_rel.any(1),
               raw_opportunity=(raw_rel & ~a['H_any']).any(1),
               pre_relative=a['relative'].sum(1))
    return {'fs_'+k:np.asarray(v) for k,v in rec.items()}


def _read_sealed(root):
    if not json.loads((root/'configs/SEALS.json').read_text(encoding='utf-8-sig')):
        raise RuntimeError('Formal scoring closed: no seal receipt')
    paths = {(f,p):root/'sealed'/f'f{f}_p{p}.npz' for f in range(4) for p in (130,100)}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Formal scoring closed; missing: '+str(missing))
    data = {}
    for p in (130,100):
        shards = []
        for f in range(4):
            with np.load(paths[f,p],allow_pickle=False) as z:
                part = {k:z[k] for k in z.files if k.startswith('fs_')}
                n = len(part['fs_i'])
                assert n and all(len(v)==n for v in part.values())
                for key,field in (('i','fs_i'),('c','fs_c'),('Graph_slot','fs_slot'),('Graph_y','fs_y4')):
                    assert np.array_equal(z[key],part[field]),(f,p,key)
                assert (part['fs_menu']==z['effective_menu']).all()
                part['fs_fold'] = np.full(n,f)
            shards.append(part)
        assert all(set(z)==set(shards[0]) for z in shards)
        merged = {k:np.concatenate([z[k] for z in shards]) for k in shards[0]}
        assert np.array_equal(np.sort(merged['fs_c']*160+merged['fs_i']), np.arange(800))
        data[f'fp{p}'] = merged
    return data


def _scan(tr,y,h,segment_indices):
    """Frozen assignment and separation. Change prediction threshold only."""
    from scipy.optimize import linear_sum_assignment
    hits, miss, prominence = {}, [], {}
    for l,r,ref in tr.sections:
        indices, props = segment_indices(y[l:r].astype(float), h)
        pred = indices+l
        used = np.zeros(len(pred),bool)
        if len(ref) and len(pred):
            dist = abs(ref[:,None]-pred[None,:])
            rr,cc = linear_sum_assignment(np.where(dist <= 4, dist/4., min(dist.shape)+1.))
            ok = dist[rr,cc] <= 4
            used[cc[ok]] = True
            for u,v in zip(rr[ok],cc[ok]):
                hits[int(AXIS[ref[u]])] = int(AXIS[pred[v]])
                prominence[int(AXIS[ref[u]])] = float(props['prominences'][v])
        miss.extend(AXIS[pred[~used]].tolist())
    return hits,miss,prominence


def _evaluate(tr, y, segment_indices, scan=True):
    count, matched, unmatched = tr.evaluate(y,details=True)
    hits = dict(matched)
    spectra = {}
    for h in (THRESHOLDS if scan else (.10,)):
        m, u, p = _scan(tr,y,h,segment_indices)
        if h == .10:
            assert hits == m and list(unmatched) == u
            prom = p
        spectra[h] = (len(m),len(u))
    masked = y[tr.mask].astype(float)
    ref = tr.y[tr.mask].astype(float)
    a,b = np.linalg.norm(masked),np.linalg.norm(ref)
    angle = float(np.arccos(np.clip((masked/a)@(ref/b),-1,1))) if a>0 and b>0 else np.nan
    return dict(hits=hits, missed=set(unmatched), prom=prom, scan=spectra,
                rmse=float(np.sqrt(count[2])), sam=angle, pred_norm=float(a), truth_norm=float(b))


def _log_rel(values):
    x = np.log(np.asarray(values,float)+EPS)
    return x-x.mean()


def _pair(aux, ctrl, arm):
    x, y = arm['hits'].keys(), ctrl['hits'].keys()
    plus = len(x-y)
    minus = len(y-x)
    return {aux+'_gained':plus,aux+'_lost':minus,aux+'_net_tp':plus-minus,
            aux+'_net_fp':len(arm['missed'])-len(ctrl['missed']),
            aux+'_delta_sam':arm['sam']-ctrl['sam'],
            aux+'_delta_logprom':arm['logprom']-ctrl['logprom']}


def _measure(data, old, segment_indices):
    """The only production function using truth, invoked strictly after seals."""
    d = old.corpus()
    obs, decisions, scans, identities, cases = [],[],[],[],[]
    for pt, payload in data.items():
        a = {k[3:]:v for k,v in payload.items() if k.startswith('fs_')}
        if 'fold' in a:
            assert np.array_equal(a['fold'], d['fold'][a['i']])
        assert len(a['i']) == 800
        for r,(i,c) in enumerate(zip(a['i'],a['c'])):
            i,c = int(i),int(c)
            key = dict(point=pt,fold=int(d['fold'][i]),half=int(d['half'][i]),i=i,
                       sample_id=str(d['ids'][i]),species=str(d['species'][i]),condition=COND[c],
                       menu=str(a['menu'][r]),branch=('zero','scalar','relative')[int(a['type'][r])])
            tr=old.truth(i)
            ref = {}
            for seg,(l,rt,peaks) in enumerate(tr.sections):
                ix,props = segment_indices(tr.y[l:rt],.10)
                assert np.array_equal(ix+l,peaks)
                for pos,j in enumerate(peaks):
                    ref[int(AXIS[j])] = (seg,pos,props['prominences'][pos])
            cache={}
            def score(y, do_scan=True):
                # All spectra evaluated as FP64 in canonical Truth. Cached repeats
                # include zero actions, routeless fallback, and identical experts.
                signature=y.astype('d').tobytes()
                if signature not in cache:
                    cache[signature]=_evaluate(tr,y,segment_indices,do_scan)
                return cache[signature]
            ys=[a['y'+str(t)][r] for t in range(1,5)]
            names=list(NAMES)
            if key['branch']=='scalar':
                ys.append(a['rho'][r]*ys[1].astype(float))
                names.append('rho-shadow')
            res=[score(y).copy() for y in ys]
            prior=set()
            for y,ok in zip(a['orig'][r],a['orig_legal'][r]):
                if ok:
                    prior.update(score(y,False)['hits'])
            common=sorted(set.intersection(*(set(m['hits']) for m in res[1:4])))
            for m in res:
                m['logprom']=np.nan
            if len(common)>=2:
                expected=_log_rel([ref[p][2] for p in common])
                for m in res[1:4]:
                    got=_log_rel([m['prom'][p] for p in common])
                    m['logprom']=float(np.abs(got-expected).mean())
            if a['scale'][r]>0 and np.isfinite(res[1]['sam']):
                assert np.isclose(res[1]['sam'],res[2]['sam'],atol=5e-8,rtol=0)
            common_sam=all(np.isfinite(v['sam']) for v in res[1:4])
            for name,m in zip(names,res):
                tp=len(m['hits'])
                fp=len(m['missed'])
                obs.append(dict(**key,method=name,tp=tp,fp=fp,fn=len(ref)-tp,zero=int(tp+fp==0),
                                rmse=m['rmse'],sam=m['sam'],sam_over_pi=m['sam']/np.pi,
                                common_sam=m['sam'] if common_sam and name in NAMES[1:] else np.nan,
                                logprom=m['logprom'],common_peaks=len(common),
                                matched_pairs='|'.join(f'{t}:{p}' for t,p in sorted(m['hits'].items())),
                                unmatched_pred='|'.join(map(str, sorted(m['missed']))),
                                pred_norm=m['pred_norm'],truth_norm=m['truth_norm']))
                for threshold,(t,p) in m['scan'].items():
                    scans.append(dict(**key,method=name,threshold=threshold,
                                      tp=t,fp=p,fn=len(ref)-t,zero=int(t+p==0)))
            for nu,(seg,pos,prom) in ref.items():
                out = dict(**key,segment=seg,position=pos,wavenumber=nu,prominence=prom,
                           reachable_A3=int(nu in prior),common=int(nu in common))
                for name,m in zip(SHORTHAND,res):
                    out[name+'_pred'] = m['hits'].get(nu,'')
                    out[name+'_prom'] = m['prom'].get(nu,'')
                identities.append(out)
            released = set(res[3]['hits'])
            assert len(released-prior) == 0 or key['branch'] != 'zero'
            preferred_rel = a['best_type'][r]==2
            use_rel = a['type'][r]==2
            row=dict(**key,slot=a['slot'][r],first=a['first'][r],best=a['best'][r],
                     background=int(a['background'][r]),scale=a['scale'][r],rho=a['rho'][r],
                     zero_norm=int(a['zero_norm'][r]),zero_shadow=int(not np.any(ys[2])),
                     available=int(a['available'][r]),opportunity=int(a['opportunity'][r]),
                     raw_available=int(a['raw_available'][r]),raw_opportunity=int(a['raw_opportunity'][r]),
                     preferred_relative=int(preferred_rel),rejected_relative=int(preferred_rel and not use_rel),
                     released_relative=int(use_rel),released_scalar=int(key['branch']=='scalar'),
                     released_beyond=int(a['released_beyond'][r]),
                     released_beyond_own=int(a['released_beyond_own'][r]),
                     changed=int(not np.array_equal(ys[1],ys[3])),
                     inside_A3=len(released & prior),outside_A3=len(released-prior),
                     **_pair('chosen',res[1],res[3]),**_pair('shadow',res[2],res[3]))
            decisions.append(row)
            if use_rel and row['chosen_net_tp']!=0:
                cases.append((row,tr,ys,res,ref))
    return obs,decisions,scans,identities,cases


def _save(root, name, x):
    dst = root/'tables'/('fourstep_'+name+'.csv')
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp = dst.with_suffix('.tmp'+str(os.getpid()))
    x.to_csv(tmp,index=False,encoding='utf-8')
    os.replace(tmp,dst)


def _examples(cases):
    """One gain and one loss by signed net TP on released relative vs step 2."""
    keys = ['point','case','sample_id','fold','species','condition','net_tp','net_fp',
            'wavenumber','target_valid','target','chosen_zero','shadow','released',
            'truth_peak','hit_chosen','hit_shadow','hit_released','fp_chosen','fp_shadow','fp_released']
    out=[]
    for point in ('fp130','fp100'):
        for sign, label in ((1,'gain'),(-1,'loss')):
            rows=[v for v in cases if v[0]['point']==point and sign*v[0]['chosen_net_tp']>0]
            if not rows:
                continue
            row,tr,ys,res,ref=min(rows,key=lambda x:(-sign*x[0]['chosen_net_tp'],
                                                       x[0]['sample_id'],COND.index(x[0]['condition'])))
            for j,nu in enumerate(AXIS):
                out.append([point,label,row['sample_id'],row['fold'],row['species'],row['condition'],
                            row['chosen_net_tp'],row['chosen_net_fp'],nu,bool(tr.mask[j]),
                            tr.y[j] if tr.mask[j] else np.nan,*(y[j] for y in ys[1:4]),int(nu in ref),
                            *(int(nu in v['hits'].values()) for v in res[1:4]),
                            *(int(nu in v['missed']) for v in res[1:4])])
    return pd.DataFrame(out, columns=keys)


def _species(records, froc=False):
    """Independent count units are specimens within a species and condition."""
    names=['point','fold','condition','species','method']
    if froc:
        names.append('threshold')
    by=[]
    for subset in ('all','zero','relative','scalar','enabled'):
        x=(records if subset=='all' else records[records.menu!='A3'] if subset=='enabled'
           else records[records.branch==subset])
        if not len(x):
            continue
        ag=dict(tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),zero=('zero','sum'),
                n=('i','size'))
        if not froc:
            ag['rmse']=('rmse','mean')
            for col in ('sam','common_sam','logprom'):
                ag[col]=(col,'mean')
                ag['n_'+col]=(col,'count')
        g=x.groupby(names,as_index=False).agg(**ag).assign(subset=subset)
        den=2*g.tp+g.fp+g.fn
        g['macro_f1']=(2*g.tp/den).where(den>0,1.)
        g['actual_fp']=g.fp/g.n
        g['zero_rate']=g.zero/g.n
        g['recall']=g.tp/(g.tp+g.fn).replace(0,np.nan)
        by.append(g)
    return pd.concat(by,ignore_index=True)


def _summary(species, froc=False):
    names=['point','subset','method']
    if froc:
        names.append('threshold')
    counts=['tp','fp','fn','zero','n']
    macro=['macro_f1','actual_fp','zero_rate','recall']
    if not froc:
        counts+=['n_sam','n_common_sam','n_logprom']
        macro+=['rmse','sam','common_sam','logprom']
    result=[]
    for label in (*COND,'degraded_mean','all_five'):
        x=(species if label=='all_five' else species[species.condition!='clean']
           if label=='degraded_mean' else species[species.condition==label])
        if x.empty:
            continue
        by=x.groupby(names)
        partial=x.groupby(names+['condition'])[macro].mean().groupby(level=names).mean()
        vals=by[counts].sum().join(partial)
        vals['species']=by.species.nunique()
        vals['conditions']=by.condition.nunique()
        if not froc:
            for col in ('sam','common_sam','logprom'):
                vals[col+'_species']=x[x[col].notna()].groupby(names).species.nunique().reindex(vals.index,fill_value=0)
        result.append(vals.reset_index().assign(condition=label))
    return pd.concat(result,ignore_index=True)


def _pairs(summary):
    out=[]
    for key,x in summary.groupby(['point','subset','condition']):
        x=x.set_index('method')
        assert set(NAMES).issubset(x.index)
        cols=['macro_f1','rmse','actual_fp','recall','zero_rate','tp','fp','fn','zero']
        for col in cols:
            chain=np.array([x.loc[k,col] for k in NAMES])
            if np.isfinite(chain).all():
                assert np.isclose(chain[-1]-chain[0],np.diff(chain).sum(),atol=1e-13,rtol=0)
        for i,j in ((1,0),(2,1),(3,2),(3,0),(3,1)):
            p,q=NAMES[i],NAMES[j]
            count=int(x.loc[p,'n'])
            assert count==x.loc[q,'n']
            out.append(dict(point=key[0],subset=key[1],condition=key[2],lhs=p,rhs=q,
                            views=count,species=int(x.loc[p,'species']),
                            **{'delta_'+m:x.loc[p,m]-x.loc[q,m] for m in cols},
                            delta_sam=x.loc[p,'common_sam']-x.loc[q,'common_sam'],
                            delta_logprom=x.loc[p,'logprom']-x.loc[q,'logprom']))
    return pd.DataFrame(out)


def _opportunity(decisions):
    keys=['point','fold','condition','menu','branch','released_beyond']
    cols=['available','opportunity','raw_available','raw_opportunity','preferred_relative',
          'rejected_relative','released_relative','released_scalar','changed','inside_A3',
          'outside_A3','chosen_gained','chosen_lost','chosen_net_tp','chosen_net_fp',
          'shadow_gained','shadow_lost','shadow_net_tp','shadow_net_fp']
    ag={col:(col,'sum') for col in cols}
    ag.update(views=('i','size'),sam_views=('shadow_delta_sam','count'),
              mean_view_delta_sam=('shadow_delta_sam','mean'),
              logprom_views=('shadow_delta_logprom','count'),
              mean_view_delta_logprom=('shadow_delta_logprom','mean'))
    by=decisions.groupby(keys,as_index=False).agg(**ag)
    assert (by.released_relative+by.rejected_relative==by.preferred_relative).all()
    return by


def _num(x):
    return float(x) if np.isfinite(x) else None


def _evidence(decisions, summary):
    doc={}
    for pt,z in decisions.groupby('point'):
        outer={}
        for label in ('degraded_mean','all_five','clean'):
            rows=z[z.branch=='relative']
            if label=='degraded_mean':
                rows=rows[rows.condition!='clean']
            elif label=='clean':
                rows=rows[rows.condition=='clean']
            evidence=dict(relative_views=len(rows),relative_species=rows.species.nunique(),
                          relative_specimens=rows.sample_id.nunique(),relative_folds=rows.fold.nunique(),
                          beyond_any_views=int(rows.released_beyond.sum()),
                          outside_A3=int(rows.outside_A3.sum()))
            sub=summary[(summary.point==pt)&(summary.subset=='relative')&
                        (summary.condition==label)].set_index('method')
            for ctrl, col in zip(NAMES[1:3],('chosen','shadow')):
                k=col+'_net_tp'
                total=int(rows[k].sum())
                count=int(rows[col+'_net_fp'].sum())
                compare=dict(net_tp=total,net_fp=count,gained=int(rows[col+'_gained'].sum()),
                             lost=int(rows[col+'_lost'].sum()))
                for what,by in [('folds','fold'),('species','species'),('specimens','sample_id')]:
                    compare['positive_'+what]=int((rows.groupby(by)[k].sum()>0).sum())
                for metric,name in [('actual_fp','actual_fp'),('sam','common_sam'),('logprom','logprom'),
                                    ('macro_f1','macro_f1'),('recall','recall')]:
                    val=sub.loc['released',name]-sub.loc[ctrl,name] if len(rows) else np.nan
                    compare['delta_'+metric]=_num(val)
                for metric,name in [('sam','common_sam'),('logprom','logprom')]:
                    compare['n_'+metric]=int(sub.loc[ctrl,'n_'+name]) if len(rows) else 0
                    compare[metric+'_species']=int(sub.loc[ctrl,name+'_species']) if len(rows) else 0
                if len(rows):
                    assert total == sub.loc['released','tp']-sub.loc[ctrl,'tp']
                    assert count == sub.loc['released','fp']-sub.loc[ctrl,'fp']
                evidence[ctrl]=compare
            if label=='degraded_mean':
                outer.update(evidence)
            else:
                outer[label]=evidence
        doc[pt]=outer
    return doc


def _outputs(root,obs,dec,scans,peaks,examples):
    assert len(obs.drop_duplicates(['point','i','condition']))==len(dec)==1600
    y=obs[obs.method!='rho-shadow']
    assert len(y)==6400
    assert ((y.tp+y.fn).groupby([y.point,y.method,y.condition]).sum()==794).all()
    assert len(peaks)==7940
    species=_species(obs)
    summary=_summary(species)
    pairs=_pairs(summary)
    opportunity=_opportunity(dec)
    froc=_summary(_species(scans,True),True)
    keys=['point','method','subset','condition']
    a=froc[froc.threshold==.10].set_index(keys).sort_index()
    b=summary.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    for k in ('tp','fp','fn','n','macro_f1','actual_fp','recall','zero_rate'):
        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-12,equal_nan=True)
    evidence=_evidence(dec,summary)
    for name,table in [('views',obs),('actions',dec),('species',species),('summary',summary),
                       ('pairs',pairs),('peaks',peaks),('opportunity',opportunity),
                       ('froc_views',scans),('froc',froc),('examples',examples)]:
        _save(root,name,table)
    config=root/'configs/s_evidence.json'
    config.parent.mkdir(exist_ok=True,parents=True)
    tmp=config.with_suffix('.partial')
    tmp.write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,config)
    return evidence


def run(data,root=ROOT):
    root=Path(root)
    assert json.loads((root/'configs/SEALS.json').read_text(encoding='utf-8-sig'))
    assert set(data)=={'fp130','fp100'}
    for k,part in data.items():
        assert np.array_equal(np.sort(part['fs_c']*160+part['fs_i']),np.arange(800))
    sys.path.append(str(root.parent/'physroute-former-20261213/src'))
    import experts
    from physpec_bridge.geometry import segment_indices
    obs,dec,scans,peaks,cases=_measure(data,experts,segment_indices)
    return _outputs(root,pd.DataFrame(obs),pd.DataFrame(dec),pd.DataFrame(scans),
                    pd.DataFrame(peaks),_examples(cases))


def replay(root=ROOT):
    """Reconstruct the ordered attribution and S diagnostics from observed counts."""
    root=Path(root)
    def read(name):
        return pd.read_csv(root/'tables'/('fourstep_'+name+'.csv'),float_precision='round_trip')
    obs=read('views')
    dec=read('actions')
    summary=_summary(_species(obs))
    pairs=_pairs(summary)
    pd.testing.assert_frame_equal(pairs,read('pairs'),check_dtype=False,atol=1e-12,rtol=0)
    evidence=_evidence(dec,summary)
    assert evidence==json.loads((root/'configs/s_evidence.json').read_text(encoding='utf-8'))
    return evidence['fp130']['relative_views']


def describe(root=ROOT):
    """Generate a short methods note and denominators from source tables."""
    root=Path(root)
    perf=pd.read_csv(root/'tables/fourstep_summary.csv')
    act=pd.read_csv(root/'tables/fourstep_actions.csv')
    evidence=json.loads((root/'configs/s_evidence.json').read_text(encoding='utf-8'))
    perf=perf[perf.condition=='degraded_mean']
    lines=['# 四步重放与动作域差','',
           '只在全部折、半折和两工作点封存后进行。四退化宏指标先在同种同工况内合并计峰、逐种等权，再对有分母的工况等权。'
           'TP、FP、视图数为合计；种数按并集。子集依发布行为划分，是描述性诊断。','',
           '|工作点|子集|步骤|物种|视图|宏F1|RMSE|宏FP|召回|静默|TP|FP|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for pt in ('fp130','fp100'):
        for subset in ('all','relative','scalar'):
            table=perf[(perf.point==pt)&(perf.subset==subset)].set_index('method')
            for name in NAMES:
                if name not in table.index:
                    continue
                r=table.loc[name]
                lines.append(f'|{pt}|{subset}|{name}|{r.species}|{r.n}|{r.macro_f1:.5f}|{r.rmse:.5f}|'
                             f'{r.actual_fp:.5f}|{r.recall:.5f}|{r.zero_rate:.5f}|{r.tp}|{r.fp}|')
    for pt in ('fp130','fp100'):
        x=act[(act.point==pt)&(act.condition!='clean')]
        de=evidence[pt]
        lines.extend(['',f'**{pt}**：{len(x)} 个退化视图中，按实际启用菜单，'
                      f'{x.available.sum()} 个视图有相对动作可选，{x.opportunity.sum()} 个视图有相对动作超出三专家调阈。'
                      f'相对动作首选 {x.preferred_relative.sum()}，拒绝 {x.rejected_relative.sum()}，'
                      f'发布 {x.released_relative.sum()}，其中超出三专家调阈 '
                      f'{de["beyond_any_views"]}，在旧三谱命中并集外实际命中 {de["outside_A3"]} 个参考峰。'
                      f'发布标量动作 {x.released_scalar.sum()}。'])
        if de['relative_views']:
            lines.extend(['','|仅实际 relative：④ 减|新增|丢失|净TP|净FP|TP净增种/折|ΔSAM(rad)/视图|Δlogprom/视图|',
                          '|---|---:|---:|---:|---:|---:|---:|---:|'])
            for name in NAMES[1:3]:
                r=de[name]
                fmt=lambda x:'NA' if x is None else f'{x:+.7f}'
                lines.append(f'|{name}|{r["gained"]}|{r["lost"]}|{r["net_tp"]:+d}|{r["net_fp"]:+d}|'
                             f'{r["positive_species"]}/{r["positive_folds"]}|'
                             f'{fmt(r["delta_sam"])}/{r["n_sam"]}|{fmt(r["delta_logprom"])}/{r["n_logprom"]}|')
        else:
            lines.extend(['','四退化未发布相对动作。相对动作的配对形态诊断与真实增益无可评分分母。'])
    lines.extend(['','## 数字来源与复算口径','',
                  '- tables/fourstep_summary.csv 和 fourstep_pairs.csv：①只开放同模型零动作；'
                  '②归零最终专家；③在完整625点轴将④投影至②；④取实际发布。'
                  '顺序差 ②−①、③−②、④−③ 不解释为因果效应。标量另记 ρ×②。缺席子集不填零分。',
                  '- fourstep_views.csv、fourstep_peaks.csv、fourstep_actions.csv：'
                  '连续有效段内保留命中、未匹配位置、各步 TP、FP、FN、RMSE、零范数与动作决策。'
                  'SAM 按有效域单位向量夹角，以弧度给出，另存角度/π。②③④共同有定义时报告配对形态差。'
                  'logprom 为固定二至四步和真值共同匹配的至少两个峰，log(突出度+1e−12)各自去均值后对真值的平均绝对误差。',
                  '- fourstep_froc.csv：参考 .10 固定，预测阈值 .06/.08/.10/.12/.15；'
                  '.10 与冻结指派逐件核对，其他阈值不作选型。fourstep_examples.csv 每工作点每个方向最多一例，'
                  '在五工况实际相对发布中按④−②净TP的正/负极值取例，平手按标本编号、工况固定顺序。'
                  '无相符病例则不选。',''])
    if (root/'tables/SI_action_domain.csv').exists():
        lines.append('SI_action_domain.csv 仅用预测侧证据，fold=−1 表示各折合计，condition=degraded 表示四退化。'
                     '全折始终探测 G7、H7 两菜单（不等于已启用）。'
                     '可用视图比例分母为全体视图，动作比例分母为该分支合法非零动作。'
                     'response_rms 为同专家改谱的完整轴 RMS，beyond_scale_rms 去除最近纯尺度。'
                     '静默按整条预测谱突出度 .10 计，不能混用正式掩码指标。'
                     '训练、内选、重拟的 LP 与正式 B 同时存在库、样本和观测差异，域差不单独归因于 B。')
    out=root/'reports'
    out.mkdir(exist_ok=True,parents=True)
    tmp=out/'FOURSTEP.partial'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.replace(tmp,out/'FOURSTEP.md')


if __name__=='__main__':
    result=run(_read_sealed(ROOT))
    import domain
    domain.run(ROOT)
    describe(ROOT)
    print(json.dumps({pt:{k:v for k,v in ev.items() if k not in ('all_five','clean')}
                      for pt,ev in result.items()},indent=2))

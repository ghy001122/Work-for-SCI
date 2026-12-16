"""Reconstruct formal evidence from all sealed PhyEx-v2 releases. No fit or search."""
from score_summary import *
sys.path.insert(0,str(ROOT/'PhyExV2/kit'))
from queue_analysis import inclusion
from frozen_geometry import Truth, RAMAN, segment_indices
from scipy.signal import find_peaks
AX=RAMAN.astype(int)
DATA=ROOT.parent/'rpa-former-20261212/cache/inputs2026.npz'
EXP=['D','R1','R2']
MAIN=EXP+['R','P','L','F','Vote','Prior']
METHODS=MAIN+[f'{n}{i}' for i in range(3) for n in ('Joint','Swap')]
EMIT={'F','Vote','Prior'}
SCORING=['R','P','L','F','Vote','Prior']

def read(path,keys=None):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in (keys or z.files)}

def jobs():
    for p,pt in enumerate(['fp130','fp100']):
        for f in range(4):
            stem=f'pub{f}_{p}.npz'
            yield pt,f,stem,read(ROOT/'sealed'/stem)

def axis(y):
    return AX[segment_indices(y,.1)[0]]

def queues():
    # Materialize the queue without loading any target, gallery or evaluation mask.
    out=[]
    for pt,f,key,a in jobs():
        z=read(ROOT/'cache'/key,['ids','risk','c'])
        assert (len(z['c'])==200 and np.isfinite(z['risk']).all()
                and np.all((z['risk']>=0)&(z['risk']<=1)))
        for bd in ['near','strict']:
            for m in SCORING:
                pred=a[m if m in ('R','P') else bd+'_'+m]
                for c in range(1,5):
                    ix=z['c']==c
                    assert ix.sum()==40
                    risk=z['risk'][ix]
                    n=np.array([len(axis(y)) for y in pred[ix]])
                    ok=n>0
                    pick=inclusion(risk,ok)
                    rnd=ok*pick.sum()/max(1,ok.sum())
                    out.append(pd.DataFrame(dict(point=pt,budget=bd,model=m,fold=f,condition=COND[c],
                                 sample_id=z['ids'][ix],risk=risk,n_full=n,eligible=ok,p_review=pick,p_random=rnd)))
    return save(pd.concat(out,ignore_index=True),'review_assignment')

def top1(d,f,ids,y):
    ids=np.asarray(ids)
    g=np.flatnonzero((d['fold']==f)&~d['gallery_query'])
    g=g[np.argsort(d['species'][g],kind='stable')]
    assert len(g)==22
    mask=d['ym'][g].all(0)
    lib=d['y'][g][:,mask].astype(float)
    lib/=np.linalg.norm(lib,axis=1)[:,None]
    q=y[:,mask].astype(float)
    hits=(np.linalg.norm(q,axis=1)>0)&(d['species'][g[(q@lib.T).argmax(1)]]==d['species'][ids])
    return np.where(d['gallery_query'][ids],hits.astype(float),np.nan)

def examine(tr,y):
    counts,hits,unmatched=tr.evaluate(y,details=True)
    h=dict(hits)
    tp=int(counts[0]);fp=int(counts[1])
    fn=sum(len(idx) for _,_,idx in tr.sections)-tp
    assert len(h)==tp and fp==len(unmatched)
    return dict(tp=tp,fp=fp,fn=fn,rmse=np.sqrt(counts[2]),h=h,u=list(map(int,unmatched)),
                full=axis(y),f1=2*tp/(2*tp+fp+fn) if (tp+fp+fn) else 1.)

def viewscope(z,j,d):
    src=z['expert_ids'][j]
    idx=int(z['idx'][j])
    u,v=np.delete(src,idx)
    ids=d['ids']; sp=d['species']
    origin=('missing' if min(u,v)<0 else 'identical_specimen' if u==v else
             'same_species' if sp[u]==sp[v] else 'different_species')
    legal=z['input_ok'][j]&z['input_valid'][j]&z['input_member_ok'][j].any(-1)&z['input_mask'][j].any()
    first='keep'
    if not np.array_equal(z['first'][j],z['input_anchor'][j]):
        risk=z['risk'][j]
        assert risk<=.25 or risk>=.75
        first='add' if risk<=.25 else 'suppress'
    return dict(risk=z['risk'][j],anchor_expert=EXP[idx],first_action=first,
                candidates=int(legal.sum()),families=int(z['input_valid'][j].sum()),
                expert_donor_ids=';'.join(ids[k] if k>=0 else '-' for k in src),
                expert_donor_species=';'.join(sp[k] if k>=0 else '-' for k in src),
                expert_pair_origin=origin)

def evidence(z,j,d,family,added):
    # Count supporting *species* once. Separate the family and the observed added centre.
    if family<0:
        return {}
    q=int(family)
    donors=z['donor'][j]
    expert=z['expert_ids'][j]
    sp=d['species'];ids=d['ids']
    outside=set(sp[expert[expert>=0]])
    member=z['input_member_ok'][j,q]
    assert (donors[member]>=0).all() and member.any()
    positions=z['input_members'][j,q,:,0]
    close=member&(np.abs(positions-added)<=8)
    fam=set(sp[donors[member]]);near=set(sp[donors[close]])
    return dict(family=q,mu=z['input_mu'][j,q],width=z['input_w'][j,q],prior=z['input_prior'][j,q],
                voters=len(fam),votes_near=len(near),other_family=len(fam-outside),
                other_near=len(near-outside),donor_ids=';'.join(ids[donors[member]]),
                member_centres=';'.join(str(int(v)) for v in positions[member]),
                extra_species=';'.join(sorted(fam-outside)),extra_near=';'.join(sorted(near-outside)))

def mode(a,prefix,k,j,default=None):
    x=a.get(prefix+'_'+k)
    if x is None:return default
    return x[j] if x.ndim else x.item()

def decoded(a,bd):
    y={k:a[k] for k in EXP+['R','P']}
    y.update({k:a[bd+'_'+k] for k in ('L','F','Vote','Prior')})
    for k in range(3):
        y['Joint'+str(k)]=a[bd+'_orig'][k]
        y['Swap'+str(k)]=a[bd+'_swapped'][k]
    return y

def action(a,bd,m,j):
    if m in EMIT:
        tag=bd+'_'+m
        final=int(mode(a,tag,'j',j))
        valid=bool(mode(a,tag,'valid',j))
        top=int(mode(a,tag,'top',j)) if valid else -1
        return dict(j=final,valid=valid,top=top,score=mode(a,tag,'score',j) if valid else np.nan,
                    mode=str(mode(a,tag,'mode',j)),tau=float(mode(a,tag,'tau',j)))
    if m.startswith(('Joint','Swap')):
        tag=bd+('_orig' if m.startswith('Joint') else '_swapped')
        k=int(m[-1])
        top=int(a[tag+'_top'][k,j])
        return dict(j=int(a[tag+'_j'][k,j]),valid=top>=0,top=top,
                    mode=str(mode(a,bd+'_F','mode',j)),tau=float(mode(a,bd+'_F','tau',j)),
                    joint_nonempty=int(a['joint'][k,j]),permuted_row=int(a['permutation'][k,j]))
    return dict(j=-1,valid=False,top=-1)

def consequence(ha,fp,h0,p0):
    gain=len(ha.keys()-h0.keys())
    loss=len(h0.keys()-ha.keys())
    dfp=fp-p0
    return int(gain>0 and loss==0 and dfp<=0),gain,loss,dfp

def release_status(refit,m,a,scope,actual):
    if m not in EMIT:return 'fixed'
    if m=='F' and not refit:return 'no_refit'
    if a['mode']=='base':return 'half_fallback'
    if np.isposinf(a['tau']):return 'second_off'
    if scope['first_action']!='keep':return 'first_locked'
    if not scope['candidates']:return 'no_action'
    if not a['valid']:return 'no_finite_choice'
    if a['j']<0:return 'below_threshold'
    return 'released' if actual else 'unchanged'

def trace_peak(tr,r,det,base,anchor,old,act,known,centre,l,h):
    # Re-score after removing the *released* increment only; never optimize on pub.
    if det is None or r in base['h']:return '',None,None
    original=set(base['h'].values())|set(base['u'])
    if det in original:return 'reassignment',None,None
    idx,props=find_peaks(anchor[l:h],prominence=0.)
    weak=[(int(AX[l+k]),float(prom)) for k,prom in zip(idx,props['prominences'])
          if 0<prom<.1 and abs(AX[l+k]-det)<=8]
    w,p=min(weak,key=lambda t:(abs(t[0]-det),t[0])) if weak else (None,None)
    if act=='suppress':return 'suppression_reveal',w,p
    if known:return 'existing_expert_response',w,p
    if w is not None:return 'weak_maximum',w,p
    if centre is not None and abs(centre-det)<=8 and not any(abs(det-x)<=8 for x in original):
        return 'line_addition',w,p
    return 'uncertain',w,p

def ledger(meta,scope,r,tr,y,s,union,z,j,d,act):
    orig=s['R']; locked=s['L']; final=s['F']; first=s['P']
    addon=act['j']>=0 and not np.array_equal(y['F'][j],y['L'][j])
    altered=not np.array_equal(y['F'][j],y['R'][j])
    kind='second_add' if addon else scope['first_action'] if altered else 'keep'
    # Since first-stage edits are locked and ADD is singular, the exact withdrawal
    # is L for a secondary addition or R for the fixed repair, both re-detected.
    without=locked if addon else orig
    extra=set(final['full'])-set(without['full'])
    centre=int(next(iter(extra))) if len(extra)==1 and kind in ('add','second_add') else None
    if addon:
        assert centre is not None and abs(z['trial_mu'][j,act['j']]-centre)<1.e-3
    src=evidence(z,j,d,act['j'],centre) if addon else {}
    first_extra=set(first['full'])-set(orig['full'])
    c1=int(next(iter(first_extra))) if scope['first_action']=='add' and len(first_extra)==1 else None
    result=[]
    for k,(l,h,truth) in enumerate(tr.sections):
        for ix in truth:
            t=int(AX[ix])
            pos=final['h'].get(t)
            body={m:s[m]['h'].get(t) for m in MAIN}
            category,weak,prom=trace_peak(tr,t,pos,without,y['L' if addon else 'R'][j],orig,kind,t in union,centre,l,h)
            pc,_,_=trace_peak(tr,t,first['h'].get(t),orig,y['R'][j],orig,scope['first_action'],t in union,c1,l,h)
            result.append(dict(**meta,ref=t,segment=k,lo_cm=AX[l],hi_cm=AX[h-1],**body,
                               in_union=int(t in union),gained=int(t in final['h'] and t not in orig['h']),
                               lost=int(t in orig['h'] and t not in final['h']),keep=int(t in orig['h'] and t in final['h']),
                               outside=int(t in final['h'] and t not in union),
                               gained_vs_L=int(t in final['h'] and t not in locked['h']),
                               lost_vs_L=int(t in locked['h'] and t not in final['h']),
                               P_gained=int(t in first['h'] and t not in orig['h']),
                               P_lost=int(t in orig['h'] and t not in first['h']),
                               P_outside=int(t in first['h'] and t not in union),
                               first_action=scope['first_action'],expert_pair_origin=scope['expert_pair_origin'],
                               expert_donor_ids=scope['expert_donor_ids'],P_category=pc,P_centre=c1,
                               action=kind,added_centre=centre,withdrawn_position=without['h'].get(t) if altered else None,
                               gone_on_withdraw=int(pos is not None and t not in without['h']) if altered else None,
                               centre_gone=int(not any(abs(x-pos)<=8 for x in (set(without['h'].values())|set(without['u']))))
                               if altered and pos is not None else None,
                               weak_position=weak,weak_prominence=prom,category=category,**src))
    return result

def support_ledger(z,d,a,key,pt,f):
    """Source diversity on the legal pool; no Truth calls and no grid search."""
    valid=z['input_ok']&z['input_valid']&z['input_member_ok'].any(-1)&z['input_mask'].any(-1)[:,None]
    j,q=np.nonzero(valid)
    # M1 performs donor-species deduplication. Verify once per view before
    # counting distinct members with boolean masks on the selected axis.
    sp=d['species']
    other=np.zeros_like(z['donor'],dtype=bool)
    for k,(m,ex) in enumerate(zip(z['donor'],z['expert_ids'])):
        fit=m[m>=0]
        assert len(set(sp[fit]))==len(fit)
        other[k]=(m>=0)&~np.isin(sp[m.clip(min=0)],sp[ex[ex>=0]])
    on=z['input_member_ok'][j,q]
    centre=z['trial_mu'][j,q].round().astype(int)
    near=on&(abs(z['input_members'][j,q,:,0]-centre[:,None])<=8)
    unlocked=(z['input_anchor']==z['first']).all(1)
    counts=pd.DataFrame(dict(point=pt,fold=f,seal=key,row=j,sample_id=z['ids'][j],
             condition=np.asarray(COND)[z['c'][j]],unlocked=unlocked[j],family=q,
             mu=z['input_mu'][j,q],added_centre=centre,votes=on.sum(1),votes_near=near.sum(1),
             other_family=(on&other[j]).sum(1),other_near=(near&other[j]).sum(1),
             prior=z['input_prior'][j,q],counterevidence=z['input_off'][j,q].sum(1)))
    path=ROOT/'weights'/f'f{f}'/key
    if path.exists():
        pred=read(path,['i','c','prior_weight','scores'])
        assert np.array_equal(pred['i'],z['i']) and np.array_equal(pred['c'],z['c'])
        counts['prior_weight']=pred['prior_weight'][j,q]
        counts['prior_shift']=counts.prior*counts.prior_weight
        counts['utility']=pred['scores'][j,q]
    for bd in ('near','strict'):
        for name in EMIT:
            tag=bd+'_'+name
            counts[tag+'_top']=(q==a[tag+'_top'][j])&a[tag+'_valid'][j]
            counts[tag+'_released']=q==a[tag+'_j'][j]
    return counts

def score():
    d=read(DATA,['ids','species','y','ym','fold','half','gallery_query'])
    truth={i:Truth(y,m) for i,(y,m) in enumerate(zip(d['y'],d['ym']))}
    samples=[]; peaks=[]; swaps=[]; costs=[];sources=[]
    for pt,f,key,a in jobs():
        z=read(ROOT/'cache'/key)
        assert np.array_equal(z['ids'],d['ids'][z['i']]) and np.all(d['fold'][z['i']]==f)
        assert np.array_equal(z['half'],d['half'][z['i']]) and np.array_equal(z['input_anchor'],a['R'])
        assert np.array_equal(z['first'],a['P']) and all(np.array_equal(a[m],z['ys'][:,k]) for k,m in enumerate(EXP))
        sources.append(support_ledger(z,d,a,key,pt,f))
        trained=bool(np.asarray(a['refit']).reshape(-1)[0])
        summary=ROOT/'weights'/f'f{f}'/'first.json'
        params=json.loads(summary.read_text('utf-8-sig'))['params'] if summary.exists() else np.nan
        times=summary.parent/key
        secs=float(read(times,['seconds'])['seconds']) if times.exists() and trained else np.nan
        costs.append(dict(point=pt,fold=f,refit=trained,trainable_head_params=params,
                          new_head_used_params=params if trained else 0,head_seconds=secs,score_rows=len(z['i']) if trained else 0,
                          head_ms_per_view=1000*secs/len(z['i'])))
        lookups=[{} for i in z['i']]
        for bd in ('near','strict'):
            y=decoded(a,bd)
            assert set(y)==set(METHODS) and all(t.shape==(200,625) and np.isfinite(t).all() for t in y.values())
            tops={m:top1(d,f,z['i'],yu) for m,yu in y.items()}
            for j,(i,c) in enumerate(zip(z['i'],z['c'])):
                tr=truth[i];cache=lookups[j]
                meta=dict(point=pt,budget=bd,fold=f,half=int(z['half'][j]),sample_id=d['ids'][i],species=d['species'][i],
                          condition=COND[c],seal=key,row=j,i=int(i))
                scope=viewscope(z,j,d)
                def get(line):
                    buf=np.asarray(line,dtype=float).tobytes()
                    if buf not in cache:cache[buf]=examine(tr,line)
                    return cache[buf]
                s={m:get(y[m][j]) for m in METHODS}
                r=s['R'];b=s['L'];u=set().union(*(s[m]['h'] for m in EXP))
                assert r['h'].keys()<=u
                actions={m:action(a,bd,m,j) for m in METHODS}
                for m,t in s.items():
                    ac=actions[m];h=t['h']
                    gained=h.keys()-r['h'].keys();lost=r['h'].keys()-h.keys()
                    shared=h.keys()&r['h'].keys()
                    altered=not np.array_equal(y[m][j],y['R'][j])
                    vs_l=not np.array_equal(y[m][j],y['L'][j])
                    alt=y['R'][j] if ac.get('mode')=='base' else y['P'][j]
                    published=ac['j']>=0 and not np.array_equal(y[m][j],alt)
                    if m in EMIT:
                        assert np.array_equal(y[m][j],z['input_trial'][j,ac['j']] if published else alt)
                        assert not published or ac['j']==ac['top']
                    if m=='F':assert published==vs_l
                    status=release_status(trained,m,ac,scope,published)
                    top_effect={}
                    if m in EMIT and ac['valid']:
                        q=ac['top']
                        assert q>=0 and z['input_ok'][j,q] and scope['first_action']=='keep'
                        # Only the already sealed top action; no rescoring the pub pool.
                        pred=get(z['input_trial'][j,q])
                        good,g,l,fp=consequence(pred['h'],pred['fp'],r['h'],r['fp'])
                        top_effect=dict(top_favorable=good,top_gain=g,top_lost=l,top_dfp=fp,top_outside=len(pred['h'].keys()-u))
                    if published:
                        actual=set(t['full'])-set(r['full'])
                        assert len(actual)==1
                        centre=int(next(iter(actual)))
                        src=evidence(z,j,d,ac['j'],centre)
                    else:
                        first_add=altered and scope['first_action']=='add' and np.array_equal(y[m][j],y['P'][j])
                        actual=set(t['full'])-set(r['full'])
                        centre=int(next(iter(actual))) if first_add and len(actual)==1 else None
                        src={}
                    good,g,l,dfp=consequence(h,t['fp'],r['h'],r['fp'])
                    name='second_add' if published else scope['first_action'] if altered and m not in EXP else 'keep' if not altered else 'fixed_expert'
                    samples.append(dict(**meta,model=m,refit=int(trained),**scope,**ac,**top_effect,**src,
                         full_peaks=';'.join(map(str,t['full'])),empty=int(len(t['full'])==0),hit_map=json.dumps(h),
                         false_positions=';'.join(map(str,t['u'])),zero=int(t['tp']+t['fp']==0),
                         no_hit=int(t['tp']==0),misleading=int(t['tp']==0 and t['fp']>0),
                         tp=t['tp'],fp=t['fp'],fn=t['fn'],rmse=t['rmse'],top1=tops[m][j],
                         gained=g,lost=l,keep=len(shared),outside=len(h.keys()-u),net_tp=t['tp']-r['tp'],net_fp=dfp,
                         gained_vs_L=len(h.keys()-b['h'].keys()),lost_vs_L=len(b['h'].keys()-h.keys()),
                         changed=int(altered),changed_vs_L=int(vs_l),edits=int(published),action=name,added_centre=centre,
                         new_hit=int(r['tp']==0<t['tp']),lost_last=int(t['tp']==0<r['tp']),
                         favorable=good,stage=status,view_f1=t['f1'],delta_f1=t['f1']-r['f1']))
                peaks.extend(ledger(meta,scope,r,tr,y,s,u,z,j,d,actions['F']))
                for k in range(3):
                    aa,bb=f'Joint{k}',f'Swap{k}'
                    left,right=actions[aa],actions[bb]
                    ix=left['permuted_row']
                    assert d['species'][z['i'][ix]]!=meta['species'] and z['c'][ix]==c and z['half'][ix]==meta['half']
                    swaps.append(dict(**meta,replicate=k,refit=int(trained),
                        permuted_id=z['ids'][ix],joint_empty=int(not left['joint_nonempty']),
                        direct_top=left['top'],shuffled_top=right['top'],
                        compared=int(trained and left['valid'] and right['valid']),
                        top_changed=int(left['top']!=right['top']) if trained and left['valid'] and right['valid'] else np.nan,
                        direct_edit=int(left['j']>=0),shuffled_edit=int(right['j']>=0),
                        release_changed=int(not np.array_equal(y[aa][j],y[bb][j])),
                        direct_tp=s[aa]['tp'],direct_fp=s[aa]['fp'],shuffled_tp=s[bb]['tp'],shuffled_fp=s[bb]['fp']))
        print('scored',pt,f,flush=True)
    views=save(pd.DataFrame(samples),'views')
    save(pd.concat(sources,ignore_index=True),'candidate_sources')
    identities=save(pd.DataFrame(peaks),'peaks')
    costs=pd.DataFrame(costs)
    timer=ROOT/'cache/generation_times.csv'
    if timer.is_file():
        times=pd.read_csv(timer)
        times=times[times.key.str.fullmatch(r'pub[0-3]_[01]')].drop_duplicates('key',keep='last').copy()
        times['point']=times.key.str[-1].map({'0':'fp130','1':'fp100'})
        times['fold']=times.key.str[3].astype(int)
        for k in ('first','pool'):times[k+'_cpu_ms_per_view']=1000*times[k+'_s']/times.rows
        costs=costs.merge(times[['point','fold','first_cpu_ms_per_view','pool_cpu_ms_per_view']],
                          on=['point','fold'],how='left',validate='one_to_one')
    save(costs,'cost')
    sw=save(pd.DataFrame(swaps),'permutation_views')
    groups=POINT+['replicate','condition']
    sw=pd.concat([sw,sw[sw.condition!='clean'].assign(condition=DEG)])
    sg=sw.groupby(groups)
    tab=sg[['refit','joint_empty','compared','top_changed','direct_edit','shuffled_edit','release_changed',
            'direct_tp','direct_fp','shuffled_tp','shuffled_fp']].sum(min_count=1)
    tab['views']=sg.size()
    tab['delta_tp']=tab.direct_tp-tab.shuffled_tp
    tab['delta_fp']=tab.direct_fp-tab.shuffled_fp
    save(tab.reset_index(),'permutations')
    return views,identities

def identity_summary(peaks):
    q=peaks[peaks.condition!='clean']
    ids=POINT+['sample_id','species','fold','ref']
    stage=['gained','lost','keep','outside','gained_vs_L','lost_vs_L','P_gained','P_lost','P_outside']
    g=q.groupby(ids)
    u=g[stage].sum()
    u['views']=g.size()
    assert u.views.eq(4).all()
    for model in MAIN:
        u[model+'_matches']=g[model].count()
    u['never_matched_by_experts']=g.in_union.max().eq(0)
    u['F_recovers_never_matched']=u.never_matched_by_experts&u.F_matches.gt(0)
    save(u.reset_index(),'unique_peaks')
    rows=[]
    for (pt,bd),x in q.groupby(POINT):
        for m in ('P','F'):
            for kind in ['existing_expert_response','weak_maximum','suppression_reveal','line_addition','reassignment','uncertain']:
                name='P_category' if m=='P' else 'category'
                outside='P_outside' if m=='P' else 'outside'
                z=x[x[name]==kind]
                rows.append(dict(point=pt,budget=bd,model=m,category=kind,identities=len(z),
                       unique_sample_ref=len(z.drop_duplicates(['sample_id','ref'])),outside=z[outside].sum(),
                       species=z.species.nunique(),specimens=z.sample_id.nunique(),conditions=z.condition.nunique()))
    save(pd.DataFrame(rows),'peak_mechanisms')
    gains=q[q.gained.eq(1)].copy()
    if 'other_near' not in gains:gains['other_near']=np.nan
    gains['other_near']=gains.other_near.fillna('not_second_stage')
    by=POINT+['action','in_union','gone_on_withdraw','other_near','expert_pair_origin']
    save(gains.groupby(by,dropna=False).size().rename('identities').reset_index(),'peak_sources')

def edits_summary(views):
    m=views[views.model.isin(['P','L','F','Vote','Prior'])].copy()
    m=pd.concat([m,m[m.condition!='clean'].assign(condition=DEG)])
    g=m.groupby(KEY+['action'])
    x=g[['gained','lost','keep','outside','net_tp','net_fp','tp','fp','changed','edits','favorable','new_hit',
         'lost_last','gained_vs_L','lost_vs_L','misleading']].sum()
    x['views']=g.size();x['species']=g.species.nunique()
    x['specimens']=g.sample_id.nunique()
    save(x.reset_index(),'table3_edits')
    g=m[m.action.isin(['add','suppress'])].groupby(KEY+['action','expert_pair_origin'])
    q=g[['gained','lost','outside','net_tp','net_fp']].sum()
    q['views']=g.size()
    save(q.reset_index(),'origin_edits')
    v=m[m.model.isin(EMIT)].copy()
    for k in ['top_favorable','top_outside']:
        if k not in v:v[k]=np.nan
    v['good_release']=v.favorable*v.edits
    v['valid_choice']=v.valid.astype(int)
    v['legal_unlocked']=((v.first_action=='keep')&v.candidates.gt(0)).astype(int)
    v['legal_unlocked_candidates']=v.candidates*v.legal_unlocked
    v['first_locked']=(v.first_action!='keep').astype(int)
    keys=['legal_unlocked_candidates','legal_unlocked','first_locked','valid_choice','top_favorable',
          'top_outside','edits','good_release','gained_vs_L','lost_vs_L','outside','net_fp','net_tp']
    for name,extra in [('funnel',[]),('stage_funnel',['fold','half','stage'])]:
        g=v.groupby(KEY+extra)
        x=g[keys].sum(min_count=1)
        x['views']=g.size()
        x['top_unfavorable_or_neutral']=x.valid_choice-x.top_favorable
        save(x.reset_index(),name)

def summarize(queues,views,identities):
    df=collect(views)
    s=save(species(df),'species')
    t=overall(s)
    cost=pd.read_csv(T/'cost.csv')
    speed=cost.groupby('point').agg(head_seconds=('head_seconds',lambda x:x.sum(min_count=1)),
               scored_by_new_head=('score_rows','sum'),head_parameters=('trainable_head_params','max')).reset_index()
    speed['head_ms_per_view']=speed.head_seconds*1000/speed.scored_by_new_head.replace(0,np.nan)
    if 'first_cpu_ms_per_view' in cost:
        speed=speed.merge(cost.groupby('point')[['first_cpu_ms_per_view','pool_cpu_ms_per_view']].mean().reset_index())
    t=t.merge(speed.assign(model='F'),on=['point','model'],how='left',validate='many_to_one')
    save(t,'table1_performance')
    save(overall(s,True),'by_fold')
    save(overall(s,True,True),'by_half')
    identity_summary(identities)
    edits_summary(views)
    decompose(t)
    p=save(paired(s),'table2_paired')
    save(review(queues,views,p),'table4_review')
    decision(t,p)

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summaries',action='store_true',help='Reuse scored ledgers, without opening Raman or predictions')
    args=cli.parse_args()
    if not (ROOT/'SEALS.json').is_file():raise SystemExit('Missing SEALS.json: do not score')
    registered=json.loads((ROOT/'SEALS.json').read_text(encoding='utf8'))['sha256']
    required={f'sealed/pub{f}_{p}.npz' for f in range(4) for p in range(2)}
    if not required.issubset({x.replace(chr(92),'/') for x in registered}):
        raise SystemExit('Incomplete release: all eight bundles must be registered before scoring')
    T.mkdir(exist_ok=True)
    if args.summaries:
        queues0,views0,peaks0=[pd.read_csv(T/(n+'.csv'),float_precision='round_trip') for n in ['review_assignment','views','peaks']]
    else:
        queues0=queues()
        views0,peaks0=score()
    summarize(queues0,views0,peaks0)

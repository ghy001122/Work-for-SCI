"""Postlock score-only G5 entry. No fitting, model changes or method selection here."""
from collections import defaultdict
from pathlib import Path
import csv,json,time
import omega_voi as v
import numpy as np
from omega_kit import side_stats as ss
MODES=('global','within_fold')
LABELS=('f1','macro_fp','total_fp','total_tp')
POL=('triage','distance','few','current','fixed')
ALL=(*POL,'random','none')
DRAWS=10000


def fetch():
    assert (v.L/'priorities.json').exists() and (v.R/'locks/SEALED.json').is_file()
    md=v.meta()
    frozen=v.load(v.L/'historical.npz')
    ranks={(i,c):r for i,c,r in zip(frozen['i'],frozen['c'],frozen['priority'])}
    sets=[]
    for f in v.FOLDS:
        d=v.load(v.V/f'f{f}.npz')
        i,c=d['i'],d['c']
        assert len(i)==160 and np.all(md['fold'][i]==f)
        assert set(zip(i,c))=={(j,a) for j in np.flatnonzero(md['fold']==f) for a in range(1,5)}
        y,h=v.outcomes('core',f,f,i,c)
        d.update(sid=md['ids'][i],sp=md['species'][i],fold=md['fold'][i],
                 now=y[:,:3],after=y[:,3:6],gained=y[:,6],lost=y[:,7],ids=h,
                 fixed=np.array([ranks[t] for t in zip(i,c)]),
                 triage=d['prio'],distance=d['x'][:,0],few=-d['x'][:,1],current=d['risk'])
        sets.append(d)
    z={k:np.concatenate([a[k] for a in sets]) for k in sets[0]}
    assert len(z['i'])==640 and len(set(z['sp']))==88
    assert np.array_equal(z['now'][:,0]+z['gained']-z['lost'],z['after'][:,0])
    assert np.array_equal(z['seed_priority'].mean(1,dtype=float),z['prio'])
    assert np.allclose(z['events'].sum(1),1.,atol=1.e-6)
    def state(y):return np.where(y[:,0]>0,2,np.where(y[:,1]>0,1,0))
    z['before_state']=state(z['now']);z['after_state']=state(z['after'])
    label=ss.directed_events(z['now'],z['after'])
    z['event']=np.select([label[k] for k in ('zero_to_hit','zero_hit','hit_to_zero','hit_to_more','hit_to_fewer')],
                        [0,1,2,3,4],default=5)
    return z


def evidence(z):
    rows=[]
    for j in range(len(z['i'])):
        one=dict(specimen=z['sid'][j],species=z['sp'][j],fold=z['fold'][j],condition=v.CONDS[z['c'][j]],
            initial_tp=z['now'][j,0],initial_fp=z['now'][j,1],ref_count=z['now'][j,2],restored_tp=z['after'][j,0],
            restored_fp=z['after'][j,1],gained=z['gained'][j],lost=z['lost'][j],
            before_identity=z['ids'][j,0],after_identity=z['ids'][j,1],new_identity=z['ids'][j,2],lost_identity=z['ids'][j,3],
            before_state=v.STATES[z['before_state'][j]],after_state=v.STATES[z['after_state'][j]],event=v.EVENTS[z['event'][j]],
            full_axis_peaks=int(-z['few'][j]),k_risk=float(z['x'][j,2]),margin=float(z['x'][j,13]),
            entropy=float(z['x'][j,14]))
        for k in POL:one[k]=float(z[k][j])
        for k in ('df1','gain','loss','dt','dfp'):one['pred_'+k]=z[k][j]
        for k,name in enumerate(v.STATES):one['p_'+name]=z['states'][j,k]
        for k,name in enumerate(v.EVENTS):one['p_'+name]=z['events'][j,k]
        for k,seed in enumerate(v.SEEDS):one['priority_'+str(seed)]=float(z['seed_priority'][j,k])
        rows.append(one)
    v.write(v.Q/'voi_views.csv',rows)
    diag=[]
    for label,cats,truth,pred in [('risk',v.STATES,z['before_state'],z['states']),('transition',v.EVENTS,z['event'],z['events'])]:
        for c in range(5):
            ii=(z['c']==c) if c else np.ones(640,bool)
            for j,cat in enumerate(cats):
                y=(truth[ii]==j).astype(float)
                prob=pred[ii,j]
                diag.append(dict(target=label,condition=v.CONDS[c] if c else 'four',category=cat,
                    n=int(ii.sum()),observed=y.sum(),probability_mean=prob.mean(),brier=np.mean((y-prob)**2)))
    v.write(v.T/'voi_directional.csv',diag)


def inclusion(rank,k):
    edge=np.sort(rank)[-k]
    p=(rank>edge).astype(float)
    eq=rank==edge
    p[eq]=(k-p.sum())/eq.sum()
    return p


def alloc(z,ii,method,mode,fraction):
    ix=np.flatnonzero(ii)
    p=np.zeros(len(ix))
    if method=='none':return p
    for g in ([-1] if mode=='global' else sorted(set(z['fold'][ix]))):
        sub=np.flatnonzero(z['fold'][ix]==g) if g!=-1 else np.arange(len(ix))
        k=max(1,int(len(sub)*fraction+.5))
        p[sub]=k/len(sub) if method=='random' else inclusion(z[method][ix[sub]],k)
    return p


def extra(z,ii,p):
    """Use linearity only for counts, directional transitions and recall."""
    data={k:z[k][ii] for k in ('sp','fold','c','now','after','gained','lost','event','before_state','after_state')}
    now=data['now'];after=data['after']
    _,inv=np.unique(np.column_stack((data['sp'],data['c'])),axis=0,return_inverse=True)
    inv=inv.ravel()
    nt=np.bincount(inv,weights=now[:,2])
    tp=now[:,0]+p*(after[:,0]-now[:,0])
    r=np.bincount(inv,weights=tp)/nt
    rb=np.bincount(inv,weights=now[:,0])/nt
    selected=np.bincount(data['event'],weights=p,minlength=6)
    initial_tp=now[:,0].sum()
    delta=tp.sum()-initial_tp
    gain=p@data['gained'];lost=p@data['lost']
    assert np.isclose(gain-lost,delta)
    assert np.isclose(selected.sum(),p.sum())
    return dict(macro_recall=r.mean(),delta_recall_vs_initial=(r-rb).mean(),gained=gain,lost=lost,
           delta_tp_vs_initial=delta,delta_fp_vs_initial=p@(after[:,1]-now[:,1]),**dict(zip(v.EVENTS,selected)))


def table_row(mode,fraction,method,condition,values,random,z,ii,p):
    diff=values-random
    lo,hi=np.quantile(diff[1:],[.025,.975],axis=0)
    a,b=np.quantile(values[1:],[.025,.975],axis=0)
    n=int(ii.sum())
    key=f'{mode}_{method}_{condition}_{round(fraction*100)}'
    row=dict(row_key=key,method=method,version=v.VERSION,track='strict_simulated_reacquisition',split='internal_4fold',
             comparator='random',mode=mode,budget_pct=round(fraction*100),condition=condition,
             queue_size=160 if mode=='global' else 40,slots=round(fraction*(160 if mode=='global' else 40)),
             views=n,species=88,actions=round(p.sum()),grid_points=1814*round(p.sum()),
             old_predictor_required=int(method=='fixed'),bootstrap=DRAWS)
    for j,k in enumerate(LABELS):
        row[k]=values[0,j]
        row[k+'_lo']=a[j];row[k+'_hi']=b[j]
        row['delta_'+k]=diff[0,j]
        row['delta_'+k+'_lo']=lo[j];row['delta_'+k+'_hi']=hi[j]
    row.update(extra(z,ii,p))
    assert np.allclose([row['total_tp'],row['total_fp']],
        z['now'][ii,:2].sum(0)+p@(z['after'][ii,:2]-z['now'][ii,:2]),atol=1.e-8)
    for f in v.FOLDS:
        mass=p[z['fold'][ii]==f].sum()
        row[f'actions_fold_{f}']=mass
        row[f'share_fold_{f}']=mass/p.sum() if p.sum() else 0.
    return row


def write_matrix(z,ii,p,mode,fraction,method,condition):
    rows=[]
    for k in range(3):
        for u in range(3):
            a=(z['before_state'][ii]==k)&(z['after_state'][ii]==u)
            selected=float(p[a].sum())
            unselected=float(a.sum()-selected)
            rows.append(dict(method=method,mode=mode,budget_pct=round(fraction*100),condition=condition,
                from_state=v.STATES[k],to_state_if_restored=v.STATES[u],all_pairs=int(a.sum()),
                selected=selected,unselected=unselected,selected_view_fraction=selected/p.sum() if p.sum() else 0.))
    return rows


def one(z,ii,rank,mode,draws):
    return ss.voi_one(z['sp'][ii],z['fold'][ii],z['now'][ii],z['after'][ii],rank[ii],
                      mode=mode,draws=draws,seed=2026,specimen=z['sid'][ii])


def by_mode(z,mode):
    rows=[];mat=[];allocations=[];pairs=[];detail=[]
    allmask=np.ones(len(z['i']),bool)
    panels={}
    for method in POL:
        parts=[one(z,z['c']==c,z[method],mode,DRAWS) for c in range(1,5)]
        panels[method]=(parts,ss.combine_voi(*parts))
        print('10k G5',mode,method,flush=True)
    # No intervention has zero actions. Use the exact identical before/after
    # mapping to obtain its paired means, with no realizations of labels added.
    unchanged=dict(z,after=z['now'])
    no=[one(unchanged,z['c']==c,z['triage'],mode,DRAWS) for c in range(1,5)]
    panels['none']=(no,ss.combine_voi(*no))
    for b in v.BUDGETS:
        for method in ALL:
            role=method if method!='random' else 'triage'
            parts,total=panels[role]
            tag='random' if method=='random' else 'policy'
            probs=np.zeros(len(allmask))
            for c in range(1,5):
                ii=z['c']==c
                p=alloc(z,ii,method,mode,b)
                probs[ii]=p
                random=panels['triage'][0][c-1][b]['random']
                a=parts[c-1][b][tag]
                rows.append(table_row(mode,b,method,v.CONDS[c],a,random,z,ii,p))
                mat+=write_matrix(z,ii,p,mode,b,method,v.CONDS[c])
                for j in np.flatnonzero(ii):
                    allocations.append(dict(mode=mode,method=method,budget_pct=round(b*100),
                        condition=v.CONDS[c],specimen=z['sid'][j],species=z['sp'][j],fold=z['fold'][j],
                        priority=float(z[method][j]) if method in POL else '',p_select=probs[j]))
            rr=panels['triage'][1][b]['random']
            a=total[b][tag]
            rows.append(table_row(mode,b,method,'four',a,rr,z,allmask,probs))
            mat+=write_matrix(z,allmask,probs,mode,b,method,'four')
            if method!='triage':
                d=panels['triage'][1][b]['policy']-a
                rec=dict(row_key=f'{mode}_vs_{method}_{round(b*100)}',method='triage',comparator=method,
                     version=v.VERSION,track='strict_simulated_reacquisition',split='internal_4fold',mode=mode,
                     condition='four',budget_pct=round(b*100),views=640,species=88,bootstrap=DRAWS)
                for j,k in enumerate(LABELS):
                    rec['delta_'+k]=d[0,j]
                    rec['delta_'+k+'_lo'],rec['delta_'+k+'_hi']=np.quantile(d[1:,j],[.025,.975])
                pairs.append(rec)
    # Rerank within each single fold and the remaining three folds after deletion.
    for f in v.FOLDS:
        for piece,restrict in [('fold',z['fold']==f),('drop',z['fold']!=f)]:
            outputs=ss.combine_voi(*(one(z,(z['c']==c)&restrict,z['triage'],mode,0) for c in range(1,5)))
            for b,obj in outputs.items():
                detail.append(dict(mode=mode,method='triage',subset=piece,fold=f,budget_pct=round(100*b),
                    views=int(restrict.sum()),species=len(set(z['sp'][restrict])),
                    **dict(zip(LABELS,obj['policy'][0])),**dict(zip(['delta_'+n for n in LABELS],obj['delta'][0]))))
    return rows,mat,allocations,pairs,detail


def history():
    # Deliberately isolated archive check, never an input to ranking or model selection.
    cached=v.load(v.L/'historical.npz')
    md=v.meta()
    index={(md['ids'][i],v.CONDS[c]):r for i,c,r in zip(cached['i'],cached['c'],cached['priority'])}
    src=v.R.parent/'spectroflow_repair/tables/voi_outcomes.csv'
    if not src.exists():return []
    with src.open(encoding='utf8') as f:
        records=[r for r in csv.DictReader(f) if r['predictor']=='S' and r['arm']=='complete']
    out=[]
    for mode in MODES:
        vals=[]
        for condition in v.CONDS[1:]:
            rr=[r for r in records if r['condition']==condition]
            def col(k):return np.asarray([r[k] for r in rr])
            def counts(prefix):return np.column_stack([col(prefix+'_tp'),col(prefix+'_fp'),col('ref_count')]).astype(int)
            rank=[index[r['specimen'],condition] for r in rr]
            vals.append(ss.voi_one(col('species'),col('fold'),counts('initial'),counts('restored'),rank,
                     specimen=col('specimen'),mode=mode,draws=0,seed=2026))
        for b,obj in ss.combine_voi(*vals).items():
            out.append(dict(predictor='historical S',track='d814c5b retrospective only',method='fixed',mode=mode,
                budget_pct=round(100*b),views=640,species=88,**dict(zip(LABELS,obj['policy'][0])),
                **dict(zip(['delta_'+n for n in LABELS],obj['delta'][0]))))
    return out


def endpoints(rows,pairs):
    result=[]
    for pct in [10,25,50]:
        ps=[r for r in pairs if r['mode']=='global' and r['budget_pct']==pct]
        target=next(r for r in rows if (r['mode'],r['budget_pct'],r['condition'],r['method'])==('global',pct,'four','triage'))
        refs={'risk':'distance','random':'random','few':'few'}
        def add(name,r,col,file,other):
            result.append(dict(metric=name,value=r[col],source='tables/'+file+'.csv',row_key=r['row_key'],
                 column=col,denominator='88 species / 160 specimens / 640 views',track=r['track'],comparator=other))
        if pct==25:
            add('voi25',target,'f1','voi','absolute')
            add('voi25_fp_delta',target,'delta_total_fp','voi','random')
            add('voi25_fp_upper95',target,'delta_total_fp_hi','voi','random')
        for suffix,method in refs.items():
            a=next(r for r in ps if r['comparator']==method)
            add(f'voi{pct}_vs_{suffix}',a,'delta_f1','voi_paired',method)
    rules=json.loads((v.R/'protocol/criteria.json').read_text(encoding='utf8'))['rules']
    assert {r['key'] for r in rules if r['group']=='G5'}=={r['metric'] for r in result}
    return result


def training():
    folds=[];rows=[]
    for f in v.FOLDS:
        val=json.loads((v.A/f'proxy{f}.json').read_text())
        fit=json.loads((v.A/f'f{f}.json').read_text())
        for rd in val['rounds']:
            for summary in rd['validation']:
                folds.append(dict(outer=f,selected=int(rd['config']['round']==val['selected']['round']),
                    scope='direct 11/11 head-tuning proxy',**rd['config'],objective=rd['objective'],**summary))
        for role,records in [('proxy',val['fits']),('final',fit['models'])]:
            for t in records:
                rows.append(dict(outer=f,role=role,q=t.get('q',''),hold=t.get('hold',''),seed=t['seed'],
                   round=t['config']['round'],inputs=t['inputs'],updates=t['steps'],views=t['training_views'],species=t['species'],
                   device=t['device'],seconds=t['seconds'],peak_bytes=t['peak_bytes'],parameters=t['parameters'],
                   initial_loss=t['trace'][0]['total'],final_loss=t['trace'][-1]['total'],
                   **{'update_'+k:w for k,w in t['updates'].items()},
                   **{'event_'+name:x for name,x in zip(v.EVENTS,t['event_count'])},
                   **{'mean_'+name:x for name,x in zip(v.EVENTS,t['means'])}))
    v.write(v.T/'voi_training.csv',rows)
    v.write(v.T/'voi_selection.csv',folds)


def score():
    tic=time.perf_counter()
    z=fetch()
    evidence(z)
    training()
    hist=history()
    if hist:v.write(v.T/'voi_historical.csv',hist)
    collections=[[],[],[],[],[]]
    for mode in MODES:
        for a,b in zip(collections,by_mode(z,mode)):a.extend(b)
    rows,mat,allocations,pairs,detail=collections
    for p,vals in [(v.T/'voi.csv',rows),(v.T/'events.csv',mat),(v.Q/'voi_allocation.csv',allocations),
                   (v.T/'voi_paired.csv',pairs),(v.T/'voi_folds.csv',detail),(v.T/'voi_endpoints.csv',endpoints(rows,pairs))]:
        v.write(p,vals)
    seeds=[]
    for j,seed in enumerate(v.SEEDS):
        for mode in MODES:
            res=ss.combine_voi(*(one(z,z['c']==c,z['seed_priority'][:,j],mode,0) for c in range(1,5)))
            for b,x in res.items():
                seeds.append(dict(seed=seed,scope='VOI seed only, same ensembled generator',mode=mode,
                    budget_pct=round(b*100),**dict(zip(LABELS,x['policy'][0])),**dict(zip(['delta_'+k for k in LABELS],x['delta'][0]))))
    v.write(v.T/'voi_seeds.csv',seeds)
    print('G5 score done in',time.perf_counter()-tic,'seconds',flush=True)
    import omega_voi_check,omega_voi_plot,omega_voi_notes,omega_voi_interval
    omega_voi_check.run()
    omega_voi_interval.interval()
    omega_voi_plot.plot()
    omega_voi_notes.text()

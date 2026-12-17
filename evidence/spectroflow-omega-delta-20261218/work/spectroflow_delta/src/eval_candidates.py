"""Post-seal probe of individual opportunities on the released physical parent.

Each row uses one isolated, unshifted line rendered against S. The best possible
line is a label-aware diagnostic, never an inference choice. The ranking and
the actual release may use a different centre, suppression or a second line.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from omega_kit import physics as ph
from frozen_geometry import Truth
from om import read
from scipy.stats import rankdata
D=Path(__file__).resolve().parents[1];T=D/'tables';Q=D/'scores';P=D/'predictions'
AX=ph.AXIS

def probe(f,m):
    name='t'+'0123'.replace(str(f),'')+f'_q{f}_strict'
    b=read(D/'cache/obs'/(name+'.npz'),'i c S valid keep grid mu width height cap')
    x=read(P/'core'/f'f{f}.npz','i c y action score simple_score cand_valid cand_mu mu0 mu1 fixed0 fixed1 candidate_indices')
    for k in ('i','c'):np.testing.assert_array_equal(x[k],b[k])
    np.testing.assert_array_equal(x['cand_valid'],b['valid']&~b['keep'])
    mask=x['cand_valid']
    np.testing.assert_allclose(x['cand_mu'][mask],b['mu'][mask],rtol=0,atol=1e-5)
    for k in ('score','simple_score'):assert np.isfinite(x[k][b['valid']]).all()
    truths={i:Truth(m['y'][i],m['ym'][i]) for i in np.unique(b['i'])}
    proposals=[];views=[];anchors=[];pieces=[]
    for j,(i,c) in enumerate(zip(b['i'],b['c'])):
        info=dict(fold=f,row=j,i=int(i),c=int(c),action=x['action'][j],species=str(m['species'][i]),
                  specimen_id=str(m['ids'][i]))
        tr=truths[i]
        s=b['S'][j]
        ref=set(int(AX[t]) for l,r,ix in tr.sections for t in ix)
        old=set(ph.peak_indices(s))
        issued=set(ph.peak_indices(x['y'][j]))
        def evaluation(signal):
            (tp,fp,_),hits,_=tr.evaluate(signal,True)
            assert int(tp)==len(hits)
            return dict(hits),int(fp)
        base,fp=evaluation(s);new,bad=evaluation(x['y'][j])
        hit_pred=set(base.values());new_pred=set(new.values())
        old_full=set(map(int,AX[list(old)]))
        assert set(b['grid'][j,b['keep'][j]])==old
        for k in np.flatnonzero(b['keep'][j]):
            index=int(b['grid'][j,k]);nu=int(AX[index])
            supported=bool(tr.mask[max(0,index-4):index+5].all())
            anchors.append(dict(**info,k=k,nu=nu,score=x['score'][j,k],simple_score=x['simple_score'][j,k],
                supported=int(supported),assigned=int(nu in hit_pred),removed=int(index not in issued),
                still_assigned=int(nu in new_pred),loss_assigned=int(nu in hit_pred and index not in issued)))
        viewsafe=set();top=0;topreg=0;safe_family=0;rerender_fail=0
        def gain(a):
            h,q=evaluation(a)
            return set(h)-set(base),set(base)-set(h),q-fp
        def safe1(gg,ll,ff):
            return bool(gg) and not ll and ff<=0
        for tag in ('fixed0','fixed1'):
            h,l,d= gain(x[tag][j])
            fresh=set(ph.peak_indices(x[tag][j]))-old
            ok=bool(fresh) and all(tr.mask[v] for v in fresh) and safe1(h,l,d)
            if tag=='fixed0':top=int(ok)
            else:topreg=int(ok)
        for k in np.flatnonzero(mask[j]):
            mu=b['mu'][j,k]
            line=ph._single(s,old,float(mu),float(b['width'][j,k]),float(b['height'][j,k]),float(b['cap']))
            rendered=line is not None
            if rendered:
                y,det=line
                supported=bool(tr.mask[int(round((det-180)/2))])
                gg,ll,dfp=gain(y)
                safe=supported and safe1(gg,ll,dfp)
                if safe:viewsafe.update(gg)
            else:
                det=np.nan;supported=False;gg=set();ll=set();dfp=np.nan;safe=False;rerender_fail+=1
            expected=bool(k==x['candidate_indices'][j,0])
            if expected:
                assert abs(float(mu)-x['mu0'][j])<1e-4 and rendered
                np.testing.assert_array_equal(x['fixed0'][j],y)
            proposals.append(dict(**info,k=k,mu=mu,detected=det,rerender=int(rendered),supported=int(supported),
                score=x['score'][j,k],simple_score=x['simple_score'][j,k],chosen_first=int(expected),
                gained='|'.join(str(v) for v in sorted(gg)),lost='|'.join(str(v) for v in sorted(ll)),
                delta_tp=len(gg)-len(ll) if rendered else np.nan,
                delta_fp=dfp,safe=int(safe),safe_first=int(expected and safe)))
            safe_family+=int(safe)
        gained=set(new)-set(base);lost=set(base)-set(new)
        # The order is fixed: insert the first line, then attenuate or add a second line.
        # A swap's second step includes interactions with the first line's background.
        act=int(x['action'][j])
        seq=[('S',base,fp)]
        if act in (2,3,4):
            a0,a1=evaluation(x['fixed1'][j])
            seq.append(('first_line',a0,a1))
        if act==1:seq.append(('suppress',new,bad))
        if act==3:seq.append(('suppress_after_first',new,bad))
        if act==4:seq.append(('second_line',new,bad))
        if act==0:seq.append(('keep',new,bad))
        assert seq[-1][1]==new and seq[-1][2]==bad
        for step,(before,after) in enumerate(zip(seq,seq[1:]),1):
            source,hit0,false0=before;dest,hit1,false1=after
            left=set(hit0);right=set(hit1)
            pieces.append(dict(**info,step=step,component=dest,parent=source,gain=len(right-left),
                loss=len(left-right),net_tp=len(right)-len(left),d_fp=false1-false0,
                gained='|'.join(map(str,sorted(right-left))),lost='|'.join(map(str,sorted(left-right))),
                reassigned=sum(hit0[k]!=hit1[k] for k in left&right)))
        views.append(dict(**info,n_ref=len(ref),reference_misses=len(ref-set(base)),n_templates=int(mask[j].sum()),
            rerender_failures=rerender_fail,safe_templates=safe_family,any_safe=int(safe_family>0),first_template=top,
            reg_template=topreg,missed_after_rank=int(safe_family>0 and not top),
            released_safe=int(safe1(gained,lost,bad-fp)),released_gain=len(gained),released_loss=len(lost),
            released_d_fp=bad-fp,any_safe_recovered=len(viewsafe&gained),safe_identities=len(viewsafe),
            removed=len(old-issued),new_detectors=len(issued-old),removed_match=len(hit_pred&(old_full-set(AX[list(issued)]))),
            removed_false=len((old_full-hit_pred)-set(AX[list(issued)])),
            safe_not_recovered='|'.join(map(str,sorted(viewsafe-gained)))))
    return proposals,views,anchors,pieces

def discrimination(d,col,target):
    truth=d[target].to_numpy(dtype=bool)
    a,b=truth.sum(),(~truth).sum()
    z=d[col].to_numpy()
    if not a or not b:return np.nan
    ranks=rankdata(z,method='average')
    return (ranks[truth].sum()-a*(a+1)/2)/(a*b)

def ranking(g,goal,key):
    """Rank without target support, then score all usable rows and the raw top pick."""
    anchor=goal=='assigned'
    use=g[g.supported==1]
    legal=g if anchor else g[g.rerender==1]
    top=legal.sort_values([key,'k'],ascending=[False,True]).iloc[0] if len(legal) else None
    out=dict(first=int(top[goal]) if top is not None else 0,
             first_idx=int(top.k) if top is not None else -1,
             first_supported=int(top.supported) if top is not None else 0,
             auc=discrimination(use,key,goal))
    return out

def within_view(proposals,anchors,views,save):
    """Pair by query, average within condition within species, resample species within fold."""
    from omega_core import draws
    import pandas as pd
    keys=['fold','row','i','c','species','specimen_id']
    units=views[keys].copy()
    rows=[];comparisons=[];contributions=[]
    for task,frame,target in [('addition',proposals,'safe'),('retention',anchors,'assigned')]:
        items=[]
        for k,z in frame.groupby(keys,sort=False):
            context=dict(zip(keys,k))
            x,y=ranking(z,target,'score'),ranking(z,target,'simple_score')
            r=dict(**context,n=len(z),n_supported=int(z.supported.sum()),
                   n_positive=int(z.loc[z.supported==1,target].sum()),task=task)
            for t,a in [('neural',x),('rule',y)]:
                r.update({t+'_'+c:v for c,v in a.items()})
            r['different_top']=int(x['first_idx']!=y['first_idx'])
            items.append(r)
        allviews=units.merge(pd.DataFrame(items),on=keys,how='left',validate='one_to_one')
        allviews['task']=task
        for col in ('n','n_positive','n_supported','neural_first','rule_first','neural_first_supported','rule_first_supported','different_top'):
            allviews[col]=allviews[col].fillna(0).astype(int)
        if task=='addition':
            # The selected template is the first geometrically valid item, using no scoring mask.
            np.testing.assert_array_equal(allviews.neural_first,views.first_template)
        rows.append(allviews)
        for cond,h in [('clean',allviews[allviews.c==0]),('degraded',allviews[allviews.c>0])]:
            for field in ['auc','first']:
                pair=['neural_'+field,'rule_'+field]
                block=h.copy()
                if task=='retention' and field=='first':
                    block=block[(block.neural_first_supported==1)&(block.rule_first_supported==1)]
                sub=block.dropna(subset=pair).copy()
                if not len(sub):continue
                ix=['fold','species']
                sp=sub.groupby(ix+['c'])[pair].mean().groupby(level=ix).mean().reset_index()
                sp['difference']=sp[pair[0]]-sp[pair[1]]
                contributions.append(sp.rename(columns={pair[0]:'neural',pair[1]:'rule'}).assign(task=task,condition=cond,metric=field))
                n=len(sp)
                if n>1:
                    w=draws(sp.fold.to_numpy())
                    lo,hi=np.quantile(w@sp.difference.to_numpy()/n,[.025,.975])
                else:lo=hi=np.nan
                comparisons.append(dict(task=task,condition=cond,metric=field,views=len(sub),n_total=len(h),
                    species=n,n_top_diff=int(sub.different_top.sum()),neural=sp[pair[0]].mean(),rule=sp[pair[1]].mean(),
                    delta=sp.difference.mean(),lo95=lo,hi95=hi,wins=int((sp.difference>1e-12).sum()),
                    ties=int((abs(sp.difference)<=1e-12).sum()),losses=int((sp.difference< -1e-12).sum()),
                    n_boot=10000,seed=2026,group='available views within species and condition, then conditions, then species'))
    save(pd.concat(rows,ignore_index=True),'candidate_ranks',Q)
    save(pd.concat(contributions,ignore_index=True),'candidate_ranking_species',Q)
    save(comparisons,'candidate_ranking')

def mechanisms(v,save):
    """Aligned contrasts by specimen and corruption. Historical templates exclude other shifts."""
    old=D.parent/'spectroflow_omega'/'scores'
    hist=pd.read_csv(old/'g3_add_menu.csv.gz',usecols=['fold','i','c','arm','top','success'])
    hist=hist[hist.arm=='template'].copy()
    k=['fold','i','c']
    hist['ranked']=hist.top*hist.success
    template=hist.groupby(k).agg(old_safe=('success','max'),old_first=('ranked','max'),old_size=('top','size'))
    was=pd.read_csv(old/'g3_views.csv',usecols=['fold','i','c','tp_S','tp','fp_S','fp','gained','lost','changed'])
    was['old_net_tp']=was.tp-was.tp_S;was['old_net_fp']=was.fp-was.fp_S
    was['old_release']=((was.gained>0)&(was.lost==0)&(was.old_net_fp<=0)).astype(int)
    h=v[v.c>0].merge(template.reset_index(),on=k,how='left',validate='one_to_one').merge(
       was[k+['old_net_tp','old_net_fp','old_release']],on=k,validate='one_to_one')
    assert len(h)==640 and h[['old_safe','old_first','old_size']].notna().all().all()
    h['net_tp']=h.released_gain-h.released_loss
    h['net_fp']=h.released_d_fp
    h['template_count']=h.n_templates-h.rerender_failures
    keys=['template_count','any_safe','first_template','released_safe','net_tp','net_fp']
    oldkeys=['old_size','old_safe','old_first','old_release','old_net_tp','old_net_fp']
    from omega_core import draws
    rows=[]
    for cond,codes in {'degraded':[1,2,3,4],'mask10':[1],'mask25':[2],'snr20':[3],'snr10':[4]}.items():
        part=h[h.c.isin(codes)]
        sp=part.groupby(['fold','species'])[keys+oldkeys].sum().reset_index()
        assert len(sp)==88
        boot=draws(sp.fold.to_numpy())
        for key,other in zip(keys,oldkeys):
            v0=sp[other].to_numpy();v1=sp[key].to_numpy()
            change=v1-v0
            lo,hi=np.quantile(boot@change,[.025,.975])
            rows.append(dict(condition=cond,metric=key,views=len(part),Omega=v0.sum(),Delta=v1.sum(),
                    difference=change.sum(),lo95=lo,hi95=hi,species_larger=int((change>0).sum()),
                    species_smaller=int((change<0).sum()),species_equal=int((change==0).sum()),
                    reference='Omega unshifted template pool and Omega final release',n_boot=10000,seed=2026))
    save(h,'candidate_history_views',Q);save(rows,'candidate_history')
    sp=pd.read_csv(T/'core_species.csv',float_precision='round_trip')
    a=sp[(sp.method=='Delta')&(sp.condition=='degraded')].copy()
    z=sp[sp.condition=='degraded'].pivot(index='species',columns='method',values='f1')
    for method in ('S','W','R2','Simple','Rule','Omega','NoShift'):
        a[method+'_f1']=a.species.map(z[method])
        a['versus_'+method]=a.f1-a[method+'_f1']
    a=a.merge(h.groupby('species')[['any_safe','first_template','reg_template','released_safe',
              'removed_match','removed_false']].sum().reset_index(),on='species',validate='one_to_one')
    assert len(a)==88
    save(a,'degraded_species')

def evaluate(m,save):
    assert (D/'locks/SEALED.json').is_file()
    rows=[probe(f,m) for f in range(4)]
    proposals,v,anchors,pieces=[pd.DataFrame([rec for batch in group for rec in batch]) for group in zip(*rows)]
    assert len(v)==800
    save(proposals,'candidate_templates',Q);save(v,'candidate_views',Q);save(anchors,'candidate_anchors',Q)
    save(pieces,'candidate_components',Q)
    overview=[];quality=[];deciles=[];action=[];decomp=[]
    scopes={'clean':(0,),'degraded':(1,2,3,4),'mask10':(1,),'mask25':(2,),'snr20':(3,),'snr10':(4,)}
    for cond,codes in scopes.items():
        sub=v[v.c.isin(codes)]
        seq=pieces[pieces.c.isin(codes)]
        assert seq.net_tp.sum()==sub.released_gain.sum()-sub.released_loss.sum()
        assert seq.d_fp.sum()==sub.released_d_fp.sum()
        for (act,stage),part in seq.groupby(['action','component']):
            decomp.append(dict(condition=cond,action=act,component=stage,views=len(part),species=part.species.nunique(),
                **part[['gain','loss','net_tp','d_fp','reassigned']].sum().to_dict()))
        old=anchors[anchors.c.isin(codes)]
        ns=proposals[proposals.c.isin(codes)]
        for act,z in [('all',sub),*list(sub.groupby('action'))]:
            a=z.drop(columns=['fold','row','i','c','action','species','specimen_id','safe_not_recovered']).sum().to_dict()
            a.update(condition=cond,action=act,views=len(z),species=z.species.nunique(),
                     missed_at_release=int(((z.any_safe==1)&(z.released_gain==0)).sum()))
            action.append(a)
            if act=='all':
                overview.append(dict(**a,anchor_detected=len(old),anchor_matched=old.assigned.sum(),
                    anchor_removed=old.removed.sum(),anchor_matched_removed=old.loss_assigned.sum(),
                    template_rows=len(ns),supported_rows=ns.supported.sum(),
                    ranking_retention=z.first_template.sum()/z.any_safe.sum() if z.any_safe.sum() else np.nan))
        for mode,frame,label in [('retention',old,'assigned'),('addition',ns,'safe')]:
            frame=frame[frame.supported==1].copy()
            for key in ('score','simple_score'):
                if not len(frame):continue
                d=frame.assign(decile=np.ceil(10*frame[key].rank(method='average',pct=True)).astype(int).clip(1,10))
                for rank,part in d.groupby('decile'):
                    deciles.append(dict(condition=cond,task=mode,score=key,decile=int(rank),n=len(part),
                        species=part.species.nunique(),min_score=part[key].min(),max_score=part[key].max(),
                        positive=part[label].sum(),fraction=part[label].mean()))
                first=frame.sort_values(['fold','row',key,'k'],ascending=[True,True,False,True]).drop_duplicates(['fold','row'])
                quality.append(dict(condition=cond,task=mode,score=key,rows=len(frame),views=len(first),
                    species=frame.species.nunique(),positive=frame[label].sum(),prevalence=frame[label].mean(),
                    auroc=discrimination(frame,key,label),first_positive=first[label].sum(),top_precision=first[label].mean(),
                    scope='Restricted to supported rows for ranking diagnostics only. No model received target masks.'))
    save(overview,'candidate_funnel');save(action,'candidate_actions');save(quality,'candidate_discrimination')
    save(decomp,'candidate_decomposition')
    save(deciles,'candidate_deciles')
    within_view(proposals,anchors,v,save)
    mechanisms(v,save)
    print('G3 candidate diagnostic',len(proposals),'individual rerenders and',len(anchors),'anchor peaks',flush=True)

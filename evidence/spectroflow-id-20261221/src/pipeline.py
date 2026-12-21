"""Glue between the proposal network, the action simulator and both decisions.
No task-specific superclass or external project import is necessary.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import softmax
from sup_menu import build_menu, peak_indices, select
from optiqual_route import quality,RISK_FIELDS,EVENTS,fit_risk,consequences
from toppush_union_dp import DecisionPanel,fit_arbiter,predict_ensemble
SEEDS=(2026,2027,2028)

@dataclass
class Draft:
    menu:object
    risk_x:np.ndarray
    other:np.ndarray
    summary:dict
    guard_sup:bool=False
    design:object=None
    sup_control:object=None

def _match_line(pool,line):
    i=np.flatnonzero((pool.family==line.family)&~pool.keep &
       (pool.mu==line.center)&(pool.width==line.width)&(pool.height==line.height))
    if not len(i):raise ValueError('line disappeared')
    return i[0]

def propose(S,experts,pool,pred,route,cap,*,no_sup=False,no_shift=False,
            block_noise=False,physical_order=False,shift_options=None,t_scores=None,retrieval_reserve=False,
            effect=None,companion=None,guard_sup=False,ordinary_third=False,keep_sup=False,trace_third=False,
            pre=None, hierarchy=None, mode=None, marginal=False, menu_head=None, cached=None,
            force_third=None,sup_control=None):
    """One visible X. S and experts must be the very same inputs as in build_pool."""
    if sup_control is not None and (not guard_sup or hierarchy is None or mode!='full'):
        raise ValueError('blended SUP needs cross-fitted risks and full donor-conditioned hierarchy')
    x,m=pool.inputs['ir'],pool.inputs['observed'];h,c=quality(x,m)
    r2=experts.get('R2')
    if r2 is None:raise ValueError('scoped R2 required')
    opened=route.decide(h,c) and not block_noise
    kp=np.asarray(pred['keep_probability'])
    rank=pool.simple if physical_order else pred['rank']
    if mode is not None:
        if mode not in ('full','no_ir') or hierarchy is None or hierarchy.mode!=mode:
            raise ValueError('condition/fit mismatch')
        cond=getattr(pool,'condition',None)
        if cond is None and hasattr(pool,'condition'):raise ValueError('missing scoped donor IR')
        if mode=='full' and cond is not None and not physical_order:
            # Apply the conditional-minus-uniform increment on top of the common legacy prior.
            dx=cond.local_x-cond.uniform_local
            rank=rank+.42*dx[:,2]+.23*dx[:,1]
    props=pool.proposals(kp,rank,None if no_shift else pred['shift_probs'])
    if retrieval_reserve and not physical_order and not ordinary_third:
        for field,source in [('reserve','reserve_score')]:
            props[field]={(a.family,a.center,a.width,a.height):float(pred[source][j])
                          for a,j in zip(props['lines'],np.flatnonzero(pool.inputs['valid']&~pool.keep),strict=True)}
    from sup_effect import nominate
    sup_info={}
    if no_sup:props['keep_prob']=None
    elif hierarchy is not None:
        choice,sup_info=hierarchy.propose(pre)
        if not keep_sup:props['keep_prob']=choice or None
    elif effect is not None:
        choice,sup_info=nominate(S,props['keep_prob'],effect,companion,h,c)
        if not keep_sup:props['keep_prob']=choice
    base=np.asarray(S,float)
    # Default: priority for eligible R2 within T; otherwise minimum edit among T0.
    # Same T choice for the full and the linear arbiter. It cannot force publication.
    score={k:-float(np.mean(abs(np.asarray(y)-base))) for k,y in experts.items()}
    if opened:score['R2']=1.
    if t_scores is not None:score.update(t_scores)
    menu=cached if cached is not None else build_menu(S,cap=cap,t0={k:y for k,y in experts.items() if k!='R2'},
           r2=r2,allow_noise=opened,t_scores=score,shift_options=shift_options,trace_third=trace_third or marginal,**props)
    design=None; marginal_x=np.zeros(4)
    if marginal and menu.third_objects:
        import menu_model as mm
        design=mm.encode(pool,menu.spectra[:5],menu.third_objects,mode)
        if menu_head is not None:
            output=menu_head.predict(design)
            win=0 if ordinary_third else int(np.argmax(mm.score(output)))
            if force_third is not None:
                win=next(i for i,y in enumerate(menu.third_choices) if np.array_equal(y,force_third))
            marginal_x=output[win]
            if win or cached is not None:
                choice=menu.third_objects[win]
                ys=menu.spectra.copy(); templ=menu.templates.copy(); acts=list(menu.actions)
                ys[5]=choice.shifted.spectrum;templ[5]=choice.template.spectrum
                acts[5]=replace(acts[5],addition=choice,
                        added=tuple(sorted(set(peak_indices(ys[5]))-set(peak_indices(ys[0])))))
                menu=replace(menu,spectra=ys,templates=templ,actions=tuple(acts))
    if not trace_third and menu_head is not None:
        menu=replace(menu,third_objects=(),third_choices=())
        design=None
    px={int(j):float(k) for j,k in zip(pool.index[pool.keep],kp[pool.keep])}
    state=np.asarray(pred['state_probs'],float)
    add=pool.inputs['valid']&~pool.keep
    ex=np.stack(list(experts.values()))
    spread=float(ex.std(0).mean())
    v=np.zeros((6,len(RISK_FIELDS)));a=np.zeros((6,4+3+2+9+6+2))
    selector_x=np.zeros((6,6))
    for slot in np.flatnonzero(menu.allowed):
        action=menu.actions[slot];ys=menu.spectra[slot]
        diff=abs(ys-base)
        v[slot,:12]=[h,c,len(px),len(peak_indices(ys)),diff.mean(),len(action.removed),
                 len(action.added),max((px[k] for k in action.removed),default=0.),
                 max((base[k] for k in action.removed),default=0.),
                 np.mean(abs(ex-ys),axis=1).mean(),1.-state[2],spread]
        a[slot, min(slot,3)]=1.
        a[slot,4:7]=state
        a[slot,7:9]=[action.source=='T_noise',diff.max()]
        if slot==2 and sup_info:
            info=sup_info[action.removed[0]]
            a[slot,18:24]=info[:6]
            if len(info)>6:selector_x[slot]=info[6:]
        if slot>=3:
            ad=action.addition;idx=_match_line(pool,ad.line)
            a[slot,9:18]=[pred[k][idx] for k in ('rank','recovery_probability','gain','margin','rank_sd')]+[
                ad.shift.step/8.,abs(ad.shift.step)/8.,(ad.shifted.detected-ad.center)/8.,pool.simple[idx]]
            if retrieval_reserve and not physical_order:
                a[slot,24:]=[pred['reserve_score'][idx]-np.mean(np.asarray(pred['reserve_score'])[add]),
                             pred['relative_reserve_sd'][idx]]
    v[2,12:18]=a[2,18:24]
    v[5,18:22]=marginal_x
    a=np.c_[np.delete(a,np.s_[18:24],axis=1),selector_x]
    vals=np.asarray(pred['recovery_probability'])[add]
    mm=np.diff(np.r_[False,~m,False].astype(int))
    gaps=np.flatnonzero(mm<0)-np.flatnonzero(mm>0)
    summary=dict(ir_coverage=c,ir_roughness=h,donor_disagreement=spread,anchor_support=float(np.mean(list(px.values()))) if px else 0.,
         candidate_count=int(add.sum()),add_probability=float(vals.max(initial=0.)),
         add_uncertainty=float(np.asarray(pred['rank_sd'])[add].mean()) if len(vals) else 0.,
         gap_fraction=1.-c,longest_gap=float(gaps.max(initial=0)/len(m)),
         pred_empty=state[0],pred_false=state[1],pred_hit=state[2])
    if not np.isfinite(v).all() or not np.isfinite(a).all():raise ValueError('bad draft')
    return Draft(menu,v,a,summary,guard_sup,design,sup_control)

def risk_rows(draft,lab):
    """Only for a held-out training specimen. Supervise all eligible responses."""
    t=lab.menu_targets(draft.menu)
    base=np.flatnonzero(t['hits'][0])
    scores=t['retrieval']
    rows=[]
    for j in np.flatnonzero(draft.menu.allowed)[1:]:
        harm=bool(scores[0]>.5 and scores[j]<=.5) if np.isfinite(scores[[0,j]]).all() else np.nan
        rows.append((min(int(j),3),draft.risk_x[j],
                     consequences(base,np.flatnonzero(t['hits'][j]),t['fp'][0],t['fp'][j],harm)))
    return rows

def risk_fit(rows,allowed):
    """rows: sequence of (TRAINING species, risk_rows)."""
    out={}
    for j in (1,2,3):
        q=[(sp,x,t) for sp,items in rows for slot,x,t in items if j==slot]
        if not q:continue
        sp,x,y=zip(*q)
        out[j]=fit_risk(dict(zip(RISK_FIELDS,np.asarray(x).T)),y,sp,allowed)
    return out

def features(draft,risks):
    z=np.zeros((6,len(EVENTS)+1)); known=np.zeros((6,1))
    for j in np.flatnonzero(draft.menu.allowed)[1:]:
        est=risks.get(min(int(j),3))
        if est is not None:
            z[j,:-1]=est.predict(dict(zip(RISK_FIELDS,draft.risk_x[j,:,None])))[0]
            known[j]=est.has_flip
            if not est.has_flip:z[j,-2]=0.
            z[j,-1]=1.
    x=np.c_[draft.risk_x,draft.other,known,z];x[~draft.menu.allowed]=0.
    return x

def crossfit_risks(drafts,labels,species,groups,allowed):
    """Cross-fit conditional consequence scores *inside* a training panel.
    All drafts must already be predictions out of fold for the given specimen.
    """
    sp=np.asarray(species);g=np.asarray(groups)
    if not len(sp)==len(drafts)==len(labels)==len(g) or set(sp)-set(allowed) or len(set(g))<2:
        raise ValueError('bad risk training split')
    if any(len(set(g[sp==a]))!=1 for a in set(sp)):raise ValueError('species crosses risk roles')
    rows=[(s,risk_rows(d,l)) for s,d,l in zip(sp,drafts,labels)]
    xs=[None]*len(rows)
    for k in np.unique(g):
        fitted=risk_fit([r for i,r in enumerate(rows) if g[i]!=k],set(sp[g!=k]))
        for i in np.flatnonzero(g==k):xs[i]=features(drafts[i],fitted)
    return np.stack(xs),risk_fit(rows,allowed)

def panel_from_labels(species,t):
    """t is a [N][5] list of Labeler.menu_targets, in locked condition order."""
    if len(t)!=len(species) or not all(len(b)==5 for b in t):raise ValueError('complete panel required')
    r=max(len(b[0]['ref_mask']) for b in t)
    h=np.zeros((len(t),5,6,r),bool);mask=np.zeros((len(t),r),bool)
    for i,b in enumerate(t):
        n=len(b[0]['ref_mask']);mask[i,:n]=b[0]['ref_mask']
        for j,z in enumerate(b):
            if not np.array_equal(z['reference_cm'],b[0]['reference_cm']):raise ValueError('identity mismatch')
            h[i,j,:,:n]=z['hits']
    stack=lambda key:np.array([[q[key] for q in b] for b in t])
    return DecisionPanel(species,stack('valid'),stack('fp'),h,mask,stack('retrieval'))

def fit_heads(x,panel,**settings):
    return {arm:[fit_arbiter(x,panel,seed=s,linear=arm=='Simple',**settings) for s in SEEDS]
            for arm in ('IDPlus','Simple')}

def sup_margin(x,*,hierarchy_mix,loss_cost,last_cost,flip_cost):
    """A4 decision score on one nominated SUP. Uses predictions, never labels.

    The two paths refer to the SAME physical intervention. The second loss
    penalty is incremental severity for losing the final hit. A missing flip
    target contributes no evidence: normalize over supported sources alone.
    This is a decision surrogate, not a calibrated error guarantee.
    """
    costs=np.array([loss_cost,last_cost,flip_cost],float)
    if not 0 < hierarchy_mix < 1 or not np.isfinite(costs).all() or (costs<0).any():
        raise ValueError('invalid SUP risk mixture')
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<len(RISK_FIELDS)+len(EVENTS)+2 or not np.isfinite(x).all():
        raise ValueError('invalid SUP features')
    pred=x[-len(EVENTS)-1:]
    if not pred[-1]:return -np.inf
    # See features(): front is RISK_FIELDS, tail is flip_known, EVENTS, head_present.
    meta=pred[[EVENTS.index(k) for k in ('saved_fp_no_loss','loses_reference','loses_last','retrieval_flip')]]
    local=x[[RISK_FIELDS.index(k) for k in ('sup_saved','sup_loss','sup_last','sup_flip')]]
    known=np.array([x[-len(EVENTS)-2],x[RISK_FIELDS.index('sup_flip_known')]])
    w=np.array([1.-hierarchy_mix,hierarchy_mix])
    if not np.isin(known,[0.,1.]).all():raise ValueError('invalid SUP flip support')
    blend=w@np.stack([meta,local])
    if known.any():
        blend[3]=np.dot(w*known,[meta[3],local[3]])/np.dot(w,known)
    else:
        blend[3]=0.
    return float(blend[0]-blend[1:]@costs)

def effective(draft,x):
    # At both fit and deployment, the same training-only risks restrict SUP.
    allowed=draft.menu.allowed.copy()
    if allowed[2] and draft.guard_sup:
        control=getattr(draft,'sup_control',None)
        if control is None:
            r=x[2,-(len(EVENTS)+1):]
            # Original A3 restriction.
            allowed[2]=bool(r[-1] and r[0]>2.*r[1]+r[2])
        else:
            allowed[2]=sup_margin(x[2],**control)>0.
    return allowed

def release(draft,risks,heads,*,without_sup=False):
    """Deploy one view. No gallery, references, species, queue or group identifiers."""
    fx=features(draft,risks)
    v=effective(draft,fx)
    # A type unseen by all three heads is unavailable, including in capacity.
    if all(hasattr(a,"trained_kinds") for a in heads):
        seen=np.logical_and.reduce([a.trained_kinds for a in heads])
        v[1:] &= seen[[0,1,2,2,2]]
    if without_sup:v[2]=False
    scores,slots=predict_ensemble(heads,fx[None],v[None])
    j=select(replace(draft.menu,allowed=v),scores[0])
    if int(slots[0])!=j:raise ValueError('inconsistent decision')
    ys=draft.menu.spectra[j].copy()
    u=scores[0][v];p=softmax(u);m=np.sort(u)
    x=dict(draft.summary,peak_count=len(peak_indices(ys)),
           top_margin=float(m[-1]-m[-2]) if len(m)>1 else 0.,
           top_entropy=float(-(p*np.log(p.clip(1.e-15))).sum()))
    return dict(spectrum=ys,no_shift=draft.menu.templates[j].copy(),action=j,logits=scores[0],eligible=v,
                voi_x=x)

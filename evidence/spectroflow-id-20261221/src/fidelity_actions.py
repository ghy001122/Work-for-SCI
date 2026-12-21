"""Read-only audit of frozen, high-fidelity predictions. No selection or veto.

Rows are complete five-view training-validation panels. A retrieval value of
-1 means no legal gallery. Safety on those rows means observed geometry only.
Physical opportunities use ALL six slots of the ordinary-third comparator.
Eligible opportunities use its post-gate slots AND require that the full arm
can publish slot 5. Eligibility of ADD depends on trained kind, not line rank.
SUP effects and NoShift effects are paired hard releases, never re-optimized.
"""
from collections import defaultdict
import numpy as np
from marginal import _geometry
from sup_menu import sup_pool

ARMS=('IDPlus','K','OrdinaryThird','BlockedSUP','KeepSUP','NoShift')
MASKS=('physical','eligible')
EVENTS=('third_changed','third_released','sup_candidates','sup_safe_candidates',
        'sup_mixed','sup_offered','sup_safe_offered','sup_admitted','sup_safe_admitted',
        'sup_released','sup_unnominated','sup_gated_out','sup_not_selected',
        'shift_changed','shift_detected_changed','shift_hit_set_changed')
COUNTS=tuple(f'{a}_{k}_{s}' for a in MASKS for k in ('rescue','identity')
             for s in ('options','nominated','admitted','released'))

def _check(ok,msg):
    if not ok: raise ValueError(msg)

def _ret(lab,x):
    if lab.gallery is None:return np.full(len(x),-1,int)
    return (lab.gallery.values(x)[1]>.5).astype(int)

def _idx(seq,y):
    for i,z in enumerate(seq):
        if np.array_equal(z,y):return i
    raise ValueError('nominee missing from legal competition')

def record(row,draft,out):
    """Score one view after inference with audit=True, without inspecting other views."""
    lab=row.label
    m=draft.menu
    full=out['IDPlus']
    ordinary=out['OrdinaryThird']
    om=ordinary['menu']
    j=int(full['action'])
    valid=full['eligible']
    _check(not row.view or lab.gallery is None, 'gallery outside clean views')
    _check(np.array_equal(om.allowed[:5],m.allowed[:5]) and
           np.array_equal(om.spectra[:5],m.spectra[:5]),'ordinary prefix changed')
    _check(np.array_equal(full['no_shift'],m.templates[j]),'NoShift must be same action')
    _check(out['BlockedSUP']['action']!=2,'SUP comparator not blocked')
    z=dict(sid=str(row.sid),sp=str(row.sp),block=str(row.block),view=int(row.view),
           nref=len(lab.reference_cm),query=int(lab.gallery is not None))
    for a in ARMS:
        if a=='K': slot,y=0,m.spectra[0]
        elif a=='NoShift':slot,y=j,full['no_shift']
        else:
            t=out[a];slot=int(t['action']);y=t['spectrum']
            menu=t.get('menu',m)
            _check(t['eligible'][slot] and np.all(t['eligible']<=menu.allowed) and
                   np.array_equal(menu.spectra[slot],y),'invalid shadow action')
        s=lab.score(y)
        z.update({a+'_act':slot,a+'_hits':','.join(map(str,sorted(s.hits))),
                  a+'_tp':int(s.tp),a+'_fp':int(s.fp),a+'_ret':int(_ret(lab,[y])[0])})
    ad=m.actions[j].addition
    z.update(shift_changed=int(not np.array_equal(full['spectrum'],full['no_shift'])),
             shift_detected_changed=int(ad is not None and ad.shifted.detected!=ad.template.detected),
             shift_hit_set_changed=int(z['IDPlus_hits']!=z['NoShift_hits']),
             shift_step_cm=int(ad.shift.step) if ad is not None else 0)

    # Batched re-detection on the original scoring support. Bitsets are exact
    # reference identities. All changes, including reassignments, are retained.
    choices=m.third_choices
    _check(bool(m.allowed[5])==bool(choices)==bool(om.allowed[5]),
           'third-choice trace missing, call predict(audit=True)')
    _check(not choices or np.array_equal(om.spectra[5],choices[0]),'ordinary third drift')
    sup=[v.spectrum for v in sup_pool(m.spectra[0])]
    _check(len(sup)==m.n_sup,'SUP pool mismatch')
    x=np.asarray([*om.spectra,*sup,*choices],float)
    bits,n=_geometry(lab,x)
    fp=n-np.array([b.bit_count() for b in bits])
    top=_ret(lab,x)
    loss=np.array([bool(bits[0]&~b) for b in bits]) | (top<top[0])
    safe=(~loss)&(fp<=fp[0])
    sr=slice(6,6+len(sup))
    saved=safe[sr]&(fp[sr]<fp[0])
    good=bool(m.allowed[2] and saved[_idx(sup,m.spectra[2])])
    z.update(sup_candidates=len(sup),sup_safe_candidates=int(saved.sum()),
             sup_mixed=int(saved.any() and loss[sr].any()),sup_offered=int(m.allowed[2]),
             sup_safe_offered=int(good),sup_admitted=int(valid[2]),
             sup_safe_admitted=int(good and valid[2]),sup_released=int(j==2),
             sup_unnominated=int(bool(sup) and not m.allowed[2]),
             sup_gated_out=int(m.allowed[2] and not valid[2]),
             sup_not_selected=int(valid[2] and j!=2),
             third_changed=int(not np.array_equal(om.spectra[5],m.spectra[5])),
             third_released=int(j==5),third_candidates=len(choices))
    ix=_idx(choices,m.spectra[5]) if choices else None
    start=6+len(sup)
    for tag,mask in [('physical',om.allowed),('eligible',ordinary['eligible'])]:
        covered=0
        for k in np.flatnonzero(mask):covered|=bits[k]
        possible=safe[start:] & (tag=='physical' or bool(valid[5]))
        extra=possible & np.array([bool(b&~covered) for b in bits[start:]],bool)
        rescue=possible & (top[start:]==1) & ~np.any(top[:6][mask]==1)
        for what,v in [('identity',extra),('rescue',rescue)]:
            key=tag+'_'+what
            picked=ix is not None and bool(v[ix])
            z[key+'_options']=int(v.sum())
            z[key+'_nominated']=int(picked)
            z[key+'_admitted']=int(picked and valid[5])
            z[key+'_released']=int(picked and j==5)
    return z

def _read(rows):
    out=[]; seen=set(); owners={}; groups={}; ids=defaultdict(set)
    for raw in rows:
        z={k:str(raw[k]) for k in ('sp','sid','block')}
        sid=z['sid'];sp=z['sp']
        _check(all(v.strip() for v in z.values()),'empty key')
        for k in ('view','query','nref','third_candidates','shift_step_cm',*EVENTS,*COUNTS):
            z[k]=int(raw[k])
            if k!='shift_step_cm':_check(z[k]>=0,'negative count')
        key=(sid,z['view'])
        _check(key not in seen and z['view'] in range(5),'repeated or unknown view')
        seen.add(key)
        _check(owners.setdefault(sid,(sp,z['nref']))==(sp,z['nref']) and
               groups.setdefault(sp,z['block'])==z['block'],'inconsistent species or reference')
        _check(z['query'] in (0,1) and (z['view']==0 or not z['query']),'query scope')
        for a in ARMS:
            for suffix in ('_tp','_fp','_act','_ret'):
                z[a+suffix]=int(raw[a+suffix])
            t=raw[a+'_hits']
            hits=[int(k) for k in t.split(',')] if t else []
            z[a+'_hits']=set(hits)
            ids[sid].update(hits)
            _check(len(set(hits))==len(hits)==z[a+'_tp'] and len(ids[sid])<=z['nref'] and
                z[a+'_fp']>=0 and z[a+'_act'] in range(6) and
                z[a+'_ret'] in ((0,1) if z['query'] else (-1,)), 'invalid outcome or gallery')
        j=z['IDPlus_act']
        _check(z['NoShift_act']==j and z['K_act']==0 and z['BlockedSUP_act']!=2 and
               z['sup_released']==int(j==2) and z['third_released']==int(j==5),'action mismatch')
        _check(z['sup_released']<=z['sup_admitted']<=z['sup_offered']<=int(z['sup_candidates']>0)
               and z['sup_safe_candidates']<=z['sup_candidates'],'SUP flow mismatch')
        for tag in MASKS:
            for what in ('identity','rescue'):
                k=tag+'_'+what
                options=z[k+'_options']
                _check(options<=z['third_candidates'] and
                       (what!='rescue' or z['query'] or not options) and
                       z[k+'_released']==z[k+'_nominated']*(j==5) and
                       z[k+'_released']<=z[k+'_admitted']<=z[k+'_nominated']<=int(options>0),
                       'third slot flow mismatch')
        out.append(z)
    _check(out and len(out)==5*len(owners),'need complete five-view panels')
    return sorted(out,key=lambda r:(r['block'],r['sp'],r['sid'],r['view']))

def _mean(vals):
    return sum(vals)/len(vals) if vals else None

def _group(rows,fn):
    result=defaultdict(list)
    for r in rows:result[fn(r)].append(r)
    return result

def _dist(rows):
    return dict(views=len(rows),specimens=len({r['sid'] for r in rows}),
                species=len({r['sp'] for r in rows}),blocks=len({r['block'] for r in rows}))

def _rates(rows,a):
    f1=[];mfp=[];top=[];mtp=[]
    for g in _group(rows,lambda r:(r['sp'],r['view'])).values():
        tp=sum(r[a+'_tp'] for r in g)
        fp=sum(r[a+'_fp'] for r in g)
        den=tp+fp+sum(r['nref'] for r in g)
        f1.append(2*tp/den if den else 1.)
        mfp.append(fp/len(g));mtp.append(tp/len(g))
        ret=[r[a+'_ret'] for r in g if r['query']]
        if ret:top.append(_mean(ret))
    return dict(tp=sum(r[a+'_tp'] for r in rows),fp=sum(r[a+'_fp'] for r in rows),
                macro_tp_per_specimen=_mean(mtp),macro_fp=_mean(mfp),f1=_mean(f1),top1=_mean(top))

def _contrast(rows,a):
    """Actual IDPlus minus an alternative. Identity union is within the requested panel."""
    def hits(arm):return {(r['sid'],k) for r in rows for k in r[arm+'_hits']}
    full,old=hits('IDPlus'),hits(a)
    q=[r for r in rows if r['query']]
    new=_rates(rows,'IDPlus');base=_rates(rows,a)
    return dict({k:new[k]-v if v is not None else None for k,v in base.items()},
        gained_identities=len(full-old),lost_identities=len(old-full),
        last_hits_lost=sum(bool(r[a+'_tp']) and not r['IDPlus_tp'] for r in rows),
        lost_any_view_identity=sum(bool(r[a+'_hits']-r['IDPlus_hits']) for r in rows),
        corrected=sum(r['IDPlus_ret']>r[a+'_ret'] for r in q) if q else None,
        broken=sum(r['IDPlus_ret']<r[a+'_ret'] for r in q) if q else None)

def _panel(rows):
    q=[r for r in rows if r['query']]
    support={k:_dist([r for r in rows if r[k]]) for k in EVENTS+COUNTS}
    counts={k:sum(r[k] for r in rows) for k in
            ('third_candidates','sup_candidates','sup_safe_candidates',*COUNTS)}
    if not q:
        for tab in (counts,support):
            for k in tab:
                if '_rescue_' in k:tab[k]=None
    sup=[r for r in rows if r['sup_released']]
    effects={}
    for a in ('K','BlockedSUP','KeepSUP'):
        def loss(r):
            return bool(r[a+'_hits']-r['IDPlus_hits']) or r['IDPlus_ret']<r[a+'_ret']
        effects[a]=dict(safe_saved=_dist([r for r in sup if not loss(r) and r['IDPlus_fp']<r[a+'_fp']]),
                        harmed=_dist([r for r in sup if loss(r)]),
                        observed_gallery=_dist([r for r in sup if r['query']]),
                        paired_delta=_contrast(sup,a))
    d=dict(panel=_dist(rows),gallery=_dist(q),support=support,counts=counts,
           rates={a:_rates(rows,a) for a in ARMS},sup_release_vs=effects,
           full_minus={a:_contrast(rows,a) for a in ARMS[1:]})
    for a,delta in d['full_minus'].items():
        units=[_contrast(g,a) for g in _group(rows,lambda r:r['sp']).values()]
        for metric in ('f1','top1','tp','fp'):
            v=[x[metric] for x in units if x[metric] is not None]
            delta[metric+'_species_up']=sum(t>0 for t in v) if v else None
            delta[metric+'_species_down']=sum(t<0 for t in v) if v else None
    return d

def summarize(rows):
    """Accept dicts or CSV DictReader text. No per-event tests or multiplicative pseudo-N."""
    rows=_read(rows)
    def report(g):
        return dict(clean=_panel([r for r in g if not r['view']]),
                    degraded=_panel([r for r in g if r['view']]))
    return dict(**report(rows),blocks={k:report(g) for k,g in _group(rows,lambda r:r['block']).items()})

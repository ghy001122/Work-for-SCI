"""Omega G3 post-seal evidence. Every counterfactual is scored on real spectra.

No training or outer decisions here. Referee endpoints are kept separate
from grid reachability and from the historical fixed Loose experiment.
"""
from omega_g3_uq import O,P,A,T,L,SF,SP,META,CONDS,read,load,scored_refs,assoc,AX,Truth,phy,score_uq
from omega_upstream import paths
import numpy as np
import pandas as pd
import itertools,sys,os
from scipy.signal import find_peaks
from pathlib import Path

ARMS=('template','half','full','reg')
def encode(items):
    return '|'.join(map(str,sorted(items)))
def counts(y,tr):
    (t,b,e),pairs,unmatched=tr.evaluate(y,True)
    return dict(pairs),int(b),float(np.sqrt(e)),tuple(unmatched)
def score(y,tr):
    truth,pred,hits,graph=assoc(y,tr,8)
    fp=len(pred)-len(hits);n=len(truth)
    f1=2*len(hits)/(len(pred)+n) if n+len(pred) else 1.
    return dict(hit=hits,tp=len(hits),fp=fp,n=n,f1=f1,pred=pred,graph=graph)
def class_position(tr,basehits,mu):
    """Determine the fixed localization target before rendering any new arm."""
    if not np.isfinite(mu):return 'no_proposal',np.nan
    k=int(np.rint((mu-180.)/2))
    if not 0<=k<len(AX) or not tr.mask[k]:return 'no_support',np.nan
    available=[int(AX[r]) for _,_,truth in tr.sections for r in truth
               if AX[r] not in basehits and abs(AX[r]-mu)<=16.]
    if len(available)==0:return 'no_target',np.nan
    if len(available)>1:return 'multiple',np.nan
    return 'unique',available[0]
def lines(s,base,mu,width,height,valid,cap):
    raw=phy.legacy_lines(s,base,mu,width,valid,cap)
    bank={}
    for line in raw:
        bank.setdefault(line.family,{})[line.source]=line
    for k in np.flatnonzero(valid):
        if k not in bank or 'template' not in bank[k]:
            y=phy.render_line(s,mu[k],width[k],height[k],cap)
            if y is None:raise ValueError('flagged template failed to render')
            bank.setdefault(k,{})['template']=phy.Line(k,mu[k],width[k],height[k],source='template')
        assert abs(bank[k]['template'].height-height[k])<1.e-6
    return bank
def weak(base,det):
    """Recover zero-displacement aliases and rejected weak shifts explicitly."""
    dx=[];wt=[]
    for h in (6,7,4):
        ix,prop=find_peaks(base[h],prominence=0.)
        p=prop['prominences'];u=AX[ix]-det
        q=np.flatnonzero((p>0)&(p<.1)&(abs(u)<=8))
        if len(q):
            k=q[np.argmax(p[q])]
            dx.append(u[k]);wt.append(p[k])
    return float(np.average(dx,weights=wt)) if wt else 0.
def render_family(s,base,mu,width,height,delta,cap,record):
    tpl=phy.render_line(s,mu,width,height,cap)
    assert tpl is not None
    physical=weak(base,tpl[1])
    if abs(physical)<1.e-8:physical=0.
    centers=dict(template=mu,half=mu+.5*physical,full=mu+physical,
                 reg=float(np.clip(mu+np.clip(delta,-8.,8.),180.,1428.)))
    out={}
    for kind,v in centers.items():
        if kind in record:assert abs(v-record[kind].center)<1.e-6
        pair=tpl if kind=='template' else phy.render_line(s,v,width,height,cap)
        yy,det=pair if pair is not None else (s,np.nan)
        out[kind]=dict(y=yy,det=det,mu=v,ok=pair is not None)
    return out
def fixed_rows(key,tr,s,k,reason,target,arms):
    empty=dict(y=s,det=np.nan,mu=np.nan,ok=False)
    base=arms.get('template',empty)
    t=score(base['y'],tr)
    rows=[]
    for name in ARMS:
        rec=arms.get(name,empty)
        cand=score(rec['y'],tr)
        ref_center=rec['mu'] if rec['ok'] else base['mu']
        ref_det=rec['det'] if rec['ok'] else base['det']
        graph_diff=cand['graph']!=t['graph']
        assert graph_diff or cand['tp']==t['tp']
        old=set(t['hit']);new=set(cand['hit'])
        rows.append(dict(key,arm=name,family=k,category=reason,local_target=target,
              template_mu=base['mu'],mu=rec['mu'],detected=rec['det'],published=int(rec['ok']),
              invalid=int(k>=0 and not rec['ok']),continuous_ae=abs(target-ref_center),
              discrete_ae=abs(target-ref_det),template_ae=abs(target-base['mu']),
              continuous_gain=abs(target-ref_center)-abs(target-base['mu']),
              detected_gain=abs(target-ref_det)-abs(target-base['det']),
              tp=cand['tp'],fp=cand['fp'],truth=cand['n'],f1=cand['f1'],
              delta_tp=cand['tp']-t['tp'],delta_fp=cand['fp']-t['fp'],
              changed_parameter=int(k>=0 and base['mu']!=rec['mu']),
              changed_spectrum=int(not np.array_equal(rec['y'],base['y'])),
              changed_detected=int(cand['pred']!=t['pred']),changed_graph=int(graph_diff),
              changed_edges=int(cand['graph'][1]!=t['graph'][1]),
              changed_count=int(len(cand['pred'])!=len(t['pred'])),
              changed_pairs=int(cand['hit']!=t['hit']),changed_identity=int(new!=old),
              changed_f1=int(cand['f1']!=t['f1']),hits=encode(new),gained=encode(new-old),lost=encode(old-new),
              n_gained=len(new-old),n_lost=len(old-new)))
    return rows
def historical():
    path=O.parents[1]/'review of GPT/SF-Omega-Final/reference/historical_hard537_for_score_only.csv'
    h=pd.read_csv(path)
    keys={k.lower():k for k in h.columns}
    col=lambda names:next(keys[k] for k in names if k in keys)
    ref=col(('reference_cm','nu','reference','ref_cm','reference_cm1','peak_cm'))
    if 'specimen' in keys or 'specimen_id' in keys:
        names=h[col(('specimen','specimen_id'))].astype(str)
    else:names=META['ids'][h[col(('i','index'))].astype(int)]
    out={(str(i),int(r)) for i,r in zip(names,h[ref])}
    assert len(out)==537 and set(i for i,_ in out)<=set(META['ids'])
    return out

def historical_flow():
    """Historical 208 releases, embedded in their own 640-view Loose run."""
    old=SF/'results/g3'
    fixed=pd.read_csv(old/'fixed_summary.csv').rename(columns={'TP':'fixed_tp','FP':'fixed_fp'})
    whole=pd.read_csv(old/'full_summary.csv')[['arm','views','TP','FP','macro_fp','F1']]
    a=fixed.merge(whole,on='arm',validate='one_to_one')
    a['track']='SpectroFlow bc5a4c9'
    b=pd.read_csv(O.parent/'spectroflow_repair/tables/g3_fixed_summary.csv')
    b=b[b.arm.isin(['template','half','full','reg','cfm','ot'])].copy()
    b['track']='Repair d814c5b'
    keys=['track','arm','n','specimens','species','fixed_tp','fixed_fp','gained','lost','net',
          'unique_gain','unique_loss','views','TP','FP','macro_fp','F1']
    h=pd.concat([a[keys],b[keys]],ignore_index=True)
    h['parent']='Loose'
    h['comparator']='same historical template'
    assert (h.n==208).all() and (h.views==640).all() and (h.gained-h.lost==h.net).all()
    h.to_csv(T/'g3_historical_208.csv',index=False)
def one_fold(f):
    d=read(P/f'core/f{f}.npz','i c y S D R1 R2 action family kind center detected mu width height valid family_logit shift name'.split())
    name=str(d['name'])
    assert set(d['i'])==set(np.flatnonzero(META['fold']==f))
    assert len(set(zip(d['i'],d['c'])))==len(d['i'])==200
    raw=read(paths(name)['shared'],['i','c','bases','amp'])
    assert np.array_equal(raw['i'],d['i']) and np.array_equal(raw['c'],d['c'])
    cap=float(raw['amp'])
    refs=scored_refs(d,{f})
    views=[];ident=[];fixed=[];cands=[];release=[]
    for j,(i,c) in enumerate(zip(d['i'],d['c'])):
        tr=refs[i];s=d['S'][j];y=d['y'][j];base=raw['bases'][j]
        action=int(d['action'][j]);family=int(d['family'][j]);kind=str(d['kind'][j])
        key=dict(fold=f,j=j,i=int(i),c=int(c),species=META['species'][i],specimen=META['ids'][i],
                 condition=CONDS[int(c)])
        sh,sfp,srmse,sfalse=counts(s,tr);yh,yfp,yrmse,yfalse=counts(y,tr)
        assert score(s,tr)['hit']==sh and score(y,tr)['hit']==yh
        gained=set(yh)-set(sh);lost=set(sh)-set(yh);retained=set(yh)&set(sh)
        shifts={r for r in retained if sh[r]!=yh[r]}
        nt=sum(len(p) for _,_,p in tr.sections)
        assert len(yh)-len(sh)==len(gained)-len(lost)
        views.append(dict(key,slot=action,kind=kind,family=family,truth=nt,tp_S=len(sh),tp=len(yh),fp_S=sfp,fp=yfp,
                rmse_S=srmse,rmse=yrmse,gained=len(gained),lost=len(lost),retained=len(retained),
                delta_tp=len(gained)-len(lost),delta_fp=yfp-sfp,changed=int(not np.array_equal(s,y)),
                new=encode(gained),removed=encode(lost),retained_refs=encode(retained),reassigned=encode(shifts),
                S_spurious=encode(sfalse),omega_spurious=encode(yfalse)))
        if c==0:continue
        ex=[counts(d[k][j],tr)[0] for k in ('D','R1','R2')]
        mu=d['mu'][j].astype('d');w=d['width'][j].astype('d');h=d['height'][j].astype('d')
        valid=d['valid'][j].astype(bool);fl=d['family_logit'][j];shift=d['shift'][j]
        assert np.isfinite(fl[valid]).all() and np.isfinite(shift[valid]).all()
        use=np.flatnonzero(valid);chosen=int(use[np.argmax(fl[use])]) if len(use) else -1
        reason,target=class_position(tr,sh,mu[chosen] if chosen>=0 else np.nan)
        # The localization membership is frozen using the unshifted center
        # and K. Only now compare variants for the common first family.
        legacy=lines(s,base,mu,w,h,valid,cap)
        top={};published_tpl=yh;replaced=yh;regonly=set();reverse=set()
        anyhit=set();firsthit=set();regcandidate=set();safehit=set();topsafe=set()
        tplfp=yfp;swapped=False
        for k in use:
            forms=render_family(s,base,mu[k],w[k],h[k],shift[k],cap,legacy[k])
            if k==chosen:top=forms
            for arm,form in forms.items():
                if not form['ok']:
                    cands.append(dict(key,k=k,arm=arm,top=int(k==chosen),valid=0,score=fl[k],
                         center=form['mu'],detected=np.nan,success=0,gained='',lost='',delta_tp=0,delta_fp=0))
                    continue
                matched,fp,_,_=counts(form['y'],tr)
                new=set(matched)-set(sh);gone=set(sh)-set(matched)
                anyhit.update(matched)
                if k==chosen:firsthit.update(matched)
                if k==chosen and arm=='reg':regcandidate.update(matched)
                support=bool(tr.mask[int(round((form['det']-180)/2))])
                if support and bool(new) and not gone and fp<=sfp:
                    safehit.update(new)
                    if k==chosen:topsafe.update(new)
                cands.append(dict(key,k=k,arm=arm,top=int(k==chosen),valid=1,score=fl[k],
                     center=form['mu'],detected=form['det'],supported=int(support),
                     success=int(support and bool(new) and not gone and fp<=sfp),
                     gained=encode(new),lost=encode(gone),delta_tp=len(matched)-len(sh),delta_fp=fp-sfp))
            if action>=2 and family==k:
                assert kind in ARMS and forms[kind]['ok']
                assert abs(forms[kind]['mu']-d['center'][j])<1.e-4
                assert forms[kind]['det']==d['detected'][j]
                assert np.allclose(forms[kind]['y'],y,rtol=1.e-5,atol=1.e-6)
                published_tpl,tfp,_,_=counts(forms['template']['y'],tr)
                if kind=='reg':
                    replaced=published_tpl;regonly=set(yh)-set(replaced);reverse=set(replaced)-set(yh)
                    swapped=True;tplfp=tfp
                release.append(dict(key,slot=action,kind=kind,k=k,reg=int(kind=='reg'),
                    template_mu=mu[k],center=d['center'][j],detected=d['detected'][j],
                    template_hit=encode(published_tpl),published_hit=encode(yh),
                    gain_over_template=encode(set(yh)-set(published_tpl)),
                    loss_vs_template=encode(set(published_tpl)-set(yh)),
                    new_over_both=encode(set(yh)-set(published_tpl)-set(sh)),delta_fp=yfp-tfp))
        if action>=2:
            assert family in use and swapped==(kind=='reg')
        fixed.extend(fixed_rows(key,tr,s,chosen,reason,target,top))
        for r in [int(AX[t]) for _,_,v in tr.sections for t in v]:
            ident.append(dict(key,nu=r,S=sh.get(r,0),omega=yh.get(r,0),
               D=ex[0].get(r,0),R1=ex[1].get(r,0),R2=ex[2].get(r,0),
               slot=action,kind=kind,family=family,changed_location=int(r in shifts),
               any_ADD=int(r in anyhit),first_family=int(r in firsthit),first_reg=int(r in regcandidate),
               safe_new=int(r in safehit),safe_new_top=int(r in topsafe),
               template_instead_of_reg=replaced.get(r,0),reg_only=int(r in regonly),reverse=int(r in reverse)))
    print('G3_SCORE',f,len(views),len(ident),len(fixed),len(cands),flush=True)
    return views,ident,fixed,cands,release

def bootstrap(panel):
    frame=panel[['fold','species']].drop_duplicates().sort_values(['fold','species'])
    assert len(frame)==88 and (frame.groupby('fold').size()==22).all()
    rng=np.random.default_rng(2026)
    idx=np.hstack([rng.integers(q*22,(q+1)*22,(10000,22)) for q in range(4)])
    order=frame.species.to_list()
    def compare(a,b,metric,ref,model):
        numer=np.asarray(a.reindex(order,fill_value=0),float)
        denom=np.asarray(b.reindex(order,fill_value=0),float) if b is not None else None
        def point(n,d,axis=0):
            if d is None:return n.sum(axis=axis)
            return np.divide(n.sum(axis=axis),d.sum(axis=axis),out=np.full_like(n.sum(axis=axis),np.nan),where=d.sum(axis=axis)>0)
        boot=point(numer[idx],None if denom is None else denom[idx],1)
        ok=np.isfinite(boot)
        lo,hi=np.quantile(boot[ok],[.025,.975]) if ok.any() else [np.nan,np.nan]
        r=dict(model=model,reference=ref,metric=metric,estimate=float(point(numer,denom)),
               lower=lo,upper=hi,valid_draws=int(ok.sum()),species=88)
        for f in range(4):
            take=frame.fold.to_numpy()==f
            for prefix,mask in [('fold',take),('without',~take)]:
                r[prefix+str(f)]=float(point(numer[mask],None if denom is None else denom[mask]))
        return r
    return compare

def aggregates(view,ids,fixed,candidates,actions,hist):
    sub=view[view.c>0].copy()
    assert len(sub)==640 and not sub.duplicated(['i','c']).any()
    keys=['specimen','nu']
    assert (ids.groupby(keys).size()==4).all() and (ids.groupby(keys).c.nunique()==4).all()
    ids['historical']=[(i,int(n)) in hist for i,n in zip(ids.specimen,ids.nu)]
    ids['current']=ids.groupby(keys)[['D','R1','R2']].transform('max').eq(0).all(axis=1)
    for k in ('S','omega','template_instead_of_reg'):ids[k+'_hit']=ids[k]>0
    u=ids.groupby(['fold','species','i']+keys).agg(
       historical=('historical','first'),current=('current','first'),S=('S_hit','any'),omega=('omega_hit','any'),
       preselected=('first_family','any'),reachable=('any_ADD','any'),first_reg=('first_reg','any'),
       safe_new=('safe_new','any'),safe_new_top=('safe_new_top','any'),
       n_views=('omega_hit','sum'),released_template=('template_instead_of_reg_hit','any'),
       gained_reg=('reg_only','any'),reverse=('reverse','any')).reset_index()
    assert u.historical.sum()==537
    u['omega_only']=u.omega&~u.S;u['S_only']=u.S&~u.omega;u['both']=u.S&u.omega
    summary=[]
    for name,g in [('historical',u[u.historical]),('same_track',u[u.current]),('all',u)]:
        for f,a in [('all',g),*list(g.groupby('fold'))]:
            summary.append(dict(denominator=name,fold=f,n=len(a),views=4*len(a),
                 specimens=a.specimen.nunique(),species=a.species.nunique(),
                 S=int(a.S.sum()),omega=int(a.omega.sum()),omega_only=int(a.omega_only.sum()),
                 S_only=int(a.S_only.sum()),both=int(a.both.sum()),untouched=int((~a.S&~a.omega).sum()),
                 recovered_specimens=a[a.omega].specimen.nunique(),recovered_species=a[a.omega].species.nunique(),
                 gross_view_hits=int(a.n_views.sum()),reachable=int(a.reachable.sum()),preselected=int(a.preselected.sum()),
                 reachable_new_over_S=int((a.safe_new&~a.S).sum()),preselected_new_over_S=int((a.safe_new_top&~a.S).sum()),
                 first_reg=int(a.first_reg.sum()),unique_over_all_templates=int((a.omega&~a.released_template).sum())))
    ident_table=pd.DataFrame(summary)
    ident_table['row_key']=ident_table.denominator+'|'+ident_table.fold.astype(str)
    ident_table.to_csv(T/'g3_identity_summary.csv',index=False)
    u.to_csv(A/'g3_identities.csv',index=False)
    ids.to_csv(A/'g3_reference_peaks.csv.gz',index=False,compression='gzip')
    view.to_csv(A/'g3_views.csv',index=False)
    fixed.to_csv(A/'g3_shift_views.csv.gz',index=False,compression='gzip')
    actions.to_csv(A/'g3_release_swaps.csv',index=False)
    candidates.to_csv(A/'g3_add_menu.csv.gz',index=False,compression='gzip')
    compare=bootstrap(sub);paired=[]
    for metric in ('delta_tp','delta_fp','gained','lost'):
        paired.append(compare(sub.groupby('species')[metric].sum(),None,metric,'S','Omega'))
    paired.append(compare(u[u.historical].groupby('species').omega.sum(),None,'hard537','zero','Omega'))
    paired.append(compare(u.groupby('species').gained_reg.sum(),None,
                          'shift_release_unique','released template substitution','released reg ADD'))
    paired.append(compare(u.groupby('species').reverse.sum(),None,
                          'reverse_template_only','released reg ADD','released template substitution'))
    recovery=[]
    for scope,g in [('clean',view[view.c==0]),('degraded',sub),('all',view)]:
        for group,a in [('all',g),*list(g.groupby('kind'))]:
            for f,j in [('all',a),*list(a.groupby('fold'))]:
                assert j.delta_tp.sum()==j.gained.sum()-j.lost.sum()
                recovery.append(dict(scope=scope,kind=group,fold=f,n=len(j),species=j.species.nunique(),
                       specimens=j.specimen.nunique(),edits=j.changed.sum(),TP_S=j.tp_S.sum(),TP=j.tp.sum(),
                       FP_S=j.fp_S.sum(),FP=j.fp.sum(),net_tp=j.delta_tp.sum(),delta_fp=j.delta_fp.sum(),
                       n_gained=j.gained.sum(),n_lost=j.lost.sum(),retained=j.retained.sum(),
                       retention=j.retained.sum()/max(1,j.tp_S.sum()),
                       gained_species=j.loc[j.gained>0,'species'].nunique(),lost_species=j.loc[j.lost>0,'species'].nunique()))
    out=pd.DataFrame(recovery)
    out['row_key']=out.scope+'|'+out.kind+'|'+out.fold.astype(str)
    out['track']='Omega released';out['comparator']='S'
    out.to_csv(T/'recovery.csv',index=False)
    mech=[]
    for arm,g in fixed.groupby('arm'):
        group=g.groupby('species')
        for field in ('delta_tp','delta_fp','continuous_gain','detected_gain'):
            paired.append(compare(group[field].sum(),None if field.startswith('delta') else group[field].count(),
                                  field,'template',arm))
        for f,a in [('all',g),*list(g.groupby('fold'))]:
            cnt=a.groupby(['species','c'])[['tp','fp','truth']].sum()
            z=cnt.sum(axis=1)
            r=dict(arm=arm,fold=f,n=len(a),species=a.species.nunique(),specimens=a.specimen.nunique(),
                 proposed=int((a.family>=0).sum()),valid=int(a.published.sum()),invalid=int(a.invalid.sum()),
                 tp=a.tp.sum(),fp=a.fp.sum(),delta_tp=a.delta_tp.sum(),delta_fp=a.delta_fp.sum(),
                 f1=np.where(z>0,2*cnt.tp/z.clip(lower=1),1.).mean(),
                 macro_fp=a.groupby(['species','c']).fp.mean().mean(),continuous_mae=a.continuous_ae.mean(),
                 discrete_mae=a.discrete_ae.mean(),delta_mae=a.continuous_gain.mean(),delta_discrete=a.detected_gain.mean())
            for col in ('no_proposal','no_target','multiple','no_support','unique'):r[col]=int((a.category==col).sum())
            for col in list(a.filter(regex='^changed_').columns)+['n_gained','n_lost']:r[col]=int(a[col].sum())
            mech.append(r)
    shift=pd.DataFrame(mech)
    shift['row_key']=shift.arm+'|'+shift.fold.astype(str)
    shift['track']='fixed family';shift['comparator']='template'
    shift.to_csv(T/'shift.csv',index=False)
    pairs=pd.DataFrame(paired);pairs.to_csv(T/'g3_paired.csv',index=False)
    swap=dict(reg_views=int((sub.kind=='reg').sum()),all_ADD_views=int((sub.slot>=2).sum()),
              unique_reg_over_template=int(u.gained_reg.sum()),unique_template_over_reg=int(u.reverse.sum()),
              unique_over_both=int(ids[(ids.reg_only==1)&(ids.S==0)].drop_duplicates(keys).shape[0]),
              gains=int(ids.reg_only.sum()),losses=int(ids.reverse.sum()),
              unique_across_all_views=int((u.omega&~u.released_template).sum()),
              reverse_across_all_views=int((u.released_template&~u.omega).sum()))
    swap['row_key']='single row'
    pd.DataFrame([swap]).to_csv(T/'g3_swap.csv',index=False)
    # Distinct identities gained in the same officially released regression
    # ADD versus replacing it by its own template. Other views are unchanged.
    h=pd.DataFrame(summary).iloc[0]
    r=out[(out.scope=='degraded')&(out['kind']=='all')&(out.fold=='all')].iloc[0]
    q=shift[(shift.arm=='reg')&(shift.fold=='all')].iloc[0]
    metrics=[('net_tp',r.net_tp,'recovery','degraded|all|all','net_tp',640,'released','S'),
        ('hard537',h.omega,'g3_identity_summary','historical|all','omega',537,'released','historical D/R1/R2 misses'),
        ('shift_mae_diff',q.delta_mae,'shift','reg|all','delta_mae',int(q['unique']),'fixed family','template'),
        ('shift_net_tp',q.delta_tp,'shift','reg|all','delta_tp',640,'fixed family','template'),
        ('shift_release_unique',swap['unique_reg_over_template'],'g3_swap','single row','unique_reg_over_template',
          swap['reg_views'],'released reg ADD','its template')]
    endpoints=pd.DataFrame(metrics,columns=['metric','value','source','row_key','column','denominator','track','comparator'])
    endpoints['source']='tables/'+endpoints.source+'.csv'
    endpoints.to_csv(T/'g3_endpoints.csv',index=False)
    print(endpoints.to_string(index=False))

def test():
    from omega_g3_uq import test as uqtest
    uqtest()
    s=np.zeros(625,'f')
    base=np.zeros((8,625),'f');base[6,65]=.06
    m=np.array([300.,400.]);w=np.array([9.,10.]);h=np.array([.12,.12]);valid=np.array([True,True])
    rec=lines(s,base,m,w,h,valid,.3)
    forms=render_family(s,base,300.,9.,.12,6.,.3,rec[0])
    ref=np.zeros_like(s);ref[66]=.6
    tr=Truth(ref,np.ones(625,bool))
    target=class_position(tr,{},300.)
    assert target==('unique',312)
    assert class_position(tr,{312:310},300.)[0]=='no_target'
    x=fixed_rows({},tr,s,0,*target,forms)
    assert x[-1]['delta_tp']==1 and x[-1]['continuous_gain']==-6
    assert len(fixed_rows({},tr,s,-1,'no_proposal',np.nan,{}))==4
    bad=dict(forms);bad['reg']=dict(y=s,det=np.nan,mu=302.,ok=False)
    failed=fixed_rows({},tr,s,0,*target,bad)[-1]
    assert failed['invalid']==1 and failed['continuous_gain']==0 and failed['tp']==0
    ref[58]=.4;tr=Truth(ref,np.ones(625,bool))
    assert class_position(tr,{},300.)[0]=='multiple'
    print('SYNTHETIC_G3_MECHANISMS_OK',flush=True)
def launch():
    assert (O/'locks/SEALED.json').is_file() and (L/'complete.json').is_file()
    hist=historical()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=int(os.environ.get('G3_WORKERS','2'))) as workers:
        results=list(workers.map(one_fold,range(4)))
    frames=[pd.DataFrame(sum(r,[])) for r in zip(*results)]
    if frames[-1].empty:frames[-1]=pd.DataFrame(columns=['fold','j','i','c','species','specimen','slot','kind','k','reg'])
    aggregates(*frames,hist)
    historical_flow()
    score_uq()
    from omega_g3_figure import draw
    draw()
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    elif sys.argv[1:]==['score']:launch()
    else:raise SystemExit('Use test or score')

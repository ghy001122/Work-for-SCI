"""Donor-scale transfer diagnostics. Run after SEALED.json.

Keep one fixed F specification (round 1, three seeds), preserve every
held-out view and never select a model or a threshold from these outcomes.
"""
from om import O,P,V,T,W,L,cache,read,paths,meta,train,fitgrp,fold,role,scopes
from omega_kit import physics as ph
from omega_g3_uq import Truth,scored_refs
from scipy.special import expit
from functools import lru_cache
import numpy as np
import pandas as pd
import sys

A=O/'scores'
EXT=O.parents[1]/'runs/RPA-Former-Final/cache'
@lru_cache(maxsize=15)
def stats(t):
    """Use actual F normalization. Raw counts are a descriptive shadow only."""
    import torch
    z=torch.load(W/('F'+t)/'r1_2026.pt',map_location='cpu',weights_only=True)
    m,s=(a.numpy()[[7,8,16]] for a in z['stats']['family'])
    fit=[]
    for name in train(t):
        x=read(cache('F',name),'family family_valid')
        fit.append(x['family'][x['family_valid']][:,[7,8,16]])
    values=np.vstack(fit).astype(float)
    # A single-group F was trained on two 11-species banks.
    n=max(11,(len(t)-1)*22)
    observed=np.rint(values[:,1]*n)
    hits=np.rint(values[:,0]*observed)
    raw=np.column_stack([hits,observed])
    np.testing.assert_allclose(values.mean(0),m,atol=1.e-5)
    np.testing.assert_allclose(values.std(0).clip(1.e-4),s,atol=1.e-5)
    return m,s,raw.mean(0),raw.std(0).clip(1.e-4)

def assess(anchor,forms,tr):
    """Same safe-any event as make_train.labels, with unknown status preserved."""
    (_,f0,_),pairs,_=tr.evaluate(anchor,True)
    hits=set(dict(pairs))
    result={}
    for k,variants in forms.items():
        tally=[]
        for r,y,det in variants:
            if not tr.mask[int((det-180)/2)]:
                tally.append((r,None))
                continue
            (_,fp,_),pr,_=tr.evaluate(y,True)
            tally.append((r,int(hits<set(dict(pr)) and fp<=f0)))
        success=any(v==1 for _,v in tally)
        known=success or bool(tally) and all(v is not None for _,v in tally)
        direct=dict(tally).get(4)
        result[k]=(int(success),int(known),int(direct==1),int(direct is not None))
    return result

def proposals(raw,j,legal):
    """Replicate nine physical grid points and the two fixed weak-peak shifts."""
    s=raw['smooth'][j];base=raw['bases'][j];mu=raw['nu'][j,0];v=raw['valid'][j,0]
    cap=float(raw['amp']);w=raw['width'][j]
    old=set(ph.peak_indices(s));forms={}
    for l in ph.legacy_lines(s,base,mu,w,v,cap):
        k=l.family
        grid=[(r,mu[k]+2*r-8) for r in range(9)] if l.source=='template' else [(9 if l.source=='half' else 10,l.center)]
        for r,cen in grid:
            out=ph._single(s,old,cen,l.width,l.height,cap)
            if out is not None:forms.setdefault(k,[]).append((r,*out))
    assert set(forms)==set(np.flatnonzero(legal))
    return forms

def source(name,check=False):
    t=fitgrp(name);n=len(t)*22
    d=read(paths(name)['shared'],'i c panel smooth bases amp width')
    d.update(read(paths(name)['a0'],'nu valid'))
    md=meta()
    fit=read(paths(name)['upstream'],'fit')['fit']
    cols=np.unique(md['sp'][fit])
    assert len(cols)==n
    assert not (d['panel'][:,:,~np.isin(np.arange(88),cols)]!=0).any()
    if n<=44:
        menus=read(cache('Hmenus',name),'1_family_logit 1_template_valid')
        x=read(cache('F',name),'i c family_valid family')
        valid=menus['1_template_valid'];logit=menus['1_family_logit']
        assert np.array_equal(x['family_valid'],valid)
        lbl=read(cache('F_labels',name),'family_safe family_known render_safe render_known')
        pairs=np.stack([lbl['family_safe'],lbl['family_known'],lbl['render_safe'][:,:,4],lbl['render_known'][:,:,4]],axis=-1)
    else:
        assert (L/'SEALED.json').is_file()
        x=read(P/('external' if n==88 else 'core')/('f%s.npz'%name.split('_')[1][1:]),'i c r1_valid r1_logit S')
        assert np.array_equal(x['S'],d['smooth'])
        valid=x['r1_valid'];logit=x['r1_logit']
    assert valid.dtype==bool and np.isfinite(logit[valid]).all()
    assert all(np.array_equal(d[k],x[k]) for k in ('i','c'))
    obs={}
    if n==88:
        ids=read(paths(name)['upstream'],'ids')['ids']
        data=read(EXT/'external_truth.npz','ids species wave observation raman mask')
        assert len(data['ids'])==736 and set(ids)==set(data['ids']) and len(ids)==394
        for a,sid in enumerate(data['ids']):
            obs.setdefault(sid,[]).append((str(data['species'][a]),int(data['wave'][a]),str(data['observation'][a]),Truth(data['raman'][a],data['mask'][a])))
    elif n==66 or check:
        refs=scored_refs(x,{int(name.split('_')[1][1:])})
    m,sd,rm,rs=stats(t)
    coverage=(d['panel']!=0).sum(-1)
    hits=(d['panel']>0).sum(-1)
    rates=np.stack([hits/coverage.clip(1),coverage/n,coverage==0],axis=-1).astype('f')
    if n<=44:np.testing.assert_allclose(rates[valid],x['family'][valid][:,[7,8,16]],atol=1.e-6)
    outside=abs((rates-m)/sd)>5.
    shadow=abs((np.stack([hits,coverage],axis=-1)-rm)/rs)>5.
    inputs=[];events=[]
    for j,(i,c) in enumerate(zip(d['i'],d['c'])):
        ks=np.flatnonzero(valid[j])
        key=dict(block=name,bank=n,fit_bank=max(11,n-22),row=j,
                 c=int(c),i=int(i),specimen=str(ids[i]) if n==88 else str(md['ids'][i]))
        if n==88:targets=obs[key['specimen']]
        else:targets=[(str(md['species'][i]),0,'',refs[i] if n==66 or check else None)]
        if n>=66 or check:forms=proposals(d,j,valid[j])
        chosen=ks[np.argmax(logit[j,ks])] if len(ks) else None
        wave_set={a[1] for a in targets}
        inputs.append(dict(key,species=targets[0][0],n_obs=len(targets),valid=len(ks),top=chosen,
                     **{'w'+str(w):int(w in wave_set) for w in [532,780,785]}))
        for species,wave,oid,tr in targets:
            if tr is not None:sc=assess(d['smooth'][j],forms,tr)
            for k in ks:
                values=sc[k] if n>=66 else tuple(map(int,pairs[j,k]))
                if check:assert sc[k]==values,(name,j,k,sc[k],values)
                success,known,direct,assessed=values
                events.append(dict(key,observation=oid,wave=wave,species=species,n_obs=len(targets),
                    k=k,top=int(k==chosen),hit_count=hits[j,k],seen_count=coverage[j,k],
                    hit_rate=hits[j,k]/max(1,coverage[j,k]),support=coverage[j,k]/n,empty=int(rates[j,k,2]),
                    clipped_hit=int(outside[j,k,0]),clipped_support=int(outside[j,k,1]),
                    clipped_empty=int(outside[j,k,2]),clipped_any=int(outside[j,k].any()),
                    shadow_hit=int(shadow[j,k,0]),shadow_seen=int(shadow[j,k,1]),
                    logit=float(logit[j,k]),probability=float(expit(logit[j,k])),
                    known=known,safe=success if known else np.nan,
                    direct_known=assessed,template=direct if assessed else np.nan))
        if check and j>=2:break
    print('BANK',name,len(inputs),len(events),flush=True)
    return pd.DataFrame(inputs),pd.DataFrame(events)

def summarize(v,g,key):
    # Unique query families for the bank itself. Error rates use every assayed
    # observation, with a separate duplicate-insensitive specimen mean.
    h=g.drop_duplicates(['block','row','k'])
    e=g[g.known==1].copy()
    first=g[g.top==1]
    e['brier']=(e.safe-e.probability)**2
    by_spec=e.groupby('specimen').brier.mean()
    top=first[first.known==1]
    return dict(key,queries=len(v),observations=int(v.n_obs.sum()) if not key.get('wave') else len(v),
         panels=v.block.nunique(),specimens=v.specimen.nunique(),
         species=v.species.nunique(),multi_wave_specimens=v.loc[v.n_obs>1,'specimen'].nunique(),
         n_with_family=(v.valid>0).sum(),unique_panelfamilies=len(h),family_observations=len(g),
         support=h.support.mean(),hit_rate=h.hit_rate.mean(),no_support=h['empty'].mean(),
         clip_hit=h.clipped_hit.mean(),clip_support=h.clipped_support.mean(),
         clip_unknown=h.clipped_empty.mean(),clip_any=h.clipped_any.mean(),
         shadow_clip_hit=h.shadow_hit.mean(),shadow_clip_seen=h.shadow_seen.mean(),
         known=len(e),unknown=len(g)-len(e),positive=int(e.safe.sum()),score=e.probability.mean(),
         precision=e.safe.mean(),brier=e.brier.mean(),constant=e.safe.var(ddof=0),
         brier_equal_specimen=by_spec.mean(),valid_top=len(top),unknown_top=len(first)-len(top),
         positive_top=int(top.safe.sum()),precision_top=top.safe.mean(),
         precision_top_equal_specimen=top.groupby('specimen').safe.mean().mean(),
         template_top_known=int(first.direct_known.sum()),template_top_hit=int(first.template.sum()),
         template_top_precision=first.template.mean())

def tables(v,g):
    rows=[]
    for n,h in v.groupby('bank'):
        q=g[g.bank==n]
        if n<88:
            for scope,select in [('all',lambda z:z.c>=0),('degraded',lambda z:z.c>0),('clean',lambda z:z.c==0)]:
                rows.append(summarize(h[select(h)],q[select(q)],dict(bank=n,scope=scope,wave=0)))
        else:
            for cohort in [303,305]:
                r=q if cohort==305 else q[~q.specimen.isin(['R250003','R250132'])]
                a=h if cohort==305 else h[~h.specimen.isin(['R250003','R250132'])]
                for wave in (0,532,780,785):
                    y=r if not wave else r[r.wave==wave]
                    b=a if not wave else a[a['w'+str(wave)]==1]
                    rows.append(summarize(b,y,dict(bank=n,scope='external'+str(cohort),wave=wave)))
                for mask,key in [(lambda z:z.n_obs>1,'repeat'),(lambda z:z.n_obs==1,'single')]:
                    rows.append(summarize(a[mask(a)],r[mask(r)],dict(bank=n,scope=key+str(cohort),wave=0)))
    frame=pd.DataFrame(rows)
    frame.to_csv(T/'g3_bank.csv',index=False)
    rows=[summarize(h,g[g.block==name],dict(block=name,bank=int(h.bank.iloc[0]))) for name,h in v.groupby('block')]
    pd.DataFrame(rows).to_csv(T/'g3_bank_blocks.csv',index=False)
    print(frame[['bank','scope','wave','support','clip_support','shadow_clip_seen','brier','precision_top','template_top_precision']].to_string(index=False))

def history():
    bank=pd.read_csv(V/'tables/g3_bank.csv')
    cal=pd.read_csv(V/'tables/g3_calibration.csv')
    rows=[]
    for model,panel,field in [('historical','original','covered_count'),('refit','refit_same','covered_fraction')]:
        z=bank[(bank.model==model)&(bank.panel=='original_candidates')&(bank.field==field)]
        broad=bank[(bank.model==model)&(bank.panel=='all_legal')&(bank.field==field)]
        assert len(z)==4
        a=cal[(cal.panel==panel)&(cal.event=='direct')&(cal.estimator=='raw_direct')]
        for scope in ('degraded','clean'):
            group=a[a.scope==scope].set_index('subset')
            u=group.loc['candidates'];q=group.loc['first']
            rows.append(dict(track='Repair',model=model,field=field,fit_bank=44,bank=66,scope=scope,
                       all_legal=broad.n.sum(),legal_clip_n=broad.clipped.sum(),legal_clip_rate=broad.clipped.sum()/broad.n.sum(),
                       all_candidates=z.n.sum(),support_all=np.average(z.outer_mean,weights=z.n)/(66 if model=='historical' else 1),
                       clip_support_all=z.clipped.sum()/z.n.sum(),clip_limit=6,
                       n=u.n,unknown=u.unknown,probability=u.pred,brier=u.brier,
                       precision=u.observed,n_top=q.n,top_precision=q.observed))
    pd.DataFrame(rows).to_csv(T/'g3_bank_historical.csv',index=False)

def main():
    if sys.argv[1:]==['test']:
        source('t0_q1',check=True)
        print('TRAINING_SIDE_TEST_OK')
        return
    assert (L/'SEALED.json').is_file()
    if sys.argv[1:]==['score']:
        names=[role(t,q) for size in [1,2] for t in scopes(size) for q in '0123' if q not in t]
        names+=[role(fold(q),q,'strict') for q in range(4)]+['t0123_q4']
        vs,gs=zip(*(source(n) for n in names))
        v=pd.concat(vs,ignore_index=True);g=pd.concat(gs,ignore_index=True)
        assert len(v[v.bank==88])==394 and v.loc[v.bank==88,'n_obs'].sum()==736
        v.to_csv(A/'g3_bank_inputs.csv.gz',index=False,compression='gzip')
        g.to_csv(A/'g3_bank_events.csv.gz',index=False,compression='gzip')
    elif sys.argv[1:]==['replay']:
        v=pd.read_csv(A/'g3_bank_inputs.csv.gz',float_precision='round_trip');g=pd.read_csv(A/'g3_bank_events.csv.gz',dtype={'observation':str},float_precision='round_trip')
        np.testing.assert_allclose(expit(g.logit),g.probability,atol=1.e-7)
        np.testing.assert_allclose(g.seen_count/g.bank,g.support,atol=1.e-7)
        np.testing.assert_allclose(g.hit_count/g.seen_count.clip(lower=1),g.hit_rate,atol=1.e-7)
        assert np.array_equal(g.safe.notna(),g.known==1) and np.array_equal(g.template.notna(),g.direct_known==1)
        assert not g.duplicated(['block','row','k','wave']).any()
        g['support']=g.seen_count/g.bank
        g['hit_rate']=g.hit_count/g.seen_count.clip(lower=1)
        first=g[g.top==1]
        assert len(first)==int(v.loc[v.valid>0,'n_obs'].sum())
        assert int((g.bank==88).sum())==sum((v.loc[v.bank==88,'valid']*v.loc[v.bank==88,'n_obs']))
        print('G3_BANK_REPLAY_OK',len(g),'observations of legal families')
    else:raise SystemExit('Use test, score, or replay')
    tables(v,g)
    history()
if __name__=='__main__':main()

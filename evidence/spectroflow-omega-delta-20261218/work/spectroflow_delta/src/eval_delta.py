"""G1–G4 from released spectra. No training, fitting, policy selection or old-file writes.

Run eval_delta.py after the joint seal. Reconstruct all non-VOI endpoints
independently from the exported per-observation and per-reference records
with eval_replay.py. --test uses synthetic data only.
"""
import os, sys, json, time, hashlib
from pathlib import Path
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]
OLD=D.parent/'spectroflow_omega'
SRC=OLD/'src'
P=D/'predictions';T=D/'tables';Q=D/'scores';L=D/'locks';A=D/'figures'
sys.path.insert(0,str(SRC))
import omega_core as core
import omega_validation as g
import omega_g3 as mech
from om import read
AX=core.RAMAN
SPEC=('y','Simple','Rule','no_shift')
RUN='Delta'
VERSION='SpectroFlow-Delta'
BASE=('S','W','D','R1','R2','Repair','Wbudget')
def save(frame,stem,folder=T):
    """New files go to Delta only. All legacy imports are read-only."""
    if not isinstance(frame,pd.DataFrame):frame=pd.DataFrame(frame)
    folder=Path(folder)
    assert folder.resolve() in [T.resolve(),Q.resolve(),A.resolve()]
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(stem+'.csv')
    tmp=dest.with_suffix('.partial')
    frame.to_csv(tmp,index=False,float_format='%.17g',na_rep='NA')
    tmp.replace(dest)

def table(stem,folder=T):
    return pd.read_csv(folder/(stem+'.csv'),float_precision='round_trip')

def check_seal():
    path=L/'SEALED.json'
    if not path.is_file():raise RuntimeError('The new joint prediction seal is absent.')
    doc=json.loads(path.read_text(encoding='utf-8-sig'))
    assert doc['method']==RUN and {'Simple','Rule','no_shift','S','W','Omega'}<=set(doc['controls'])
    scope={r['name']:int(r['n']) for r in doc['scope']}
    assert len(scope)==9
    assert (OLD/'locks/SEALED.json').exists() and (OLD/'side/bg_replay/SEAL.json').exists()
    for f in range(5):
        for track in (['core','stress'] if f<4 else ['external']):
            p=P/track/f'f{f}.npz'
            assert p.is_file(),p
            assert hashlib.sha256(p.read_bytes()).hexdigest()==doc['sha256'][p.relative_to(D).as_posix()]
            with np.load(p,allow_pickle=False) as x:
                fields={'i','c','axis','name','action','allowed','simple_action',*SPEC}
                if track=='core':fields.update('mu0 mu1 valid0 valid1 fixed0 fixed1 applied_shift cand_mu cand_valid score simple_score action'.split())
                assert fields<=set(x.files),(p,fields-set(x.files))
                np.testing.assert_array_equal(x['axis'],AX)
                n={'core':200,'stress':560,'external':394}[track]
                expected='t0123_q4' if track=='external' else g.role(g.fold(f),f,'stress' if track=='stress' else 'strict')
                assert str(x['name'])==expected and scope[expected]==n
                assert x['allowed'].shape==(n,5)
                for k in ('action','simple_action'):
                    assert ((x[k]>=0)&(x[k]<5)).all() and x['allowed'][np.arange(n),x[k]].all()
                same=x['action']==x['simple_action']
                np.testing.assert_array_equal(x['y'][same],x['Simple'][same])
                old=read(OLD/'predictions'/track/f'f{f}.npz','i c')
                for k in ('i','c'):np.testing.assert_array_equal(x[k],old[k])
                for k in [*SPEC]+(['fixed0','fixed1'] if track=='core' else []):
                    z=x[k]
                    assert z.shape==(n,625) and np.isfinite(z).all() and z.min()>=-1e-6,(p,k)
    return doc

def gaussian(f,tag,idx,cond):
    b=read(OLD/'side/bg_replay'/f'f{f}.npz','i c cat y axis repeat')
    sel=b['cat']==tag
    np.testing.assert_array_equal(idx,b['i'][sel]);np.testing.assert_array_equal(cond,b['c'][sel])
    np.testing.assert_array_equal(AX,b['axis'])
    return b['y'][sel],b['repeat'][sel]

def action(d):
    """Opaque release metadata, used only for descriptive post-selection splits."""
    for key in ('kind','action','policy'):
        if key in d and d[key].shape==d['i'].shape:return d[key].astype(str)
    return np.full(len(d['i']),'release')

def plus(ys,d):
    for key in ('S','W'):
        if key in d:np.testing.assert_array_equal(ys[key],d[key])
    ys['OmegaSimple']=ys.pop('Simple')
    ys.update(Delta=d['y'],Simple=d['Simple'],Rule=d['Rule'],NoShift=d['no_shift'])
    return ys

def data_core(f,m,original):
    d=read(P/'core'/f'f{f}.npz')
    old=read(OLD/'predictions/core'/f'f{f}.npz',['i','c','y','Simple',*BASE])
    i,c=d['i'],d['c']
    assert len(i)==200 and set(zip(i,c))=={(j,k) for j in np.flatnonzero(m['fold']==f) for k in range(5)}
    bg,_=gaussian(f,'strict',i,c)
    bg[c==0]=original[i[c==0]]
    ys=plus({**{k:old[k] for k in BASE},'Omega':old['y'],'Simple':old['Simple'],
             'B':m['B'][c,i],'B_G':bg},d)
    return d,ys

def view_core(f,m,d,ys):
    i=d['i'];truth={k:g.Truth(m['y'][k],m['ym'][k]) for k in np.unique(i)}
    tops={k:core.gallery(f,m,truth,i,y) for k,y in ys.items()}
    views=[];ret=[];ids=[];fixed=[];peaks=[];events=[]
    act=action(d)
    for j,(i,c) in enumerate(zip(i,d['c'])):
        key=dict(fold=f,row=j,i=i,c=c,specimen_id=str(m['ids'][i]),species=str(m['species'][i]),
                 condition=core.CONDS[c])
        tr=truth[i]
        ref={int(AX[x]) for _,_,rr in tr.sections for x in rr}
        vals={};cache={}
        for k,y in ys.items():
            raw=(y.dtype.str,y[j].tobytes())
            if raw not in cache:cache[raw]=core.evaluate(y[j],tr)
            vals[k]=cache[raw]
        base,fp0,pred0,_=vals['S']
        for k,(hit,extra,pred,rmse) in vals.items():
            assert set(hit)<=ref and len(hit)+len(extra)==len(pred)
            same=set(base)&set(hit)
            views.append(dict(**key,method=k,tp=len(hit),fp=len(extra),n_ref=len(ref),rmse=rmse,
                valid_positions=int(tr.mask.sum()),empty=int(not pred),zero_hit=int(not hit),mislead=int(not hit and bool(pred)),
                top1=tops[k][0][j] if not c else np.nan,changed_S=int(not np.array_equal(ys[k][j],ys['S'][j])),
                changed_detected=int(pred!=pred0),matched_S=len(base),gain=len(set(hit)-set(base)),loss=len(set(base)-set(hit)),
                retained=len(same),reassigned=sum(base[r]!=hit[r] for r in same),d_fp=len(extra)-len(fp0),
                reference_cm=core.pack(ref),matched_reference_cm=core.pack(hit),
                matched_prediction_cm='|'.join(str(hit[x]) for x in sorted(hit)),
                unmatched_prediction_cm=core.pack(extra),new_reference_cm=core.pack(set(hit)-set(base)),
                lost_reference_cm=core.pack(set(base)-set(hit))))
            if not c and m['gallery_query'][i]:
                nearest=tops[k][1][j];assert nearest!=i
                ret.append(dict(**key,method=k,nearest='' if nearest<0 else str(m['ids'][nearest]),
                                correct=int(tops[k][0][j]),common_positions=tops[k][2]))
        for r in sorted(ref):peaks.append(dict(**key,reference_cm=r,**{k:hit[0].get(r) for k,hit in vals.items()}))
        primary=vals[RUN];both=set(primary[0])&set(base)
        shifted=bool(d['applied_shift'][j])
        noshift=vals['NoShift'][0]
        if not shifted:np.testing.assert_array_equal(d['y'][j],d['no_shift'][j])
        events.append(dict(**key,kind=act[j],edited=int(not np.array_equal(d['y'][j],ys['S'][j])),
             detected_edit=int(primary[2]!=pred0),reg=int(shifted),
             tp_S=len(base),tp=len(primary[0]),fp_S=len(fp0),fp=len(primary[1]),
             n_ref=len(ref),retained=len(both),n_gained=len(set(primary[0])-both),n_lost=len(set(base)-both),
             new=core.pack(set(primary[0])-both),removed=core.pack(set(base)-both),
             from_shift=core.pack(set(primary[0])-set(noshift)),reverse_shift=core.pack(set(noshift)-set(primary[0])),
             reassigned=sum(base[r]!=primary[0][r] for r in both),net_tp=len(primary[0])-len(base),delta_fp=len(primary[1])-len(fp0)))
        if c:
            hits={k:val[0] for k,val in vals.items()}
            fixed_row,details=fixed_family(key,d,j,ys['S'][j],tr,ref,hits)
            fixed+=fixed_row;ids+=details
    return views,ret,ids,fixed,peaks,events

def line_detected(y,s,mu):
    def full(a):return core.segment_indices(a.astype('d'),.1)[0]
    a=full(y);b=full(s);new=np.setdiff1d(a,b)
    if len(new)==1 and len(a)==len(b)+1:return float(AX[new[0]])
    return np.nan

def fixed_family(key,d,j,s,tr,ref,hits):
    mu0,mu1=[float(d[k][j]) for k in ('mu0','mu1')]
    a,b=[bool(d[k][j]) for k in ('valid0','valid1')]
    y0,y1=[d[k][j] for k in ('fixed0','fixed1')]
    assert a==bool(np.isfinite(mu0)) and (not b or a)
    if not a:np.testing.assert_array_equal(y0,s)
    if not b:np.testing.assert_array_equal(y0,y1)
    if a:assert abs(mu1-mu0)<=8.0001 and 180<=mu0<=1428 and 180<=mu1<=1428
    reason,target=mech.class_position(tr,hits['S'],mu0)
    top0=mech.score(y0,tr);top1=mech.score(y1,tr)
    rows=[]
    for name,x,mu,legal,arr in [('template',top0,mu0,a,y0),('reg',top1,mu1,b,y1)]:
        hit=x['hit'];pre=top0['hit']
        graph=x['graph']!=top0['graph']
        assert graph or x['tp']==top0['tp']
        det=line_detected(arr,s,mu) if a else np.nan
        det0=line_detected(y0,s,mu0) if a else np.nan
        rows.append(dict(**key,arm=name,category=reason,local_target=target,published=int(legal),
             invalid=int(a and not legal),template_mu=mu0,mu=mu,detected=det,template_det=det0,
             continuous_ae=abs(target-mu),discrete_ae=abs(target-det),template_ae=abs(target-mu0),
             continuous_gain=abs(target-mu)-abs(target-mu0),detected_gain=abs(target-det)-abs(target-det0),
             tp=x['tp'],fp=x['fp'],truth=x['n'],f1=x['f1'],delta_tp=x['tp']-top0['tp'],delta_fp=x['fp']-top0['fp'],
             changed_parameter=int(a and mu0!=mu),changed_spectrum=int(not np.array_equal(arr,y0)),
             changed_detected=int(x['pred']!=top0['pred']),changed_graph=int(graph),
             changed_edges=int(x['graph'][1]!=top0['graph'][1]),changed_count=int(len(x['pred'])!=len(top0['pred'])),
             changed_pairs=int(hit!=pre),changed_identity=int(set(hit)!=set(pre)),changed_f1=int(x['f1']!=top0['f1']),
             hits=core.pack(hit),gained=core.pack(set(hit)-set(pre)),lost=core.pack(set(pre)-set(hit)),
             n_gained=len(set(hit)-set(pre)),n_lost=len(set(pre)-set(hit))))
    centers=d['cand_mu'][j][d['cand_valid'][j].astype(bool)]
    assert np.isfinite(centers).all()
    details=[]
    for r in sorted(ref):
        dist=np.min(abs(centers-r)) if len(centers) else np.nan
        assigned=hits[RUN].get(r)
        details.append(dict(**key,nu=r,n_candidates=len(centers),nearest_unshifted_cm=dist,
            in8=int(dist<=8),in16=int(dist<=16),top_in8=int(abs(mu0-r)<=8),top_in16=int(abs(mu0-r)<=16),
            template=top0['hit'].get(r,0),reg=top1['hit'].get(r,0),S=hits['S'].get(r,0),
            Delta=assigned or 0,Simple=hits['Simple'].get(r,0),Rule=hits['Rule'].get(r,0),Omega=hits['Omega'].get(r,0),
            D=hits['D'].get(r,0),R1=hits['R1'].get(r,0),R2=hits['R2'].get(r,0),
            reg_release=int(d['applied_shift'][j]),NoShift=hits['NoShift'].get(r,0),
            reg_only=int(r in hits[RUN] and r not in hits['NoShift']),
            reverse=int(r in hits['NoShift'] and r not in hits[RUN]),
            any_new=int(r in hits[RUN] and r not in hits['S']),
            lost=int(r not in hits[RUN] and r in hits['S'])))
    return rows,details


def paired_core(sp):
    """Species paired bootstrap. TP and FP are unweighted counts throughout."""
    rows=[];contrib=[]
    for cond,h in sp.groupby('condition'):
        group=h.pivot(index=['fold','species'],columns='method',values=core.METRICS+['tp','fp']).sort_index()
        names=group.index.get_level_values('species').to_numpy()
        folds=group.index.get_level_values('fold').to_numpy()
        assert np.array_equal(folds,np.repeat(np.arange(4),22))
        boot=core.draws(folds)
        for metric in core.METRICS+['tp','fp']:
            scores=group[metric]
            keep=scores[RUN].notna().to_numpy()
            assert (scores.notna()==keep[:,None]).to_numpy().all()
            if not np.any(keep):continue
            z=scores[keep];f=folds[keep];w=boot[:,keep]
            ctrl=z.drop(columns=RUN);diff=ctrl.rsub(z[RUN],axis=0)
            terms=w@diff.to_numpy()
            raw=metric in ['tp','fp']
            if not raw:terms/=w.sum(axis=1,keepdims=True)
            bounds=np.quantile(terms,[.025,.975],axis=0)
            reduce=np.sum if raw else np.mean
            for j,k in enumerate(ctrl.columns):
                v=diff[k].to_numpy();lo,hi=bounds[:,j];big=np.argmax(abs(v))
                sign=v if metric in ('tp','recall','top1','f1') else -v
                r=dict(row_key=f'{RUN}_vs_{k}_{cond}_{metric}',method=RUN,condition=cond,comparator=k,
                       metric=metric,delta=reduce(v),lo95=lo,hi95=hi,n_species=len(v),
                       wins=int(sum(sign>1e-12)),losses=int(sum(sign< -1e-12)),ties=int(sum(abs(sign)<=1e-12)),
                       largest_species=names[keep][big],largest_delta=v[big],omit_largest=reduce(np.delete(v,big)),
                       seed=core.SEED,n_boot=core.N_BOOT,track=core.track(k),version=VERSION,split='internal_4fold')
                for q in range(4):
                    r[f'fold{q}']=reduce(v[f==q])
                    r[f'omit_fold{q}']=reduce(v[f!=q])
                rows.append(r)
                if metric=='f1':
                    contrib.append(pd.DataFrame(dict(condition=cond,species=names[keep],fold=f,method=RUN,comparator=k,
                            delta_f1=z[RUN].to_numpy(),control_f1=ctrl[k].to_numpy(),delta=v,contribution=v/len(v))))
    save(pd.concat(contrib,ignore_index=True),'core_contributions',Q)
    return pd.DataFrame(rows)

def endpoint(rows,metric,frame,stem,column,den,track,cmp=''):
    assert len(frame)==1,(metric,stem,len(frame))
    z=frame.iloc[0]
    rows.append(dict(metric=metric,value=z[column],source='tables/'+stem+'.csv',row_key=z.row_key,
                     column=column,denominator=den,track=track,comparator=cmp))

def core_summary(obs,ret,peaks):
    assert len(ret)==72*obs.method.nunique() and ret.species.nunique()==38
    assert len(peaks)==794*5
    assert not obs.duplicated(['i','c','method']).any()
    sp=core.by_species(obs)
    a=core.aggregate(sp);folds=core.aggregate(sp,True)
    for m in [a,folds]:m['version']=VERSION
    w=a[a.method=='B_G'].set_index('condition')
    a.loc[a.method=='B_G','all_three_budgets']=int(w.at['clean','macro_fp']<=1.171 and w.at['degraded','macro_fp']<=.96 and w.at['degraded','fp']<=550)
    assert ((a.condition=='degraded')*3+1==a.views/160).all() and (a.species==88).all()
    assert (a.n_ref==a.views*794/160).all()
    pair=paired_core(sp)
    a['paired_reference']=a.method.replace({RUN:'S'})
    z=pair[pair.metric=='f1'][['condition','comparator','delta','lo95','hi95']].rename(
        columns={'comparator':'paired_reference','delta':'delta_minus_reference'})
    a=a.merge(z,on=['condition','paired_reference'],how='left',validate='many_to_one')
    assert a.delta_minus_reference.notna().all()
    save(obs,'core_views',Q);save(peaks,'core_identities',Q)
    save(ret,'core_retrieval');save(a,'core');save(sp,'core_species');save(folds,'core_folds');save(pair,'core_paired')
    rows=[]
    for condition,prefix,views in [('clean','clean',160),('degraded','deg',640)]:
        den=f'88 species / {views} views'
        h=a[(a.method==RUN)&(a.condition==condition)]
        tr='species-held-out development'
        for suffix,col in [('f1','f1'),('mfp','macro_fp')]:
            endpoint(rows,prefix+'_'+suffix,h,'core',col,den,tr)
        if condition=='clean':endpoint(rows,'top1',h,'core','top1','38 species / 72 eligible queries',tr)
        else:endpoint(rows,'deg_fp',h,'core','fp',den,tr)
        for ref in ['S','W','Simple']:
            h=pair[(pair.comparator==ref)&(pair.condition==condition)&(pair.metric=='f1')]
            endpoint(rows,prefix+'_vs_'+ref,h,'core_paired','delta',den,tr,ref)
    for cond in ['mask25','snr10']:
        endpoint(rows,cond,a[(a.method==RUN)&(a.condition==cond)],'core','f1','88 species / 160 views',tr)
    assert len(rows)==14
    save(rows,'core_endpoints')
    print('G1',a[a.method.isin([RUN,'Simple','Omega','S','W','NoShift']) & a.condition.isin(['clean','degraded'])][
              ['method','condition','f1','macro_fp','tp','fp','gain','loss','top1']].to_string(index=False),flush=True)

def g3_summary(events,ids,fixed):
    ids=ids.copy()
    h=mech.historical()
    ids['historical']=[(i,int(n)) in h for i,n in zip(ids.specimen_id,ids.nu)]
    keys=['specimen_id','nu']
    assert len(ids)==794*4 and (ids.groupby(keys).c.nunique()==4).all()
    assert (ids.loc[ids.reg_release==0,'reg_only']==0).all()
    ids['current']=ids.groupby(keys)[['D','R1','R2']].transform('max').eq(0).all(axis=1)
    for k in ['S','Delta','NoShift','Omega','Simple','Rule','template','reg']:ids[k+'_hit']=ids[k]>0
    u=ids.groupby(['fold','species','i']+keys).agg(
        historical=('historical','first'),current=('current','first'),S=('S_hit','any'),Delta=('Delta_hit','any'),
        Omega=('Omega_hit','any'),NoShift=('NoShift_hit','any'),Simple=('Simple_hit','any'),Rule=('Rule_hit','any'),
        template=('template_hit','any'),reg=('reg_hit','any'),in8=('in8','any'),in16=('in16','any'),
        top_in8=('top_in8','any'),top_in16=('top_in16','any'),n_views=('Delta_hit','sum'),
        gained_reg=('reg_only','any'),reverse=('reverse','any'),new_in_view=('any_new','any'),lost_in_view=('lost','any')).reset_index()
    assert len(u)==794 and u.historical.sum()==537
    u['Delta_only']=u.Delta&~u.S;u['S_only']=u.S&~u.Delta;u['both']=u.S&u.Delta
    out=[]
    for den,gp in [('historical',u[u.historical]),('same_track',u[u.current]),('all',u)]:
        for f,a in [('all',gp),*list(gp.groupby('fold'))]:
            out.append(dict(denominator=den,fold=f,row_key=f'{den}|{f}',n=len(a),views=4*len(a),
                  specimens=a.specimen_id.nunique(),species=a.species.nunique(),recovered_species=a[a.Delta].species.nunique(),
                  recovered_specimens=a[a.Delta].specimen_id.nunique(),gross_view_hits=a.n_views.sum(),
                  untouched=(~a.S&~a.Delta).sum(),**{col:a[col].sum() for col in
                    'S Delta Omega Rule Simple NoShift Delta_only S_only both template reg in8 in16 top_in8 top_in16 gained_reg reverse'.split()}))
    summary=pd.DataFrame(out)
    save(ids,'g3_reference_views',Q);save(u,'g3_identities',Q);save(summary,'g3_identity_summary')
    save(events,'g3_views',Q);save(fixed,'g3_shift_views',Q)
    sub=events[events.c>0]
    assert len(sub)==640 and not sub.duplicated(['i','c']).any()
    recovery=[]
    for name,q in [('clean',events[events.c==0]),('degraded',sub),('all',events)]:
        for kind,block in [('all',q),*list(q.groupby('kind'))]:
            for f,a in [('all',block),*list(block.groupby('fold'))]:
                assert a.net_tp.sum()==a.n_gained.sum()-a.n_lost.sum()
                recovery.append(dict(scope=name,kind=kind,fold=f,row_key=f'{name}|{kind}|{f}',
                    n=len(a),species=a.species.nunique(),specimens=a.specimen_id.nunique(),edits=a.edited.sum(),
                    TP_S=a.tp_S.sum(),TP=a.tp.sum(),FP_S=a.fp_S.sum(),FP=a.fp.sum(),detected_edits=a.detected_edit.sum(),
                    net_tp=a.net_tp.sum(),delta_fp=a.delta_fp.sum(),n_gained=a.n_gained.sum(),n_lost=a.n_lost.sum(),
                    retained=a.retained.sum(),retention=a.retained.sum()/a.tp_S.sum() if a.tp_S.sum() else np.nan,
                    gained_species=a[a.n_gained>0].species.nunique(),lost_species=a[a.n_lost>0].species.nunique(),
                    reassigned=a.reassigned.sum(),track='Delta released',comparator='S'))
    recovery=pd.DataFrame(recovery)
    assert recovery.row_key.is_unique
    save(recovery,'recovery')
    compare=mech.bootstrap(sub)
    pairs=[compare(sub.groupby('species')[col].sum(),None,col,'S',RUN)
        for col in ('net_tp','delta_fp','n_gained','n_lost')]
    pairs.append(compare(u[u.historical].groupby('species').Delta.sum(),None,'hard537','zero',RUN))
    pairs.append(compare(u.groupby('species').gained_reg.sum(),None,'shift_release_unique','NoShift',RUN))
    shifts=[]
    for arm,block in fixed.groupby('arm'):
        by=block.groupby('species')
        for col in ('delta_tp','delta_fp','continuous_gain','detected_gain'):
            pairs.append(compare(by[col].sum(),None if col.startswith('delta') else by[col].count(),col,'template',arm))
        for f,a in [('all',block),*list(block.groupby('fold'))]:
            cnt=a.groupby(['species','c'])[['tp','fp','truth']].sum()
            z=cnt.sum(axis=1)
            r=dict(arm=arm,fold=f,row_key=f'{arm}|{f}',n=len(a),species=a.species.nunique(),
                  specimens=a.specimen_id.nunique(),proposed=(a.category!='no_proposal').sum(),valid=a.published.sum(),
                  invalid=a.invalid.sum(),tp=a.tp.sum(),fp=a.fp.sum(),delta_tp=a.delta_tp.sum(),delta_fp=a.delta_fp.sum(),
                  f1=np.where(z>0,2*cnt.tp/z.clip(lower=1),1.).mean(),
                  macro_fp=a.groupby(['species','c']).fp.mean().mean(),continuous_mae=a.continuous_ae.mean(),
                  discrete_mae=a.discrete_ae.mean(),delta_mae=a.continuous_gain.mean(),delta_discrete=a.detected_gain.mean(),
                  track='fixed top family',comparator='template')
            for cat in ('no_proposal','no_target','multiple','no_support','unique'):r[cat]=(a.category==cat).sum()
            for col in list(a.filter(regex='^changed_').columns)+['n_gained','n_lost']:r[col]=a[col].sum()
            shifts.append(r)
    shifts=pd.DataFrame(shifts);save(shifts,'shift');save(pairs,'g3_paired')
    swap=pd.DataFrame([dict(row_key='single row',reg_views=int(sub.reg.sum()),
        unique_reg_over_template=int(u.gained_reg.sum()),unique_template_over_reg=int(u.reverse.sum()),
        unique_over_both=len(ids[(ids.reg_only==1)&(ids.S==0)].drop_duplicates(keys)),
        gains=int(ids.reg_only.sum()),losses=int(ids.reverse.sum()),
        unique_across_all_views=int((u.Delta&~u.NoShift).sum()),reverse_across_all_views=int((u.NoShift&~u.Delta).sum()))])
    save(swap,'g3_swap')
    z=shifts[shifts.row_key=='reg|all']
    rows=[]
    endpoint(rows,'net_tp',recovery[recovery.row_key=='degraded|all|all'],'recovery','net_tp',640,'released','S')
    endpoint(rows,'hard537',summary[summary.row_key=='historical|all'],'g3_identity_summary','Delta',537,'released','historical D/R1/R2 misses')
    endpoint(rows,'shift_mae_diff',z,'shift','delta_mae',int(z.iloc[0]['unique']),'fixed family','template')
    endpoint(rows,'shift_net_tp',z,'shift','delta_tp',640,'fixed family','template')
    endpoint(rows,'shift_release_unique',swap,'g3_swap','unique_reg_over_template',int(swap.iloc[0].reg_views),'released shifted ADD','same action, zero shift')
    assert len(rows)==5
    save(rows,'g3_endpoints')
    print('G3',[(r['metric'],r['value']) for r in rows],flush=True)


def validate_controls():
    checks=[]
    for name,fields in [('core',['condition']),('stress',['unit']),('external',['cohort','wave'])]:
        old=table(name,OLD/'tables');new=table(name)
        old.loc[old.model=='Simple','model']='OmegaSimple'
        keys=['model',*fields]
        stats=['f1','mfp','tp','fp','n_ref','recall','rmse','empty','misleading','no_hit']+(['top1'] if name=='core' else [])
        overlap=old.merge(new,on=keys,how='inner',suffixes=('_old','_new'),validate='one_to_one')
        assert {'S','W','Omega','OmegaSimple','R2','B'}<=set(overlap.model)
        for metric in stats:
            x,y=overlap[metric+'_old'],overlap[metric+'_new']
            np.testing.assert_allclose(x,y,rtol=0,atol=1e-12,equal_nan=True)
            checks.append(dict(table=name,column=metric,compared=int(x.notna().sum()),max_abs=float(abs(x-y).max())))
        if name!='external':
            bg=table('bg_replay',OLD/'tables')
            bg=bg[bg.track==name]
            match=new[new.model=='B_G'].merge(bg,left_on=fields[0],right_on='unit',validate='one_to_one',suffixes=('_new','_old'))
            assert len(match)==len(bg)>0
            for metric in ['f1','mfp','tp','fp','rmse']:
                x,y=match[metric+'_old'],match[metric+'_new']
                np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)
                checks.append(dict(table='B_G '+name,column=metric,compared=int(x.notna().sum()),max_abs=float(abs(x-y).max())))
    save(checks,'control_agreement')
    print('Aligned archived control cells',sum(r['compared'] for r in checks),'max error',max(r['max_abs'] for r in checks),flush=True)

def score_g24():
    """Reuse the frozen stress and external postprocessors with new sources and write targets."""
    original=g.source
    def source(f):
        # Original source uses the module's output key for the old prediction.
        u,ys,_=original(f)
        ys['Omega']=ys.pop(RUN)
        track='external' if f==4 else 'stress'
        d=read(P/track/f'f{f}.npz')
        for k in ('i','c'):np.testing.assert_array_equal(u[k],d[k])
        if f!=4:
            bg,rep=gaussian(f,'stress',d['i'],d['c'])
            np.testing.assert_array_equal(rep,u['repeat'])
            if 'repeat' in d:np.testing.assert_array_equal(rep,d['repeat'])
            ys['B_G']=bg
        elif 'ids' in d:np.testing.assert_array_equal(d['ids'],u['ids'])
        return u,plus(ys,d),action(d)
    def to_delta(frame,name,folder=T):
        frame=pd.DataFrame(frame).rename(columns={'omega_minus_reference':'delta_minus_reference','omega_f1':'delta_f1'})
        if 'version' in frame:frame['version']=VERSION
        save(frame,name,folder)
    before=(g.OMEGA,g.SCORES,g.T,g.source,g.save)
    try:
        g.OMEGA=RUN;g.SCORES=Q;g.T=T;g.source=source;g.save=to_delta
        g.stress();g.external();g.endpoints()
    finally:
        g.OMEGA,g.SCORES,g.T,g.source,g.save=before
    audit=table('paired_wave_audit')
    assert {(int(r.cohort),int(r.wave),int(r.n_pairs)) for r in audit.itertuples()}=={
        (n,w,p) for n in (303,305) for w,p in ((780,238),(785,104))}

def score_g13():
    m=read(g.R/'inputs2026.npz','ids species fold gallery_query B y ym')
    original=read(g.R/'history_clean_p0.npz','B_G')['B_G']
    ledger=[]
    for f in range(4):
        d,ys=data_core(f,m,original)
        ledger.append(view_core(f,m,d,ys))
        print('Core spectra rescored for fold',f,flush=True)
    views,ret,ids,fixed,peaks,events=[pd.DataFrame([rec for batch in group for rec in batch]) for group in zip(*ledger)]
    core_summary(views,ret,peaks)
    g3_summary(events,ids,fixed)
    from eval_candidates import evaluate
    evaluate(m,save)

def self_test():
    s=np.zeros(625);s[22]=.25
    a=s.copy();a[70]=.18
    b=s.copy();b[74]=.18
    ref=s.copy();ref[75]=.70
    tr=g.Truth(ref,np.ones(625,bool))
    hits={k:core.evaluate(y,tr)[0] for k,y in {'S':s,'D':s,'R1':s,'R2':s,'Delta':b,
        'NoShift':a,'Simple':s,'Omega':s,'Rule':s}.items()}
    d=dict(mu0=[AX[70]],mu1=[AX[74]],valid0=[True],valid1=[True],fixed0=[a],fixed1=[b],applied_shift=[True],
           cand_mu=np.array([[AX[70]]]),cand_valid=np.array([[True]]))
    out,rows=fixed_family({},d,0,s,tr,{int(AX[22]),int(AX[75])},hits)
    assert out[-1]['continuous_gain']==-8 and out[-1]['delta_tp']==1
    assert sum(x['reg_only'] for x in rows)==1 and sum(x['in8'] for x in rows)==0
    for k in ('mu0','mu1'):d[k]=[np.nan]
    for k in ('valid0','valid1','applied_shift'):d[k]=[False]
    for k in ('fixed0','fixed1'):d[k]=[s]
    hits['Delta']=hits['NoShift']=hits['S']
    out,rows=fixed_family({},d,0,s,tr,{int(AX[22]),int(AX[75])},hits)
    assert out[-1]['category']=='no_proposal' and not out[-1]['delta_tp'] and not any(x['reg_only'] for x in rows)
    print('Synthetic checks passed. No access to release labels.')

def main(argv):
    if argv==['--test']:return self_test()
    if argv:raise ValueError('Run without flags or with --test')
    check_seal()
    start=time.perf_counter()
    score_g13()
    score_g24()
    validate_controls()
    from eval_replay import replay
    replay()
    from eval_figures import figures
    figures()
    print(f'G1–4 scoring, replay and figures completed in {time.perf_counter()-start:.2f} s')

if __name__=='__main__':main(sys.argv[1:])

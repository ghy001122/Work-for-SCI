"""Post-seal G2/G4 scoring from the released arrays, one unchanged spectrum per specimen.

Run omega_validation.py after the release lock. Statistical resampling is
clustered by species and, for stress, stratified by held-out fold.
"""
from om import O,P,S,T,read,fold,role,paths
import sys,json,itertools
from functools import lru_cache
import numpy as np
import pandas as pd
from omega_kit.paired_wave import analyze_pairs
ROOT=O.parents[1];R=ROOT/'runs/RPA-Former-Final/cache'
sys.path.insert(0,str(ROOT/'runs/PhysRoute-Former-PSG/src'))
from frozen_geometry import RAMAN,Truth

SCORES=O/'scores'; F=O/'figures'
UNITS=['Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20','SNR26','SNR27','SNR28']
CATEGORIES=['low']*3+['position']*2+['noise','combined']+['diagnostic']*3
STATES=['empty','false_only','hit']
REPAIRED={'R250003','R250132'}
OMEGA='Omega'
MAIN='four_category'
STAT=['f1','mfp','empty','misleading','no_hit','recall','rmse']
TOT=['tp','fp','n_ref','gain','loss','retained','d_fp','changed','changed_detected']
NBOOT=10000
SEED=2026

def save(data,stem,folder=T):
    if not isinstance(data,pd.DataFrame):data=pd.DataFrame(data)
    path=folder/(stem+'.csv')
    tmp=path.with_suffix('.writing')
    data.to_csv(tmp,index=False,na_rep='NA',float_format='%.17g')
    tmp.replace(path)

def source(f):
    ext=f==4
    name='t0123_q4' if ext else role(fold(f),f,'stress')
    path=P/('external' if ext else 'stress')/f'f{f}.npz'
    keys='i c y S W R2 Simple Repair D R1 action'
    d=read(path,keys)
    u=read(paths(name)['upstream'],'i c '+('ids repaired' if ext else 'repeat'))
    assert all(np.array_equal(u[k],d[k]) for k in ('i','c'))
    n=len(d['i'])
    assert n==(394 if ext else 560)
    b=read(paths(name)['shared'],'smooth bases W')
    for k,a in [('S',b['smooth']),('W',b['W']),('D',b['bases'][:,6]),('R1',b['bases'][:,7]),('R2',b['bases'][:,4])]:
        np.testing.assert_array_equal(a,d[k])
    ys={k:d[k] for k in 'S W R2 Simple Repair D R1'.split()}
    ys[OMEGA]=d['y']
    if ext:
        assert set(d['i'])==set(range(394)) and len(set(u['ids']))==394
        assert set(u['ids'][u['repaired']])==REPAIRED
        # u.ids has the same order as external IR. Require a unique one-to-one alignment.
        assert np.array_equal(u['i'],np.arange(n))
        for model,stem,key in [('B','release_external_p0','B'),('B_G','history_external_BG','BG0'),('S4_B10','release_external_p0','S4_B10')]:
            archive=read(R/(stem+'.npz'),'ids '+key)
            order={s:j for j,s in enumerate(archive['ids'])}
            assert len(order)==len(archive['ids'])==394 and set(order)==set(u['ids'])
            ys[model]=archive[key][[order[s] for s in u['ids']]]
    else:
        b=read(S/f'upstream/B_stress{f}.npz','i c B')
        assert all(np.array_equal(b[k],d[k]) for k in ('i','c'))
        ys['B']=b['B']
    for k,y in ys.items():
        assert y.shape==(n,625) and np.isfinite(y).all(),k
        if k!='B_G':assert y.min()>=-1.e-6,k
    return u,ys,d['action']

def score_view(truth,ys,j,attrs,action):
    ref=[int(RAMAN[k]) for _,_,idx in truth.sections for k in idx]
    n=len(ref);results={};local={};rows=[]
    for k,y in ys.items():
        key=y[j].tobytes()
        if key not in local:
            (a,b,e),pairs,bad=truth.evaluate(y[j],True)
            h=dict(pairs);detected=frozenset(h.values())|frozenset(bad)
            assert len(h)==a and set(h)<=set(ref) and len(detected)==a+b
            local[key]=(int(a),int(b),float(np.sqrt(e)),h,bad,detected)
        results[k]=local[key]
    base=results['S'][3].keys()
    for k,(tp,fp,err,h,bad,detected) in results.items():
        rows.append(dict(**attrs,model=k,action=action if k==OMEGA else '',tp=tp,fp=fp,n_ref=n,
            support=int(truth.mask.sum()),rmse=err,empty=int(tp+fp==0),misleading=int(tp==0 and fp>0),
            no_hit=int(tp==0),state=STATES[2 if tp else 1 if fp else 0],
            gain=len(h.keys()-base),loss=len(base-h.keys()),retained=len(base&h.keys()),
            d_fp=fp-results['S'][1],changed=int(not np.array_equal(ys[k][j],ys['S'][j])),
            changed_detected=int(detected!=results['S'][-1]),unmatched_cm='|'.join(map(str,bad))))
    ledger=[dict(**attrs,reference_cm=r,**{k:v[3].get(r) for k,v in results.items()}) for r in ref]
    return rows,ledger

def species_rates(d,keys):
    g=d.groupby(keys,observed=True)
    x=g[['tp','fp','n_ref']].sum()
    x['f1']=(2*x.tp/(x.n_ref+x.tp+x.fp)).fillna(1.)
    x['mfp']=x.fp/g.size()
    x['recall']=x.tp/x.n_ref
    for k in ('empty','misleading','no_hit','rmse'):x[k]=g[k].mean()
    return x[STAT]

def report(v,sp,track,**keys):
    by=v.groupby('model')
    stat=sp.groupby('model')[STAT].mean().join(by[TOT].sum())
    stat['n_species']=by.species.nunique()
    stat['n_recall_species']=sp.groupby('model').recall.count()
    stat['n_obs']=by.size();stat['n_specimens']=by.specimen_id.nunique()
    stat['net_tp']=stat.gain-stat.loss
    assert (stat.tp-stat.at['S','tp']==stat.net_tp).all()
    stat['delta_f1_S']=stat.f1-stat.at['S','f1']
    stat['edited_specimens']=v[v.changed==1].groupby('model').specimen_id.nunique().reindex(stat.index,fill_value=0)
    stat['detected_change_specimens']=v[v.changed_detected==1].groupby('model').specimen_id.nunique().reindex(stat.index,fill_value=0)
    stat['comparator']='S';stat['track']=track
    stat['version']='Omega-20261217'
    stat['source']='locked spectra'
    stat.loc[stat.index.isin(['B','B_G','S4_B10']),'source']='fixed archived prediction'
    return stat.reset_index().assign(**keys)

@lru_cache(maxsize=8)
def weight(n,stratified):
    groups=4 if stratified else 1
    assert not stratified or n==88
    size=n//groups
    rng=np.random.default_rng(SEED)
    w=np.zeros((NBOOT,n))
    for i in range(groups):
        idx=rng.integers(size,size=(NBOOT,size))+i*size
        np.add.at(w,(np.arange(NBOOT)[:,None],idx),1.)
    return w/n

def compare(sp,keys,tag):
    stress=tag=='stress';index=['fold','species'] if stress else ['species']
    rows=[];contrib=[]
    for key,d in sp.groupby(keys if len(keys)>1 else keys[0]):
        meta=dict(zip(keys,key if isinstance(key,tuple) else [key]))
        a=d.pivot(index=index,columns='model',values=STAT).sort_index()
        species=a.index.get_level_values('species').to_numpy()
        n=len(species)
        if stress:assert np.array_equal(a.index.get_level_values('fold'),np.repeat(np.arange(4),22))
        arms=[(m,c) for m in STAT if m!='recall' for c in sorted(set(d.model)-{OMEGA})]
        x=np.stack([(a[m][OMEGA]-a[m][k]).to_numpy() for m,k in arms],1)
        assert np.isfinite(x).all()
        bounds=np.quantile(weight(n,stress)@x,[.025,.975],axis=0)
        for (metric,ctrl),v,(lo,hi) in zip(arms,x.T,bounds.T):
            signed=v if metric=='f1' else -v
            largest=int(np.argmax(abs(v)))
            row=dict(**meta,model=OMEGA,comparator=ctrl,metric=metric,delta=v.mean(),lo95=lo,hi95=hi,
                n_species=n,wins=int((signed>1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),losses=int((signed< -1e-12).sum()),
                largest_species=species[largest],largest_delta=v[largest],omit_largest=np.delete(v,largest).mean(),
                seed=SEED,n_boot=NBOOT,track='scoped-stress' if stress else 'locked-retrospective')
            if stress:
                for f in range(4):
                    row[f'fold{f}']=v.reshape(4,22)[f].mean()
                    row[f'omit_fold{f}']=np.delete(v.reshape(4,22),f,axis=0).mean()
            rows.append(row)
            if metric=='f1':
                contrib.append(pd.DataFrame(dict(**meta,species=species,model=OMEGA,comparator=ctrl,
                    omega_f1=a[metric][OMEGA].to_numpy(),control_f1=a[metric][ctrl].to_numpy(),delta=v,
                    contribution=v/n,fold=a.index.get_level_values('fold') if stress else None)))
    paired=pd.DataFrame(rows)
    save(paired,tag+'_paired')
    save(pd.concat(contrib,ignore_index=True),tag+'_contributions',SCORES)
    return paired

def count_intervals(obs,tag):
    """Totals are not weighted macros. Retain each species' complete raw observation block."""
    stress=tag=='stress'
    panels=[('four_category',obs[obs.category!='diagnostic'])] if stress else [(303,obs[~obs.repaired]),(305,obs)]
    output=[]
    for panel,d in panels:
        idx=['fold','species'] if stress else ['species']
        x=d.groupby(idx+['model'])[['tp','fp']].sum().unstack('model').sort_index()
        n=len(x);w=weight(n,stress)
        for k in sorted(set(d.model)-{OMEGA}):
            for metric in ('tp','fp'):
                delta=(x[metric][OMEGA]-x[metric][k]).to_numpy()
                boot=w@delta*n
                low,high=np.quantile(boot,[.025,.975])
                row=dict(panel=panel,model=OMEGA,comparator=k,metric=metric,delta=int(delta.sum()),
                         lo95=low,hi95=high,n_species=n,n_boot=NBOOT,seed=SEED)
                if stress:
                    for f in range(4):
                        row[f'fold{f}']=delta.reshape(4,22)[f].sum()
                        row[f'omit_fold{f}']=delta.sum()-row[f'fold{f}']
                output.append(row)
    save(output,tag+'_raw_deltas')

def attach_intervals(t,paired,keys):
    # Control rows carry Omega minus this comparator; the Omega row gives Omega minus S.
    src=paired[paired.metric=='f1'][keys+['comparator','delta','lo95','hi95']].rename(
        columns={'comparator':'paired_reference','delta':'omega_minus_reference'})
    t=t.copy();t['paired_reference']=t.model.replace({OMEGA:'S'})
    return t.merge(src,on=keys+['paired_reference'],how='left',validate='many_to_one')

def transition(v,keys):
    join=['specimen_id','fold','unit','repeat'] if 'unit' in v else ['observation_id']
    state=v.pivot(index=join,columns='model',values='state')
    out=[]
    for cmp in ['S','R2']:
        for a,b in itertools.product(STATES,repeat=2):
            sel=state[cmp].eq(a);n=sel.sum();count=(sel&state[OMEGA].eq(b)).sum()
            out.append(dict(**keys,comparator=cmp,model=OMEGA,before=a,after=b,count=int(count),
                  n_source=int(n),n_obs=len(state),fraction=count/len(state),conditional=count/n if n else np.nan))
    return out

def stress():
    m=read(R/'inputs2026.npz','ids species fold y ym')
    obs=[];ledger=[]
    for f in range(4):
        u,ys,action=source(f)
        ids=np.flatnonzero(m['fold']==f)
        expected={(i,c,r) for i in ids for c in range(10) for r in range(3 if c in (5,6) else 1)}
        assert set(zip(u['i'],u['c'],u['repeat']))==expected
        refs={i:Truth(m['y'][i],m['ym'][i]) for i in ids}
        for j,(i,c,r) in enumerate(zip(u['i'],u['c'],u['repeat'])):
            attrs=dict(fold=f,row=j,specimen_id=m['ids'][i],species=m['species'][i],unit=UNITS[c],category=CATEGORIES[c],repeat=r)
            rows,hits=score_view(refs[i],ys,j,attrs,action[j]);obs.extend(rows);ledger.extend(hits)
        print('G2 scored fold',f,flush=True)
    v=pd.DataFrame(obs)
    save(v,'stress_views',SCORES);save(ledger,'stress_identities',SCORES)
    keys=['model','fold','species']
    unit=species_rates(v,keys+['unit','category','repeat']).groupby(level=keys+['unit','category']).mean().reset_index()
    main=unit[unit.category!='diagnostic']
    avg=main.groupby(keys+['category'])[STAT].mean().groupby(level=keys).mean().reset_index()
    seven=main.groupby(keys)[STAT].mean().reset_index()
    sp=pd.concat([avg.assign(unit=MAIN),seven.assign(unit='seven_unit'),unit],ignore_index=True)
    save(sp,'stress_species',SCORES)
    save(sp.groupby(['model','fold','unit'])[STAT].mean().reset_index(),'stress_folds')
    scores=[];tr=[]
    for name,d in sp.groupby('unit'):
        vx=v[v.category!='diagnostic'] if name in (MAIN,'seven_unit') else v[v.unit==name]
        scores.append(report(vx,d,'scoped-stress',unit=name))
        tr.extend(transition(vx,dict(unit=name)))
    save(tr,'stress_transitions')
    paired=compare(sp,['unit'],'stress')
    count_intervals(v,'stress')
    scores=attach_intervals(pd.concat(scores),paired,['unit'])
    p=scores[(scores.unit==MAIN)&(scores.model==OMEGA)].iloc[0]
    assert (p.n_obs,p.n_specimens,p.n_species)==(1760,160,88)
    save(scores,'stress')
    save(v[v.category!='diagnostic'].groupby(['model','fold','action'],dropna=False)[TOT].sum().reset_index(),
         'stress_actions')
    print('G2',p.to_dict(),flush=True)

def external():
    u,ys,action=source(4)
    a=read(R/'external_truth.npz','ids species wave quality observation raman mask axis')
    assert len(a['ids'])==len(set(a['observation']))==736
    assert set(a['ids'])==set(u['ids']) and len(set(zip(a['ids'],a['wave'])))==736
    np.testing.assert_array_equal(a['axis'],RAMAN)
    ix={s:j for j,s in enumerate(u['ids'])}
    obs=[];ledger=[];paired_input=[]
    for j,sid in enumerate(a['ids']):
        i=ix[sid]
        attrs=dict(specimen_id=str(sid),species=str(a['species'][j]),wave=int(a['wave'][j]),
            observation_id=str(a['observation'][j]),quality=str(a['quality'][j]),repaired=sid in REPAIRED,row=i)
        truth=Truth(a['raman'][j],a['mask'][j])
        rows,hits=score_view(truth,ys,i,attrs,action[i])
        obs.extend(rows);ledger.extend(hits)
        paired_input.append(dict(**attrs,y=truth.y,mask=truth.mask))
    v=pd.DataFrame(obs)
    save(v,'external_observations',SCORES);save(ledger,'external_identities',SCORES)
    spectra={s:ys[OMEGA][j] for s,j in ix.items()}
    scores=[];all_sp=[];tr=[];waves={}
    for n,ns,no in [(303,392,734),(305,394,736)]:
        part=v[~v.repaired] if n==303 else v
        assert (len(part),part.specimen_id.nunique(),part.species.nunique())==(no*len(ys),ns,n)
        pp=[r for r in paired_input if n==305 or not r['repaired']]
        result=analyze_pairs(pp,{r['specimen_id']:spectra[r['specimen_id']] for r in pp},n_boot=NBOOT,seed=SEED)
        for audit in result['audit']:
            group=[r for r in result['pairs'] if r['wave']==audit['wave']]
            count=lambda k:sum(r[k] for r in group)
            audit.update(n_532=count('n_532'),n_other=count('n_other'),
                unmatched_532=count('n_532')-count('n_common'),unmatched_other=count('n_other')-count('n_common'),
                n_same_pred=count('same_pred'),n_different_pred=count('different_pred'),
                n_only_532=count('only_532'),n_only_other=count('only_other'),n_neither=count('neither'))
            assert count('n_common')==sum(count(k) for k in ('same_pred','different_pred','only_532','only_other','neither'))
        for row in result['macro']:
            group=[r for r in result['pairs'] if r['wave']==row['wave']]
            row.update(n_pairs=len(group),n_valid_pairs=sum(r[row['metric']] is not None for r in group),
                model=OMEGA,track='common-support paired diagnostic',comparator='532 nm')
        for k,records in result.items():
            waves.setdefault(k,[]).extend([dict(cohort=n,**r) for r in records])
        for wave in [0,532,780,785]:
            sub=part[part.wave==wave] if wave else part
            sp=species_rates(sub,['model','species','wave']).groupby(level=['model','species']).mean().reset_index()
            keys=dict(cohort=n,wave=wave)
            tr.extend(transition(sub,keys))
            all_sp.append(sp.assign(**keys))
            scores.append(report(sub,sp,'locked-retrospective',**keys))
    for key,table in waves.items():
        if key=='macro':save(table,'paired_wave')
        elif key=='audit':save(table,'paired_wave_audit')
        else:save(table,'paired_wave_'+key,SCORES)
    save(tr,'external_transitions')
    sp=pd.concat(all_sp,ignore_index=True);save(sp,'external_species',SCORES)
    paired=compare(sp,['cohort','wave'],'external')
    count_intervals(v,'external')
    score=attach_intervals(pd.concat(scores),paired,['cohort','wave'])
    score['top1']=np.nan
    score['top1_reason']='No independent external gallery'
    # Historical S is the alignment check, not a criterion for choosing the new model.
    historical=pd.read_csv(S/'tables/external_scores.csv')
    for n,target in [(303,.115610),(305,.118295)]:
        old=historical[(historical.cohort==n)&(historical.model=='smooth')&(historical.wavelength==0)].iloc[0]
        now=score[(score.cohort==n)&(score.model=='S')&(score.wave==0)].iloc[0]
        assert abs(now.f1-old.macro_f1)<1e-10 and abs(now.f1-target)<1.e-6 and (old.tp,old.fp)==(now.tp,now.fp)
        print('G4',score[(score.cohort==n)&(score.wave==0)&(score.model==OMEGA)].iloc[0].to_dict(),flush=True)
    save(score,'external')
    save(v[v.model==OMEGA].groupby(['repaired','action'],dropna=False)[TOT].sum().reset_index(),'external_actions')

def endpoints():
    rows=[]
    def add(metric,file,keys,col,den,track,cmp='none'):
        frame=pd.read_csv(T/(file+'.csv'),float_precision='round_trip')
        for k,v in keys.items():frame=frame[frame[k]==v]
        assert len(frame)==1,(file,keys)
        value=frame.iloc[0][col]
        assert np.isfinite(value)
        rows.append(dict(metric=metric,value=value,source='tables/'+file+'.csv',
            row_key=json.dumps(keys,separators=(',',':')),column=col,denominator=den,track=track,comparator=cmp))
    den='88 species / 160 specimens / 1760 views'
    for metric,col in [('stress_f1','f1'),('stress_fp','fp'),('stress_empty','empty')]:
        add(metric,'stress',dict(unit=MAIN,model=OMEGA),col,den,'scoped-stress')
    for m,k in [('f1','S'),('f1','W'),('f1','R2'),('misleading','R2')]:
        add('stress_'+('mislead_' if m=='misleading' else '')+'vs_'+k,'stress_paired',
            dict(unit=MAIN,model=OMEGA,metric=m,comparator=k),'delta',den,'scoped-stress',k)
    for n,ns,no in [(303,392,734),(305,394,736)]:
        for k,col in [('f1','f1'),('vs_S','delta_f1_S'),('net_tp','net_tp'),('edits','edited_specimens')]:
            add(f'ext{n}_'+k,'external',dict(cohort=n,wave=0,model=OMEGA),col,
                f'{n} species / {ns} specimens / {no} observations','locked-retrospective','none' if k=='f1' else 'S')
    assert len(rows)==15
    save(rows,'g24_endpoints')

def summary():
    read_table=lambda k:pd.read_csv(T/(k+'.csv'),float_precision='round_trip')
    t=read_table('stress')
    p=read_table('stress_paired')
    v=t[(t.unit==MAIN)&(t.model==OMEGA)].iloc[0]
    d=p[(p.unit==MAIN)&(p.metric=='f1')].set_index('comparator')
    text=['# G2 and G4 results',
          '## Held-out stress conditions',
          f'Across {v.n_species} species and {v.n_obs:,} views, Ω reached a four-category macro F1 of {v.f1:.6f}, '
          f'with {v.tp:,} matches and {v.fp:,} false detections. The macro empty and false-only rates were {v["empty"]:.6f} and {v.misleading:.6f}. '
          f'Relative to S, Ω gained {v.gain} matches and lost {v.loss}. The raw false-peak difference was {v.d_fp:+d}. '
          'The 26–28 dB conditions are supplementary. The original stress panel informed method development.']
    for k in ('S','W','R2'):
        r=d.loc[k];omit=r[[f'omit_fold{f}' for f in range(4)]]
        text.append(f'Against {k}, the F1 difference was {r.delta:+.6f} (95% interval {r.lo95:+.6f} to {r.hi95:+.6f}). '
                    f'Leaving out one fold at a time gave differences from {omit.min():+.6f} to {omit.max():+.6f}.')
    t=read_table('external')
    text.extend(['## Retrospective transfer',
            'One frozen prediction was used across the wavelengths of each specimen. '
            'The 305-species sensitivity cohort contains the entire 303-species cohort.'])
    for n in (303,305):
        v=t[(t.cohort==n)&(t.wave==0)&(t.model==OMEGA)].iloc[0]
        text.append(f'In {v.n_species} species ({v.n_specimens} specimens, {v.n_obs} observations), '
             f'Ω changed {v.edited_specimens} spectra relative to S. The detected set changed in {v.changed_detected} observations. '
             f'Macro F1 was {v.f1:.6f}, a difference of {v.delta_f1_S:+.6f} from S (95% interval {v.lo95:+.6f} to {v.hi95:+.6f}). '
             f'The edit ledger showed {v.gain} gained and {v.loss} lost matches. The false detection count changed by {v.d_fp:+d}.')
    t=read_table('paired_wave');a=read_table('paired_wave_audit')
    for w in (780,785):
        q=t[(t.cohort==303)&(t.wave==w)].set_index('metric')
        j=a[(a.cohort==303)&(a.wave==w)].iloc[0]
        text.append(f'For 532 and {w} nm ({j.n_pairs} paired specimens, {j.n_species} species), '
            f'{j.n_matched_peaks} measured peaks matched within ±8 cm⁻¹ on common support. '
            f'{j.unmatched_532} peaks at 532 nm and {j.unmatched_other} peaks at {w} nm remained unmatched. '
            f'The same predicted peak matched both measurements in {j.n_same_pred} pairs of peaks. '
            f'Macro absolute position difference was {q.at["abs_shift_cm","estimate"]:.3f} cm⁻¹. '
            f'Mean absolute peak-share difference was {q.at["share_mae","estimate"]:.4f} '
            f'({j.n_with_shares} specimens, {q.at["share_mae","n_species"]} species).')
    text.append('Intervals use 10,000 species bootstrap draws with seed 2026, stratified by fold for stress. '
                'They condition on the fitted models. Position differences are truncated by the matching tolerance. '
                'The fixed fourth-power reweighting assumes nonresonant scattering, matched modes, common temperature and geometry, '
                'comparable spectral response and negligible line-width effects. It changes no prediction.')
    (T/'g24_summary.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')

def sealed():
    assert (O/'locks/SEALED.json').is_file(),'Release seal required before scoring'
    for name in ['core','stress','external']:
        for f in ([4] if name=='external' else range(4)):
            assert (P/name/f'f{f}.npz').is_file(),(name,f)

if __name__=='__main__':
    sealed()
    for task in sys.argv[1:] or ['stress','external','endpoints','summary']:
        {'stress':stress,'external':external,'endpoints':endpoints,'summary':summary}[task]()

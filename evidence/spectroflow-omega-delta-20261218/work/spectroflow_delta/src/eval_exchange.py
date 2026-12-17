"""Locked internal post hoc intervention. No candidate or parameter selection.

Decompose released Delta versus the same-pool rule in a 2 x 2 crossing of
(score, order, bounded shift) and (price vector). Both price vectors and both
candidate pipelines are read verbatim from the pre-existing OOF choices.
Off-diagonal cells are diagnostics only and cannot replace a release.
"""
from pathlib import Path
import os,sys,json
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parents[1]
from delta_menu import menu,hard
import numpy as np
import pandas as pd
from eval_delta import P,T,Q,g,core,check_seal,read,table,save

def fold(f,config,m):
    released=read(P/'core'/f'f{f}.npz','i c Rule y name action rule_action Simple simple_action')
    n=str(released['name'])
    obs=read(D/'cache/obs'/(n+'.npz'))
    for k in ['i','c']:np.testing.assert_array_equal(obs[k],released[k])
    out={}
    for bank in ['Delta','Rule']:
        triplet=menu(n,config[bank]['recipe'],obs)
        for cost in ['Delta','Rule']:
            p=[config[cost][k] for k in ('add','drop','swap')]
            idx,_=hard(triplet,p)
            y=triplet['specs'][np.arange(len(idx)),idx]
            if bank==cost:
                np.testing.assert_array_equal(idx,released['action' if bank=='Delta' else 'rule_action'])
                np.testing.assert_array_equal(y,released['y' if bank=='Delta' else 'Rule'])
            if bank=='Delta' and cost=='Delta':
                np.testing.assert_array_equal(released['Simple'],triplet['specs'][np.arange(len(idx)),released['simple_action']])
            out[(bank,cost)]=(y,idx)
    refs={i:g.Truth(m['y'][i],m['ym'][i]) for i in np.unique(obs['i'])}
    rows=[]
    for j,(i,c) in enumerate(zip(obs['i'],obs['c'])):
        tr=refs[i]
        base=core.evaluate(obs['S'][j],tr)[0]
        count=sum(len(v) for _,_,v in tr.sections)
        for (bank,cost),(y,idx) in out.items():
            hits,bad,_,rmse=core.evaluate(y[j],tr)
            rows.append(dict(fold=f,row=j,species=str(m['species'][i]),specimen_id=str(m['ids'][i]),
                c=int(c),condition=core.CONDS[c],bank=bank,cost=cost,arm=bank[0]+cost[0],
                released=int(bank==cost),action=idx[j],tp=len(hits),fp=len(bad),n_ref=count,
                gain=len(set(hits)-set(base)),loss=len(set(base)-set(hits)),rmse=rmse))
    return rows

def replay():
    check_seal()
    config=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
    m=read(g.R/'inputs2026.npz','ids species fold y ym')
    v=pd.DataFrame([r for f in range(4) for r in fold(f,config[f],m)])
    assert len(v)==4*800
    save(v,'exchange_views',Q)
    raw=['tp','fp','gain','loss'];metrics=['f1','mfp','rmse',*raw]
    keys=['bank','cost','arm','released','fold','species']
    group=v.groupby(keys+['condition'])
    a=group[raw+['n_ref']].sum()
    a['rmse']=group.rmse.mean();a['mfp']=a.fp/group.size()
    a['f1']=(2*a.tp/(a.n_ref+a.tp+a.fp)).fillna(1.)
    a=a.reset_index()
    g0=a[a.condition!='clean'].groupby(keys)
    b=g0[raw+['n_ref']].sum().join(g0[['f1','mfp','rmse']].mean()).reset_index()
    sp=pd.concat([a,b.assign(condition='degraded')],ignore_index=True)
    save(sp,'exchange_species',Q)
    group=sp.groupby(['condition','bank','cost','arm','released'])
    summary=group[raw+['n_ref']].sum().join(group[['f1','mfp','rmse']].mean()).reset_index()
    old=table('core')
    for q in summary[summary.released==1].itertuples():
        r=old[(old.condition==q.condition)&(old.method==q.bank)].iloc[0]
        for key in metrics:assert abs(getattr(q,key)-r[key])<1e-12
    save(summary,'exchange')
    rows=[]
    for cond,sub in sp.groupby('condition'):
        cube=sub.pivot(index=['fold','species'],columns='arm',values=metrics).sort_index()
        f=cube.index.get_level_values('fold').to_numpy()
        assert len(f)==88 and np.array_equal(f,np.repeat(np.arange(4),22))
        bank=core.draws(f)
        for metric in metrics:
            b=cube[metric]
            score_rule=b.DR-b.RR;score_neural=b.DD-b.RD
            price_rule=b.RD-b.RR;price_neural=b.DD-b.DR
            score=.5*(score_rule+score_neural)
            price=.5*(price_rule+price_neural)
            net=b.DD-b.RR
            np.testing.assert_allclose(score+price,net,rtol=0,atol=1e-14)
            for effect,d in [('bank_at_rule_price',score_rule),('bank_at_neural_price',score_neural),
                ('price_on_rule',price_rule),('price_on_neural',price_neural),('average_bank',score),
                ('average_price',price),('interaction',score_neural-score_rule),('official_difference',net)]:
                scale=1 if metric in raw else len(d)
                low,high=np.quantile((bank@d.to_numpy())/scale,[.025,.975])
                rows.append(dict(condition=cond,metric=metric,effect=effect,estimate=d.sum()/scale,lo95=low,hi95=high,
                                 n_species=88,n_boot=10000,seed=2026,track='post hoc, internal only'))
    diag=pd.DataFrame(rows)
    save(diag,'exchange_effects')
    receipt=dict(status='PASS',scope='Post-seal internal replay only. Off-diagonal arms cannot replace a registered prediction.',
        diagonal_equal_spectra=int(v.released.sum()),diagonal_equal_actions=int(v.released.sum()),
        same_menu_simple_equal_spectra=len(v)//4,seeds=[2026,2027,2028],
        derived_from='locks/GENERATOR.json',prices=['add','drop','swap'],
        network_intervention='Peak scoring, menu order, suppression and bounded displacement change together.',
        columns='First letter describes proposal machinery. Second letter describes OOF price vector. D is Delta, R is the analytic rule.',
        descriptive_interval='10000 paired species draws with replacement, stratified by fold, seed 2026.',
        endpoints_replaced=False)
    (Q/'exchange_check.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(diag[diag.condition.isin(['clean','degraded','snr10'])&(diag.metric=='f1')&diag.effect.isin(
          ['average_bank','average_price','interaction','official_difference'])].to_string(index=False))

if __name__=='__main__':replay()

from analysis_tables import *
def rd(n):return pd.read_csv(T/(n+'.csv'))
def dump(x,n):x.to_csv(T/(n+'.csv'),index=False)
def finish():
    b=rd('internal_scores');t=[b];fields=['point','model']
    for c,co in [('mask_mean',COND[1:3]),('noise_mean',COND[3:]),('degraded_mean',COND[1:])]:
        sub=b[b.condition.isin(co)];g=sub.groupby(fields);t.append(g.mean(numeric_only=True)[g.size()==len(co)].reset_index().assign(condition=c))
    full=pd.concat(t)[b.columns];dump(full,'Table2_robustness');r=rd('route_decisions');rows=[]
    for (pt,c,ref),g in r.groupby(['point','condition','reference']):
        a=g[g.changed];com=g.common.sum();assert a.net_tp.sum()==g.net_tp.sum() and a.net_fp.sum()==g.net_fp.sum()
        rows.append(dict(point=pt,condition=c,reference=ref,n=len(g),**{'unique_'+str(n):(g.distinct==n).sum() for n in (1,2,3)},**{'use_'+n:(g.selected==n).sum() for n in NAMES},switches=g.switch.sum(),changed=len(a),switch_rate=g.switch.mean(),change_rate=g.changed.mean(),gained=a.gained.sum(),lost=a.lost.sum(),net_tp=a.net_tp.sum(),net_fp=a.net_fp.sum(),changed_no_net_tp=(a.net_tp==0).sum(),shared_tp=com,delta_appd_cm=(g.pos_err.sum()-g.ctrl_err.sum())/com if com else np.nan,mean_regret=g.regret.mean(),control_regret=g.regret_ref.mean(),threshold=(g.fallback=='threshold').sum(),ref_best=(g.fallback=='reference_best').sum()))
    pair=rd('paired');ix=['point','condition','reference'];s=pair.query('population=="internal" and metric=="macro_f1"');route=pd.DataFrame(rows).merge(s.drop(columns=['n','population','metric','wavelength','cohort']),on=ix,validate='1:1');dump(route,'routing_effects')
    rc=rd('truth_reachability');key=['point','condition','bank','fold','half','species','sample_id'];u=rc.assign(total=1,**{k:(rc.reason==k).astype(int) for k in ['unreachable','ranking','threshold']}).groupby(key,as_index=False)[['total','reachable','actual','rescued','unreachable','ranking','threshold']].sum();m=rd('menu_samples');u=m.merge(u,on=key,how='left',suffixes=('','_peaks'),validate='m:1');dump(u,'candidate_reachability');reach=rd('reachability').groupby(['point','condition','bank'],as_index=False).sum(numeric_only=True);assert (reach.n==reach.actual+reach.unreachable+reach.ranking+reach.threshold).all()
    v=rd('expert_diversity').groupby(['point','condition','pair'],as_index=False)[['same_donor','same_spectrum','rms','amp_abs','support_iou','different_peaks']].mean();dump(v,'diversity_means')
    k=rd('candidate_ledger');a=k[k.legal].groupby(['point','condition','expert','fold']).agg(n=('amp','size'),median_amp=('amp','median'),low_rate=('low','mean'),high_rate=('high','mean'),max_abs_shift=('shift','max'),max_abs_mass_error=('mass_error',lambda x:x.abs().max()),min_slope=('min_slope','min'),mean_support=('support','mean'),silent=('tp',lambda x:int(((x+k.loc[x.index,'fp'])==0).sum())),**{'mean_term%d'%i:('term%d'%i,'mean') for i in range(7)}).reset_index();dump(a,'physical_checks')
    data=[];ts=[]
    for path in sorted(T.glob('native_*.json')):
        h=cfg(path);times=h.pop('times');data.append(h);ts.extend([dict(arm=h['arm'],trial=i,ms=x) for i,x in enumerate(times)])
    native=save(data,'native_cost');save(ts,'native_queries')
    panels={'cross':rd('cross_scores'),'intervention':rd('cross_effects'),'reach':reach,'menu':rd('menu_scores'),'diversity':v,'route':route,'constraints':a,'cost':native,'amplitude':rd('amplitude_scan'),'paired':pair.query('population=="internal"')}
    save([d.assign(panel=n) for n,d in panels.items()],'Table3_mechanisms')
    ext=rd('external_scores');risk=rd('risk_results');xp=pair.query('population=="external"');
    for co,pop,name in [(303,'common392','Table4_transfer'),(305,'repair394','SI_transfer305')]:
        save([ext[ext.cohort==co].assign(panel='performance'),xp[xp.cohort==co].assign(panel='paired'),risk[risk.population==pop].assign(cohort=co,wavelength=0,panel='risk')],name)
    q=full.query('point=="fp130" and condition in ["clean","degraded_mean"] and model in ["B","B_G","R1","R2","D","old_F","MatchedMLP","Rule","PhysRoute","Fixed"]');print(q[['model','condition','macro_f1','rmse','actual_fp','recall','top1','zero_rate','tp']].round(5).to_string(index=False))
if __name__=='__main__':finish()

"""Source-linked text and figure audit for the locked supplement only."""
from pathlib import Path
from functools import lru_cache
import pandas as pd,numpy as np,json,re,math
R=Path(__file__).resolve().parent
O=R.parent;D=O.parent/'spectroflow_delta'
@lru_cache(None)
def table(ref):
 p=R/(ref+'.csv')
 return pd.read_csv(p,float_precision='round_trip')
ledger=[]
def field(key):
 name,j,field,*fmt=key.split('|')
 fmt=fmt[0] if fmt else '.6f'
 frame=table(name)
 subset=frame
 for sel in j.split(','):
  k,val=sel.split('=')
  subset=subset[subset[k].astype(str)==val]
 if len(subset)!=1:raise ValueError(key)
 row=int(subset.index[0])
 val=frame.loc[row,field]
 txt=format(float(val),fmt)
 assert np.isfinite(float(val))
 ledger.append(dict(source=name+'.csv',record=row+1,selector=j,column=field,value=val,format=fmt,printed=txt))
 return txt
def checks():
 a=table('gallery_check/check').set_index('pool')
 b=table('gallery_limits').set_index('pool')
 for k,t in [('five','five_slots'),('five_first','five_plus_first_template'),('five_both','five_plus_shortlist_templates')]:
  assert a.loc[k,'hits']==b.loc[t,'raw_query_hits_max']
  np.testing.assert_allclose(a.loc[k,'macro_top1'],b.loc[t,'macro_top_max'],atol=1e-14,rtol=0)
  np.testing.assert_allclose(a.loc[k,'f1_given_max_top1'],b.loc[t,'joint_f1' if k=='five_both' else 'max_f1_under_fp'],atol=1e-14,rtol=0)
 v=table('gallery_check/weights')
 assert sum(v.total_queries)==72 and sum(v.n_species)==38 and v.second_increment.sum()==1
 assert v[v.second_increment==1].query_weight.item()=='1/76'
 assert abs(a.loc['five_both','macro_top1']-a.loc['five','macro_top1']-1/76)<1e-14
 l=table('label_agreement').set_index('pool').loc['all']
 assert l.TP==1809 and l.known==19771 and l.total==19914 and l.FP+l.FN+l.safe_outside_known==0
 z=table('ranking_depth').set_index('metric')['diff']
 assert abs(z.loc[['top_neg','neg2_3','neg4_10','neg11plus']].sum()-z.auc)<1e-14
 u=table('inner_ranks').query("scope=='degraded'")
 assert len(u)==5 and (u.post_first<u.prior_first).all() and (u.auc_delta>0).all() and sum(u.first_delta>0)==2
 w=table('readout');s=table('separators')
 assert len(w)==10 and (s.upper_min_margin<0).all() and (w.all_four_and_caps==0).all()
 v=table('capacity/gaps')
 assert (v.menu_joint==[True,False,True,False,True]).all() and not v.veto_joint.any()
 assert table('shift_reversion').query('positive_joint==1').reversions.min()==19
 v=table('transfer/rarity').iloc[-1]
 assert v.distinct_subsets==math.comb(113,11) and v.positive_and_both==5
 w=table('voi/edits')
 assert w.query('both_pass==1').replaced_slots.min()==17 and w.query('stretch_both_pass==1').replaced_slots.min()==20
 for file,passed in [(D,12),(O,7)]:
  g=pd.read_csv(file/'scores/goal_report.csv',float_precision='round_trip')
  assert len(g)==46 and sum(g.main_status=='MET')==passed and not (g.stretch_status=='MET').any() and g.stretch.notna().sum()==8
 for kind in ('pdf','svg','png'):
  assert (R/'figures'/('S1.'+kind)).is_file()
 for panel,ref,cols in [('A','ranking_depth',['diff','lo','hi']),('B','gallery_limits',['raw_query_hits_max','macro_top_max']),
                        ('D','voi/edits',['maximum_f1','constrained_maximum_f1','minimum_fp'])]:
  v=table('figures/S1'+panel);k=v.columns[0]
  orig=table(ref).set_index(k).loc[v[k].values]
  for j in cols:np.testing.assert_allclose(orig[j].to_numpy(float),v[j].to_numpy(float),atol=0,rtol=0,equal_nan=True)
 v=table('figures/S1C').set_index('metric')
 t=table('capacity/capacity').query('panel==4').set_index('policy')
 for k in ('locked','veto_cap','full_cap'):assert v[k].tolist()==t.loc[k,v.index].tolist()
 assert list(v.goal)==[.232,.176,.150,.136]
def render(src,dest):
 start=len(ledger)
 template=(R/src).read_text(encoding='utf8')
 result=re.sub(r'\[\[([^]\n]+)\]\]',lambda m:field(m.group(1)),template)
 result=result.replace('组合仍比规则低 -','组合相对规则的首选差仍为 -').replace('( +','(+').replace('( -','(-').replace(' ).',').')
 assert '[[' not in result
 for it in ledger[start:]:it['document']=dest
 for url in re.findall(r'\]\(([^)]+)\)',result):
  if url not in ('SUPPLEMENT.md','README.md','numbers.csv','verified.json','replay.json'):
   assert (R/url.split('#')[0]).exists(),url
 (R/dest).write_text(result,encoding='utf8')
 assert (R/dest).read_text(encoding='utf8')==result
def main():
 checks()
 render('zh.template','README.md');render('en.template','SUPPLEMENT.md')
 df=pd.DataFrame(ledger)
 for row in df.itertuples():
  assert format(float(table(row.source[:-4]).iloc[row.record-1][row.column]),row.format)==row.printed
 df.to_csv(R/'numbers.csv',index=False)
 report=dict(rendered_source_values=df.groupby('document').size().to_dict(),format_mismatches=0,
  links_checked=True,figure_panels=['A','B','C','D'],gallery_methods_agree=True,
  formal_status=dict(Omega=7,Delta=12,required=46,stretch_pass=0,stretch_total=8))
 (R/'verified.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
 print(report)
if __name__=='__main__':main()

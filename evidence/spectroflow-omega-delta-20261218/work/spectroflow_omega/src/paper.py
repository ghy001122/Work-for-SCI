"""Render paper and audit each empirical number against a uniquely addressed row."""
from pathlib import Path
import csv, json, re, sys, io
from functools import lru_cache
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parents[1]
M=O/'manuscript'
E=O/'evidence'
mode=sys.argv[1] if len(sys.argv)>1 else 'check'
assert mode in ('build','check','sync')
def emit(p,s):
 if mode=='build':p.write_text(s,encoding='utf-8')
 else:assert p.read_text(encoding='utf-8-sig')==s, 'Source or document mismatch '+str(p)
def csvtext(rows):
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows);return f.getvalue()
def file(k):
 return (k if '/' in k else 'tables/'+k)+'.csv'
@lru_cache(None)
def df(k):
 return pd.read_csv(O/file(k),float_precision='round_trip',encoding='utf-8-sig')
def row(k,**keys):
 a=df(k);m=np.ones(len(a),bool)
 for c,v in keys.items():m&=(a[c]==v).to_numpy()
 assert sum(m)==1,(k,keys,sum(m))
 return k,int(np.flatnonzero(m)[0]),json.dumps(keys,ensure_ascii=False)
def core(m='Omega',c='degraded'):return row('core',method=m,condition=c)
def pair(m='S',c='degraded'):return row('core_paired',condition=c,method='Omega',comparator=m,metric='f1')
def stress(m='Omega',u='four_category'):return row('stress',model=m,unit=u)
def rec(k='all'):return row('recovery',scope='degraded',kind=k,fold='all')
def route(m='Omega',a='all'):return row('core_routes',method=m,condition='degraded',action=a)
def shift(a):return row('shift',arm=a,fold='all')
def ident(d):return row('g3_identity_summary',denominator=d,fold='all')
def gp(m,metric):return row('g3_paired',model=m,reference='S' if m=='Omega' else 'template',metric=metric)
def ext(n=303,m='Omega',w=0):return row('external',model=m,cohort=n,wave=w)
def wave(w,c):return row('paired_wave',cohort=303,wave=w,metric=c)
def wa(w):return row('paired_wave_audit',cohort=303,wave=w)
def voi(m='triage',b=25,q='global'):return row('voi',condition='four',mode=q,method=m,budget_pct=b)
def uq(t='empirical',l=.8):return row('uq',track=t,scope='degraded',fold='all',level=l)
def src(r,c):
 k,i,keys=r
 return df(k).at[i,c]
numbers=[];audits=[]
def v(r,c,fmt='.6f'):
 k,i,keys=r;x=src(r,c)
 assert np.isfinite(x),(r,c)
 if fmt.endswith('.0f'):assert x==int(x),(r,c,x)
 label=format(float(x),fmt)
 numbers.append(dict(source=file(k),data_row=i+1,row_key=keys,column=c,value=repr(float(x)),fmt=fmt,printed=label))
 return '«'+str(len(numbers)-1)+'»'
def n(r,c):return v(r,c,'.0f')
def delta(r,c='delta'):return v(r,c,'+.6f')
def signed(r,c):return v(r,c,'+.0f')
def ci(r,lo='lo95',hi='hi95',fmt='+.6f'):return '['+v(r,lo,fmt)+', '+v(r,hi,fmt)+']'
def table(header,rows):
 return '\n'.join(['| '+' | '.join(header.split('|'))+' |','|'+('---|'*len(header.split('|')))]+['| '+' | '.join(map(str,a))+' |' for a in rows])
def fig(i,title,desc):
 key=['','Fig1_method','Fig2_paired','Fig3_recovery','Fig4_transfer','Fig5_voi'][i]
 return f'![{title}](../figures/{key}.png)\n\n**Figure {i}. {title}.** {desc} [Vector graphic](../figures/{key}.svg) · [PDF](../figures/{key}.pdf)'
def render(s,path):
 def replace(m):
  d=numbers[int(m[1])]
  audits.append(dict(document=path,line=s.count('\n',0,m.start())+1,**d))
  return d['printed']
 return re.sub(r'«(\d+)»',replace,s)
d=core();c=core(c='clean');s=core('S');sc=core('S','clean');p=pair();pc=pair(c='clean')
t=stress();e=ext();e2=ext(305);q=voi();qr=voi('random');qw=voi(q='within_fold')
a=rec();t1=rec('T1');add=route(a='ADD');r=shift('reg');tem=shift('template')
h=ident('historical');h2=ident('same_track');ha=ident('all');g=gp('reg','continuous_gain');nt=gp('Omega','delta_tp')
sw=row('g3_swap');cost=row('native')
def fun(label):return n(row('figures/g3_funnel',label=label),'n')
def claimset():
 claims=[]
 for _,ep in df('endpoints').iterrows():
  k=ep.metric;rr=row('scores/goal_report',metric=k);track=ep.track
  assert float(src(rr,'value'))==float(ep.value),(k,src(rr,'value'),ep.value)
  grp=src(rr,'group')
  limits={'G1':'Repeated development species and scoped upstream proxies.','G2':'Conditions held out here have a development history.','G3':'Diagnostic bounds and published matches have different denominators.','G4':'Previously inspected and overlapping cohorts.','G5':'Simulated complete restoration, conditional on fixed predictions.'}
  names={'clean_f1':'Clean species-macro F1','clean_mfp':'The clean macro false-detection rate','top1':'Eligible clean macro top-1 accuracy','deg_f1':'Mean degraded macro F1','deg_mfp':'The degraded macro false-detection rate','deg_fp':'The degraded false-detection count','mask25':'Mask25 F1','snr10':'SNR10 F1','stress_f1':'Four-category macro F1','stress_fp':'The stress false-detection count','stress_empty':'Macro stress empty fraction','stress_mislead_vs_R2':'Stress false-only fraction relative to R2','net_tp':'The degraded change in true positives relative to S','hard537':'The number of distinct historical misses recovered','shift_mae_diff':'The regression minus template center MAE in inverse centimeters','shift_net_tp':'The fixed-family change in true positives','shift_release_unique':'The count of unique released regression recoveries over template','voi25':'Whole-queue F1 after quarter-budget restoration','voi25_fp_delta':'The quarter-budget false-positive difference from random','voi25_fp_upper95':'The upper interval limit of the quarter-budget false-positive difference'}
  if k.startswith('ext'):
   names[k]='In the '+k[3:6]+'-species cohort, '+{'f1':'macro F1','vs_S':'the F1 difference from S','net_tp':'the net change in matches from S','edits':'the count of edited specimens'}[k[7:]]
  if k not in names:
   z,ref=k.split('_vs_')
   names[k]=('Whole-queue F1 at '+z[3:]+'% minus that of ' if z.startswith('voi') else {'clean':'Clean','deg':'Degraded','stress':'Stress'}[z]+' F1 minus that of ')+{'risk':'distance ranking','few':'few-peak ranking'}.get(ref,ref)
  interval=''
  if ep.source.endswith('paired.csv'):
   key=json.loads(ep.row_key) if ep.row_key.startswith('{') else {'row_key':ep.row_key}
   z=row(ep.source[:-4],**key);fields=df(z[0]).columns
   left,right=('lo95','hi95') if 'lo95' in fields else ('delta_f1_lo','delta_f1_hi')
   if left in fields:interval=ci(z,left,right)
  for name,z in [('net_tp',nt),('shift_net_tp',gp('reg','delta_tp')),('shift_mae_diff',g)]:
   if k==name:interval=ci(z,'lower','upper')
  if k in ('ext303_vs_S','ext305_vs_S'):interval=ci(ext(int(k[3:6])))
  if k=='voi25_fp_delta':interval=ci(q,'delta_total_fp_lo','delta_total_fp_hi')
  if k.startswith('voi') and k.endswith('_vs_random'):interval=ci(voi(b=int(k[3:5])),'delta_f1_lo','delta_f1_hi')
  value=v(row('endpoints',metric=k),'value')
  claims.append(dict(metric=k,sentence=names[k]+' was '+value+'.',group=grp,track=track,denominator=ep.denominator,source=ep.source,row_key=ep.row_key,column=ep.column,comparator='' if pd.isna(ep.comparator) else ep.comparator,interval95=interval or 'point only',grade={'G1':'internal development','G2':'reserved stress','G3':'paired mechanism','G4':'retrospective','G5':'simulation'}[grp],status=src(rr,'main_status'),limit=limits[grp]))
 for k,z,col,desc,den,comp,limit in [
 ('T1loss',t1,'n_lost','The number of lost matches on T1 views','T1 degraded views','S','Conditional on the chosen action.'),
 ('ADDgain',add,'gain','The number of matches gained on local additions','Released degraded ADD','S','Does not estimate all candidate benefits.'),
 ('empirical90',uq(l=.9),'detected_coverage','Coverage including failures of association','All degraded reference instances','nominal 90%','Main descriptive calibration only.'),
 ('split90',uq('split_joint',.9),'uninformative','The proportion of vacuous joint sets','Held-out species','nominal 90%','Includes infinite scores.'),
 ('recovery_unique',h,'omega_only','The number of exclusive historical recoveries','Historical all-expert misses','S','Archive identities, deduplicated.'),
 ('wave780',wave(780,'common_dice'),'estimate','Paired peak Dice for 532 and 780 nm','Primary paired records','532 nm','Common support only.'),
 ('wave785',wave(785,'common_dice'),'estimate','Paired peak Dice for 532 and 785 nm','Primary paired records','532 nm','Common support only.'),
 ('native',cost,'ms_per_input','Mean CPU latency in milliseconds per input','First eight clean inputs of fold zero','sealed outputs','Single CPU batch with prepared library.')]:
  claims.append(dict(metric=k,sentence=desc+' was '+v(z,col)+'.',group='support',track=z[0],denominator=den,source=file(z[0]),row_key=z[2],column=col,comparator=comp,interval95=ci(z) if k.startswith('wave') else 'point only',grade='diagnostic',status='descriptive',limit=limit))
 return claims
def t1_ledger():
 ledger=df('scores/g3_views')
 bucket=ledger[(ledger.c>0)&(ledger.kind=='T1')].copy()
 assert len(bucket)==src(t1,'n') and bucket.lost.sum()==src(a,'n_lost')
 bucket['fp_event']=np.select([bucket.delta_fp<0,bucket.delta_fp>0],['fewer','more'],default='equal')
 bucket['match_event']=np.select([bucket.lost>0,bucket.gained>0],['lost','gained'],default='unchanged')
 cells=[]
 for ev in ['lost','gained','unchanged','all']:
  l=bucket if ev=='all' else bucket[bucket.match_event==ev]
  cells.append(dict(event=ev,views=len(l),species=l.species.nunique(),fewer=int((l.delta_fp<0).sum()),equal=int((l.delta_fp==0).sum()),more=int((l.delta_fp>0).sum()),delta_tp=l.delta_tp.sum(),delta_fp=l.delta_fp.sum(),source='scores/g3_views.csv'))
 emit(O/'tables/t1_tradeoff.csv',csvtext(cells))
 out=ledger[ledger.c>0].groupby('species',sort=True).agg(views=('i','size'),edits=('changed','sum'),gained=('gained','sum'),lost=('lost','sum'),retained=('retained','sum'),delta_tp=('delta_tp','sum'),delta_fp=('delta_fp','sum'))
 hist=df('scores/g3_identities').groupby('species')[['omega_only','S_only','both']].sum()
 diff=df('scores/core_contributions')
 diff=diff[(diff.condition=='degraded')&(diff.comparator=='S')].set_index('species')[['omega_f1','control_f1','delta']]
 out=out.join(hist,how='left').join(diff,how='left')
 assert len(out)==88 and out.delta.notna().all() and np.isclose(out.delta.mean(),src(p,'delta'))
 assert out.delta_tp.sum()==src(a,'net_tp') and out.delta_fp.sum()==src(a,'delta_fp')
 emit(O/'tables/degraded_species.csv',out.to_csv(float_format='%.17g',lineterminator='\n'))
 return row('t1_tradeoff',event='lost'),row('t1_tradeoff',event='unchanged')
lt,ut=t1_ledger()
claims=claimset()
claims.append(dict(metric='lost_and_fewer_fp',sentence='Of the T1 views that lost a reference match, '+n(lt,'fewer')+' reduced false detections.',group='G3',track='post hoc decomposition',denominator=str(src(lt,'views'))+' T1 views with at least one lost match',source=file(lt[0]),row_key='event=lost',column='fewer',comparator='S',interval95='point only',grade='post hoc descriptive',status='diagnostic',limit='Conditioning on reference outcomes cannot define a release rule.'))
def bg(unit):return row('bg_replay',unit=unit)
def bg_p(unit,key='f1'):return row('bg_replay_paired',unit=unit,metric=key)
for unit in ['degraded','snr10','four_category']:
 ref=bg_p(unit)
 claims.append(dict(metric='omega_vs_bg_'+unit,sentence='The paired difference in macro F1 between Ω and the frozen Gaussian reconstruction was '+delta(ref)+'.',group='G2' if unit=='four_category' else 'G1',track='supplement following main lock',denominator=n(bg(unit),'n_obs')+' views in 88 species',source=file(ref[0]),row_key=ref[2],column='delta',comparator='B_G',interval95=ci(ref),grade='frozen post-lock replay',status='supplement',limit='Same views, original single stochastic pass per query. No policy selection or modification of the primary gate.'))
emit(E/'claims.csv',render(csvtext(claims),'evidence/claims.csv'))


def tbl1():
 out=[]
 for m in ['B','B_G','D','R1','R2','S','W','Wbudget','Repair','Simple','Omega']:
  z=core(m,'clean');fields=[m.replace('Omega','Ω'),v(z,'f1'),v(z,'top1'),v(z,'mfp'),v(z,'recall'),v(z,'rmse')]
  z=bg('degraded') if m=='B_G' else core(m)
  out.append(fields+[v(z,'f1'),n(z,'tp'),n(z,'fp'),v(z,'mfp'),v(z,'recall'),v(z,'rmse')])
 return table('Model|Clean F1|Top-1|FP/view|Recall|RMSE|Degraded F1|TP|FP|FP/view|Recall|RMSE',out)
def tbl2():
 out=[]
 for u in ('Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20','four_category'):
  z=stress(u=u)
  out.append([u.replace('four_category','Four categories'),n(z,'n_obs')]+[v(stress(m,u),'f1') for m in ['S','W','R2','Simple','Omega']]+[n(z,'tp'),n(z,'fp'),v(z,'empty'),v(z,'misleading')])
 return table('Cell|Views|S|W|R2|Simple|Ω|Ω TP|Ω FP|Empty|False only',out)
def tbl3():
 out=[]
 for k in ['K','T0','T1','template','half','full','reg','all']:
  z=rec(k);out.append([k,n(z,'n'),n(z,'n_gained'),n(z,'n_lost'),n(z,'retained'),signed(z,'net_tp'),signed(z,'delta_fp')])
 tab=table('Released action|Views|Gained|Lost|Kept|ΔTP|ΔFP',out)
 out=[]
 for k in ['template','half','full','reg']:
  z=shift(k);out.append([k,n(z,'invalid'),v(z,'continuous_mae'),v(z,'discrete_mae'),n(z,'tp'),n(z,'fp'),signed(z,'delta_tp'),n(z,'changed_detected'),n(z,'changed_graph'),n(z,'changed_f1')])
 tab+='\n\n'+table('Fixed family|Invalid|Center MAE|Detected MAE|TP|FP|ΔTP|Δ detections¹|Δ graph¹|Δ F1¹',out)
 out=[]
 for track in ['empirical','split_matched','split_joint']:
  for level in [.8,.9]:
   z=uq(track,level);out.append([track.replace('_',' '),v(z,'level','.0%'),n(z,'n_test'),v(z,'coverage'),v(z,'detected_coverage'),v(z,'uninformative'),'∞' if np.isinf(src(z,'mean_width')) else v(z,'mean_width','.2f')])
 return tab+'\n\n'+table('Localization|Nominal|Units|Coverage|Detected & covered|Vacuous|Mean width',out)
def tbl4():
 out=[]
 for size in (303,305):
  for m in ['S','W','R2','Repair','Simple','Omega']:
   z=ext(size,m);out.append([n(z,'n_species'),m.replace('Omega','Ω'),v(z,'f1'),v(z,'rmse'),n(z,'tp'),n(z,'fp'),n(z,'edited_specimens'),n(z,'changed_detected'),n(z,'gain'),n(z,'loss'),signed(z,'net_tp')])
 tab=table('Species|Method|F1|RMSE|TP|FP|Edited specimens|Δ peak sets¹|Gains|Losses|Net TP',out)
 out=[]
 for w in (780,785):
  z=wa(w);sh=wave(w,'share_mae')
  out.append([str(w),n(z,'n_pairs'),n(z,'n_species'),n(z,'n_matched_peaks'),n(z,'unmatched_532'),n(z,'unmatched_other'),v(wave(w,'common_dice'),'estimate'),v(wave(w,'abs_shift_cm'),'estimate','.3f'),v(sh,'estimate'),n(sh,'n_valid_pairs'),n(sh,'n_species')])
 return tab+'\n\n'+table('Other nm|Pairs|Species|Matches|Unpaired 532|Unpaired other|Dice|Position MAE|Share MAE|Share pairs|Share species',out)
def tbl5():
 out=[]
 for m in ['none','random','distance','current','few','fixed','triage']:
  for queue in (['global','within_fold'] if m in ['triage','random'] else ['global']):
   fields=[m,queue.replace('_',' ')]
   for b in (10,25,50):
    z=voi(m,b,queue);fields += [v(z,'f1'),v(z,'total_fp','.2f')]
   z=voi(m,25,queue)
   out.append(fields+[v(z,'zero_to_hit','.2f'),v(z,'hit_to_zero','.2f')])
 return table('Order|Queue|F1 10%|FP|F1 25%|FP|F1 50%|FP|First hits at 25%|Last hits lost at 25%',out)
def references():
 entries=re.split(r'(?m)^@\w+\{',(M/'references.bib').read_text(encoding='utf-8-sig'))[1:]
 refs=[]
 for block in entries:
  key=block.split(',')[0]
  def field(k):
   match=re.search(r'\b'+k+r'\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}',block,re.M)
   return match[1].replace('{','').replace('}','') if match else ''
  author=field('author').split(' and ');names=[x.split(',')[0] for x in author]
  lbl=names[0]+' et al.' if len(names)>2 else ' and '.join(names)
  uri='https://doi.org/'+field('doi') if field('doi') else field('url')
  assert uri.startswith('https://') and field('title') and field('year'),key
  detail=', '.join(z for z in [field('volume'),field('pages').replace('--','–')] if z)
  detail=(', '+detail if detail else '')+'.'+(' '+field('note')+'.' if field('note') else '')
  refs.append((key,f"{lbl} ({field('year')}). [{field('title')}]({uri}). *{field('journal') or field('booktitle')}*{detail}"))
 return refs
refs=references()
def cited(txt):
 for i,(key,_) in enumerate(refs,1):
  assert '@'+key in txt,key
  txt=txt.replace('@'+key,str(i))
 assert not re.search(r'@[a-zA-Z]',txt)
 return txt+'\n\n## References\n\n'+'\n'.join(f'{i}. {x}' for i,(_,x) in enumerate(refs,1))+'\n'
def newpeak(name):
 return n(row('scores/g3_views',species=name,gained=1),'new')
def unhit(to):
 return row('stress_transitions',unit='four_category',comparator='S',before='empty',after=to)
def main():
 return cited(fr"""# From plausible lines to recovered peaks in infrared-to-Raman prediction for unseen mineral species

## Abstract

A mineral spectrum generator can offer a plausible Raman line at the correct frequency and still discard it when deciding which spectrum to return. We measured that gap under a false-peak budget. SpectroFlow-Ω uses observable infrared evidence and a training-library co-occurrence graph to propose whole-spectrum replacements and nonnegative local edits. A neural decision model learns from the exact expected species-level peak F1 of a finite menu. In a grouped development study of {n(c,'species')} species and {n(c,'views')} specimens, a retrospective search found a safe local addition in {fun('Any valid family')} of {n(d,'views')} degraded views. The model released {n(add,'selected')} additions, of which {n(add,'safe_gain')} produced a safe gain. Relative to a smooth physical parent, the complete system gained {n(a,'n_gained')} matches, lost {n(a,'n_lost')} and reduced false detections from {n(a,'FP_S')} to {n(a,'FP')}. Degraded macro F1 was {v(d,'f1')} versus {v(s,'f1')} (paired difference {delta(p)}, 95% interval {ci(p)}). Clean macro F1 was {v(c,'f1')} versus {v(sc,'f1')}. In a previously examined external cohort of {n(e,'n_species')} species, edits changed {n(e,'edited_specimens')} predictions and yielded {n(e,'gain')} additional matches. At a quarter-budget simulated IR reacquisition, priority ranking increased false detections by {v(q,'delta_total_fp','.1f')} relative to random allocation. The main obstacle was deciding which reference matches an edit would preserve. The data support evaluating this decision separately from candidate availability, center accuracy and waveform error.

**Keywords** · infrared spectroscopy · Raman scattering · mineral spectra · peak assignment · constrained learning · selective measurement

## 1. Introduction

A missing line and a spurious line have different consequences when a synthetic Raman spectrum guides mineral identification. Missing a discriminating feature can leave related minerals indistinguishable. A plausible extra peak may suggest an unsupported identification. A smooth prediction may score well under a pointwise error and still make either mistake. We therefore ask whether a neural editor can improve the set of recovered reference peaks while limiting the number of false detections.

SpectroGen studied prediction across vibrational and diffraction modalities, including minerals [@Zhu2026SpectroGen]. Other work has used paired serum spectra and near-infrared measurements of agricultural samples for cross-modal generation [@Chang2027PIAttnGAN, @Yang2026Goji]. Contrastive identification and molecular-string prediction address related tasks with different information at inference [@Rocabert2025VibraCLIP, @Sorrentino2026Mol2Raman]. Our query contains a measured IR spectrum and its support. We withhold every specimen of the query species from its fitting library. A numerical ranking across these studies would confound differences in material, available inputs and readout.

Both measurements depend on vibrational modes. Their intensities depend on different response derivatives, involving dipole moment for IR and polarizability for Raman scattering [@Xu2024Tensor, @Bagheri2023Raman]. A Raman feature may have little local IR evidence. This makes an IR peak list an unreliable template and leaves open a narrower opportunity. A training mineral may supply a candidate frequency, other modes may support it, and observable IR quality may indicate when to trust the transfer.

We separate four questions. Does specialized scoring allow useful local additions to survive competition with whole spectra? Do normalized donor statistics remain informative as libraries grow? When does continuous displacement actually change a discrete match? Can a model distinguish failures that improve after a new measurement from successful predictions that would deteriorate? We trace these questions from candidate families through the final spectra and through a simulated decision to reacquire an input.

## 2. Materials and methods

### 2.1. Observations and partitioning

The development pairs came from the SpectroGen supplementary collection [@Zhu2026SpectroGen], whose measurements originate from RRUFF [@Lafuente2016RRUFF]. The development panel contained {n(c,'n_ref')} reference peaks under nominal 514 nm excitation. The archived angular setting alone cannot resolve crystal orientation. The IR grid contained 1,814 points from 374 to 4,000 cm⁻¹ and the Raman grid 625 points from 180 to 1,428 cm⁻¹, both at 2 cm⁻¹ spacing. We retained contiguous measurement support, interpolated within it, and used relative, individually scaled intensities. Masked bins carried an explicit indicator. Each specimen supplied its original IR, low-end gaps covering 10% and 25% of the nominal IR span (Mask10 and Mask25), and simulated Gaussian noise at 20 and 10 dB (SNR20 and SNR10). All variants stayed together.

Four disjoint groups each contained 22 species and 40 specimens. Each held-out group was predicted from the remaining 66 species. We applied nested selection [@Varma2006CV] within the latter. For a set of groups T and one group q in T, the physical library used to construct training inputs for q excluded q. Training the second stage on q used first-stage models fitted on T excluding q. We repeated this construction within smaller sets, splitting single groups in halves of 11 species when required. We used these cross-fits to select the release policy and then applied the corresponding fits on all eligible training species. Stored target supports, peak identities, degradation labels and restored inputs were unavailable to the generator and the acquisition policy. The released spectra and priorities were locked before comparative scoring. These species had informed previous development.

### 2.2. Generating an editable parent

The expert D transfers an aligned donor spectrum. R1 and R2 change retrieval and amplitude estimation. For libraries of 11, 22 and 44 species, the background was a support-normalized Gaussian smooth of species-balanced training Raman spectra with a standard deviation of 12 grid cells. For 66 species we used the archived fold-specific low-pass prior. The background weight was 0.1. Internal routing took the first available R1, R2 or D at gain 0.675 and alignment threshold 0.03. A separate G7 rule used roughness and amplitude adjustment. A physical repair P uses agreement of the two unselected expert predictions at close retrieval distances and can attenuate unsupported responses at large distances. The parent S mixes G7, P and R2 smoothly according to measured coverage, roughness and distance. The weak-consensus control W uses a hard route and may add a supported weak line. We reconstructed these controls with the same permitted libraries as Ω. Older opposite-half calibrations remain separate. B and B_G are local reconstructions of the SpectroGen approach with their archived readouts.

For local editing we combined the first eight global retrievals with up to four per band, limiting the union to 12 donor species and 24 peak families. A species contributes one of three states for each family, observed with a peak, observed without a peak, or unknown. We normalized positive counts by observed species and support by eligible species, with an explicit missing-support flag. For families j and k, only the m jointly observed species contributed to the four presence–absence counts. The signed graph weight was

$$
w_{{jk}}=\frac{{m}}{{m+\lambda}}\log\frac{{(n_{{11}}+0.5)(n_{{00}}+0.5)}}{{(n_{{01}}+0.5)(n_{{10}}+0.5)}} .
$$

We connected only distinct families more than 16 cm⁻¹ apart, distinguished unknown support and aggregated positive and negative messages separately. The graph describes association within a training collection. It cannot establish vibrational coupling.

### 2.3. Alternative-specific generation and arbitration

Inspired by alternative-specific utility networks [@Wang2020ASU], PhysASU-Net shares observed context and learns separate heads for parent risk, replacement outcomes and local families. The separation refers to features and tasks. No orthogonality constraint is imposed on learned vectors. Families attend to masked 32-point IR patches using four attention heads. Adjacent differences use valid contiguous points. The model suppresses local evidence outside IR support while retaining distant context and graph features.

Each query offers up to five mutually exclusive spectra. K preserves S. One T slot is contested by T0 replacements that keep all detected parent coordinates and T1 replacements that may omit one weak coordinate with prominence in [0.10, 0.18). In the selected recipe their score is predicted gains minus 1.5 times losses minus 0.35 times the signed change in false detections. A tie favors T0. The other slots offer up to three single additions from families separated by more than 16 cm⁻¹. Each is rendered on K with a compact nonnegative pseudo-Voigt profile, Lorentz fraction 0.4, donor width and library-bounded amplitude. Full-axis redetection must retain all parent coordinates and yield exactly one extra detection within 8 cm⁻¹ of its center.

Each family competes through an unshifted template, half and full physical steps from weak expert evidence, and a one-step neural displacement bounded by the axis and ±8 cm⁻¹. Training the displacement requires an unambiguous unmatched reference that survives exact rerendering. Other legal proposals can still provide reachability labels. We average displacements across seeds, rerender, average scores on identical alternatives, and send each family's winning rendering to the family ranking. The first-stage loss combines risk classification, replacement events and counts, family success and ranking, reachability, Huber displacement error and rendering success. Consistency training compares aligned predictions under small IR perturbations.

{fig(1,'Observed inputs, candidate spectra and release','An eligible Mask25 record illustrates the actions. The outline identifies the decision after offsets. Shading separates supervision from quantities available at inference. Each local trace represents a complete alternative.')}

### 2.4. Optimizing a species-level decision

We adapted the project's earlier count recursion to the new menu. Expected F-measure and constrained learning motivate the objective [@Waegeman2014F, @Cotter2019Games]. For one specimen, let p(j) sum action probabilities yielding j predicted detections and u(j) sum the same probabilities times their respective true-positive counts. Within a species and condition, initialize z(0) = 1 and m(0) = 0 with other entries zero. For each specimen update the count distribution z and its true-positive moment m simultaneously using discrete convolution. With N reference peaks,

$$
z'=z*p,\qquad m'=m*p+z*u,\qquad
\mathbb{{E}}[F_1]=\sum_k\frac{{2m(k)}}{{N+k}}.
$$

For N = 0 the score is z(0). The recursion is exact for independent categorical draws from fixed menus. Gradients reach action probabilities. Detection, rendering and matching remain discrete. The loss weights clean and degraded expected F1 by 0.30 and 0.70. It also penalizes lost matches, newly empty predictions, detections with no match and false peaks, with a small training-gallery reward. Projected dual updates target clean macro false detections ≤1.171, degraded macro ≤0.960 and degraded raw total ≤550 per 640 views. These targets require a separate check on hard predictions.

We used seeds 2026–2028 in every ensemble and tested three training recipes and six fixed offsets per recipe. We ranked policies by feasibility, summed relative excess, an internal F1 composite and degraded true positives. Fold-specific selection used no outer score. We also fitted a linear arbiter (Simple) on the same menus and retained the earlier Repair policy, individual expert controls and restricted editing policies. The [supplement](supplement.md) details the selection path.

### 2.5. Endpoints, external transfer and simulated reacquisition

We detected peaks separately on continuous target support with prominence 0.10 and separation of at least four bins. Within ±8 cm⁻¹ one-to-one assignment maximized match count and then minimized absolute distance. We pooled counts within each species and condition before computing twice the true positives divided by the sum of predicted and reference counts. Two empty sets scored one. We averaged species and then conditions equally. We also report raw counts and species averages of supported per-spectrum root mean squared error (RMSE), false detections and failure rates. Clean retrieval uses cosine similarity to the prespecified non-query gallery within each held-out fold on the intersection of gallery masks. Only queries with a same-species gallery counterpart qualify. Zero predictions fail retrieval.

We retained the entire specimen cluster in each of 10,000 paired species bootstrap samples, stratified by fold internally. Intervals are descriptive 95% percentile intervals conditional on fitted predictors. The prespecified stress panel assigns equal weight to four groups of conditions. These comprise three low-end masks, two masks at other locations, noise alone and a combined mask and noise. Repeated noise realizations are shared across methods. The panel was reserved from this round's training and had informed earlier design.

For external transfer we froze one prediction per specimen from the full development library. This path uses the archived 88-species B background and neural router, with the modal setting across fold locks as the G7 proxy. We pooled counts within species and excitation, averaged available excitations within species and then averaged species equally. The primary cohort had been examined in previous work. A nested sensitivity cohort restored two records by sorting each IR axis with its intensities and mask. We also compared measured spectra of the same specimen on common support across excitation wavelengths. No external observation informed a new weight, threshold or donor.

We simulated full IR reacquisition by substituting the locked clean prediction of each selected specimen for its degraded prediction. Following the decision perspective of active feature acquisition [@Valancius2024Acquisition], VOI-Triage estimated transitions in match count, including the loss of a last hit. Training associated each transition with the marginal species F1 change obtained by restoring one input. At inference we used predicted transitions and counts from the current observation. Each budget was applied separately to each condition. We integrated random selection and cutoff ties over equally probable subsets and reranked each bootstrap queue.

## 3. Results

### 3.1. Fewer false detections came with fewer matches

**Table 1. Species-level performance and raw degraded counts.** Top-1 covers {n(c,'queries')} queries in {n(c,'gallery_species')} species. The B_G row combines the original clean archive with a separate post-lock replay of the frozen Gaussian model on the degraded views. [Source](../tables/core.csv) · [Contrasts](../tables/core_paired.csv) · [B_G supplement](../tables/bg_replay.csv)

{tbl1()}

Compared with the local SpectroGen reconstructions, Ω gained {delta(pair('B'))} in degraded F1 over B and {delta(bg_p('degraded'))} over B_G {ci(bg_p('degraded'))}. The latter comparison involved {n(d,'fp')} versus {n(bg('degraded'),'fp')} false detections. Under SNR10 the difference from B_G narrowed to {delta(bg_p('snr10'))} {ci(bg_p('snr10'))}. These contrasts include the entire donor and editing pipeline. To assess the incremental value of editing, we compared the released predictions with their parent.

Under clean input, Ω reduced the macro false-peak rate from {v(sc,'mfp')} to {v(c,'mfp')}, still above the limit of 1.171. Its F1 difference from S was {delta(pc)} {ci(pc)}. Under degradation, Ω met both false-peak limits, with the total exactly at the cap. The change in matches was {signed(nt,'estimate')} {ci(nt,'lower','upper','+.0f')}. F1 improved in {n(p,'wins')} species, declined in {n(p,'losses')} and tied in {n(p,'ties')}. Its difference from S remained negative after each fold deletion. The comparison with Simple gave a difference of {delta(pair('Simple'))} {ci(pair('Simple'))}, with {n(core('Simple'),'fp')} false detections for Simple. Neither Simple nor S met the raw degraded budget. These comparisons describe realized policies at different error costs.

The edit mechanism was active. It changed {n(d,'changed_S')} degraded spectra, of which {n(d,'changed_detected')} changed the detected peak set. Mask25 and SNR10 yielded F1 of {v(core(c='mask25'),'f1')} and {v(core(c='snr10'),'f1')}. The difference between the two conditions illustrates why an aggregate score alone can obscure performance under severe noise.

### 3.2. Performance under reserved perturbations

**Table 2. Stress panel.** The middle columns give macro F1. The last four summarize Ω. False-only views have detections and zero matches, with all views in the denominator. [Source](../tables/stress.csv) · [Transitions](../tables/stress_transitions.csv)

{tbl2()}

Across {n(t,'n_obs')} stress views, Ω gained {n(t,'gain')} matches and lost {n(t,'loss')} against S. Its F1 difference was {delta(t,'omega_minus_reference')} {ci(t)} against S and {delta(stress('R2'),'omega_minus_reference')} {ci(stress('R2'))} against R2. The latter single expert had the highest four-category F1 of the listed policies. Of {n(unhit('hit'),'n_source')} views where S produced no detection, Ω converted {n(unhit('false_only'),'count')} to false-only spectra and {n(unhit('hit'),'count')} to hits. A reduction in empty predictions alone would misrepresent these transitions.

{fig(2,'Performance relative to matched controls','Differences use Ω minus the labeled comparator. Intervals resample whole species within folds. Fold-specific effects show heterogeneity. The stress contrasts retain equal category weights.')}

### 3.3. Which edits reached a reference peak?

**Table 3. Released identities, fixed-family displacements and localization coverage.** Changes are relative to S in the first panel and to the fixed template in the second. ¹Numbers of views that changed. Errors and widths are in cm⁻¹. Empirical units are wide matches. Split units are species. The empirical detected-and-covered denominator includes all reference instances. [Actions](../tables/recovery.csv) · [Displacements](../tables/shift.csv) · [Coverage](../tables/uq.csv)

{tbl3()}

A safe addition gained a supported match without losing a match or increasing false detections. Using references after release, we found such a rendering somewhere in the menu for {fun('Any valid family')} views. Restricting attention to the leading family retained {fun('Top family, any arm')} opportunities. Forcing the leading addition across the panel gained {n(core('F_ADD'),'gain')} matches at a cost of {signed(core('F_ADD'),'d_fp')} false peaks. The released additions gained {n(add,'gain')} at a cost of {signed(add,'d_fp')}. All {n(t1,'n_lost')} losses occurred on T1 replacements, which changed false detections by {signed(t1,'delta_fp')}. The safe-opportunity counts use target information and cannot be deployed.

T1 recovered reference peaks in Beryl ({newpeak('Beryl')} cm⁻¹) and Clinochlore ({newpeak('Clinochlore')} cm⁻¹) under SNR20. A full physical step recovered a Laumontite line at {newpeak('Laumontite')} cm⁻¹ under Mask25, and the unshifted template recovered a Clinozoisite line at {newpeak('Clinozoisite')} cm⁻¹ under SNR10. Collapsing repeated reference identities across conditions left {n(ha,'omega_only')} exclusive to Ω and {n(ha,'S_only')} exclusive to S. Both recovered the same {n(h,'both')} of {n(h,'n')} identities missed by all three historical experts. Reconstructing the misses using the current upstream libraries gave {n(h2,'n')} identities and {n(h2,'omega')} recoveries by Ω.

Holding the leading family fixed, regression changed {n(r,'changed_spectrum')} spectra and {n(r,'changed_detected')} detected coordinate sets. The admissible assignment graph changed on {n(r,'changed_graph')} views. For the {n(r,'unique')} views with exactly one unclaimed reference within 16 cm⁻¹ of the template, regression increased mean absolute center error by {delta(g,'estimate')} cm⁻¹ {ci(g,'lower','upper')}. Replacing the template mechanically across all views changed true positives by {signed(r,'delta_tp')} {ci(gp('reg','delta_tp'),'lower','upper','+.0f')}. In the actual output, reverting the {n(sw,'reg_views')} regression additions to their corresponding templates removed {n(sw,'unique_reg_over_template')} unique hits.

{fig(3,'Where physically admissible additions were lost','The first bars condition on family rank. The final bar covers all released additions and can include lower ranks. The spectral examples use median absolute count change within their event class and stable specimen order. The shaded windows show the scoring tolerance.')}

### 3.4. A narrow population for localization uncertainty

With wide matching at ±24 cm⁻¹, {n(uq(),'n_test')} of {n(uq(),'targets')} reference instances had an association. At nominal 90%, empirical coverage was {v(uq(l=.9),'coverage')} among associations and {v(uq(l=.9),'detected_coverage')} with unmatched references counted as failures. A separate species-split experiment used a fixed first-recipe generator without utility offsets trained on 44 species, 22 calibration species and 22 evaluation species per rotation. We calibrated the maximum localization error within each species using split conformal ranks [@Lei2018Split, @Lee2026Hierarchical]. Conditioning on at least one association retained {n(uq('split_matched'),'n_test')} species. Assigning infinite error to each missed reference yielded a vacuous joint set at both levels. High conditional coverage therefore provides little evidence that an entire Raman spectrum is reliable.

### 3.5. Transfer across excitation conditions

**Table 4. Retrospective prediction and measured cross-excitation agreement.** The two cohorts overlap. ¹Changed detection sets count observations. Edits and gains are relative to S. The lower panel pairs measured spectra with 532 nm, with position error in cm⁻¹ and normalized height shares for at least two common positive peaks. [Prediction](../tables/external.csv) · [Measurements](../tables/paired_wave.csv) · [Denominators](../tables/paired_wave_audit.csv)

{tbl4()}

The primary analysis included {n(e,'n_specimens')} specimens and {n(e,'n_obs')} observations. Only {n(e,'detected_change_specimens')} specimens changed detected peak sets despite edits to {n(e,'edited_specimens')} spectra. The change in F1 relative to S was {delta(e,'omega_minus_reference')} {ci(e)}, with {n(e,'loss')} lost matches and a false-peak change of {signed(e,'d_fp')}. The expanded cohort of {n(e2,'n_specimens')} specimens and {n(e2,'n_obs')} observations yielded a difference of {delta(e2,'omega_minus_reference')} {ci(e2)}. External retrieval was unavailable.

The two excitation comparisons shared {n(wa(780),'n_triple')} specimens, leaving {n(wa(780),'n_unique_paired')} distinct paired specimens. Measured positions agreed closely conditional on the ±8 cm⁻¹ tolerance. The numbers of unmatched peaks show how strongly this conditioning restricts the comparison. A common predicted peak matched both measurements for {n(wa(780),'n_same_pred')} peak pairs at 532/780 nm and {n(wa(785),'n_same_pred')} at 532/785 nm.

{fig(4,'Within-specimen variation across excitations','Each specimen has one IR-derived prediction. Examples are nearest the median share change within each wavelength pair. Position histograms include only matched peaks. Height shares are normalized within the matched subset.')}

### 3.6. Value of restoring a degraded input

**Table 5. Simulated full reacquisition.** F1 and total false detections refer to the entire panel, including unselected cases. Counts can be fractional under tied or randomized allocation. The fixed order uses a separate archived predictor. [Queues](../tables/voi.csv) · [Directional events](../tables/events.csv)

{tbl5()}

At 25%, the directed policy restored {n(q,'actions')} views and gained {n(q,'gained')} matches while losing {n(q,'lost')}. The corresponding F1 difference from random was {delta(q,'delta_f1')} {ci(q,'delta_f1_lo','delta_f1_hi')}. False detections increased by {v(q,'delta_total_fp','+.1f')} {ci(q,'delta_total_fp_lo','delta_total_fp_hi','+.2f')}. Global ranking allocated {', '.join(n(q,'actions_fold_'+str(j)) for j in range(4))} actions to successive folds. Fixed fold quotas brought the difference in F1 to {delta(qw,'delta_f1')}, with {v(qw,'delta_total_fp','+.1f')} additional false peaks. At 50%, global ranking exceeded random by {delta(voi(b=50),'delta_f1')} but trailed ranking by fewest predicted peaks. These results do not justify preferential reacquisition from this score.

{fig(5,'Effect of simulated complete IR restoration','Curves distinguish global queues from fixed fold quotas. Matrices show transitions among empty, false-only and matched predictions for the selected quarter. The simulation assumes complete restoration without laboratory cost or repeat-measurement error.')}

## 4. Discussion

### 4.1. The cost of choosing a spectrum

A useful local edit existed on most degraded views under a reference-informed search. Ranking families removed many opportunities. Accepting the leading addition indiscriminately nearly doubled the permitted raw false count. The learned arbiter rarely released an addition. T1 protected high-prominence coordinates, yet a weak parent detection could be the only representative of a real line.

A [post hoc cross-tabulation](../tables/t1_tradeoff.csv) shows why the aggregate error trade-off needs care. Among the {n(lt,'views')} T1 views losing a match, {n(lt,'equal')} had unchanged false counts and {n(lt,'more')} incurred more false detections. None saved a false peak. In contrast, {n(ut,'fewer')} other T1 views reduced false detections while retaining every matched reference. The benefits and harms arose on different specimens or conditions. The action class can remove false peaks safely in some cases. Predicting which cases belong to that subset remains unresolved. Choosing them after observing outcomes would yield a biased estimate of benefit.

The exact expected-score recursion made the trade-off differentiable given the menu. It could neither identify a correct family that the upstream ranking discarded nor guarantee the realized budget after choosing one spectrum. The linear control released more additions at greater false-positive cost. The comparison supplies no evidence of neural dominance at equal realized cost. The joint-ranking archive also used a different proposal set. These results constrain claims about the complete pipeline more strongly than claims about any individual attention layer.

### 4.2. Center accuracy, confidence and acquisition

At fixed predicted and reference counts, an unchanged admissible bipartite graph fixes the size of a maximum matching. Minimizing distance within that graph may still move the assigned reference identity. Thus a visible change in a rendered line, an improvement in continuous position and recovery of an additional reference are separate events. Here the independent localization test did not establish a benefit even before the final release decision. This result applies to the present family ranking, profiles and tolerance.

Donor coverage and neural confidence also convey different information. Library normalization kept support features largely within training scale across bank sizes, while predicted family success remained dependent on the evaluated population (Supplementary Table S3). Empirical reliability requires checking outcomes [@Guo2017Calibration]. A location interval computed only among detected peaks says little about the many missing modes. The same distinction matters for acquisition. A currently unsuccessful specimen can remain difficult with complete IR, and a successful transfer can lose a match. Unequal fold allocations suggest sensitivity to the comparability of scores across fitted models or to case mix. The quota analysis cannot separate those explanations.

### 4.3. Limitations

The internal results describe repeated methodological development on a small collection. Reserved perturbations represent simulated instrument failures. Historical baselines differ in calibration, and restricted internal proxies differ from the deployed background and routing. The external cohorts were previously examined and share nearly all observations. Their measured differences can reflect sample geometry, preprocessing, response and excitation. A common prediction cannot resolve wavelength-specific effects. Relative intensities carry no absolute cross-section interpretation. Our constraints operate on observed support, line shapes and bounded shifts, without a governing-equation residual. We did not test prospective acquisition, laboratory cost or the consequences of using a synthetic spectrum for an identification decision.

## 5. Conclusion

The editor changed most spectra and met the degraded false-peak budget. It lost more reference matches than it gained, missed the clean budget and failed to improve the smooth parent on either external cohort. Its value in this experiment is a traceable separation of available edits, predicted actions and verified matches. The results support retaining the parent as a comparator and withholding claims of improved recovery, calibrated whole-spectrum confidence or savings in real acquisitions.

## Data and code availability

The [reproduction guide](../evidence/README.md) describes the paired records, required project assets and executable reconstruction from frozen predictions. [Source tables](../tables/endpoints.csv), the [claim index](../evidence/claims.csv), [supplement](supplement.md) and [bibliography](references.bib) accompany this local research record. The RRUFF source collection is described in [@Lafuente2016RRUFF]. No public release of the working collection or fitted models is implied.""")

article=main()

def aggregates():
 refs=O.parents[1]/'review of GPT/SF-Omega-Final/reference'
 for name,source in [('historical_bounds','OmegaFeasibility/results/core_bounds.csv'),('historical_T1','historical_T1.csv')]:
  emit(O/'tables'/(name+'.csv'),(refs/source).read_text(encoding='utf-8-sig'))
 train=df('training')
 out=[]
 for stage,group in [('all',train)]+list(train.groupby('stage')):
  out.append(dict(stage=stage,fits=len(group),primary=int(group.core.sum()),seconds=group.seconds.sum(),peak_bytes=group.bytes.max(),min_change=group.change.min(),min_grad=group.min_grad.min(),source='tables/training.csv'))
 assert out[0]['fits']==717 and out[0]['primary']==48 and out[0]['min_change']>0
 emit(O/'tables/fit_totals.csv',csvtext(out))
aggregates()
def selected(f,a):
 return row('selection',f=f,**({'selected':1} if a=='H' else {'selected_simple':1} if a=='Simple' else {'arch':a}))
def feasible(f,t):
 return row('selection_feasibility',panel=f,round=t)
def feasibility_totals():
 selection=json.loads((E/'selection_check.json').read_text(encoding='utf-8'))
 assert selection['passed'] and selection['selection_and_counts_exact'] and selection['max_abs_error']<1e-12
 assert selection['checked_combinations']==240
 data=df('selection_feasibility')
 out=[]
 for f in range(5):
  rows=data[data.panel==f]
  assert set(rows['round'])=={1,2,3} and len(rows)==3
  result=dict(panel=f,**{k:int(rows[k].sum()) for k in ('n_H','n_H_compliant','n_H_compliant_beats_all_both')})
  assert result==selection['by_panel'][f] and result['n_H']==18
  out.append(result)
 assert [r['n_H_compliant'] for r in out]==[0,5,0,0,0]
 assert not data['n_H_compliant_beats_all_both'].any()
 assert not data['n_H_compliant_beats_S_both'].any()
 emit(O/'tables/selection_totals.csv',csvtext(out))
feasibility_totals()
def compliant(f):
 return n(row('selection_totals',panel=f),'n_H_compliant')
def supplement():
 bg_rows=[]
 for unit in ['clean','degraded','mask10','mask25','snr20','snr10','four_category','Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20']:
  z=bg(unit)
  bg_rows.append([unit.replace('four_category','Four categories'),n(z,'n_obs'),v(z,'f1'),v(z,'mfp'),v(z,'rmse'),v(z,'recall'),n(z,'tp'),n(z,'fp'),delta(bg_p(unit)),ci(bg_p(unit))])
 parity=df('bg_replay_parity')
 parity_case=row('bg_replay_parity',specimen=parity.loc[parity.max_abs.idxmax(),'specimen'])
 p1=[];feasibility=[]
 for f in range(5):
  z=selected(f,'H')
  p1.append([str(f) if f<4 else 'Deployment',str(src(z,'group')),src(z,'bias'),v(z,'violation'),v(z,'clean'),v(z,'deg')]+[v(selected(f,m),'deg') for m in ['S','W','Simple']])
  total=row('selection_totals',panel=f)
  feasibility.append([str(f) if f<4 else 'Deployment',n(feasible(f,1),'species'),n(total,'n_H')]+[n(feasible(f,t),'n_H_compliant') for t in (1,2,3)]+[compliant(f),n(total,'n_H_compliant_beats_all_both')])
 p2=[]
 for name in ['Omega','S','R2','Simple','SimpleOwn','Repair','direct','T0','AB','Qres','NoConsistency','seed2026','seed2027','seed2028','S_archive','W_archive','Repair_archive']:
  z=core(name)
  p2.append([name.replace('Omega','Ω')]+[v(core(name,cond),'f1') for cond in ['clean','mask10','mask25','snr20','snr10','degraded']]+[n(z,'tp'),n(z,'fp'),v(z,'rmse')])
 p3=[]
 for b in (22,44,66,88):
  z=row('g3_bank',bank=b,wave=0,scope='external305' if b==88 else 'all')
  p3.append([str(b),n(z,'known'),n(z,'unknown'),v(z,'support'),v(z,'clip_support'),v(z,'shadow_clip_seen'),v(z,'brier'),v(z,'precision_top')])
 p4=[]
 for m in ['Joint','F_T','F_ADD','Simple','Omega']:
  z=route(m)
  p4.append([m.replace('Omega','Ω'),n(route(m,'T'),'selected'),n(route(m,'ADD'),'selected'),n(z,'safe_gain'),n(z,'safe_fp_reduction_only'),signed(z,'net_tp'),signed(z,'d_fp'),v(core(m),'recall'),v(core(m),'f1')])
 p5=[]
 for stage in df('fit_totals').stage:
  z=row('fit_totals',stage=stage)
  p5.append([stage,n(z,'fits'),n(z,'primary'),v(z,'seconds','.3f'),n(z,'peak_bytes'),v(z,'min_change','.5f')])
 p6=[]
 for mode1 in ('global','within_fold'):
  for b in [10,25,50]:
   z=voi(b=b,q=mode1)
   p6.append([mode1.replace('_',' '),str(b),delta(z,'delta_f1'),ci(z,'delta_f1_lo','delta_f1_hi'),v(z,'delta_total_fp','+.2f'),ci(z,'delta_total_fp_lo','delta_total_fp_hi','+.2f')])
 p7=[]
 for name in ['S','W','Simple','R2']:
  for cond in ['clean','degraded','stress']:
   z=pair(name,cond) if cond!='stress' else row('stress_paired',unit='four_category',model='Omega',comparator=name,metric='f1')
   p7.append([name,cond,delta(z),ci(z)]+[delta(z,'omit_fold'+str(i)) for i in range(4)])
 p8=[]
 for w in [532,780,785]:
  z=ext(303,'Omega',w)
  p8.append([str(w),n(z,'n_species'),n(z,'n_obs'),v(ext(303,'S',w),'f1'),v(z,'f1'),n(z,'gain'),n(z,'loss'),signed(z,'d_fp'),v(z,'rmse')])
 x,y=[row('g3_bank_historical',scope='degraded',model=m) for m in ['historical','refit']]
 cal=row('g3_calibration',scope='degraded',bin='all');top=row('g3_precision_coverage',scope='degraded',fraction=.1)
 jig=row('core_jitter',condition='degraded',repeat='pooled')
 hist=row('historical_bounds',slots='K+T+A+B+C')
 hist2=row('historical_T1',scope='degraded',pool='T1',mode='old_rank')
 vr=row('voi_paired',mode='global',condition='four',budget_pct=25,comparator='current')
 return f"""# Supplementary material

[Main article](main.md) · [Computational protocol](../evidence/README.md) · [Claim index](../evidence/claims.csv)

## S1. Cross-fitting and selection

We constructed menus out of fold from both the physical library and the learned proposal heads. Each held-out group contributed an entire panel for the policy comparison. Selection did not pool scores from outer tests. The full-library model used cross-predictions across the four development groups. The one-group bridge uses two opposing halves. A released outer prediction uses the scoped low-pass background and fixed proxy rules throughout. The published development archives used opposite-half calibration. Our application to the retrospective cohort uses the archived deployment background, deployed router and a modal proxy for G7. This change of upstream model complicates the interpretation of transfer.

**Table S1. Out-of-fit training results per excluded fold or deployment.** Excess sums the positive violations relative to all three caps. The last three columns show degraded F1 without adjusting their realized false counts. [Complete search](../tables/selection.csv) · [Policy lock](../locks/GENERATOR.json)

{table('Excluded|Recipe|Offset|Excess|Clean F1|Degraded F1|S|W|Simple',p1)}

**Table S1b. Feasibility of the neural decision policies on training species.** Each round contributed six offsets for the three-seed ensemble. The last column counts feasible policies that exceeded S, W and the Simple policy selected within the same round on both clean and degraded F1. Training panels overlap, so these counts cannot be pooled as independent replications. [Per-round results](../tables/selection_feasibility.csv) · [Reconstruction from the saved decision weights](../evidence/selection_check.json)

{table('Excluded|Species|Policies|Feasible R1|Feasible R2|Feasible R3|Feasible total|Above all controls',feasibility)}

We recomputed the hard decisions and counts with a separate implementation using cached out-of-fit features and the saved network weights. The keep action supplied S and the training records supplied W. The false-peak count limit scaled with panel size. At 550 per 640 degraded views, a panel of 480 views allowed at most 412 false detections. All reconstructed choices matched the original selection records. Even against S alone, no feasible policy improved F1 in both conditions.

Within each of the three rounds, the menu generator and the decision model used fixed optimization lengths. In round order, first-stage widths were 32, 48 and 48 and learning rates were 0.001, 0.0025 and 0.0035. Graph shrinkages were 10, 5 and 18. Decision widths were 16, 32 and 24, learning rates 0.001, 0.004 and 0.007, temperatures 1, 0.60 and 0.38 and multiplier steps 0.05, 0.022 and 0.009. AdamW used weight decay 0.01 and gradient clipping at norm 1. The first stage used 48 full-panel updates and the second 64. The count recursion used double precision.

The first recipe used the basic family features and loss. The next two expanded evidence and emphasized positive safe additions, replacement losses, net match changes and displacement. The second subtracted 0.17 times predicted loss probability from replacement utility. The third applied an additional reward of 0.14 per predicted false detection removed and a loss-probability penalty of 0.10. It admitted a quality-dependent residual parent as another replacement candidate. A separate quality control reused the first recipe. Perturbation consistency used weight 0.05 on aligned heads, with gradients stopped on the original input.

For a feasible policy the internal criterion weighted clean F1 by 0.30, the degraded mean by 0.50 and Mask25 and SNR10 each by 0.10. Where no eligible policy met all limits, we used the minimum summed relative violation. Only the panel excluding fold one had a feasible selected neural policy. The selected precision offset penalized all T actions by 0.10, T1 by another 0.10 and each addition by 0.45 relative to keeping S. The same result across panels follows from independent selection. The internal evidence did not establish superiority over all controls. The locked comparison followed exhaustion of the authorized rounds.

## S2. Conditions and controls

**Table S2. Internal species-macro peak F1 by condition and degraded counts.** The last column is degraded RMSE. [All rows](../tables/core.csv) · [Fold scores](../tables/core_folds.csv)

{table('Policy|Clean|Mask10|Mask25|SNR20|SNR10|Mean degraded|TP|FP|RMSE',p2)}

Direct removes the final preset utility offsets. T0 disallows the relaxed deletion. AB replaces the third single-line alternative with a joint trial of the first two. Qres permits the quality residual, and NoConsistency omits consistency supervision. SimpleOwn selects its proposal configuration independently. Single-seed rows vary the arbiter over the shared ensemble menu. The archived rows use a different background and calibration and cannot isolate editor improvements.

Three fresh Gaussian perturbations used standard deviation 0.005 on observed, normalized IR with clipping to the unit interval. Across {n(jig,'views')} degraded comparisons, the slot changed at rate {v(jig,'slot_change')}, tolerance-based Jaccard agreement was {v(jig,'jaccard_8')} and mean perturbed F1 was {v(jig,'f1')}. Two empty sets received agreement one. Regenerating the menu can change a candidate even when its slot stays fixed. [Stability](../tables/core_jitter.csv)

## S3. Donor scale, events and calibration

**Table S3. Fixed first-recipe family scores.** Known and unknown count family observations. Support measures the fraction of eligible donor species contributing an observed positive or negative. Clipping uses the fitted ±5 scale. Shadow clipping uses raw observed counts against their own training distributions. [Source](../tables/g3_bank.csv)

{table('Bank|Known|Unknown|Support|Clipped|Shadow|Brier|Top precision',p3)}

Each bank used a head trained with out-of-group evidence from smaller libraries. The first two banks reuse queries across three panels per query. The largest bank covers external observations, including repeated wavelengths. A positive family supplied a safe rendering among the training-grid offsets and distinct physical steps. A family with no verified success and at least one unknown support outcome stayed unknown. The top-family score is a ranking quantity, with empirical calibration assessed separately. No model used shadow counts for release.

In the [historical Repair diagnostic](../tables/g3_bank_historical.csv) the raw-count and rate-based readers gave Brier errors of {v(x,'brier')} and {v(y,'brier')} on {n(x,'n')} assessable degraded proposals. The readers differ in fitting as well as scale, and the target here is unshifted template success. The large historical difference does not estimate the causal effect of normalization on Ω.

A training-side logistic model scored predicted-peak presence separately. Among {n(cal,'n')} assessable detections the Brier error was {v(cal,'brier')}, compared with {v(cal,'constant')} for the observed constant rate. The latter is an in-sample reference. At the top decile, {n(top,'true')} of {n(top,'assessable')} assessable detections matched. We retained unsupported detections in the denominator of the selection fraction. [Calibration](../tables/g3_calibration.csv) · [Selective precision](../tables/g3_precision_coverage.csv) · [Reliability plot](../figures/g3_reliability.svg)

## S4. Proposal accounting and split inference

**Table S4. Degraded decisions on common views.** Joint is the earlier ungated ranking. F_T and F_ADD force the leading proposal of one branch where feasible, retaining the parent otherwise. A safe event gains at least one identity and costs no match or additional false detection. A pure reduction leaves the matched set intact. [Source](../tables/core_routes.csv)

{table('Path|T|ADD|Safe gains|Pure FP reductions|Net TP|Net FP|Recall|F1',p4)}

The full-axis test tries heights 0.12 and 0.18 within the training-derived cap. A cosine window tapers the profile from two to three donor widths. Final target support may remove a candidate or change matching. The fixed localization analysis had {n(r,'no_target')} cases without a target, {n(r,'multiple')} with multiple targets and {n(r,'no_support')} without center support. Invalid releases reverted to the parent for scoring and used the template center for localization. An older [fixed proposal comparison](../tables/g3_historical_208.csv) used a different parent and is excluded from the present shift estimate.

For empirical localization we used observed finite errors from training-side cross-predictions. For split inference with outer group f, the next group cyclically supplied calibration and the other two supplied the fixed direct first-recipe generator. This side analysis uses the four degraded views from stream zero. Primary evaluation uses stream three and the selected precision offset. A species contributes its maximum error among wide matches for conditional inference. The joint analysis scores any miss as infinite. With m eligible calibration species the order statistic has rank ceil((m + 1)(1 − α)), with infinity above the sample. Exchangeability is required for new species in the corresponding population. Conditional inference excludes species without associated targets. The main selected estimator has no split-conformal claim. [Calibration and test denominators](../tables/uq.csv)

In an earlier [reference-assisted exercise](../tables/historical_bounds.csv), choosing among K, strict T and three local candidates using known outcomes gave a degraded upper bound of {v(hist,'oracleF')} without a global false-peak limit. That menu could reach {n(hist,'hard')} historical misses. On the separate [historical T1 panel](../tables/historical_T1.csv), forcing the old replacement ranking gained {n(hist2,'gained')} and lost {n(hist2,'lost')} matches while adding {n(hist2,'delta_fp')} false detections. Neither exercise constitutes prospective performance. The current first choice, fixed renderings and hard decisions use different scopes and are tabulated separately.

## S5. Computation and reconstruction

**Table S5. Cumulative optimizer time and maximum recorded GPU allocation.** Primary counts refer to the designated first-recipe F and H tasks. The remaining tasks include smaller bridge fits, other permitted configurations, controls and acquisition heads. Time excludes feature preparation and transfers. [Per-fit record](../tables/training.csv)

{table('Stage|Fits|Primary|Seconds|Peak bytes|Minimum update norm sum',p5)}

On a single CPU thread, a batch of {n(cost,'n')} prepared clean IR inputs from fold zero took {v(cost,'batch_s','.3f')} seconds for retrieval through release, including weight loading. The amortized time was {v(cost,'ms_per_input','.3f')} ms per input. Imports and library preparation took another {v(cost,'python_import_s','.3f')} and {v(cost,'setup_s','.3f')} seconds, respectively. The three first-stage networks contained {n(cost,'parameters_F')} parameters in total and the three arbiters {n(cost,'parameters_H')}. The separate quality networks were inactive in the selected policy. All {n(cost,'identical_spectra')} spectra matched the lock pointwise. This small batch does not characterize device-independent latency. [Measurement](../tables/native.csv)

## S6. Simulated acquisition and queue uncertainty

The six transitions distinguish first gain and continuing failure among initially unsuccessful spectra, and total loss, increasing, decreasing or unchanged hit count among initially successful spectra. We trained the head to predict these events and signed count changes. Priority combines the event-weighted training mean of the marginal F1 change with 0.05 times the probability of first gain minus total loss, plus 0.02 times predicted net hits minus 0.02 times predicted excess false detections. No restored signal was available at ranking.

We used training-only opposing halves of 11 species for proxy selection. Three feature sets with 18, 41 and 61 observed inputs added band summaries, interaction terms and predicted-peak support. A restoration at 25% received half the selection weight, and the other two budgets each received one quarter. The four selected recipes were {', '.join(n(row('voi_selection',outer=f,selected=1,fraction=.25),'round') for f in range(4))} in fold order. Proxy heads differ from final heads in training sample size. [Selection](../tables/voi_selection.csv) · [Directed outcomes](../tables/voi_directional.csv)

**Table S6. Whole-panel differences from uniform allocation.** All intervals use the corresponding resampled queues. [All contrasts](../tables/voi_paired.csv)

{table('Queue|Budget %|ΔF1|Interval|ΔFP|Interval',p6)}

At 25%, triage relative to ordering by current no-hit risk gave a difference of {delta(vr,'delta_f1')} {ci(vr,'delta_f1_lo','delta_f1_hi')}. The distance order uses retrieval distance alone. The few-peak order prioritizes the smallest number of full-axis detections from the same model. The historical fixed order requires a second prediction path. In the absence of ties, the realized queues determine the transition counts exactly. The simulation assumes the full clean input becomes available after one action.

## S7. Influence of each outer fold

**Table S7. Paired F1 differences and deletion sensitivity.** Columns headed by a minus sign omit that fold. [Core](../tables/core_paired.csv) · [Stress](../tables/stress_paired.csv) · [State transitions](../figures/FigS2_transitions.svg)

{table('Reference|Condition|Ω difference|Interval|−0|−1|−2|−3',p7)}

The stress weights were 1/12 for each low-end mask, 1/8 for each other location, and 1/4 each for noise and the combined condition. The additional high-SNR conditions at 26–28 dB were descriptive only. Counts sum original views and therefore weight repeated noise draws differently from the macro means.

## S8. Retrospective wavelength strata

**Table S8. Primary external cohort by excitation.** Denominators overlap across rows. The two corrected specimen axes in the wider sensitivity panel were R250003 and R250132. [Source](../tables/external.csv)

{table('nm|Species|Observations|S F1|Ω F1|Gained|Lost|ΔFP|Ω RMSE',p8)}

A sensitivity calculation reweighted measured 532 nm peak heights by the ratio of the fourth powers of scattered frequencies at the two excitations and renormalized the common shares. It changed mean absolute share error by {delta(wave(780,'share_mae_fourth_minus_raw'),'estimate')} {ci(wave(780,'share_mae_fourth_minus_raw'))} at 780 nm and {delta(wave(785,'share_mae_fourth_minus_raw'),'estimate')} {ci(wave(785,'share_mae_fourth_minus_raw'))} at 785 nm. It assumes matched modes, nonresonant scattering and comparable temperature, response and geometry. The calculation did not alter predictions. Neither the simulation nor the retrospective paired data estimate prospective laboratory benefit.

## S9. Frozen Gaussian comparator on the same perturbed measurements

The archive initially contained only the clean internal predictions of B_G. After the main evaluation we recovered all four original Gaussian fold models. We checked that the held-out specimens and the training roster matched the development split. With the epoch-200 checkpoints in evaluation mode, we used the original stripe codec and one CUDA draw per specimen keyed by specimen ID and seed 2026. The exact input arrays and masks came from the frozen Ω view files. There was no optimization, calibration or seed selection. We kept the original clean reference predictions in Table 1. The maximum absolute discrepancy in their GPU reproduction was {v(parity_case,'max_abs','.3e')}. Peak sets, one-to-one assignments and eligible retrieval decisions agreed throughout. The supplementary arrays were saved separately before scoring. They do not change the primary endpoints.

**Table S9. Gaussian comparator and paired Ω minus B_G contrasts.** The last column is a 95% interval from the same fold-stratified species bootstrap as the main analysis. [All cells and diagnostic noise levels](../tables/bg_replay.csv) · [Paired differences](../tables/bg_replay_paired.csv) · [Reproduction check](../evidence/bg_replay.json) · [Specimen checks](../tables/bg_replay_parity.csv)

{table('Condition|Views|B_G F1|FP/view|RMSE|Recall|TP|FP|ΔF1|Interval',bg_rows)}
"""

supp=supplement()



def verdict():
 goals=df('scores/goal_report')
 assert len(goals)==46 and goals.metric.is_unique and goals.stretch.notna().sum()==8
 chk=json.loads((E/'checker.json').read_text())
 assert chk['exit_code']==1
 lines=[];details=[]
 for group,part in goals.groupby('group'):
  lines.append([group,str(sum(part.main_status=='MET'))+'/'+str(len(part)),str(sum(part.stretch_status=='MET'))+'/'+str(part.stretch.notna().sum()),'未整体通过'])
  for idx,rr in part.iterrows():
   loc=row('scores/goal_report',metric=rr.metric)
   fm='.6f' if rr.value!=int(rr.value) else '.0f'
   main_target=rr.op+format(rr.target,'g')
   sign=1 if rr.op[0]=='>' else -1
   extra='—' if pd.isna(rr.stretch) else f"{rr.op}{rr.stretch:g} ({sign*(rr.value-rr.stretch):+.6f})"
   details.append([group,rr.description,v(loc,'value',fm),main_target,delta(loc,'margin'),rr.main_status,extra])
 tally=sum(goals.main_status=='MET')
 passed=sum(goals.stretch_status=='MET')
 fp=gp('Omega','delta_fp')
 rm=row('core_paired',method='Omega',comparator='S',condition='degraded',metric='rmse')
 top=row('core_paired',method='Omega',comparator='S',condition='clean',metric='top1')
 ntot=row('fit_totals',stage='all')
 return f"""# SpectroFlow-Ω 最终裁决

**不升级主方法。原验收器退出码 {chk['exit_code']}，主判 {tally}/{len(goals)}，冲刺 {passed}/{goals.stretch.notna().sum()}，缺项 0。** 三轮内选已用完。神经网络实际改谱，未证明其优于同轨强规则。原冻结结果保留。本轮可作为峰级决策与误报代价的研究稿，证据不足以支持性能突破、直接投稿或期刊分区承诺。

| 问题 | 实测结果 | 判定 |
|---|---|---|
| G1 内部识别 | 正常 F1 {v(c,'f1')}，Top-1 {v(c,'top1')}，宏 FP {v(c,'mfp')}。退化 F1 {v(d,'f1')}，宏 FP {v(d,'mfp')}，总 FP {n(d,'fp')}。Mask25 和 SNR10 分别为 {v(core(c='mask25'),'f1')}、{v(core(c='snr10'),'f1')} | 仅退化两项误报过线。正常宏 FP 超过 1.171 |
| G2 保留压力 | 四类等权 F1 {v(t,'f1')}，S 为 {v(stress('S'),'f1')}，W 为 {v(stress('W'),'f1')}，R2 为 {v(stress('R2'),'f1')}。总 FP {n(t,'fp')}，空谱率 {v(t,'empty')}，有峰零命中率 {v(t,'misleading')} | 仅总 FP 过线。相对 S 新增 {n(t,'gain')}、丢失 {n(t,'loss')} |
| G3 真实恢复 | 退化净增 {signed(a,'net_tp')} TP，历史共同漏峰命中 {n(h,'omega')}/{n(h,'n')}，Ω 独有 {n(h,'omega_only')}。固定族定位误差变化 {delta(g,'estimate')} cm⁻¹，净 TP {signed(r,'delta_tp')} | 无回归位移独有命中，未过线 |
| G4 回顾性外推 | {n(e,'n_species')} 种 F1 {v(e,'f1')}，对 S {delta(e,'omega_minus_reference')}。{n(e2,'n_species')} 种 F1 {v(e2,'f1')}，对 S {delta(e2,'omega_minus_reference')} | 两队列都改了 {n(e,'edited_specimens')} 件，均新增 {n(e,'gain')}、丢失 {n(e,'loss')}、FP {signed(e,'d_fp')}。仅改谱数过线 |
| G5 模拟补测 | 25% 全队列 F1 {v(q,'f1')}，随机 {v(qr,'f1')}，差 {delta(q,'delta_f1')}，95% 区间 {ci(q,'delta_f1_lo','delta_f1_hi')}。FP 差 {v(q,'delta_total_fp','+.1f')}，区间 {ci(q,'delta_total_fp_lo','delta_total_fp_hi','+.2f')} | 50% 时胜随机和距离排序，仍低于少峰排序。未达到应用标准 |

{table('组别|主判通过数|冲刺通过数|结论',lines)}

## 三条最强可写发现

1. **可达性与实际恢复差距很大。** 在 {n(d,'views')} 条退化视图上，借助评分真值可在 {fun('Any valid family')} 条中找到至少一个安全加峰，排名首族只保留 {fun('Top family, any arm')} 条。若强制采用首选 ADD，净增 {signed(core('F_ADD'),'net_tp')} TP，同时增加 {n(core('F_ADD'),'d_fp')} FP。正式策略仅发出 {n(add,'selected')} 次局部加峰，命中新增 {n(add,'gain')} 个，多出 {n(add,'d_fp')} 个 FP。前两项是真值诊断和强制回放，不能计作正式增益。
2. **损失集中于可删弱峰的整谱替换。** T0 共 {n(rec('T0'),'n')} 次，TP 与 FP 净变化均为 0。T1 共 {n(t1,'n')} 次，新命中 {n(t1,'n_gained')}、丢失 {n(t1,'n_lost')}，FP {signed(t1,'delta_fp')}。退化总计保留 {n(a,'retained')}，新增 {n(a,'n_gained')}，丢失 {n(a,'n_lost')}，相对 S 的净 TP 95% 区间 {ci(nt,'lower','upper','+.0f')}，净 FP {signed(a,'delta_fp')}，区间 {ci(fp,'lower','upper','+.0f')}。F1 改善、下降、持平的物种数分别为 {n(p,'wins')}、{n(p,'losses')}、{n(p,'ties')}。跨工况去重后 Ω 独有 {n(ha,'omega_only')} 个，S 独有 {n(ha,'S_only')} 个。
3. **连续位置变化只有一小部分改变离散配对。** {n(r,'changed_spectrum')} 条固定首族渲染发生变化，{n(r,'changed_detected')} 条检出坐标集合变化，{n(r,'changed_graph')} 条容许配对图变化，{n(r,'changed_identity')} 条参考身份变化，{n(r,'changed_f1')} 条 F1 变化。定位子集 {n(r,'unique')} 条中 MAE 从 {v(tem,'continuous_mae')} 到 {v(r,'continuous_mae')} cm⁻¹，差值区间 {ci(g,'lower','upper')}。约束的是这套渲染和匹配条件下的结论。

## 可复查的新增命中与模型代价

| 物种 | 工况 | 参考峰 / cm⁻¹ | 决策 |
|---|---|---:|---|
| Beryl | SNR20 | {newpeak('Beryl')} | T1 |
| Clinochlore | SNR20 | {newpeak('Clinochlore')} | T1 |
| Laumontite | Mask25 | {newpeak('Laumontite')} | 物理全步 |
| Clinozoisite | SNR10 | {newpeak('Clinozoisite')} | 原模板 |

**事后分解。** 丢失旧峰的 {n(lt,'views')} 条 T1 视图中，{n(lt,'equal')} 条假峰数不变，{n(lt,'more')} 条反而增加，没有一条减少假峰。另有 {n(ut,'fewer')} 条 T1 在不改变命中集合的情况下减少了假峰。总账中的两种变化来自不同视图。不能借助评分真值筛选后重新发布。

[逐视图得失](scores/g3_views.csv) · [逐物种对照](tables/degraded_species.csv) · [T1 交叉表](tables/t1_tradeoff.csv) · [去重参考身份](scores/g3_identities.csv) · [全部逐峰账本](scores/g3_reference_peaks.csv.gz) · [候选与渲染](scores/g3_add_menu.csv.gz)

- 开发面板正常改谱 {n(c,'changed_S')}/{n(c,'views')}，退化改谱 {n(d,'changed_S')}/{n(d,'views')}，退化检出集合改变 {n(d,'changed_detected')} 条。正常 F1 对 S 差 {delta(pc)}，退化差 {delta(p)}，区间 {ci(p)}。退化 RMSE 从 {v(s,'rmse')} 到 {v(d,'rmse')}，差 {delta(rm)}。正常 Top-1 从 {v(sc,'top1')} 到 {v(c,'top1')}，差 {delta(top)}，限 {n(c,'gallery_species')} 种 {n(c,'queries')} 次查询。退化 Simple 的 F1 为 {v(core('Simple'),'f1')}，总 FP {n(core('Simple'),'fp')}。同轨 S 总 FP 为 {n(s,'fp')}。不据此声称严格等误报下任一方领先。
- 本轮同轨三专家共同漏峰 {n(h2,'n')} 个，Ω、S 各恢复 {n(h2,'omega')} 个。历史集合的共同恢复不能归功于新网络。90% 经验定位覆盖在宽匹配条件下为 {v(uq(l=.9),'coverage')}，计入漏检仅 {v(uq(l=.9),'detected_coverage')}。按物种分裂且缺失记无穷时，两档联合预测集均无信息。
- 303 种主队列有 {n(e,'n_specimens')} 件、{n(e,'n_obs')} 次观测，检出集合变化仅 {n(e,'detected_change_specimens')} 件、{n(e,'changed_detected')} 次观测。305 种嵌套队列额外恢复两件 IR 轴。532/780 和 532/785 nm 各 {n(wa(780),'n_pairs')}、{n(wa(785),'n_pairs')} 对，合计去重 {n(wa(780),'n_unique_paired')} 件。两组实测峰 Dice 为 {v(wave(780,'common_dice'),'estimate')}、{v(wave(785,'common_dice'),'estimate')}。每件各波长共用一条预测，未做外部适配。
- 25% 补测选择 {n(q,'actions')} 次，按折分配 {', '.join(n(q,'actions_fold_'+str(i)) for i in range(4))}，折内固定额度后 F1 对随机差 {delta(qw,'delta_f1')}，FP 差 {v(qw,'delta_total_fp','+.1f')}。队列差异可能包含折间分数尺度或样本构成影响。没有真实仪器复测。
- 指定 AutoDL V100 的 {n(ntot,'fits')} 次拟合记录含 {n(ntot,'primary')} 个主任务及桥接、对照、训练侧辅助和分流拟合。累计记录训练 {v(ntot,'seconds','.2f')} 秒，不含数据准备、排队和传输。单 CPU 线程从归一化 IR 到发布的首批 {n(cost,'n')} 件均与封存谱逐点相同，摊销 {v(cost,'ms_per_input','.3f')} ms/件，含权重加载，另计模块导入和库准备。未测同机独立 S 端到端延迟，不能声称部署加速。

## 冻结 B_G 补充回放

原内部存档只含正常谱。主结果封存评分后，在原 V100 上使用四折既有权重和同一输入、掩码、标本随机读出补齐 B_G。160 件正常谱复演未改变检峰集合、匹配身份或检索命中。退化 F1 为 {v(bg('degraded'),'f1')}，Ω 对它的配对差为 {delta(bg_p('degraded'))}，95% 区间 {ci(bg_p('degraded'))}。两者假峰总数分别为 {n(bg('degraded'),'fp')} 和 {n(d,'fp')}。四类压力下 B_G 为 {v(bg('four_category'),'f1')}，差 {delta(bg_p('four_category'))}。这是完整流程相对本机复现的证据，新编辑器的贡献仍以同轨 S 为对照。SNR10 差 {delta(bg_p('snr10'))}，区间 {ci(bg_p('snr10'))} 跨零。补充结果未参与内选、部署或主判。

[冻结回放表](tables/bg_replay.csv) · [配对区间](tables/bg_replay_paired.csv) · [逐物种](scores/bg_replay_species.csv) · [逐峰](scores/bg_replay_peaks.csv) · [独立封存](side/bg_replay/SEAL.json) · [补充前版本](side/bg_replay/pre_supplement/FINAL.md)

## 结论边界与停止决定

从三种子权重和内选缓存重建的 240 项组合与锁中计数和选择一致，包含神经策略、简单对照和辅助分支。各折训练侧分别考察 18 个主神经策略，按折 0 至 3，三项误报均合规的依次有 {compliant(0)}、{compliant(1)}、{compliant(2)}、{compliant(3)} 个。88 种部署内选有 {compliant(4)} 个合规。没有合规策略能在正常和退化两项 F1 同时超过 S。面板之间存在物种重叠，不作独立重复。[分轮结果](tables/selection_feasibility.csv) · [按面板汇总](tables/selection_totals.csv) · [内选复算](evidence/selection_check.json)

三轮均完成 2026–2028 三种子和六种偏置的训练侧比较。四折和全量部署均选第一轮 precision。仅排除折 1 的内选面板存在合规的选中神经策略。另三折及全量按超限和最小规则锁定，未实现内层全面胜出。无外折或外部回流重选。内部沿用开发种及历史压力面板，外部已在前轮揭盲。历史结果和当前同轨推断分列。参考锚点 d814c5b 与前序 bc5a4c9 使用本地对应资产，工作区无可解析的 Git 提交对象。数据隔离按 [输入角色表](protocol/scope.csv) 和 [模型锁](locks/GENERATOR.json) 核对。清单的 66 种背景已据实更正为逐折存档 LP，未改动输入或预测。训练包仅作旧版 Python 注解兼容和本地接口适配。

可以写入候选与实际恢复落差、替换代价、配对图敏感性和补测限度。不能写神经方法在同预算全面领先、位移独立恢复、全谱置信保证、前瞻性外部验证或真实补测节省。此次结果不支持更换现有主方法。三轮额度已用尽，停止扩网、重选和追加种子。未投稿、推送或对外发布。

## 逐项主判与冲刺差额

差额按有利方向计算，正数为越过目标的幅度。严格大于或小于时等于门槛仍未达。冲刺列括号内为同口径差额。以[原验收报告](scores/goal_report.csv)未舍入值为准。[旧版 29 项](tables/legacy29.csv)仅供历史对照。

{table('组|端点|实测|主线|有利差额|主判|冲刺线与差额',details)}

## 成稿、数据与复算

[英文全文](manuscript/main.md) · [补充材料](manuscript/supplement.md) · [引文原始出处](manuscript/literature.md) · [主张索引](evidence/claims.csv) · [逐数字定位](evidence/numbers.csv) · [核验记录](evidence/numeric_check.json) · [46 个端点来源](tables/endpoints.csv) · [封存清单](locks/SEALED.json) · [拟合参数与路径](tables/training.csv) · [独立复算说明](evidence/README.md)

[表 1](tables/core.csv) · [表 2](tables/stress.csv) · [表 3](tables/recovery.csv) / [位移](tables/shift.csv) / [覆盖](tables/uq.csv) · [表 4](tables/external.csv) / [双波长](tables/paired_wave.csv) · [表 5](tables/voi.csv) / [转移](tables/events.csv)

[图 1](figures/Fig1_method.svg) · [图 2](figures/Fig2_paired.svg) · [图 3](figures/Fig3_recovery.svg) · [图 4](figures/Fig4_transfer.svg) · [图 5](figures/Fig5_voi.svg)

在项目根目录执行以下命令，从锁定谱重新评分并核对文稿。程序需要保留本机项目依赖。数值复算通过与研究目标达成分开判定。

```powershell
python -B -X utf8 work/spectroflow_omega/evidence/reproduce.py
```
"""
docs={'manuscript/main.md':article,'manuscript/supplement.md':supp,'FINAL.md':verdict()}
for path,raw in docs.items():
 doc=render(raw,path)
 assert '«' not in doc and 'nan' not in doc.lower().split()
 emit(O/path,doc)
emit(E/'numbers.csv',csvtext(audits))
def verify():
 errors=[];links=0
 for path in docs:
  content=(O/path).read_text(encoding='utf-8')
  for target in re.findall(r'\]\(([^)]+)\)',content):
   if target.startswith('https://'):continue
   if target=='evidence/numeric_check.json' and mode=='build' and not (E/'numeric_check.json').is_file():continue
   assert ((O/path).parent/target).is_file(),(path,target)
   links+=1
 sources={};texts={}
 for u in audits:
  pth=u['source']
  if pth not in sources:
   with (O/pth).open(encoding='utf-8-sig',newline='') as f:sources[pth]=list(csv.DictReader(f))
  z=sources[pth][u['data_row']-1];exact=float(z[u['column']])
  if exact!=float(u['value']) or format(exact,u['fmt'])!=u['printed']:errors.append(u)
  if u['document'] not in texts:texts[u['document']]=(O/u['document']).read_text(encoding='utf-8').splitlines()
  assert u['printed'] in texts[u['document']][u['line']-1],u
 assert not errors,errors[:3]
 ep=df('endpoints');diff={}
 for k in ep.itertuples():
  loc=json.loads(k.row_key) if k.row_key.startswith('{') else dict(row_key=k.row_key)
  z=row(k.source[:-4],**loc)
  diff[k.metric]=float(src(z,k.column))-k.value
 assert max(map(abs,diff.values()))==0,diff
 assert src(d,'tp')==src(s,'tp')+src(a,'n_gained')-src(a,'n_lost')
 assert src(a,'retained')+src(a,'n_gained')==src(d,'tp')
 assert src(t1,'n_lost')==src(a,'n_lost')
 assert src(wa(780),'n_pairs')+src(wa(785),'n_pairs')-src(wa(780),'n_triple')==src(wa(780),'n_unique_paired')
 assert src(h,'omega')==src(h,'both')+src(h,'omega_only')
 assert src(q,'actions')==sum(src(q,'actions_fold_'+str(i)) for i in range(4))
 repro=json.loads((E/'reproduction.json').read_text())
 assert repro['exact']==len(ep)==46 and repro['max_unrounded_error']==0
 assert len(refs)==16 and article.count('![')==5
 result=dict(status='PASS',scope='Regeneration and exact numeric checks for empirical values in the paper, supplement, claim index and final report. Protocol constants, labels, formulae, bibliographic details and ordered identifiers are fixed text. Numerical goal status is separate.',citations=len(refs),local_links=links,article_words_including_tables=len(article.split()),rendered_cells=len(audits),source_tables=len(sources),by_document={k:sum(w['document']==k for w in audits) for k in texts},mismatches=len(errors),endpoint_source_max_abs_error=max(map(abs,diff.values())),locked_spectrum_replay_exact=repro['exact'],locked_spectrum_replay_max_abs_error=repro['max_unrounded_error'],goal_exit_code=1)
 (E/'numeric_check.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False))
verify()
if mode=='sync':
 root=O.parents[1]/'manuscript'/'main.md'
 content=(M/'main.md').read_text(encoding='utf-8')
 def link(m):
  path=m[1]
  if path.startswith('https://'):return m[0]
  target=(M/path).resolve()
  assert target.is_file()
  return '](../'+target.relative_to(O.parents[1]).as_posix()+')'
 copy=re.sub(r'\]\(([^)]+)\)',link,content)
 root.parent.mkdir(parents=True,exist_ok=True)
 if root.exists():
  prior=root.read_text(encoding='utf-8')
  if prior!=copy:
   assert prior==(O/'side/bg_replay/pre_supplement/root_main.md').read_text(encoding='utf-8'),'Existing user changes preserved'
   root.write_text(copy,encoding='utf-8')
 else:root.write_text(copy,encoding='utf-8')
 print(root)


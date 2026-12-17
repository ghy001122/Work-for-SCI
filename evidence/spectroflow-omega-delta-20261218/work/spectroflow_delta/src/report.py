"""Render the two reports from source cells and independently verify the printed values."""
from pathlib import Path
import re,math,json,csv
from functools import lru_cache
D=Path(__file__).resolve().parents[1];O=D.parent/'spectroflow_omega'
ledger=[];cells=[]
@lru_cache(None)
def data(k):
 p=k if '/' in k else 'tables/'+k
 with (D/(p+'.csv')).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def cell(k,col,fmt='.6f',**kwargs):
 tab=data(k)
 def eq(a,b):
  if isinstance(b,(float,int)):
   try:return float(a)==b
   except ValueError:return False
  return str(a)==str(b)
 i,=[i for i,r in enumerate(tab) if all(eq(r[z],v) for z,v in kwargs.items())]
 return at(k,i,col,fmt)
def at(k,i,col,fmt='.6f'):
 v=data(k)[i][col]
 s=v if fmt=='s' else format(float(v),fmt)
 assert s not in ('nan','inf','-inf','NA','')
 cells.append(dict(source=(k if '/' in k else 'tables/'+k)+'.csv',data_row=i+1,column=col,raw=v,fmt=fmt,printed=s))
 return '«%d»'%(len(cells)-1)
def render(name,body):
 p=D/name;p.parent.mkdir(exist_ok=True)
 lines=[]
 for ln,t in enumerate(body.strip().splitlines(),1):
  def insert(m):
   v=cells[int(m[1])]
   ledger.append(dict(document=name,line=ln,**v))
   return v['printed']
  lines.append(re.sub('«([0-9]+)»',insert,t))
 val='\n'.join(lines)+'\n'
 for link in re.findall(r'\]\(([^)]+)\)',val):
  if not link.startswith(('http','#','../evidence/claims.csv','evidence/numeric_check.json')):assert (p.parent/link.split('#')[0]).exists(),link
 p.write_text(val,encoding='utf8')
def check():
 target=D/'evidence/claims.csv'
 with target.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=ledger[0].keys());w.writeheader();w.writerows(ledger)
 cache={};docs={};summary={}
 with target.open(encoding='utf8',newline='') as f:
  for row in csv.DictReader(f):
   src=row['source'];doc=row['document']
   if src not in cache:
    with (D/src).open(encoding='utf-8-sig',newline='') as h:cache[src]=list(csv.DictReader(h))
   if doc not in docs:docs[doc]=(D/doc).read_text(encoding='utf8').splitlines()
   raw=cache[src][int(row['data_row'])-1][row['column']]
   assert raw==row['raw']
   v=raw if row['fmt']=='s' else format(float(raw),row['fmt'])
   assert v==row['printed'] and v in docs[doc][int(row['line'])-1]
   summary[doc]=summary.get(doc,0)+1
 stats=dict(verified=summary,source_tables=len(cache),display_mismatches=0,raw_locator_mismatches=0,
  scope='Marked results, including empirical table entries and repeated uses. Row 1 is the first CSV data record. Design constants, specimen labels, references, captions in linked figures and bibliography are outside the count.')
 (D/'evidence/numeric_check.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
 print(stats)
def row(*args):return '| '+' | '.join(str(a) for a in args)+' |'
def table(headers,rows):return '\n'.join([row(*headers),row(*(['---']*len(headers)))]+[row(*r) for r in rows])
def c(m,b='degraded',k='f1',fmt='.6f'):return cell('core',k,fmt,method=m,condition=b)
def a(k,b='degraded',fmt='.0f'):return c('Delta',b,k,fmt)
def d(m='S',b='degraded',metric='f1',k='delta',fmt='+.6f'):return cell('core_paired',k,fmt,condition=b,comparator=m,metric=metric)
def ci(m='S',b='degraded',metric='f1'):return d(m,b,metric)+' ['+d(m,b,metric,'lo95')+', '+d(m,b,metric,'hi95')+']'
def run(k,fmt='.0f'):return cell('run',k,fmt)
def ep(m,fmt='.6f'):return cell('endpoints','value',fmt,metric=m)
def g(k,den='all'):return cell('g3_identity_summary',k,'.0f',denominator=den,fold='all')
def cov(k):return cell('g3_coverage_vs_repeat',k,'.0f',scope='all')
def funnel(k):return cell('candidate_funnel',k,'.0f',condition='degraded')
def first(k,metric='first',fmt='+.6f'):return cell('common_ranking',k,fmt,metric=metric)
def vs(k,u='first_view'):return cell('discordance',k,'.0f',unit=u)
def price(op,k='estimate'):return cell('exchange_effects',k,'+.6f',metric='f1',condition='degraded',effect=op)
def probe(k,h='foreign_local_IR',fmt='.0f',b='degraded'):return cell('interventions',k,fmt,scope=b,variant=h)
def ret(k,b='clean',fmt='.0f'):return cell('deletion_risk',k,fmt,scope=b,removed=1)
def ext(n,m='Delta',k='f1',fmt='.6f',w=0):return cell('external',k,fmt,model=m,cohort=n,wave=w)
def wave(w,k='estimate',m='f1_delta',fmt='+.6f'):return cell('paired_wave',k,fmt,cohort=303,wave=w,metric=m)
def new(m='Delta',k='f1',fmt='.6f'):return cell('independent/summary',k,fmt,stratum='all',model=m)
def pair(k,fmt='+.6f'):return cell('independent/contrasts',k,fmt,comparison='Delta - S',stratum='all',metric='f1')
def uq(k,level,t='empirical',fmt='.6f'):return cell('uq',k,fmt,scope='degraded',track=t,level=level,fold='all')
def st(m,k='f1',fmt='.6f',u='four_category'):return cell('stress',k,fmt,unit=u,model=m)
def voi(b,m='triage',k='f1',fmt='.6f'):return cell('voi',k,fmt,budget_pct=b,condition='four',mode='global',method=m)
def vc(m,k,fmt='+.2f'):return cell('voi_transfer',k,fmt,mode='global',metric=m)
def src(k,kind='cluster'):return cell('peak_paths',k,'.0f',scope='degraded',event='gain',source=kind)
def sel(f,k,fmt='.0f',m='Delta'):return cell('selection_feasibility',k,fmt,panel=f,arm=m)
def case(name,k,fmt='.0f'):return cell('degraded_species',k,fmt,species=name)
def sp(k,fmt='.0f'):return cell('shift',k,fmt,arm='reg',fold='all')
def hist(k):return cell('candidate_history','Omega','.0f',metric=k,condition='degraded')
def fig(i,title):
 slug=['method','paired','recovery','transfer','voi'][i-1]
 path=f'../figures/Fig{i}_{slug}'
 return f'![{title}]({path}.png)\n\n**Figure {i}.** {title} [Vector PDF]({path}.pdf) · [SVG]({path}.svg)'
def tbl1():
 rows=[]
 for m in ['B','B_G','D','R1','R2','Repair','S','W','Omega','Rule','Simple','NoShift','Delta']:
  rows.append([m,c(m,'clean'),c(m,'clean','top1'),c(m,'clean','macro_fp'),c(m),c(m,'degraded','recall'),c(m,'degraded','rmse'),c(m,'degraded','macro_fp'),c(m,'degraded','tp','.0f'),c(m,'degraded','fp','.0f'),c(m,'degraded','all_three_budgets','.0f')])
 return table(['Model','Clean F1','Top-1','Clean FP/view','Degraded F1','Recall','RMSE','FP/view','TP','FP','Caps'],rows)
def tbl2():
 return table(['Model','Four classes','Seven units','Recall','Empty','False only','RMSE','TP','FP'],[[m,st(m),st(m,u='seven_unit')]+[st(m,k) for k in ['recall','empty','misleading','rmse']]+[st(m,k,'.0f') for k in ['tp','fp']] for m in ['B','B_G','S','W','R1','R2','Repair','Omega','Rule','Simple','NoShift','Delta']])
def tbl3():
 return table(['View','S F1','Delta F1','Difference [95% interval]','Gain','Loss','FP difference','Edited'],[[b,c('S',b),c('Delta',b),ci('S',b),a('gain',b),a('loss',b),a('d_fp',b,'+.0f'),a('changed_S',b)] for b in ['clean','mask10','mask25','snr20','snr10','degraded']])
def tbl4():
 rows=[]
 for n in (303,305):
  for w in [532,780,785,0]:
   x=lambda k,f='.0f':ext(n,'Delta',k,f,w)
   rows.append([n,w or 'union',x('n_species'),x('n_specimens'),x('n_obs'),ext(n,'S',w=w),ext(n,w=w),x('rmse','.6f'),x('gain'),x('loss'),x('d_fp','+.0f')])
 rows.append(['New','pooled',new(k='n_species',fmt='.0f'),new(k='n_specimens',fmt='.0f'),new(k='n_specimens',fmt='.0f'),new('S'),new(),new(k='rmse'),new(k='gain',fmt='.0f'),new(k='lost',fmt='.0f'),cell('independent/contrasts','delta','+.0f',comparison='Delta - S',stratum='all',metric='fp')])
 return table(['Cohort','nm','Species','Specimens','Spectra','S F1','Delta F1','RMSE','Gain','Loss','FP difference'],rows)
def tbl5():
 return table(['Budget','Priority','Random','Distance','Few peaks','ΔF1 [95% interval]','ΔTP','ΔFP [95% interval]'],[[str(b)+'%']+[voi(b,m) for m in ['triage','random','distance','few']]+[voi(b,k='delta_f1',fmt='+.6f')+' ['+voi(b,k='delta_f1_lo',fmt='+.6f')+', '+voi(b,k='delta_f1_hi',fmt='+.6f')+']',voi(b,k='delta_total_tp',fmt='+.2f'),voi(b,k='delta_total_fp',fmt='+.2f')+' ['+voi(b,k='delta_total_fp_lo',fmt='+.2f')+', '+voi(b,k='delta_total_fp_hi',fmt='+.2f')+']'] for b in [10,25,50]])

def counts(k,z='all',fmt='+.6f',b='degraded'):return cell('count_decomposition',k,fmt,scope=b,transition=z)
def paper():
 bib=(O/'manuscript/main.md').read_text(encoding='utf8').split('## References\n')[-1].strip()
 assert bib.startswith('1. Zhu')
 render('manuscript/main.md',f"""# Why better ranking can recover fewer distinct Raman peaks from mineral infrared spectra

## Abstract

A neural editor for infrared-to-Raman prediction must decide which line to add and which existing detection to put at risk. We tested both decisions using a smooth physical predictor, a constrained neural editor and two controls with matched candidate information. In a species-grouped development study, the neural score improved within-spectrum pairwise discrimination by {first('difference','auc')} yet changed the safe first-choice rate by {first('difference')} on the same {first('views','auc','.0f')} informative degraded views. The editor gained {a('gain')} matches and lost {a('loss')} across {a('views')} degraded views. The change in distinct specimen–peak identities was {cov('coverage_change')}, while repeated matches increased by {cov('repeat_change')}. Species-macro peak F1 changed by {ci()} under degradation and {ci('S','clean')} on clean spectra. Under severe noise the change was {ci('S','snr10')}. A separate prediction-first test on {pair('species','.0f')} additional species from the same archive yielded a difference of {pair('delta')}. The results isolate a failure of first-choice selection and show why a small gain in pooled hits cannot establish broader coverage of mineral Raman features.

**Keywords**  infrared spectroscopy · Raman spectra · mineral identification · species holdout · peak matching · constrained decision making

## 1. Introduction

An IR spectrum can narrow the range of plausible Raman lines without uniquely specifying their positions or relative heights. IR activity depends on changes in dipole moment, whereas Raman activity depends on changes in polarizability. Calculations based on atomic structure and response tensors supply information unavailable in an IR-only query [3, 4]. A line at a similar wavenumber in the two modalities therefore supplies a hypothesis that must be tested against paired measurements.

SpectroGen studied cross-modal prediction in mineral characterization [1]. Related studies use serum spectra or near-infrared measurements for Raman generation [5, 6], multimodal retrieval [7] and molecular graphs for prediction [8]. Our question concerns the decision to modify a measured-donor prediction when the query mineral species is excluded from fitting. This comparison keeps the observation, candidate library, detector and matching tolerance fixed. Different collection and query designs preclude a numerical ranking across those studies.

We asked three questions. Does a learned score improve the first admissible line that an editor can emit? Which pre-existing matches are lost in paying for the added detections? Does a gain survive a change in mineral species and excitation wavelength? We distinguish identification of possible lines from release of a spectrum, and an extra match under another perturbation from recovery of a previously uncovered reference identity.

## 2. Materials and methods

### 2.1. Specimens and isolation

The paired development records originated from the SpectroGen supplementary data [1] and the RRUFF archive [2]. At nominal 514 nm excitation, {a('views','clean')} specimens representing {a('species','clean')} species supplied {a('n_ref','clean')} reference detections. The input and output grids covered 374–4000 and 180–1428 cm⁻¹ respectively in steps of 2 cm⁻¹. Frozen preprocessing retained contiguous support, scaled spectra individually and supplied an explicit IR validity mask. Each specimen contributed one clean view, two low-frequency gaps (Mask10 and Mask25) and Gaussian noise at 20 and 10 dB (SNR20 and SNR10). Noise levels denote simulations.

Each of four groups contained 22 species and 40 specimens. All views of a specimen stayed together. For each outer group, three inner groups supplied 66 training species. Rotating the inner validation group produced scores from a network fitted on 44 species. Within those 44, each half supplied a donor library for the other half. Refitting on 66 used the three 44-to-22 cross-fits. The deployment model used four 66-to-22 cross-fits covering all 88 development species. We used nested selection [12] on the training side. Earlier studies had examined the development and stress species. Their scores therefore measure development performance.

We excluded species names, specimen identifiers, condition and fold labels, query Raman values and query Raman masks from forward features. The training and scoring functions had separate access to supervision. The selection records, predictions, calibration and reacquisition priorities were sealed before scoring. The two archival external panels had been scored in earlier work. A separate same-archive test used previously unscored targets after a single recorded opening, with no external calibration. Its IR records had been inventoried but excluded from fitting.

### 2.2. Candidate construction and physical constraints

The aligned donor expert D and its retrieval and amplitude variants R1 and R2 generated a common basis. The frozen parent S mixes a rule-based route, an agreement-based repair and R2 using observed quality and donor distance. W uses a hard route and can add a weak consensus line. B and B_G are local SpectroGen reconstructions with historical readouts. Their comparison measures the whole pipeline. We retained the earlier neural editor Omega without retraining. The [parent protocol](../../spectroflow_omega/manuscript/main.md) documents its frozen operators and the low-pass background for reduced libraries.

We preserved up to 24 aligned donor families. A complementary library ranked distinct training species by a weighted sum of correlations on visible IR support. We combined Gaussian-smoothed, broad band-pass and fine band-pass responses with weights 0.32, 0.53 and 0.15. The 12 highest-ranked species contributed lines weighted by a softmax with inverse temperature 16. Peaks of their smoothed Raman density supplied extra candidates. A view held at most 48 tokens including existing detections. These operations use empirical support and line shape. They do not infer polarizability or enforce crystal selection rules.

At each candidate, the training library supplies presence within 8 cm⁻¹, observed absence, or missing support. For two line neighborhoods, we computed the log odds ratio of co-occurrence with a half-count in every cell, multiplied by m/(m+10) for m jointly observed species. We disabled edges at separations of 16 cm⁻¹ or less. Positive and negative messages were normalized separately. A two-layer convolution processed the local IR and a smooth residual in a 17-point window. Incomplete windows contributed a zero patch and a validity indicator. A feedforward branch encoded prominence, expert support, donor disagreement and input quality. Attention used the signed edges as a bias. The network compared each message with the attention-weighted context to estimate retention, residual peak presence, wider reach and displacement.

The renderer mixed a Lorentzian and a Gaussian in proportions 0.4 and 0.6, applied a cosine taper and scaled to one of two admissible relative heights (0.12 and 0.18). The first legal height was used. A new nonnegative component had to preserve the previous detection coordinates and yield exactly one additional full-axis detection within 8 cm⁻¹ of its proposed center. Displacements were bounded to ±8 cm⁻¹. The three-seed mean displacement was divided by one plus the between-seed standard deviation divided by three. An invalid shift reverted to its template. Suppression lowered one connected lobe with prominence below 0.25 to a residual prominence of 0.086. An isolated suppression could never empty the spectrum.

### 2.3. Supervision and release

Existing detections received one-to-one assignment labels. The positive labels for additions were unmatched reference peaks within 8 cm⁻¹ of the trial detection. A second head estimated reach within 14 cm⁻¹ of the center. We used Huber regression when the center had exactly one unmatched target within 8 cm⁻¹. The training loss summed retention cross-entropy, 1.6 times insertion cross-entropy, 0.20 times reach loss, 0.16 times scaled regression loss, listwise cross-entropy and a probability consistency term under small feature perturbations. Species weights were inverse to frequency. The listwise term gives credit to all positive proposals. The emitted spectrum depends disproportionately on the highest-ranked proposal.

Three recipes used widths 24, 40 and 48, AdamW learning rates 0.003, 0.002 and 0.0017, and 36, 52 and 60 full-batch updates. Listwise weights were 0.07, 0.25 and 0.35. Perturbation weights were 0, 0.30 and 0.60. All used seeds 2026–2028. We combined the mean predicted insertion probability and wider reach in proportions 0.88 and 0.12. The neural contribution to the final score was 0.75, 0.55 or 0.85 by recipe. The remainder was a fixed score of donor density, training frequency, expert support and prominence. This mixed score is a decision variable with no assumed probability calibration [13].

Each view offered up to five actions. These retained S, attenuated one old peak, added one line, exchanged an old peak for a new line, or added two separated lines. Let p and q denote the two leading admissible scores, r the weakest suppressible score and a, b, s the insertion, suppression and exchange prices. Utilities were 0, b−r, p−a, p−r−s and p+q−2a−0.04, respectively. We adjusted a by −0.026 for empty parents, +0.045 at two or more peaks and another +0.025 at three or more. Invalid actions were masked. Alternative-specific utilities [9] and direct optimization of an F measure [10] motivated this construction.

For a species and condition with R reference peaks, the dynamic program propagated the probability of each total predicted count n and the probability-weighted true matches t(n). The expected F1 was the sum of 2t(n)/(R+n), with the probability of an empty prediction added when R was zero. This calculation is exact for independent categorical draws from fixed menus. We differentiated the expectation with respect to the decision parameters. Peak rendering and assignment remained discrete. Projected dual updates [11] addressed three false-positive (FP) constraints. The clean and degraded species-macro ceilings were 1.171 and 0.960 per view. The degraded pooled ceiling was 550 per 640 views, scaled to inner sample size.

The hard policy competed at 126 fixed price vectors and one optimized vector per recipe. We minimized positive relative cap excess before maximizing 0.30 clean F1 + 0.50 degraded F1 + 0.10 Mask25 F1 + 0.10 SNR10 F1. Ties used degraded hits then prescribed order. Rule used the deterministic score on the same pool. Simple was an affine chooser fitted to the same realized five choices as the selected neural recipe. It evaluated 127 offsets including a duplicate zero offset. Readout counts per recipe were matched. Total training effort and realized false-peak expenditure differed. NoShift replayed the chosen actions at unshifted centers.

### 2.4. Measurements and decision diagnostics

We detected peaks on continuous Raman support with prominence 0.10 and minimum separation of four grid cells. One-to-one assignment maximized the number of pairs within ±8 cm⁻¹ and then minimized distance. We pooled counts within species and condition, scored 2TP/(2TP+FP+FN) with two empty sets scoring one, and equally weighted species and conditions. We also measured supported root mean squared error (RMSE), recall, false detections and cosine retrieval against the prespecified held-out gallery. Clean retrieval used {a('queries','clean')} queries from {a('gallery_species','clean')} species having another gallery specimen. No independent external gallery was available.

A safe template added a match, preserved existing matches and did not increase false detections. We evaluated each admissible template individually after release. In a separate diagnostic we crossed the frozen proposal pipelines and the two inner-selected price vectors. Further interventions swapped jointly supported local IR windows between different species of the same fold and condition, or zeroed signed graph edges. They retained the parent, physical candidates, weights and prices. A fixed specimen permutation was shared across views. These post-release interventions test sensitivity and cannot be selected for deployment.

We used 10,000 paired bootstrap resamples of species, stratified by fold internally. Intervals are descriptive 95% percentile intervals conditional on the fitted models, with no multiplicity adjustment. Stress evaluation averaged four classes equally, covering low-end masks, displaced masks, noise, and combined mask and noise. External scoring pooled counts per species and wavelength, then averaged available wavelengths within each species. The primary contrast on new species was the paired macro F1 difference against S, with an exact two-sided sign-flip test under sign exchangeability.

For localization uncertainty [14, 15], empirical intervals conditioned on a proposal–reference association within 24 cm⁻¹. A separate fixed-policy split used 44 fitting, 22 calibration and 22 test species per rotation. Matched-only maxima and joint maxima treating missing references as infinite were kept separate. We also simulated access to a clean IR observation at fixed budgets [16]. Three seeded tree ensembles modeled transitions between detection outcomes and estimated the change in false-peak count from the restored count, support correction, current detections and predicted change in true matches. The scoring denominator included every unselected view. Random allocation and ties used exact finite-population expectations.

{fig(1,'Candidate generation, constrained editing and the observed score profile. Physical features require only the query IR and the permitted training library.')}

## 3. Results

### 3.1. Constrained prediction

**Table 1.** Clean and degraded performance. The final column marks joint compliance with the three ceilings. Recall, RMSE and the final count columns refer to degraded views. [Source](../tables/core.csv) · [Paired contrasts](../tables/core_paired.csv)

{tbl1()}

The four inner selections chose recipes {', '.join(sel(i,'recipe') for i in range(4))} in fold order. Deployment selected recipe {sel(4,'recipe')} with the optimized price vector. All locked choices were reproduced from the [inner records](../tables/selection_feasibility.csv). Delta met all three caps. Its degraded F1 difference was {ci('W')} against W, {ci('Omega')} against Omega and {ci('Rule')} against Rule. Against the same-menu affine chooser the contrast was {ci('Simple')}. Delta spent {a('fp')} false detections, compared with {c('Simple','degraded','fp','.0f')} for Simple and {c('Rule','degraded','fp','.0f')} for Rule. The comparison with Simple therefore includes differences in action frequency.

Relative to S, {d(k='wins',fmt='.0f')} species improved, {d(k='losses',fmt='.0f')} declined and {d(k='ties',fmt='.0f')} tied under degradation. The change in RMSE was {ci('S','degraded','rmse')}. The change in clean retrieval was {d('S','clean','top1')}. In a fold omission analysis, removing fold 1 changed the degraded F1 advantage to {d(k='omit_fold1')}. The sign of the overall gain depended on the species composition.

{fig(2,'Paired differences by model and operating condition. Intervals retain the species clusters within each development fold.')}

### 3.2. Stress and peak recovery

**Table 2.** Stress performance across {st('Delta','n_obs','.0f')} observations. The first two columns use two different weighting schemes. Empty and false-only rates include every view. [Source](../tables/stress.csv) · [Individual stress units](../tables/stress_paired.csv)

{tbl2()}

The F1 difference against R2, the strongest single expert, was {ep('stress_vs_R2','+.6f')}. Delta produced fewer false peaks, yet more views with detections and no true match. The noise-only development advantage did not extend to the full stress panel.

**Table 3.** Changes against S. Gains and losses count reference matches in each view. The final row gives equal weight to the four degraded conditions. [Source](../tables/core.csv) · [Per-species results](../tables/degraded_species.csv) · [Peak provenance](../scores/peak_paths.csv)

{tbl3()}

The SNR10 contrast was positive in all four folds ({', '.join(d('S','snr10',k='fold'+str(i)) for i in range(4))}). Against Rule it was {ci('Rule','snr10')}, and against R2 it was {ci('R2','snr10')}. Clean F1 fell in every fold. Siderite gained {case('Siderite','gain')} matches and lost {case('Siderite','loss')}. Fluorapatite lost {case('Fluorapatite','loss')} and gained {case('Fluorapatite','gain')}. We report these examples to illustrate the distribution of outcomes.

The editor exposed {funnel('n_templates')} unshifted proposals. At least one safe choice existed in {funnel('any_safe')} degraded views, compared with {hist('any_safe')} in the earlier pool using the same template definition. The first template was safe in {funnel('first_template')} views and its refined version in {funnel('reg_template')}. The released actions made a safe gain in {funnel('released_safe')}. These counts can overlap without forming a nested sequence because release can move, suppress or combine lines.

On the [same informative views](../tables/common_ranking.csv), the mixed score improved mean within-view ROC AUC from {first('rule','auc','.6f')} to {first('neural','auc','.6f')}. The safe first-choice rate fell from {first('rule','first','.6f')} to {first('neural','first','.6f')}. Both methods succeeded on {vs('both')} first choices. Only the neural score succeeded on {vs('delta_only')}, and only the fixed rule on {vs('rule_only')}. Among {ret('count')} clean parent peaks selected for removal, {ret('matches')} had a true match. Their mean retention score was {ret('mean_score',fmt='.6f')}, against an observed matched fraction of {ret('actual_match',fmt='.6f')}. Under degradation the corresponding values were {ret('mean_score','degraded','.6f')} and {ret('actual_match','degraded','.6f')}.

The raw FP count alone obscured the failure to improve precision where it mattered for macro F1. Across {counts('denominator',fmt='.0f')} degraded species–condition cells, {counts('cells','both_zero','.0f')} had zero true matches for both methods. The FP change in those cells was {counts('dfp','both_zero','+.0f')}. Every cell contained at least one reference, so removing false detections in these cells made no difference to F1. We substituted the two observed TP and FP counts one at a time in each cell, averaged over the two substitution orders and then averaged cells. The [algebraic contributions](../tables/count_decomposition.csv) were {counts('tp_term')} from TP and {counts('fp_term')} from FP. This decomposition describes the metric and carries no causal interpretation.

A [factorial replay](../tables/exchange_effects.csv) decomposed Delta minus Rule into a mean proposal effect of {price('average_bank')} and a mean price effect of {price('average_price')}. The proposal intervention includes ordering, suppression and displacement. Applying the Delta prices to Rule yielded F1 {cell('exchange','f1',condition='degraded',arm='RD')} at {cell('exchange','fp','.0f',condition='degraded',arm='RD')} false detections, beyond the permitted budget. Swapping local IR changed {probe('changed_y')} degraded spectra. The released-minus-swapped F1 difference was {probe('released_minus_probe',fmt='+.6f')}. Zeroing signed edges changed {probe('changed_y','zero_signed_edges')} spectra with a difference of {probe('released_minus_probe','zero_signed_edges','+.6f')}. These are [frozen-input sensitivity tests](../tables/interventions.csv).

Distinct peak coverage fell from {g('S')} to {g('Delta')} of {g('n')} specimen–coordinate identities. The signed change was {cov('coverage_change')} [{cov('coverage_change_lo95')}, {cov('coverage_change_hi95')}]. Repeat hits increased by {cov('repeat_change')} [{cov('repeat_change_lo95')}, {cov('repeat_change_hi95')}]. Of the {g('n','historical')} historical expert misses, Delta reached {g('Delta','historical')}. Among the {g('n','same_track')} current three-expert misses, Delta and Rule each recovered {g('Delta','same_track')}, with {vs('both','expert_miss_identity')} shared. All new Delta recoveries in this latter set originated in the aligned donor families. The [source ledger](../scores/donor_paths.csv) records each contributing specimen.

{fig(3,'Peak-level recovery and changes after bounded displacement. Repeated views of one reference identity can move the raw hit count in either direction.')}

### 3.3. Position estimates and missing peaks

For {sp('unique')} first proposals with one unmatched reference within 16 cm⁻¹, displacement changed mean absolute error by {sp('delta_mae','+.6f')} cm⁻¹. Replacing the unshifted first line across views changed true matches by {sp('delta_tp','+.0f')}. In the released action comparison, {cell('g3_swap','unique_reg_over_template','.0f')} identities favored displacement and {cell('g3_swap','unique_template_over_reg','.0f')} favored the template. [Localization audit](../tables/shift.csv) · [Fixed-action comparison](../tables/g3_swap.csv)

The empirical matched-peak coverage at nominal 80% and 90% was {uq('coverage',.8)} and {uq('coverage',.9)} on {uq('n_test',.8,fmt='.0f')} associated degraded references. Counting all reference opportunities reduced detected coverage to {uq('detected_coverage',.8)} and {uq('detected_coverage',.9)}. The separate species-split analysis covered {uq('coverage',.8,'split_matched')} and {uq('coverage',.9,'split_matched')} of {uq('n_test',.8,'split_matched','.0f')} species with usable matches. Both joint calibrations required an infinite radius. A finite unconditional location guarantee was unavailable. [Calibration tables](../tables/uq.csv)

### 3.4. Excitation transfer and additional species

**Table 4.** Direct prediction on overlapping retrospective cohorts and the distinct test. The larger cohort includes two previously repaired inputs. Rates weight species equally. Gains, losses and FP differences use S as reference. [Archive](../tables/external.csv) · [Additional species](../independent/summary.csv)

{tbl4()}

Delta changed {ext(303,k='edited_specimens',fmt='.0f')} predictions in the common cohort. Its F1 difference was {ep('ext303_vs_S','+.6f')} and the sensitivity estimate was {ep('ext305_vs_S','+.6f')}. On common spectral support, applying the same prediction at 780 versus 532 nm gave a paired change of {wave(780)} in {wave(780,'n_pairs',fmt='.0f')} specimens. The corresponding change at 785 nm was {wave(785)} in {wave(785,'n_pairs',fmt='.0f')}. The pairs differ between wavelength comparisons. These [within-specimen estimates](../tables/paired_wave.csv) do not isolate an excitation effect from measurement quality.

All {pair('specimens','.0f')} extra observations were evaluable. They covered nominal excitations of 514, 515, 632 and 633 nm. The primary estimate was {pair('delta')} [{pair('lower95')}, {pair('upper95')}], with {pair('positive','.0f')} improvement, {pair('zero','.0f')} ties and {pair('negative','.0f')} decline. The exact two-sided sign-flip probability was {pair('exact_p','.3f')}. Suppression lost a match on Plumbophyllite and removed a false detection on Marsaalamite-(Y). [Locked test and both cases](../independent/RESULTS.md)

{fig(4,'Direct transfer and paired excitation comparisons. The sensitivity set contains the common cohort. The separate test is reported in Table 4.')}

### 3.5. Value of restoring the IR input

**Table 5.** Simulated restoration of the complete IR observation. Differences refer to random selection at the same budget, with expectations over ties and random allocation. [Source](../tables/voi.csv) · [Cost decomposition](../tables/voi_note.md)

{tbl5()}

At 25% the training proxy forecast {vc('fp','scaled_training_forecast')} additional false detections relative to random allocation. The fitted outer models forecast {vc('fp','outer_forecast')} and realized {vc('fp','outer_realized')}. The corresponding outer prediction for true matches was {vc('tp','outer_forecast')} against {vc('tp','outer_realized')} observed. Previous trajectories, training library size and the population all differed across stages. This simulation cannot quantify laboratory cost or real remeasurement variability.

{fig(5,'Budget curves and transitions from the degraded to the original input. The denominator includes unselected specimens.')}

## 4. Discussion

The most informative disagreement arose within individual spectra. A score can correctly order many weak negative candidates below a plausible positive and still place one misleading candidate first. The listwise loss rewards all nearby positives, whereas a physical edit succeeds only after re-detection and assignment. The difference persisted when both ranking measures used exactly the same views. Training frequency, IR neighborhood agreement and expert support can therefore produce useful ordering without resolving the last choice among competing lines.

A second failure arose when paying for insertions by suppressing existing detections. On clean inputs, a weak lobe was often the only matched feature of a difficult spectrum. A low decision score provided limited protection. The combination of small improvements in the waveform error, lower clean retrieval and fewer distinct reference identities shows why the evaluation must include both gained and lost matches. Candidate expansion contributed only {src('views','smoothed_IR')} degraded gains directly through the added unwarped branch. Shared features can still affect which original family wins.

The severe-noise result warrants a narrower interpretation. Under high noise, S frequently returned little usable structure. A conservative edit could then recover a supported line at limited risk to previous matches. The gap against a rule using the same candidates was much smaller than the gap against S. The crossed-price comparison and input interventions provide no consistent evidence of an independent advantage for the learned proposal machinery. They are post-release diagnostics and involve changes in the distribution of evidence supplied to a fixed predictor.

The development species had influenced previous studies. The transfer panels come from a common archive and share measurement conventions. The additional cohort excludes known prior species contacts but includes related minerals and very few informative contrasts. Its interval is wide. The evidence supports neither equivalence nor a reliable benefit on new species. Conditional localization accuracy also omits undetected references. Any practical use would require direct Raman confirmation.

## 5. Conclusion

The constrained editor improved strong-noise recovery relative to its parent and satisfied the false-peak limits. It failed to preserve clean identification and distinct reference coverage. Peak-level decisions should be evaluated through the first emitted proposal, the cost of deleting previous matches and the identities recovered across perturbations. The current evidence does not support replacing the frozen method.

## Data and code availability

The [reproduction guide](../evidence/README.md) links local inputs, frozen selections, training logs, the [source index](../evidence/claims.csv) and the [endpoint reconstruction](../tables/replay46.csv). The paired specimens derive from the collections in [1, 2]. This manuscript is a local research draft. Author, funding and repository declarations remain with the investigators.

## References

{bib}""")


def chinese():
 goals=[]
 for i,r in enumerate(data('scores/goal_report')):
  cc=lambda k,fmt='.6f':at('scores/goal_report',i,k,fmt)
  goals.append([r['group'],r['metric'],r['op'].replace('<','&lt;')+' '+cc('target'),cc('value'),cc('margin','+.6f'),r['main_status'],cc('stretch') if r['stretch'] else '—'])
 rows=[]
 for i,r in enumerate(data('expert_misses')):
  rows.append([r['species'],r['specimen'],r['condition']]+[at('expert_misses',i,k,'.0f') for k in ['ref_cm','detected_cm','donors','rule_hit','no_shift_hit']])
 z=table(['矿种','标本','退化','实测','检出','供体数','Rule 命中','关位移命中'],rows)
 comp=table(['方法','正常 F1','正常 Top-1','正常宏 FP','退化 F1','退化召回','退化 RMSE','退化宏 FP','TP','FP'],[
  [m,c(m,'clean'),c(m,'clean','top1'),c(m,'clean','macro_fp'),c(m),c(m,k='recall'),c(m,k='rmse'),c(m,k='macro_fp'),c(m,k='tp',fmt='.0f'),c(m,k='fp',fmt='.0f')] for m in ['B','B_G','S','W','R2','Omega','Rule','Simple','NoShift','Delta']])
 groups=table(['验收组','本轮达标','上轮达标','主判总数','冲刺达标','冲刺总数'],[[r['group']]+[at('acceptance',i,k,'.0f') for k in ['passed','previous','total','stretch_pass','stretch_total']] for i,r in enumerate(data('acceptance'))])
 inner=table(['面板','配方','读出序号','合规数','正常 F1','退化 F1','正常宏 FP','退化宏 FP','总 FP'],[[f if f<4 else '部署']+[sel(f,k) for k in ['recipe','ordinal','joint_pass']]+[sel(f,k,'.6f') for k in ['clean','degraded','clean_fp','degraded_fp']]+[sel(f,'fp')] for f in range(5)])
 ctr=table(['工况','相对 S 的 F1 差及区间','相对 Rule 的 F1 差及区间','获得','损失','假峰差','改谱'],[[b,ci('S',b),ci('Rule',b),a('gain',b),a('loss',b),a('d_fp',b,'+.0f'),a('changed_S',b)] for b in ['clean','mask10','mask25','snr20','snr10','degraded']])
 extab=table(['面板','种','件','观测','S F1','Δ F1','相对 S','增','丢','FP 差'],[[str(n)]+[ext(n,k=k,fmt='.0f') for k in ['n_species','n_specimens','n_obs']]+[ext(n,'S'),ext(n),ext(n,k='delta_f1_S',fmt='+.6f')]+[ext(n,k=k,fmt='.0f') for k in ['gain','loss','d_fp']] for n in [303,305]]+[['新增',pair('species','.0f'),pair('specimens','.0f'),pair('specimens','.0f'),new('S'),new(),pair('delta'),new(k='gain',fmt='.0f'),new(k='lost',fmt='.0f'),cell('independent/contrasts','delta','+.0f',comparison='Delta - S',stratum='all',metric='fp')]])
 render('FINAL.md',f"""# SpectroFlow-Δ 研究裁决与证据

2026-12-17　｜　[英文研究稿及五表五图](manuscript/main.md) · [复算入口](evidence/README.md) · [原验收器输出](scores/goal_report.csv) · [独立验证](independent/RESULTS.md)

**维持冻结主方法。** 本轮在三项误报上限内，四退化宏 F1 达到 {c('Delta')}，相对 S 为 {ci()}，相对上一轮 Ω 为 {ci('Omega')}。正常谱相对 S 为 {ci('S','clean')}，检索 Top-1 由 {c('S','clean','top1')} 降至 {c('Delta','clean','top1')}。新增物种相对 S 的配对 F1 差为 {pair('delta')}。验收器退出码 {run('checker_exit')}，原定突破目标未达到。没有用正式结果更换配方、挑种子或增加外部适配。

最明确的进展来自 SNR10。相对 S 四折全部提高，平均 F1 差 {ci('S','snr10')}。该工况的同候选物理规则也有明显恢复，Δ 相对它为 {ci('Rule','snr10')}，相对 R2 为 {ci('R2','snr10')}。这支持强噪声下相对指定父谱的收益，尚不足以归功于神经分支。

{groups}

## 1　为何重做峰级决策

旧 Ω 的安全候选在逐层筛选后很少发布，弱峰交换又损伤原命中。新方案同时给原峰和剩余目标峰做监督。IR 多尺度相似度决定补充供体，固定专家支持、局部 IR、小波段内的供体峰形和正负共现分别进入网络。模型给出保留分、新峰存在分、可达分与位移，三种子合成后结合物理分。每条谱从保留、抑制、加一条、换一条、加两条中选一项。非负线形、位移范围、相邻峰保护和原峰检出约束都实际参与渲染。物理含义限于经验支持和谱形约束，未由 IR 唯一反演 Raman 强度。

[方案与预算](protocol/PLAN.md) · [决策规则](protocol/READOUT.md) · [比较组](protocol/CONTROL.md) · [新种验证计划](independent/PROTOCOL.md)

## 2　真实训练与定参

指定 AutoDL V100 上完成 {run('fits')} 次神经拟合、{run('dp_panels')} 组动态规划标定、{run('affine_fits')} 次同菜单仿射拟合。神经训练函数累计 {run('fit_seconds','.2f')} 秒，标定与仿射对照累计 {run('dp_and_affine_seconds','.2f')} 秒。训练日志的各分支首步梯度和终点参数变化均为正。推理端在本地 CPU 用缓存批量读出。四个主批次同时输出对照，每视图折算 {cell('release_timing','per_view_ms','.2f',scope='t023_q1_strict')} 至 {cell('release_timing','per_view_ms','.2f',scope='t123_q0_strict')} ms，未计入上游检索与缓存构建。不能据此推算单谱端到端增量耗时。

内部四组按种隔离，每组 22 种、40 件。66 种训练内轮换 44 种拟合、22 种留出，生成拟合输入时再排除自身组。定参后在对应 66 种重拟。部署用 88 种的组外输入。三种子为 2026–2028，全部参与。三种神经配方每个各有 127 个读出选项。确定性 Rule 用同初始候选，Simple 使用锁定神经配方生成的逐项菜单，其 127 行偏置含一次重复零偏置。读出机会相近，神经组训练成本和总体机会更高。内选优先满足三项误报约束，再按登记的加权 F1、命中数和固定次序选取。

{inner}

每个面板的合规数分母为三种配方合计 381 行。四个开发面板用 480 条退化视图，合规总数上限依比例向下取整。部署面板为 640 条。{run('inner_policies')} 行内选记录中 {run('joint_feasible')} 行满足全部上限。重建结果与原始内选数值及排序逐行相同。仅部署模型选中动态规划给出的价格，四个外折均选中固定价格网格。动态规划对固定离散菜单概率求精确期望，不能把它写成整个峰检出器端到端可微。

[拟合与梯度](tables/training.csv) · [权重目录](fits) · [决策参数](calibration) · [内选全集](tables/inner_search.csv) · [排序检查](evidence/selection_check.json) · [封存清单](locks/SEALED.json) · [批时延](tables/release_timing.csv)

## 3　哪些比较成立

{comp}

S 是平滑物理父谱，W 是弱峰共识规则，R2 是单专家。B 和 B_G 是本地复现的冻结预测。Rule 独立排列同一初始峰库，Simple 用相同的已生成候选谱做仿射选择，NoShift 保留已定动作并关闭位移。后三者均未据正式成绩改选。相对 Simple 退化 F1 差 {ci('Simple')}，但实际总 FP 分别为 {a('fp')} 和 {c('Simple',k='fp',fmt='.0f')}。这只支持共同上限下两套读出的差异。相对 Rule 的提升区间跨零。相对 S 的退化 RMSE 差为 {ci('S','degraded','rmse')}。Top-1 限 {a('gallery_species','clean')} 种的 {a('queries','clean')} 个合格查询。

{ctr}

四退化在 {d(k='wins',fmt='.0f')} 种上提高，{d(k='losses',fmt='.0f')} 种上下降，{d(k='ties',fmt='.0f')} 种持平。四折差为 {', '.join(d(k='fold'+str(j)) for j in range(4))}。去掉折 1 后为 {d(k='omit_fold1')}。Siderite 新增 {case('Siderite','gain')} 个命中，Calcite 新增 {case('Calcite','gain')} 个。Fluorapatite 损失 {case('Fluorapatite','loss')} 个，Witherite 损失 {case('Witherite','loss')} 个。区间由 10,000 次物种成组、内部按折分层的配对重抽得到，均为条件性描述区间，未作多重校正，不含重拟不确定性。

[全方法及工作点](tables/core.csv) · [折别](tables/core_folds.csv) · [逐种](tables/degraded_species.csv) · [逐谱](scores/core_views.csv) · [配对区间](tables/core_paired.csv)

## 4　主要损失发生在哪里

**首选峰。** 对齐到未位移模板，Ω 与 Δ 在退化视图中至少有一次安全加峰的数量分别是 {hist('any_safe')} 和 {funnel('any_safe')}。Δ 重绘 {funnel('n_templates')} 个候选，首选安全 {funnel('first_template')} 条，位移后 {funnel('reg_template')} 条，实际发布后安全获益 {funnel('released_safe')} 条。最后几步可改变候选、位移和删峰，不能按单向漏斗解释。安全要求保住旧命中、增加新命中且不增加假峰。真值只在锁后重绘诊断时参与判定。

将 AUC 和首选安全率限定在同一批 {first('views',fmt='.0f')} 条正负候选都有的视图。神经组合相对固定规则 AUC 差 {first('difference','auc')} [{first('lo95','auc')}, {first('hi95','auc')}]，首选安全率差 {first('difference')} [{first('lo95')}, {first('hi95')}]。首选仅神经组合正确 {vs('delta_only')} 次，仅规则正确 {vs('rule_only')} 次。监督为多个可能补到剩余峰的候选同时提供正标签，许多容易排后的负例足以改善成对排序，最难的首位竞争仍可能失败。这是实测排序现象及其机制解释，未单独建立损失函数的因果效应。

**删峰。** 正常谱被删的 {ret('count')} 个峰中 {ret('matches')} 个原有匹配，平均保留分 {ret('mean_score',fmt='.6f')}，实测有用比例 {ret('actual_match',fmt='.6f')}。退化谱被删的 {ret('count','degraded')} 个中 {ret('matches','degraded')} 个有匹配。单独抑制损失 {cell('candidate_decomposition','loss','.0f',condition='degraded',component='suppress')} 个，交换内抑制损失 {cell('candidate_decomposition','loss','.0f',condition='degraded',component='suppress_after_first')} 个。混合分未经概率校准。低分删除在正常谱和 SNR20 上代价尤其高。

**省下的误报落在哪里。** 四退化的 {counts('denominator',fmt='.0f')} 个物种与工况组合中，有 {counts('cells','both_zero','.0f')} 个组合两种方法都没有命中。这些组合的假峰差为 {counts('dfp','both_zero','+.0f')}，但每个组合都有参考峰，F1 仍为零。逐组合依次替换两种方法的 TP 与 FP，两种替换次序取平均，得到宏 F1 的 [命中计数贡献](tables/count_decomposition.csv) {counts('tp_term')}，误报计数贡献 {counts('fp_term')}。这是指标的代数分解，不能直接解释为可实现的策略。SNR10 有 {counts('cells','first_match','.0f','snr10')} 种由零转为有命中，另有 {counts('cells','last_lost','.0f','snr10')} 种丢失最后一次命中。

**神经路径与价格。** 交叉置换已选的提案机制与价格后，提案组合平均贡献 {price('average_bank')}，价格平均贡献 {price('average_price')}，合计 {price('official_difference')}。将 Δ 价格直接用在 Rule 提案时得到 F1 {cell('exchange','f1',condition='degraded',arm='RD')}，付出 {cell('exchange','fp','.0f',condition='degraded',arm='RD')} 个 FP，超过上限。这组诊断不能替代正式结果。价格与候选分数尺度耦合，提案因素也同时改变了位移和旧峰选择。

**真实信息依赖。** 固定候选、全局检索、权重和价格，只在同折同条件下以异种同坐标替换双方都可见的局部 IR 和局部摘要。退化视图中 {probe('changed_first')} 条首选变化，{probe('changed_action')} 条动作变化，{probe('changed_y')} 条波形变化。原输出减置换的 F1 差为 {probe('released_minus_probe',fmt='+.6f')} [{probe('lo95',fmt='+.6f')}, {probe('hi95',fmt='+.6f')}]。清空有符号连边后 {probe('changed_y','zero_signed_edges')} 条波形改变，原输出相对它为 {probe('released_minus_probe','zero_signed_edges','+.6f')}。这说明两个通路确实参与输出。单次置换保留了上游 IR 的影响，不能推断 IR 本身无用，也不能把去边结果当作重新训练后的消融。

[同分母排序](tables/common_ranking.csv) · [逐候选](scores/candidate_templates.csv) · [删峰代价](tables/deletion_risk.csv) · [价格交叉](tables/exchange_effects.csv) · [干预汇总](tables/interventions.csv) · [逐条置换](scores/interventions.csv)

## 5　恢复了哪些真实参考峰

相对 S 净命中 {a('net_tp',fmt='+.0f')}，按标本和参考峰位去重后，覆盖从 {g('S')} 个降至 {g('Delta')} 个，其中共有 {g('both')} 个。独立身份差 {cov('coverage_change')}，重复命中差 +{cov('repeat_change')}。单独计入历史 {g('n','historical')} 个三专家共同漏峰时，本轮命中 {g('Delta','historical')} 个，S 命中 {g('S','historical')} 个，交集 {g('both','historical')} 个。

本轮同轨三专家共同漏掉的 {g('n','same_track')} 个身份中，Δ 命中 {g('Delta','same_track')} 个，来自 {g('recovered_species','same_track')} 种。Rule 同样命中 {g('Rule','same_track')} 个，交集 {vs('both','expert_miss_identity')} 个。下表中的峰位单位均为 cm⁻¹。

{z}

退化视图的新增命中中，{src('views')} 次来自原供体簇，{src('views','smoothed_IR')} 次来自补充的平滑 IR 检索。上述同轨专家漏峰全部出自原供体簇。例如 Braunite 的 R050385 使用 Kyanite 的 R050450 供体，在匹配容差边界找回一条线。这说明模板存在能支持真实命中，并不能证明二者有相同的振动模式。

固定候选族的 {sp('unique')} 个唯一可定位例中，精修使 MAE 变化 {sp('delta_mae','+.6f')} cm⁻¹，机械替换使 TP 变化 {sp('delta_tp','+.0f')}。按正式加峰动作比较位移和模板，前者独得 {cell('g3_swap','unique_reg_over_template','.0f')} 个，后者独得 {cell('g3_swap','unique_template_over_reg','.0f')} 个。80% / 90% 经验条件覆盖为 {uq('coverage',.8)} / {uq('coverage',.9)}。独立 44/22/22 轨有匹配的 {uq('n_test',.8,'split_matched','.0f')} 种上覆盖为 {uq('coverage',.8,'split_matched')} / {uq('coverage',.9,'split_matched')}。未检出也计入时两档都回退到无限半径，不能宣称有效的全峰保证。

[逐身份](scores/g3_identities.csv) · [跨工况分解](tables/g3_coverage_vs_repeat.csv) · [实际供体](scores/donor_paths.csv) · [同轨三专家漏峰](tables/expert_misses.csv) · [定位](tables/shift.csv) · [覆盖](tables/uq.csv)

## 6　压力、同档案验证与模拟补测

七单元四类等权 F1 为 {st('Delta')}，S 为 {st('S')}，W 为 {st('W')}，R2 为 {st('R2')}。总 FP 为 {st('Delta','fp','.0f')}，空谱率 {st('Delta','empty')}，有峰零命中率 {st('Delta','misleading')}。这些压力种已有开发接触史。

{extab}

303 种主回顾和 305 种修复敏感性队列相互嵌套。两者均改变 {ext(303,k='edited_specimens',fmt='.0f')} 件。532/780 nm 同件 {wave(780,'n_pairs',fmt='.0f')} 对，共同支持上另一波长减 532 的 F1 差为 {wave(780)}。532/785 nm 同件 {wave(785,'n_pairs',fmt='.0f')} 对，差为 {wave(785)}。

新增队列为同一 RRUFF 档案的不同物种，涵盖 514、515、632、633 nm。曾做 IR 清点，未用于拟合。经预训练、接触史与命名排除后，先定名册，再封存全部预测，最后持久化唯一目标访问事件。{pair('specimens','.0f')} 件全部可评分，含 {new(k='nref',fmt='.0f')} 个参考峰。配对差区间 [{pair('lower95')}, {pair('upper95')}]，{pair('positive','.0f')} 胜、{pair('zero','.0f')} 平、{pair('negative','.0f')} 负，双侧精确符号翻转 p={pair('exact_p','.3f')}。Plumbophyllite 丢一条命中，Marsaalamite-(Y) 省一个假峰。小样本不能证明等效，也不代表跨实验室验证。本队列今后只能回顾。

补测 25% 时全队列宏 F1 为 {voi(25)}，随机为 {voi(25,'random')}，少峰优先为 {voi(25,'few')}。假峰数相对随机在训练侧预计 {vc('fp','scaled_training_forecast')}，外折模型预计 {vc('fp','outer_forecast')}，实际 {vc('fp','outer_realized')} [{voi(25,k='delta_total_fp_lo',fmt='+.2f')}, {voi(25,k='delta_total_fp_hi',fmt='+.2f')}]。成本估计在迁移时方向反转。此处模拟恢复历史正常 IR，无法推算真实测量时间。

[压力](tables/stress.csv) · [回顾](tables/external.csv) · [同件波长](tables/paired_wave.csv) · [新增验证](independent/RESULTS.md) · [补测全预算](tables/voi_note.md)

## 7　论文与复算

可写贡献为可保护原检测的物理渲染、神经峰级排序与首选安全性间的实测差异、约束代价分解、跨工况的独立身份与重复命中分解，以及一次物种隔离的小样本验证。不能写成全面超过强规则、独立位移增益、可用的联合共形覆盖或真实补测节省。现有证据不支持预定的高水平突破结论。保留冻结原版和本轮全部结果。下一次确认需要从未参与本轮选型或评分的独立配对物种，不能继续把这批未见种作为盲测。

[表一](tables/core.csv) · [表二](tables/stress.csv) · [表三](tables/recovery.csv) · [表四](tables/external.csv) · [表五](tables/voi.csv)

[图一](figures/Fig1_method.pdf) · [图二](figures/Fig2_paired.pdf) · [图三](figures/Fig3_recovery.pdf) · [图四](figures/Fig4_transfer.pdf) · [图五](figures/Fig5_voi.pdf) · [新增改谱两例](independent/cases.pdf)

[逐项复算](tables/replay46.csv)最大绝对差 {run('max_replay_difference','.3e')}。源表精确定位及报告显示值见[核验记录](evidence/numeric_check.json)。快速及完整复算命令见[执行说明](evidence/README.md)。

## 8　原门槛逐项判定

余量按达标方向取正，严格不等号依原始未舍入值判断。主判以 MET 表示达到，MISS 表示未达到。原版验收器中 Ω 的固定描述在此指受评方法 Δ，表中单独列出的 Omega 仍为冻结对照。

{table(['组','键','主门槛','实测','余量','判定','冲刺门槛'],goals)}""")
if __name__=='__main__':paper();chinese();check()

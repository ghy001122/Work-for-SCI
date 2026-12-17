"""Render paper figures 1–4 from final rows and fixed-rule examples.

Examples use predeclared order, never a best-of set. Curves are on the raw
relative intensity scale, cropped to common support for the two-wave panels.
All control differences are Delta minus the named row.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
D=Path(__file__).resolve().parents[1]
T=D/'tables';Q=D/'scores';F=D/'figures';P=D/'predictions'
R=D.parents[1]/'runs/RPA-Former-Final/cache'
O=D.parent/'spectroflow_omega'
AX=np.arange(180,1430,2)
INK='#172E42';SUB='#4A6173';BLUE='#2D5D8D';PAL='#D5E3EA';LIGHT='#F1F6F8'
TEAL='#027A76';ORANGE='#B74E24';MAUVE='#785480';MUTED='#778995'
mpl.rcParams.update({'font.size':9.4,'font.family':'DejaVu Sans','axes.labelcolor':SUB,
  'axes.edgecolor':PAL,'text.color':INK,'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,
  'axes.spines.right':False,'axes.titlesize':11.0,'axes.titlecolor':INK,'axes.titleweight':'bold',
  'axes.titlelocation':'left','axes.titlepad':11,'axes.labelpad':6,'axes.axisbelow':True,
  'xtick.major.size':3,'ytick.major.size':2,'grid.color':PAL,'grid.linewidth':.6,
  'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':110})

def load(name,folder=T):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')
def save(frame,name):
    pd.DataFrame(frame).to_csv(F/(name+'.csv'),index=False,float_format='%.17g',na_rep='NA')
def npz(path,keys):
    with np.load(path,allow_pickle=False) as d:return {k:d[k] for k in keys.split()}
def export(fig,name):
    for ext in ['svg','pdf','png']:
        fig.savefig(F/(name+'.'+ext),dpi=210)
    plt.close(fig)
def base(tag,head,sub,h=7.4):
    f=plt.figure(figsize=(11.6,h),facecolor='white')
    f.text(.055,.946,tag,fontsize=10,color=TEAL,weight='bold',va='center')
    f.text(.141,.946,head,fontsize=15.0,weight='bold',va='center')
    f.text(.055,.897,sub,fontsize=9.5,color=SUB,va='center')
    f.add_artist(Line2D([.055,.965],[.865,.865],transform=f.transFigure,color=PAL,lw=1))
    return f
def footer(f,text):
    f.text(.055,.036,text,fontsize=8.6,color=SUB,va='center')
def label(name):
    return {'Delta':'Δ','Omega':'Ω','Simple':'Same-menu head','Rule':'Same-pool rule','OmegaSimple':'Ω simple','B_G':'B_G',
            'NoShift':'Shift disabled','S':'S','W':'W','R2':'R2'}.get(name,name)
def forest(ax,data,title,xlabel='Macro F1 difference',dots=None):
    x=data.delta.to_numpy();l=data.lo95.to_numpy();h=data.hi95.to_numpy()
    y=np.arange(len(data))
    ax.grid(axis='x');ax.axvline(0,lw=1,color=INK,zorder=2)
    if dots:
        for i,k in enumerate(dots):
            ax.scatter(data[k],y+(i-1.5)*.10,s=17,color=MUTED,alpha=.6,zorder=3,edgecolors='none')
    ax.hlines(y,l,h,color=BLUE,lw=1.8,zorder=4)
    ax.scatter(x,y,c=[TEAL if z>0 else ORANGE if z<0 else INK for z in x],s=38,zorder=6,
               edgecolors='white',linewidths=.8)
    ax.set_yticks(y,data['label']);ax.set_ylim(-.6,len(y)-.4);ax.invert_yaxis()
    ax.set_xlabel(xlabel);ax.set_title(title);ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis='y',length=0,pad=6);ax.spines['left'].set_visible(False)
    ax.margins(x=.12)
def figure1():
    f=base('FIG. 1','Peak-level decisions on a common physical spectrum',
           'Each specimen enters with a measured IR spectrum and mask. The output is one nonnegative, 625-point Raman prediction.')
    ax=f.add_axes([.055,.585,.91,.245]);ax.axis('off')
    ax.text(0,.97,'a   Prediction path',fontsize=11,weight='bold',va='top')
    nodes=[(.0,.19,'Observed IR','Local differences\nNoise and coverage'),
           (.229,.206,'Physical support','S peaks and donors\nCo-occurrence evidence'),
           (.473,.228,'Neural estimation','Cross-peak attention\nRetention, addition, shift'),
           (.739,.261,'Constrained release','Render and redetect peaks\nSelect under training-side limits')]
    for i,(left,width,title,body) in enumerate(nodes):
        color=TEAL if i==2 else BLUE
        ax.add_patch(FancyBboxPatch((left+.003,.265),width-.006,.48,boxstyle='round,pad=.003,rounding_size=.017',
                     ec=color,lw=1.1,fc='#EBF6F5' if i==2 else LIGHT))
        ax.text(left+width/2,.626,title,ha='center',va='center',weight='bold',color=color,fontsize=10)
        ax.text(left+width/2,.413,body,ha='center',va='center',linespacing=1.45,fontsize=9.2)
        if i:
            x,w,*_=nodes[i-1]
            ax.add_patch(FancyArrowPatch((x+w+.003,.51),(left-.002,.51),arrowstyle='-|>',mutation_scale=13,lw=1,color=SUB))
    ax.text(.5,.057,'Training labels from grouped out-of-fit peak assignments and false-peak counts     •     Inference with a three-seed ensemble',
            ha='center',color=SUB,fontsize=9.2)
    base0=load('core')
    keep=['Delta','S','W','Simple','Rule','R2','Omega','B','B_G']
    sub=base0[(base0.method.isin(keep))&base0.condition.isin(['clean','degraded'])]
    save(sub,'Fig1_scores')
    for i,(cond,title,limit) in enumerate([('clean','b   Clean input',1.171),('degraded','c   Four degradations',.960)]):
        ax=f.add_axes([.16+i*.469,.15,.316,.325])
        z=sub[sub.condition==cond].set_index('method').loc[keep]
        for k,r in enumerate(z.itertuples()):
            ok=r.macro_fp<=limit and (cond=='clean' or r.fp<=550)
            c=TEAL if k==0 else BLUE
            ax.plot([0,r.f1],[k,k],lw=2,c=PAL,zorder=2)
            ax.scatter([r.f1],[k],s=46,c=c if ok else 'white',edgecolors=c,lw=1.5,zorder=4)
            ax.text(r.f1+.009,k,f'{r.f1:.3f}',color=c,va='center',ha='left',fontsize=8.7)
        ax.set_yticks(range(len(z)),[label(x) for x in keep]);ax.set_ylim(len(z)-.4,-.6)
        ax.get_yticklabels()[0].set_color(TEAL);ax.get_yticklabels()[0].set_weight('bold')
        ax.set_xlim(0,max(.29,sub.f1.max()+.055));ax.grid(axis='x');ax.set_xlabel('Species-macro peak F1')
        ax.set_title(title);ax.tick_params(axis='y',length=0,pad=5)
    footer(f,'Filled points meet the condition-specific false-peak limits. Hollow points exceed at least one limit. The same-pool rule uses the new candidates.')
    export(f,'Fig1_method')

def figure2():
    f=base('FIG. 2','Paired effects and the cost of false detections',
           'The difference is Δ minus each comparator. Lines show 95% species bootstrap intervals. Grey dots omit one fold at a time.')
    ref=['S','W','R2','Simple','Rule','Omega','NoShift']
    pieces=[]
    for k,(scope,heading) in enumerate([('clean','a   Clean input'),('degraded','b   Four degradations'),
                                       ('four_category','c   Four stress categories')]):
        stress=k==2
        z=load('stress_paired' if stress else 'core_paired')
        one=z[(z['unit' if stress else 'condition']==scope)&(z.metric=='f1')].set_index('comparator').loc[ref].reset_index()
        one['label']=[label(x) for x in one.comparator]
        pieces.append(one.assign(panel=scope))
        ax=f.add_axes([.155+.466*(k%2),.558-.416*(k//2),.322,.223])
        forest(ax,one,heading,dots=[f'omit_fold{i}' for i in range(4)])
    save(pd.concat(pieces,ignore_index=True),'Fig2_contrasts')
    a=load('stress')
    z=a[(a.unit=='four_category')&a.model.isin(['Delta',*ref])].set_index('model').loc[['Delta',*ref]]
    save(z.reset_index(),'Fig2_stress_cost')
    ax=f.add_axes([.621,.142,.322,.223])
    for i,r in enumerate(z.itertuples()):
        c=TEAL if i==0 else BLUE
        ax.plot([0,r.fp],[i,i],c=PAL,lw=3)
        ax.scatter([r.fp],[i],c=c,s=29,zorder=3)
        ax.text(r.fp+55,i,f'{r.fp:,.0f}',ha='left',va='center',fontsize=8.3,color=c,
                bbox=dict(facecolor='white',edgecolor='none',pad=.4))
    ax.axvline(1764,ls='--',color=ORANGE,lw=1.)
    ax.set_title('d   Stress false peaks');ax.set_xlabel('False peaks in 1,760 views')
    ax.set_ylim(len(z)-.4,-.6);ax.set_yticks(range(len(z)),[label(x) for x in z.index])
    ax.set_xlim(0,max(1764,z.fp.max())*1.22);ax.grid(axis='x');ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis='y',length=0,pad=5)
    footer(f,'Each held-out fold contains 22 species. The stress mean gives equal weight to four categories. The dashed line marks 1,764 false peaks.')
    export(f,'Fig2_paired')

def traces(ax,rows,titles,colors):
    for idx,(name,color) in enumerate(zip(titles,colors)):
        vals=rows[name].to_numpy()
        offset=(len(titles)-idx-1)*1.18
        ax.plot(AX,vals+offset,color=color,lw=1.08)
    ax.set_xlim(180,1428);ax.set_xticks([200,400,600,800,1000,1200,1400])
    ax.set_yticks(np.arange(len(titles))[::-1]*1.18+.25,titles)
    for t,c in zip(ax.get_yticklabels(),colors):t.set_color(c)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.set_xlabel('Raman shift (cm⁻¹)');ax.spines['left'].set_visible(False)
    ax.set_ylim(-.1,max(3.48,2.45+np.nanmax(rows[titles[0]])))

def figure3():
    f=base('FIG. 3','Reference identities and the effect of a bounded shift',
           'A safe gain preserves all S matches and adds a match without increasing false peaks. Panels a and b cover 640 degraded views.')
    shift=load('shift')
    r=shift[(shift.arm=='reg')&(shift.fold=='all')].iloc[0]
    ax=f.add_axes([.15,.555,.14,.218])
    v=load('candidate_funnel')
    p=v[v.condition=='degraded'].iloc[0]
    names=['Any template','First template','Refined first','Final release']
    y=[int(p[k]) for k in ['any_safe','first_template','reg_template','released_safe']]
    save(pd.DataFrame(dict(stage=names,safe_views=y)),'Fig3_candidate_screen')
    ax.set_title('a   Safe gains')
    ax.barh(range(len(y)),y,color=[BLUE,BLUE,TEAL,TEAL],height=.56)
    ax.set_yticks(range(len(y)),names);ax.invert_yaxis();ax.set_xlim(0,max(160,max(y)*1.30))
    ax.xaxis.set_major_locator(MaxNLocator(3,integer=True))
    ax.tick_params(axis='y',length=0);ax.grid(axis='x')
    for i,n in enumerate(y):ax.text(n+max(3,max(y)*.03),i,str(n),va='center',fontsize=9)
    ax.set_xlabel('Views with a safe gain')
    ax=f.add_axes([.419,.555,.166,.218])
    labels=['Parameter','Spectrum','Detections','Match graph','Identities','F1']
    vals=[int(r['changed_'+x]) for x in ('parameter','spectrum','detected','graph','identity','f1')]
    save(pd.DataFrame(dict(stage=labels,n_changed=vals)),'Fig3_shift_changes')
    ax.set_title('b   Fixed proposal')
    ax.barh(range(len(vals)),vals,color=[BLUE,BLUE,BLUE,TEAL,TEAL,TEAL],height=.6)
    ax.set_yticks(range(len(vals)),labels);ax.invert_yaxis();ax.set_xlim(0,765)
    ax.xaxis.set_major_locator(MaxNLocator(3,integer=True))
    ax.tick_params(axis='y',length=0);ax.grid(axis='x')
    for i,n in enumerate(vals):ax.text(n+10,i,str(n),va='center',fontsize=9)
    ax.set_xlabel('Views changed by shift')
    ax=f.add_axes([.705,.555,.25,.218])
    q=load('core')
    h=q[(q.method=='Delta')&(q.condition!='degraded')].set_index('condition').loc[['clean','mask10','mask25','snr20','snr10']]
    save(h.reset_index(),'Fig3_recovery')
    y=np.arange(len(h));w=.34
    ax.barh(y-w/2,h.gain,height=w,color=TEAL,label='Gained');ax.barh(y+w/2,-h.loss,height=w,color=ORANGE,label='Lost')
    ax.set_yticks(y,['Clean','Mask10','Mask25','SNR20','SNR10']);ax.invert_yaxis();ax.grid(axis='x')
    ax.axvline(0,c=INK,lw=.9);ax.set_xlabel('Changed matches relative to S')
    ax.set_title('c   Release');ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    if max(h.gain.max(),h.loss.max())<1:ax.set_xlim(-1,1)
    ax.legend(frameon=False,ncol=2,bbox_to_anchor=(1.03,1.24),loc='upper right',fontsize=8.5,handlelength=1,columnspacing=1)
    ev=load('g3_views',Q)
    sub=ev[ev.c>0].sort_values(['species','specimen_id','c'])
    frames=[]
    for i,(target,heading) in enumerate([('n_gained','d   Gained match'),('n_lost','e   Lost match')]):
        ax=f.add_axes([.122+.466*i,.145,.351,.247])
        found=sub[sub[target]>0]
        if found.empty:
            heading=('d' if not i else 'e')+'   Illustration without this event'
            found=sub[(sub.detected_edit==1)|(sub.edited==1)]
            if found.empty:found=sub
        x=found.iloc[0]
        info=npz(R/'inputs2026.npz','y ym')
        pred=npz(P/'core'/f'f{x.fold}.npz','y')['y'][x.row]
        anchor=npz(O/'predictions/core'/f'f{x.fold}.npz','S')['S'][x.row]
        mask=info['ym'][x.i].astype(bool)
        frame=pd.DataFrame(dict(cm=AX,reference=info['y'][x.i],S=anchor,Delta=pred))
        frame.loc[~mask,['reference','S','Delta']]=np.nan
        frames.append(frame.assign(view=target,fold=x.fold,row=x.row,species=x.species,specimen=x.specimen_id,condition=x.condition))
        traces(ax,frame,['reference','S','Delta'],[INK,BLUE,TEAL])
        ax.set_title(heading,pad=22)
        ax.text(0,1.037,f'{x.species}  ·  {x.specimen_id}  ·  {x.condition}',transform=ax.transAxes,fontsize=8.7,color=SUB)
        h=load('g3_reference_views',Q)
        case=h[(h.fold==x.fold)&(h.row==x.row)]
        for p in case.itertuples():
            if p.any_new or p.lost:ax.axvspan(p.nu-8,p.nu+8,color=TEAL if p.any_new else ORANGE,alpha=.18,lw=0,zorder=0)
    save(pd.concat(frames,ignore_index=True),'Fig3_examples')
    footer(f,'Examples use the first eligible species, specimen and degradation in sorted order. Traces are offset vertically. The matching tolerance is ±8 cm⁻¹.')
    export(f,'Fig3_recovery')


def figure4():
    f=base('FIG. 4','Retrospective transfer across excitation wavelengths',
           'Each specimen uses a single prediction at every wavelength. The 305-species sensitivity cohort includes all 303 primary species.')
    x=load('external_paired')
    pairs=load('paired_wave_pairs',Q);pairs=pairs[pairs.cohort==303]
    ax=f.add_axes([.167,.558,.302,.224])
    keep=['S','W','R2','Simple','Rule','Omega','NoShift']
    a=x[(x.cohort==303)&(x.wave==0)&(x.metric=='f1')].set_index('comparator').loc[keep].reset_index()
    a['label']=[label(x) for x in a.comparator]
    save(a,'Fig4_transfer_contrasts')
    forest(ax,a,'a   Primary cohort')
    ax=f.add_axes([.625,.558,.314,.224]);ax.set_title('b   Measured peak differences')
    u=load('paired_wave')
    u=u[(u.cohort==303)&u.metric.isin(['abs_shift_cm','share_mae'])]
    save(u,'Fig4_pairs')
    ax.axis('off')
    for j,(w,color) in enumerate([(780,BLUE),(785,TEAL)]):
        z=u[u.wave==w].set_index('metric')
        ax.text(.02+j*.52,.91,f'532 and {w} nm',color=color,weight='bold',fontsize=10.8,transform=ax.transAxes)
        for k,(metric,unit) in enumerate([('abs_shift_cm','cm⁻¹'),('share_mae','peak share')]):
            p=z.loc[metric]
            ax.text(.02+j*.52,.695-.41*k,f'{p.estimate:.3f}  {unit}',weight='bold',color=INK,fontsize=11.3,transform=ax.transAxes)
            ax.text(.02+j*.52,.535-.41*k,f'[{p.lo95:.3f}, {p.hi95:.3f}]\n{int(p.n_valid_pairs)} of {int(p.n_pairs)} specimens',
                    color=SUB,ha='left',va='center',linespacing=1.4,fontsize=8.8,transform=ax.transAxes)
    a=npz(R/'external_truth.npz','ids wave mask raman')
    u=npz(O.parent/'spectroflow_final/upstream/t0123_q4.npz','ids i')
    pred=npz(P/'external/f4.npz','i y')
    np.testing.assert_array_equal(u['i'],pred['i'])
    frames=[]
    for j,w in enumerate([780,785]):
        ax=f.add_axes([.124+.465*j,.157,.35,.238])
        data=pairs[(pairs.wave==w)&pairs.abs_shift_cm.notna()&(pairs.n_common>0)&(pairs.support_bins>0)].copy()
        data['dist']=abs(data.abs_shift_cm-data.abs_shift_cm.median())
        row=data.sort_values(['dist','specimen_id']).iloc[0]
        sid=row.specimen_id
        def index(wave):return int(np.flatnonzero((a['ids']==sid)&(a['wave']==wave)).item())
        k0=index(532);k1=index(w)
        mask=a['mask'][k0].astype(bool)&a['mask'][k1].astype(bool)
        assert int(mask.sum())==row.support_bins
        pr=pred['y'][np.flatnonzero(u['ids']==sid).item()]
        frame=pd.DataFrame({'cm':AX,'532 nm':a['raman'][k0],f'{w} nm':a['raman'][k1],'Delta':pr})
        frame.loc[~mask,['532 nm',f'{w} nm','Delta']]=np.nan
        traces(ax,frame,['532 nm',f'{w} nm','Delta'],[INK,BLUE,TEAL])
        frames.append(frame.rename(columns={f'{w} nm':'other'}).assign(other_nm=w,species=row.species,specimen=sid,
                      abs_shift_cm=row.abs_shift_cm,median_distance=row.dist))
        ax.set_title(('c' if j==0 else 'd')+f'   Same specimen at 532 and {w} nm',pad=22)
        ax.text(0,1.037,f'{row.species}  ·  {sid}  ·  {int(row.n_common)} measured peak pairs',transform=ax.transAxes,
                fontsize=8.7,color=SUB)
    save(pd.concat(frames,ignore_index=True),'Fig4_examples')
    footer(f,'Intervals use species resampling. Examples are nearest the median mean absolute shift for each pair of wavelengths. Traces share support and are offset.')
    export(f,'Fig4_transfer')

def figures():
    assert (D/'locks/SEALED.json').is_file() and (Q/'eval_replay.json').is_file()
    F.mkdir(parents=True,exist_ok=True)
    for draw in (figure1,figure2,figure3,figure4):draw()

if __name__=='__main__':figures()

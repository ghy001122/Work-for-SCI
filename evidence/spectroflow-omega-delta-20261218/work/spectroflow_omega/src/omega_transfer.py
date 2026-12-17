"""G4 paired excitation and G2 raw transition figures, after independent scoring.

Spectrum selection is fixed before target access. Within the 303-species
cohort and excitation pair, use the specimen nearest the median absolute
share change among specimens with at least two matched positive-height
peaks. Resolve exact ties by identifier. Never select on model performance.
"""
from omega_validation import T,SCORES,F,P,R,RAMAN,STATES,MAIN,OMEGA,paths,read,save,sealed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, colors
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator

TEAL='#087F83';ORANGE='#C45B27';NAVY='#233B56';SLATE='#546A7C';LINE='#D4E0E4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelsize':9.5,
    'axes.titlesize':10,'axes.labelcolor':NAVY,'axes.edgecolor':LINE,'text.color':NAVY,
    'xtick.color':NAVY,'ytick.color':NAVY,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,
    'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})

def export(fig,stem,caption):
    for ext in ('pdf','svg','png'):
        fig.savefig(F/(stem+'.'+ext),dpi=360,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    (F/(stem+'_caption.md')).write_text(caption+'\n',encoding='utf8')

def matrix():
    d=pd.read_csv(T/'stress_transitions.csv',keep_default_na=False)
    d=d[d.unit==MAIN]
    fig,axs=plt.subplots(1,2,figsize=(7.55,3.10))
    cmap=colors.LinearSegmentedColormap.from_list('fraction',['#F0F6F7','#B8E2DF',TEAL,NAVY])
    names=['Empty','False only','Hit']
    for i,(ax,k) in enumerate(zip(axs,['S','R2'])):
        q=d[d.comparator==k]
        extract=lambda x:q.pivot(index='before',columns='after',values=x).loc[STATES,STATES].to_numpy()
        v=extract('conditional').astype(float);raw=extract('count').astype(int)
        ax.imshow(v,vmin=0,vmax=1,cmap=cmap,aspect='auto')
        for j in range(3):
            for h in range(3):
                s='—' if np.isnan(v[j,h]) else f'{v[j,h]:.1%}'
                col='white' if v[j,h]>.59 else NAVY
                ax.text(h,j-.12,str(raw[j,h]),weight='bold',size=10,color=col,ha='center',va='center')
                ax.text(h,j+.17,s,size=9,color=col,ha='center',va='center')
        for g in [.5,1.5]:
            ax.axvline(g,c='white',lw=1.6);ax.axhline(g,c='white',lw=1.6)
        ax.set_xticks(range(3),names);ax.set_yticks(range(3),names)
        ax.set_xlabel('Released state (Ω)')
        ax.set_title('AB'[i]+'   '+k+' → Ω',loc='left',weight='bold',pad=8)
        ax.tick_params(length=0,pad=5)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.subplots_adjust(wspace=.43,left=.12,right=.98,top=.86,bottom=.19)
    save(d,'FigS2_transitions',F)
    export(fig,'FigS2_transitions',
        '**Figure S2. Changes in detection state on the seven held-out stress conditions.** '
        'Rows give the initial state under the smooth spectrum S (A) or the R2 expert (B). '
        'Columns give the state under Ω. Cells show raw view counts and the percentage of '
        'the corresponding row among 1,760 views. Empty denotes no detected peak, false only '
        'denotes one or more detections with no reference match, and hit denotes at least one '
        'match. Each noisy condition contributes three realizations. These are view counts. '
        'The primary stress summary weights the four categories equally.')

def get_examples(pairs):
    d=read(P/'external/f4.npz','i y')
    ids=read(paths('t0123_q4')['upstream'],'ids')['ids'][d['i']]
    a=read(R/'external_truth.npz','ids wave mask raman')
    ri={(sid,int(w)):j for j,(sid,w) in enumerate(zip(a['ids'],a['wave']))}
    out=[]
    for wave in (780,785):
        q=pairs[(pairs.wave==wave)&(pairs.share_reason=='ok')].copy()
        if q.empty:continue
        q['abs_to_median']=(q.share_mae-q.share_mae.median()).abs()
        r=q.sort_values(['abs_to_median','specimen_id']).iloc[0]
        i,j=[ri[r.specimen_id,w] for w in (532,wave)]
        valid=a['mask'][i].astype(bool)&a['mask'][j].astype(bool)
        y=d['y'][np.flatnonzero(ids==r.specimen_id).item()]
        out.append(pd.DataFrame(dict(specimen_id=r.specimen_id,species=r.species,other=wave,
            nu=RAMAN,valid=valid.astype(int),ref532=np.where(valid,a['raman'][i],np.nan),
            ref_other=np.where(valid,a['raman'][j],np.nan),omega=np.where(valid,y,np.nan),
            share_mae=r.share_mae,group_median=q.share_mae.median(),n_valid_pairs=len(q))))
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=['other'])

def fig4():
    pairs=pd.read_csv(SCORES/'paired_wave_pairs.csv',dtype={'specimen_id':str},float_precision='round_trip')
    pairs=pairs[pairs.cohort==303]
    peaks=pd.read_csv(SCORES/'paired_wave_peaks.csv',float_precision='round_trip')
    peaks=peaks[peaks.cohort==303]
    traces=get_examples(pairs)
    curves=[];freqs=[]
    for w in (780,785):
        matched=peaks[peaks.wave==w]
        for k in range(-8,10,2):
            count=int((matched.shift_cm==k).sum())
            freqs.append(dict(wave=w,shift_cm=k,count=count,n_matched=len(matched),
                fraction=count/len(matched) if len(matched) else np.nan))
        q=pairs[(pairs.wave==w)&(pairs.share_reason=='ok')].sort_values('share_mae')
        for j,r in enumerate(q.itertuples()):
            curves.append(dict(wave=w,specimen_id=r.specimen_id,share_mae=r.share_mae,
                cumulative=(j+1)/len(q),n_valid=len(q)))
    freqs=pd.DataFrame(freqs);curves=pd.DataFrame(curves)
    save(freqs,'Fig4_shift',F);save(curves,'Fig4_height',F);save(traces,'Fig4_spectra',F)
    draw(traces,freqs,curves)

def draw(traces,freqs,curves):
    fig,axes=plt.subplots(2,2,figsize=(7.65,5.75),gridspec_kw={'height_ratios':[1.07,1.]})
    fig.subplots_adjust(left=.105,right=.99,bottom=.10,top=.92,hspace=.66,wspace=.34)
    for i,(w,ax) in enumerate(zip((780,785),axes[0])):
        a=traces[traces.other==w]
        if len(a):
            ax.set_title('AB'[i]+f'   {a.species.iat[0]}  ·  {a.specimen_id.iat[0]}',loc='left',pad=7,weight='bold')
            for k,col,level in [('ref532',NAVY,2.4),('ref_other',ORANGE,1.2),('omega',TEAL,0.)]:
                ax.plot(a.nu,a[k]+level,c=col,lw=1)
            ax.set_yticks([2.8,1.6,.4],['532 nm',str(w)+' nm','Ω'])
            for tick,col in zip(ax.get_yticklabels(),[NAVY,ORANGE,TEAL]):tick.set_color(col)
            ax.set_xlim(180,1428);ax.set_xticks([200,500,800,1100,1400])
            ax.set_xlabel('Raman shift (cm⁻¹)')
            ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        else:ax.text(.5,.5,'No eligible pair',ha='center',transform=ax.transAxes)
    c,d=axes[1]
    for i,(w,col) in enumerate([(780,ORANGE),(785,TEAL)]):
        a=freqs[freqs.wave==w]
        c.bar(a.shift_cm+(2*i-1)*.41,a.fraction,width=.8,color=col,label=f'{w} nm')
        if len(curves):
            b=curves[curves.wave==w]
            d.step(np.r_[0,b.share_mae],np.r_[0,b.cumulative],where='post',lw=1.8,
                color=col,ls='-' if i==0 else '--',label=f'{w} nm  (n = {len(b)})')
    c.set_title('C   Matched peak positions',weight='bold',loc='left',pad=8)
    c.set_xticks([-8,-4,0,4,8]);c.set_xlabel('Peak displacement relative to 532 nm (cm⁻¹)',fontsize=9)
    c.set_ylabel('Matched peaks');c.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    c.legend(loc='upper right',frameon=False,fontsize=9,handlelength=1)
    d.set_title('D   Relative peak heights',weight='bold',loc='left',pad=8)
    d.set_xlabel('Mean absolute change in peak share')
    d.set_ylabel('Cumulative fraction')
    d.set_ylim(0,1.045);d.set_xlim(left=0);d.xaxis.set_major_locator(MaxNLocator(5))
    d.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    if len(curves):d.legend(loc='lower right',frameon=False,fontsize=9)
    for ax in [c,d]:
        ax.grid(axis='y',color=LINE,lw=.6);ax.set_axisbelow(True)
    export(fig,'Fig4_transfer',
      '**Figure 4. Excitation-dependent agreement on the same mineral specimen.** '
      'A and B show measurements at 532 and 780 or 785 nm and the single IR-derived prediction '
      'shared by both wavelengths. Traces retain their relative intensity scales and are '
      'offset vertically. Each example is nearest the median specimen-level peak-share change '
      'within its wavelength pair, with ties resolved by specimen identifier. All traces are '
      'restricted to common support. C shows signed position differences for one-to-one '
      'matches within ±8 cm⁻¹. Unmatched peaks are excluded from this conditional distribution. '
      'D shows empirical distributions across specimens with at least two matched, '
      'positive-height peaks. Each height is divided by the sum over matched peaks at the '
      'same excitation before computing absolute differences and averaging within a specimen. '
      'Panels C and D describe the paired measurements in the primary retrospective cohort. '
      'Neither distribution is used to correct the prediction.')

if __name__=='__main__':
    sealed();matrix();fig4()

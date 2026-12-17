"""English vector G5 figure. Fixed plotting order and colors, no model selection."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

R=Path(__file__).resolve().parents[1]
T=R/'tables';F=R/'figures'
TEAL='#087F83';ORANGE='#C45B27';NAVY='#233B56'
SERIES=[
    ('random','Random','#78868E','--','o'),
    ('distance','Retrieval risk','#8065A1',':','s'),
    ('few','Few peaks',ORANGE,'-.','^'),
    ('current','Current risk','#668344',':','D'),
    ('fixed','Historical order',NAVY,'--','v'),
    ('triage','VOI-Triage',TEAL,'-','o')]
MODES=('global','within_fold')
STATES=('empty','false_only','hit')
NAMES=('Empty','False only','Hit')


def read(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def draw(source,events,dest):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':NAVY,
        'axes.edgecolor':'#CCD5DB','xtick.color':NAVY,'ytick.color':NAVY,'text.color':NAVY,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3,'ytick.major.size':3})
    fig,aa=plt.subplots(2,3,figsize=(11.8,6.65),gridspec_kw={'width_ratios':[1,1,.96]})
    fig.subplots_adjust(left=.076,right=.98,top=.81,bottom=.108,wspace=.42,hspace=.57)
    cmap=LinearSegmentedColormap.from_list('votes',['#F5F8FA','#CEE7E5','#68B2B1',TEAL])
    events=[r for r in events if r['method']=='triage' and r['condition']=='four' and int(r['budget_pct'])==25]
    source=[r for r in source if r['method']!='none' and r['condition']=='four']
    vmax=max(float(r['selected']) for r in events)
    limits=[]
    for metric in ('f1','total_fp'):
        vals=[float(r[k]) for r in source for k in ((metric,metric+'_lo',metric+'_hi') if r['method']=='triage' else (metric,))]
        margin=.08*max(.0001,np.ptp(vals))
        limits.append((min(vals)-margin,max(vals)+margin))
    for row,mode in enumerate(MODES):
        for col,metric in enumerate(('f1','total_fp')):
            ax=aa[row,col]
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#E0E8ED',lw=.65)
            for method,label,color,style,marker in SERIES:
                a=sorted([r for r in source if r['mode']==mode and r['method']==method],key=lambda r:int(r['budget_pct']))
                assert len(a)==3
                x=np.array([int(r['budget_pct']) for r in a])
                y=np.array([float(r[metric]) for r in a])
                line=method=='triage'
                if line:
                    lo,hi=(np.array([float(r[metric+'_'+k]) for r in a]) for k in ('lo','hi'))
                    ax.vlines(x,lo,hi,color=TEAL,lw=1.12,zorder=4)
                    for end in [lo,hi]:ax.hlines(end,x-.9,x+.9,color=TEAL,lw=1.12,zorder=4)
                ax.plot(x,y,linestyle=style,color=color,marker=marker,mfc=color if line else 'white',
                        ms=5.3 if line else 4.15,lw=2.05 if line else 1.16,mew=1,zorder=6 if line else 2)
            ax.set_xlim(6,54)
            ax.set_ylim(*limits[col])
            ax.set_xticks([10,25,50],['10%','25%','50%'])
            ax.set_ylabel('Macro peak F1' if col==0 else 'Total false peaks',labelpad=4)
            if row==1:ax.set_xlabel('Fraction restored')
        ax=aa[row,2]
        records=[r for r in events if r['mode']==mode]
        assert len(records)==9
        counts=np.zeros((3,3))
        for r in records:
            counts[STATES.index(r['from_state']),STATES.index(r['to_state_if_restored'])]=float(r['selected'])
        assert np.isclose(counts.sum(),160)
        ax.set_xlim(-.5,2.5)
        ax.set_ylim(2.5,-.5)
        for (j,k),num in np.ndenumerate(counts):
            ax.add_patch(Rectangle((k-.5,j-.5),1.,1.,fc=cmap(num/vmax),ec='white',lw=1.1))
            ax.text(k,j,f'{num:.0f}' if float(num).is_integer() else f'{num:.1f}',ha='center',va='center',
                    color='white' if num>.72*vmax else NAVY,fontsize=11,fontweight='bold')
        ax.set_xticks(range(3),NAMES)
        ax.set_yticks(range(3),NAMES)
        ax.set_xticks([.5,1.5],minor=True);ax.set_yticks([.5,1.5],minor=True)
        ax.tick_params(which='both',length=0,pad=4)
        ax.grid(which='minor',color='white',lw=2)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_ylabel('Before',labelpad=2)
        if row==1:ax.set_xlabel('After full restoration')
        ax.tick_params(axis='both',labelsize=8.1)
        for col,subtitle in enumerate(('Peak detection','False-peak cost','Selected transitions at 25%')):
            ax=aa[row,col]
            letter='ABCDEF'[3*row+col]
            label='Global' if row==0 else 'Within fold'
            title=(label+'  ·  '+subtitle) if col!=2 else subtitle
            ax.text(-.025,1.065,letter,transform=ax.transAxes,ha='right',va='bottom',fontsize=11,fontweight='bold',color=TEAL)
            ax.text(.025,1.065,title,transform=ax.transAxes,ha='left',va='bottom',fontsize=9.6,fontweight='bold')
    handles=[Line2D([0],[0],color=c,linestyle=ls,marker=mk,mfc=c if m=='triage' else 'white',
                ms=5,lw=1.8 if m=='triage' else 1.2,label=label) for m,label,c,ls,mk in SERIES[::-1]]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.518,.975),ncol=6,frameon=False,
               handlelength=2.1,columnspacing=1.86,handletextpad=.6,fontsize=9.4)
    dest.parent.mkdir(exist_ok=True,parents=True)
    for ext in ['svg','pdf','png']:
        fig.savefig(dest.with_suffix('.'+ext),dpi=335 if ext=='png' else 150,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)


def plot():
    source=read(T/'voi.csv');events=read(T/'events.csv')
    draw(source,events,F/'Fig5_voi')
    caption=(
      '**Figure 5. Simulated allocation of complete infrared reacquisition.** '
      '(A, B) In each degradation, one queue of 160 specimens received 16, 40 or 80 restorations. '
      '(D, E) Four separate fold queues of 40 specimens each received 4, 10 or 20 restorations. '
      'Lines show whole-cohort performance after replacement, including unchanged predictions for all unselected specimens. '
      'F1 averages species and conditions equally. False positives sum all 640 degraded views. '
      'Teal error bars show descriptive 95% percentile intervals from 10,000 within-fold species resamples with budget allocation and ranking repeated in each draw. '
      'Uniform sampling and ties use exact finite-population expectations. The historical order requires a second, archived predictor. '
      '(C, F) Counts for the 160 views selected by VOI-Triage at 25% across four conditions. Rows describe the initial prediction, and columns describe the paired prediction after simulated full restoration. '
      'Empty denotes no detected peak on supported segments. False only denotes at least one detected peak without a match. Hit denotes at least one matched peak. '
      'One action spans 1,814 nominal grid positions. No new laboratory measurement was acquired.\\n')
    (F/'Fig5_voi.md').write_text(caption.replace('\\n','\n'),encoding='utf8')
    rows=[]
    for row in source:
        if row['condition']=='four' and row['method']!='none':
            rows.append({k:row[k] for k in ('mode','method','budget_pct','f1','f1_lo','f1_hi','total_fp','total_fp_lo','total_fp_hi')})
    from omega_voi import write
    write(F/'Fig5_voi_curves.csv',rows)
    write(F/'Fig5_voi_matrix.csv',[r for r in events if r['condition']=='four' and r['method']=='triage' and int(r['budget_pct'])==25])


if __name__=='__main__':plot()

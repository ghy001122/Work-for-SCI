"""Rebuild the paired G1/G2 forest and fold sensitivity figure from exported intervals."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

R=Path(__file__).resolve().parents[1];T=R/'tables';F=R/'figures'
PALETTE=('#087F83','#C45B27','#233B56')
CTRL=('S','W','R2','Repair','Simple')
SETS=('clean','degraded','four_category')
LABELS=('Clean','Four degradations','Seven stress cells')


def source():
    data=[]
    for cond in SETS:
        src='stress_paired.csv' if cond==SETS[-1] else 'core_paired.csv'
        with (T/src).open(encoding='utf8',newline='') as file:
            rows=[r for r in csv.DictReader(file) if r.get('unit',r.get('condition'))==cond]
        for k in CTRL:
            for metric in ('f1','mfp'):
                key='macro_fp' if metric=='mfp' and cond!=SETS[-1] else metric
                a,=[r for r in rows if r['metric']==key and r['comparator']==k]
                data.append(dict(source='tables/'+src,condition=cond,comparator=k,metric=metric,
                         **{col:float(a[col]) for col in ['delta','lo95','hi95',*('fold'+str(i) for i in range(4)),*('omit_fold'+str(i) for i in range(4))]}))
    return data


def label(x):
    if abs(x)<.005:return '0'
    return ('+' if x>0 else '−')+f'{abs(x):.2f}'


def draw(data,dest):
    teal,orange,navy=PALETTE
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':navy,
        'axes.edgecolor':'#CDD9E0','xtick.color':navy,'ytick.color':navy,'text.color':navy,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3,'ytick.major.size':3,
        'axes.unicode_minus':True})
    fig,axes=plt.subplots(3,3,figsize=(11.5,7.55),gridspec_kw={'width_ratios':[1.08,1.08,1.12]})
    fig.subplots_adjust(top=.805,left=.102,right=.982,bottom=.084,wspace=.17,hspace=.44)
    for i,title in enumerate(['a    Macro F1 difference','b    False peaks per spectrum','c    Macro F1 by held-out fold']):
        ax=axes[0,i]
        x=ax.get_position().x0
        fig.text(x,.948,title,color=navy,fontsize=11.65,weight='bold')
        fig.text(x,.91,['Percentage points, higher is better','Macro difference, lower is better','Percentage points, 22 species per fold'][i],
                 fontsize=9.25,color='#516978')
    cmap=LinearSegmentedColormap.from_list('effect',[orange,'#F6F8FA',teal])
    heatmax=max([.05]+[abs(r['fold'+str(f)])*100 for r in data if r['metric']=='f1' for f in range(4)])
    y=np.arange(5)[::-1]
    for col,metric in enumerate(('f1','mfp')):
        scale=100 if col==0 else 1.
        a=[d for d in data if d['metric']==metric]
        lo=min([0.]+[r['lo95']*scale for r in a])
        hi=max([0.]+[r['hi95']*scale for r in a])
        margin=max(.12*(hi-lo),.1 if col==0 else .005)
        for i,cond in enumerate(SETS):
            ax=axes[i,col]
            rows=[d for d in a if d['condition']==cond]
            assert tuple(r['comparator'] for r in rows)==CTRL
            if col==0:
                ax.text(-.25,1.09,LABELS[i],transform=ax.transAxes,weight='bold',fontsize=10.6,color=navy)
            ax.set_xlim(lo-margin,hi+margin);ax.set_ylim(-.56,4.56)
            ax.set_yticks(y,CTRL if col==0 else ['']*5,fontsize=9.5)
            ax.tick_params(axis='y',length=0,pad=8)
            ax.spines['left'].set_visible(False)
            ax.grid(axis='x',lw=.65,color='#DDE6EA')
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:('0' if abs(x)<1.e-8 else f'{x:.3g}').replace('-','−')))
            ax.tick_params(axis='x',labelsize=8.6)
            ax.axvline(0,lw=1.15,color='#879BA9',zorder=1)
            for j,r in enumerate(rows):
                mid,l,h=[r[k]*scale for k in ('delta','lo95','hi95')]
                c=teal if col==0 else orange
                ax.hlines(y[j],l,h,lw=1.4,color=c,zorder=2)
                ax.vlines([l,h],y[j]-.125,y[j]+.125,lw=1,color=c)
                ax.plot([mid],[y[j]],'o' if col==0 else 's',ms=5.5 if col==0 else 4.85,mfc=c,mec='white',mew=.6,zorder=4)
                if col!=0:continue
                heat=axes[i,2]
                for f in range(4):
                    amount=100*r['fold'+str(f)]
                    frac=amount/heatmax
                    heat.add_patch(Rectangle((f-.5,y[j]-.5),1.,1.,fc=cmap(.5+.5*frac),ec='white',lw=1.35))
                    heat.text(f,y[j],label(amount),ha='center',va='center',fontsize=8.7,
                            color='white' if abs(frac)>.69 else navy,weight='bold' if abs(frac)>.69 else 'normal')
            if col==0:
                heat.set_xlim(-.5,3.5);heat.set_ylim(-.56,4.56)
                heat.set_xticks(range(4),[f'Fold {k}' for k in range(4)],fontsize=8.8)
                heat.set_yticks([])
                heat.tick_params(axis='x',length=0,pad=6)
                for s in heat.spines.values():s.set_visible(False)
    fig.text(.025,.018,'All differences are Ω minus the indicated comparator. Bars show paired 95% intervals. Shading shows the sign and size of each fold estimate.',
             color='#516978',fontsize=8.95)
    for fmt in ('pdf','png','svg'):
        fig.savefig(dest.with_suffix('.'+fmt),dpi=330,facecolor='white')
    plt.close(fig)


def plot():
    d=source();F.mkdir(exist_ok=True,parents=True)
    dest=F/'Fig2_paired'
    with dest.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(d[0]));w.writeheader();w.writerows(d)
    draw(d,dest)
    dest.with_suffix('.md').write_text(
        '**Figure 2. Paired changes in peak recovery and false detections.** '
        '(a) Differences in species-macro peak F1 in percentage points and (b) differences in species-macro false peaks per spectrum compare the same locked Ω release with each control. '
        'The controls use the same restricted upstream libraries. Simple shares the neural proposals and uses a linear utility. '
        'Points show estimates across 88 species. Bars give percentile intervals from 10,000 paired resamples of species within folds, conditional on the fitted predictors. '
        'All views for a sampled species remain together. The four degradation conditions have equal weight. Stress results weight four categories equally, preserving the seven cells and the repeated noise realizations. '
        '(c) Fold-specific F1 differences use the same contrasts and weights. Teal denotes a gain and orange a loss. '
        'Exact zeros may correspond to identical decisions. Values in this panel are rounded to two decimal places. '
        'The paired source tables also contain all four leave-one-fold-out estimates.\\n'.replace('\\n','\n'),encoding='utf8')
    print('Fig2_paired',len(d),'estimates and paired intervals',flush=True)


if __name__=='__main__':plot()

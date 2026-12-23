"""Aggregate public figures. Panels with individual measurements are omitted. Each function consumes only its own exported F*.csv beside this file.
Run python plot.py [1 2 ...] with numpy, pandas and matplotlib. Text remains editable in SVG.
"""
from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'replay-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter,FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,FancyArrowPatch
import matplotlib.colors as colors
import numpy as np
import pandas as pd

def matrix(ax, values, **kwargs):
    """Keep each annotated cell editable as a vector object in SVG."""
    rows, cols = values.shape
    ax.pcolormesh(np.arange(cols + 1) - .5, np.arange(rows + 1) - .5,
                  np.asarray(values), shading='flat', **kwargs)
    ax.set_xlim(-.5, cols - .5)
    ax.set_ylim(rows - .5, -.5)

INK='#172D40';GRAY='#506677';LIGHT='#DAE4E8';PAPER='#F1F6F7';WHITE='#FFFFFF'
TEAL='#00766C';BLUE='#27619F';RED='#B2452B';GOLD='#B47B12';MAUVE='#75548C'
C=dict(V5=TEAL,S=GRAY,L=BLUE,triage=TEAL,random=GRAY,risk=GOLD,few=MAUVE)
LABELS={'V5':'V5','B_G':'B_G','IDPlus':'ID+','Delta':'Δ','CNN1D':'CNN1D','pointwise':'Pointwise',
 'no_birth':'No synthesis','no_warp':'No shift head','NoShift':'Fixed locations','triage':'VOI','risk':'Distance',
 'random':'Random','few':'Few peaks','mask25':'Mask25','mask10':'Mask10','snr20':'SNR20','snr10':'SNR10'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8.5,'axes.titleweight':'bold',
    'font.weight':'normal','text.color':INK,'axes.labelcolor':INK,'xtick.color':GRAY,'ytick.color':GRAY,
    'axes.edgecolor':'#AFC0C7','axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'ytick.major.size':0,'xtick.major.size':0,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'axes.labelsize':7.5,'legend.frameon':False,'svg.fonttype':'none','svg.hashsalt':'SFV5','pdf.fonttype':42,
    'axes.axisbelow':True,'grid.color':LIGHT,'grid.linewidth':.5,'savefig.facecolor':WHITE,'figure.facecolor':WHITE})
def stem(j):return str(j) if str(j).startswith('S') else f'F{j}'
def load(j):
    z=pd.read_csv(HERE/f'{stem(j)}.csv',float_precision='round_trip',encoding='utf-8-sig',low_memory=False)
    return {k:x.dropna(axis=1,how='all').reset_index(drop=True) for k,x in z.groupby('section')}
def name(k):return LABELS.get(k,k)
def panel(ax,letter,title,grid='x'):
    if grid:ax.grid(axis=grid)
    ax.set_title(letter+'   '+title,loc='left',pad=10,color=INK)
    return ax
def mark(ax,x,labels,fs=7):
    a=np.arange(len(labels))
    ax.set_yticks(a,labels,fontsize=fs);ax.set_ylim(len(a)-.45,-.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=x))
    return a
def lineleg(ax,labels,loc='upper center',**kw):
    items=[Line2D([],[],ls='-',marker='o',ms=3,color=C[k],lw=1,label=name(k)) for k in labels]
    ax.legend(handles=items,loc=loc,handlelength=1.5,handletextpad=.5,columnspacing=1,**kw)
def textcol(v):return TEAL if v>0 else RED if v<0 else GRAY
def finish(fig,j):
    fig.canvas.draw()
    for label in fig.findobj(matplotlib.text.Text):
        if not label.get_visible() or not label.get_text():continue
        box=label.get_window_extent()
        if box.width and (box.xmin<-.5 or box.xmax>fig.bbox.xmax+.5 or box.ymin<-.5 or box.ymax>fig.bbox.ymax+.5):
            if label in sum([a.get_xticklabels()+a.get_yticklabels() for a in fig.axes],[]):continue
            print('Inspect margin',j,label.get_text()[:55],tuple(round(x,1) for x in box.bounds))
    for ext in ('svg','png'):
        fig.savefig(DEST/f'{stem(j)}.{ext}',dpi=190,metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
def diagram(ax):
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def box(x,y,w,h,c,title,words):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=c,alpha=.075,edgecolor='none'))
        ax.plot([x,x+w],[y+h,y+h],lw=1.5,c=c)
        ax.text(x+.012,y+h-.033,title,fontsize=7.5,color=c,va='top',fontweight='bold')
        ax.text(x+.012,y+.057,words,color=INK,fontsize=6.85,va='bottom',linespacing=1.4)
    def arrow(x,y,x1,y1):
        ax.add_patch(FancyArrowPatch((x,y),(x1,y1),arrowstyle='-|>',color=GRAY,mutation_scale=7,lw=.85,shrinkA=1,shrinkB=1))
    box(0,.39,.217,.47,BLUE,'LG-RelRouter','Visible IR only\nBlind blocks and lags\nLocal reliability')
    box(.26,.39,.226,.47,TEAL,'DonorField-Conformer','Training donors + IR\n625-site event field\nCenters, area, width')
    box(.53,.39,.206,.47,MAUVE,'WarpDP-Synth','Ordered shifts\nCount and spacing\nFive spectra')
    box(.78,.39,.22,.47,RED,'SpecArbiter-V5','Candidate attention\nOne published trace\nNo gallery input')
    for x in (.217,.486,.736):arrow(x,.63,x+.043,.63)
    ax.text(.0,.205,'66 training species',color=BLUE,weight='bold')
    ax.text(.0,.062,'44 fit → 22 validate, rotated',fontsize=6.9)
    ax.text(.339,.205,'Freeze one recipe',color=TEAL,weight='bold')
    ax.text(.339,.062,'Refit on all 66 species',fontsize=6.9)
    ax.text(.665,.205,'22 held-out species',color=RED,weight='bold')
    ax.text(.665,.062,'40 specimens per fold, 4 folds',fontsize=6.9)
    for x in (.256,.576):arrow(x,.17,x+.053,.17)
def fig1(d):
    g=plt.figure(figsize=(7.35,5.10))
    gs=g.add_gridspec(2,2,left=.12,right=.98,top=.943,bottom=.101,height_ratios=[1.12,2.28],hspace=.25,wspace=.38)
    h=g.add_subplot(gs[0,:]);diagram(h)
    h.text(0,1.005,'a   Spectrum generation and species isolation',fontsize=8.5,weight='bold')
    for j,(track,letter,title) in enumerate([('clean','b','Clean IR'),('degraded','c','Four degradations')]):
        ax=panel(g.add_subplot(gs[1,j]),letter,title)
        x=d['intervals'].query('track == @track').set_index('method').loc[d['core'].method]
        y=mark(ax,4,[name(k) for k in x.index])
        for i,(k,r) in enumerate(x.iterrows()):
            color=C.get(k,GRAY)
            if k=='V5':ax.axhspan(i-.46,i+.46,facecolor=TEAL,alpha=.09)
            ax.plot([r.lo,r.hi],[i,i],color=color,lw=1)
            ax.plot(r.f1,i,'o',ms=4.4 if k in C else 3.1,color=color)
        ax.set_xlabel('Species-macro F1 with 95% interval')
        ax.axvline(x.loc['L','f1'],color=BLUE,ls=(0,(2,3)),lw=.7)
        ax.margins(x=.08)
    return g

def forest(ax,points,labels,xlab,orientation=1):
    y=mark(ax,4,labels)
    ax.axvline(0,color=GRAY,lw=.75,zorder=1)
    extent=0.
    for j,(delta,lo,hi) in enumerate(points):
        color=textcol(delta*orientation)
        ax.plot([lo,hi],[j,j],lw=1.15,c=color,solid_capstyle='round')
        ax.plot(delta,j,'o',c=color,ms=4.3)
        extent=max(extent,abs(lo),abs(hi))
    if extent<1e-6:extent=.001
    ax.set_xlim(-extent*1.09,extent*1.09)
    ax.set_xlabel(xlab)
def fig4(d):
    g=plt.figure(figsize=(7.35,6.5))
    gs=g.add_gridspec(2,2,left=.155,right=.97,bottom=.1,top=.938,hspace=.5,wspace=.61)
    a=panel(g.add_subplot(gs[0,0]),'a','Degraded performance')
    x=d['contrasts'];order=['L','pointwise','no_birth','no_warp','NoShift']
    z=x.query("endpoint == 'degraded'").set_index('baseline').loc[order]
    forest(a,z[['delta','lo','hi']].values,[name(k) for k in order],'ΔF1, V5 minus comparator')
    b=panel(g.add_subplot(gs[0,1]),'b','Gallery decisions')
    z=d['retrieval'].set_index('control').loc[['S',*order[:-1]]]
    y=mark(b,5,[name(k) for k in z.index])
    b.barh(y,-z.lost,.47,color=RED,label='Lost')
    b.barh(y,z.gained,.47,color=TEAL,label='Gained')
    b.axvline(0,c=INK,lw=.6);b.set_xlabel('Queries changing correctness')
    b.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
    b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19))
    c=panel(g.add_subplot(gs[1,0]),'c','External transfer')
    order=['ext303','ext305','nm780','nm785']
    z=x[x.endpoint.isin(order)].set_index('endpoint').loc[order]
    forest(c,z[['delta','lo','hi']].values,['303 species','305 species','780 vs 532','785 vs 532'],'ΔF1 or paired difference in ΔF1')
    c.axhline(1.5,ls=(0,(2,3)),lw=.7,c=GRAY)
    h=panel(g.add_subplot(gs[1,1]),'d','Whole-species coverage')
    z=d['bands'].sort_values(['level','track'])
    labels=[f"{'Split' if k.track.startswith('split') else 'OOF'}  {k.level:.0%}" for k in z.itertuples()]
    y=mark(h,5,labels)
    for j,r in enumerate(z.itertuples()):
        h.plot([r.level,r.coverage],[j,j],c='#8FA9B7',lw=2)
        h.plot(r.level,j,'|',ms=11,c=INK)
        h.plot(r.coverage,j,'o',ms=4.5,c=TEAL if r.track.startswith('split') else BLUE)
        h.text(1.02,j,f'{r.width:.3f}',transform=h.get_yaxis_transform(),va='center',ha='right',fontsize=6.8)
    h.text(1.02,1.01,'Width',transform=h.transAxes,ha='right',fontsize=6.8,color=GRAY)
    h.set_xlim(min(.65,z.coverage.min()-.05),1.09);h.xaxis.set_major_formatter(PercentFormatter(1,0))
    h.set_xlabel('Coverage  (tick = nominal)')
    return g
def fig5(d):
    g=plt.figure(figsize=(7.35,4.76))
    gs=g.add_gridspec(2,2,left=.119,right=.965,bottom=.117,top=.922,wspace=.51,hspace=.80,
                     height_ratios=[1.48,1.28])
    a=panel(g.add_subplot(gs[0,0]),'a','Full-queue recovery','both')
    x=d['policy'].query("queue == 'global'").sort_values('budget')
    for k in ['few','risk','random','triage']:
        a.plot(x.budget,x[k],'-o',lw=1.55 if k=='triage' else .95,color=C[k],ms=3.4,label=name(k))
    a.set_xticks([10,25,50],['10%','25%','50%']);a.set_ylabel('Species-macro F1')
    a.margins(x=.09,y=.14);a.yaxis.set_major_locator(MaxNLocator(4))
    lineleg(a,['triage','random','few','risk'],ncol=4,bbox_to_anchor=(.5,-.135),fontsize=6.35)
    b=panel(g.add_subplot(gs[0,1]),'b','False calls after recovery')
    forest(b,x[['delta_fp','fp_lo','fp_hi']].values,['10%','25%','50%'],'VOI minus random, total FP',-1)
    c=panel(g.add_subplot(gs[1,0]),'c','Global allocation at 25%',None)
    h=d['allocation'].query('budget == 25').pivot(index='condition',columns='fold',values='take').loc[['mask10','mask25','snr20','snr10']]
    matrix(c,h,vmin=0,cmap=colors.LinearSegmentedColormap.from_list('allocation',[PAPER,BLUE]))
    c.set_yticks(range(4),[name(k) for k in h.index])
    c.set_xticks(range(4),[f'Block {j}' for j in 'ABCD'])
    for i in range(4):
        for j in range(4):
            x=h.iloc[i,j]
            c.text(j,i,f'{x:.1f}' if not float(x).is_integer() else f'{x:.0f}',va='center',ha='center',
                   color=WHITE if x>.57*h.values.max() else INK)
    e=panel(g.add_subplot(gs[1,1]),'d','Single-specimen latency')
    t=d['time'].set_index('component').loc[['single_S_ms','donor_ms','generator_ms','arbiter_ms','chain_ms']]
    y=mark(e,4,['S parent','Donor data','Field + DP','Arbiter','Full chain'])
    for j,r in enumerate(t.itertuples()):
        e.plot([r.median_ms,r.p95_ms],[j,j],lw=1.4,c=TEAL)
        e.plot(r.median_ms,j,'o',ms=3.7,c=TEAL);e.plot(r.p95_ms,j,'|',c=INK,ms=7)
    e.set_xscale('log');e.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
    e.set_xlabel('Milliseconds, median to P95');e.tick_params(which='minor',length=0)
    return g

DEST=Path.cwd()/'replayed_spectroflow_v5'
def main(ids):
    DEST.mkdir(exist_ok=True)
    for j in ids:
        g=functions[j](load(j))
        finish(g,j)
        print('rendered',j,flush=True)

def fig2(d):
    g=plt.figure(figsize=(7.35,6.35))
    gs=g.add_gridspec(2,2,left=.136,right=.965,top=.937,bottom=.133,hspace=.53,wspace=.49)
    z=d['stress']
    a=panel(g.add_subplot(gs[0,0]),'a','Standard degradations')
    b=panel(g.add_subplot(gs[0,1]),'b','Fixed stress reassessment')
    for ax,k,order in [(a,'core',['mask10','mask25','snr20','snr10']),
                   (b,'stress',['Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20'])]:
        x=z[z.track==k].copy()
        x.index=x.cell.str.split('/').str[-1]
        x=x.loc[order]
        y=mark(ax,4,[name(k) for k in order],6.9)
        for dy,key in [(-.20,'S'),(0,'L'),(.20,'V5')]:
            ax.scatter(x[key+'_f1'],y+dy,c=C[key],s=17 if key=='V5' else 12,lw=0)
        ax.margins(x=.12);ax.set_xlabel('Species-macro F1')
        lineleg(ax,['S','L','V5'],bbox_to_anchor=(.5,-.18),ncol=3)
    c=panel(g.add_subplot(gs[1,0]),'c','New noise draws, ΔF1 (V5 F1)',None)
    x=d['noise'];x=x[x.method=='V5']
    m=x.pivot(index='sigma',columns='snr',values='vs_L_estimate').sort_index()
    w=max(.01,np.abs(m.values).max())
    co=colors.LinearSegmentedColormap.from_list('balance',[RED,'#F8F9F8',TEAL])
    matrix(c,m,cmap=co,vmin=-w,vmax=w)
    c.set_xticks(range(3),[f'{v:.0f}' for v in m.columns]);c.set_yticks(range(3),['White','σ = 3','σ = 7'])
    c.set_xlabel('Signal-to-noise ratio (dB)')
    for j in range(3):
        for i in range(3):
            v=m.iloc[i,j];s=x[(x.sigma==m.index[i])&(x.snr==m.columns[j])].iloc[0]
            c.text(j,i,f'{v:+.3f}\n({s.f1:.3f})',ha='center',va='center',color=WHITE if abs(v)>.65*w else INK,fontsize=7)
    h=panel(g.add_subplot(gs[1,1]),'d','False calls and detection','both')
    z=d['prices'].set_index('policy')
    curve=z.loc[['0.75','1.0','1.5','2.0']]
    h.plot(curve.dfp,curve.deg,'-',lw=1,c=TEAL,zorder=1)
    h.scatter(curve.dfp,curve.deg,c=WHITE,edgecolor=TEAL,s=22,lw=1,zorder=2,label='Price sweep')
    for k,m,co,s,label in [('S','s',GRAY,20,'S'),('L','D',BLUE,21,'L'),('1.0','o',TEAL,25,'V5'),('inner_rule','x',RED,38,'Inner rule')]:
        r=z.loc[k];h.scatter(r.dfp,r.deg,c=co,s=s,marker=m,lw=1,zorder=3,label=label)
    h.set_xlabel('Macro false calls per view')
    h.set_ylabel('Degraded F1');h.margins(.15);h.xaxis.set_major_locator(MaxNLocator(4))
    h.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),columnspacing=.6,handletextpad=.15,fontsize=6.3)
    return g
def fig3(d):
    g=plt.figure(figsize=(7.35,6.8))
    gs=g.add_gridspec(2,2,left=.14,right=.969,bottom=.11,top=.94,hspace=.5,wspace=.51)
    a=panel(g.add_subplot(gs[0,0]),'a','Distinct and repeat hits')
    x=d['counts'].set_index('method').loc[['S','IDPlus','L','NoShift','pointwise','V5']]
    y=mark(a,5,[name(k) for k in x.index])
    a.barh(y,x.U,height=.54,color=TEAL,label='Distinct')
    a.barh(y,x.repeat_R,left=x.U,height=.54,color='#A8CFCD',label='Repeat')
    for j,(_,r) in enumerate(x.iterrows()):a.text(r.TP+5,j,f'{r.TP:.0f}',va='center',size=6.7)
    a.set_xlim(0,x.TP.max()*1.17);a.set_xlabel('Matched reference events')
    a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.18))
    b=panel(g.add_subplot(gs[0,1]),'b','Hits across four conditions',None)
    y=d['frequency'].query("scope == 'all'").pivot(index='S',columns='V5',values='identities')
    mat=np.sqrt(y.values)
    matrix(b,mat,cmap=colors.LinearSegmentedColormap.from_list('cue',['#F4F7F7',TEAL]))
    for i in range(5):
        for j in range(5):
            b.text(j,i,str(int(y.iloc[i,j])),ha='center',va='center',color=WHITE if mat[i,j]>.59*mat.max() else INK)
    b.set_xticks(np.arange(5));b.set_yticks(np.arange(5));b.set_ylabel('S hits per identity');b.set_xlabel('V5 hits per identity')
    c=panel(g.add_subplot(gs[1,0]),'c','Distinct coverage by source')
    x=d['identities'].set_index('source').loc[['S','legal6','L','available','V5']]
    y=mark(c,4,['S','Six-slot union','L','V5 union','V5 release'])
    c.barh(y,x.U,height=.58,color='#C4D8DE',label='All')
    c.barh(y,x.hard,height=.58,color=MAUVE,label='Historical set')
    for j,(_,z) in enumerate(x.iterrows()):c.text(z.U+3,j,f'{z.U:.0f}',fontsize=6.6,va='center')
    c.set_xlim(0,x.U.max()*1.18);c.set_xlabel('Unique specimen–peak identities')
    c.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.18))
    h=panel(g.add_subplot(gs[1,1]),'d','Effect of the selected shifts')
    sub=d['motion'].query("population == 'all'").set_index('track').loc[['mask10','mask25','snr20','snr10','degraded']]
    y=mark(h,5,[name(k) if k!='degraded' else 'Pooled' for k in sub.index])
    h.barh(y,-sub.lost,.38,color=RED,label='Lost')
    h.barh(y,sub.gained,.38,color=TEAL,label='Gained')
    h.axvline(0,color=GRAY,lw=.6)
    lim=max(sub.gained.max(),sub.lost.max(),1)*1.2
    h.set_xlim(-lim,lim);h.set_xlabel('Events relative to fixed locations')
    h.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True));h.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.18))
    return g

functions={1:fig1,2:fig2,3:fig3,4:fig4,5:fig5}
if __name__=='__main__':main([int(k) if k.isnumeric() else k for k in sys.argv[1:]] or list(functions))

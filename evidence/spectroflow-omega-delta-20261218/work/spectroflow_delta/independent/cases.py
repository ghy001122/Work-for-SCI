"""Supplement to the primary comparison. Plot all changed items, with no tracking of raw files."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
P=Path(__file__).resolve().parent
def main():
    event=json.loads((P/'UNBLIND_EVENT.json').read_text())
    assert event['event_id']==json.loads((P/'verification.json').read_text())['event_id']
    with (P/'observations.csv').open(encoding='utf-8') as f:
        obs={(r['specimen_id'],r['model']):r for r in csv.DictReader(f)}
    with np.load(P/'predictions.npz') as d,np.load(P/'shared.npz') as s:
        ids=d['ids'];y=d['y'];axis=d['axis'];anchor=s['smooth']
    edited=np.flatnonzero((y!=anchor).any(1))
    assert list(ids[edited])==['R130081','R250141']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9EAFC0',
                         'text.color':'#112F42','axes.labelcolor':'#28465C','xtick.color':'#385465','ytick.color':'#385465'})
    fig=plt.figure(figsize=(10.2,5.9))
    gs=fig.add_gridspec(2,2,width_ratios=[1.9,1],hspace=.77,wspace=.19,left=.08,right=.973,bottom=.125,top=.784)
    refc='#647885';sc='#B64725';dc='#006A87'
    handles=[Line2D([0],[0],color=refc,lw=1.15,label='Measured Raman'),
             Line2D([0],[0],color=sc,lw=1.8,label='S'),Line2D([0],[0],color=dc,lw=1.6,ls='--',label='Delta')]
    fig.text(.08,.943,'Two edits with opposite consequences',fontsize=15,fontweight='bold')
    fig.text(.08,.897,'Every changed prediction in the nine-specimen holdout',color='#415B70',fontsize=10)
    fig.legend(handles=handles,ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.983,.945),columnspacing=1.7,handlelength=2.6)
    table=[]
    for row,j in enumerate(edited):
        sid=ids[j];a=obs[sid,'S'];b=obs[sid,'Delta']
        with np.load(P/'quarantine'/(sid+'.npz')) as q:
            assert str(q['event'])==event['event_id']
            truth=q['raman'];m=q['mask']
        main=fig.add_subplot(gs[row,0]);zoom=fig.add_subplot(gs[row,1])
        center=int(axis[np.argmax(abs(anchor[j]-y[j]))])
        xmin,xmax=center-44,center+44
        clip=(axis>=xmin)&(axis<=xmax)
        main.axvspan(xmin,xmax,color='#DBEAF0',alpha=.8)
        for ax in (main,zoom):
            ax.grid(axis='y',color='#DFE7EC',linewidth=.6);ax.set_axisbelow(True)
            ax.plot(axis,np.where(m,truth,np.nan),c=refc,lw=1.05,alpha=.95)
            ax.plot(axis,anchor[j],color=sc,linewidth=1.55)
            ax.plot(axis,y[j],color=dc,ls='--',linewidth=1.25,dashes=(4,2.5))
            ax.tick_params(labelsize=8,length=3)
        main.set(xlim=(180,1428),ylim=(-.018,1.075),ylabel='Relative intensity')
        main.xaxis.set_major_locator(MultipleLocator(200));main.set_yticks([0,.5,1])
        main.set_title(('A' if row==0 else 'B')+'    '+a['species']+'    '+sid+'    '+a['wave']+' nm',loc='left',fontsize=10.5,pad=10,fontweight='bold')
        ytop=1.15*max(anchor[j,clip].max(),y[j,clip].max(),truth[clip&m].max())
        zoom.set(xlim=(xmin,xmax),ylim=(-.018*ytop,ytop))
        zoom.set_xticks([center-36,center-18,center,center+18,center+36])
        zoom.set_title('Lost match at 1064 cm⁻¹' if row==0 else 'Removed false peak at 292 cm⁻¹',loc='left',fontsize=10.5,pad=10,fontweight='bold')
        zoom.scatter([center],[anchor[j][axis==center][0]],s=30,edgecolor=sc,facecolor='white',linewidth=1.5,zorder=6)
        zoom.axvline(center,color=sc,lw=.7,ls=':',alpha=.60)
        if not row:
            zoom.scatter([1064],[truth[axis==1064][0]],s=28,color=refc,zorder=6)
        caption='TP   '+a['tp']+' → '+b['tp']+'        FP   '+a['fp']+' → '+b['fp']+'        F1   '+format(float(a['f1']),'.3f')+' → '+format(float(b['f1']),'.3f')
        main.text(0,-.32,caption,transform=main.transAxes,fontsize=9,fontweight='bold',color='#234E65')
        for k,v in enumerate(axis):
            table.append(dict(specimen_id=sid,species=a['species'],nm=a['wave'],cm=int(v),valid=int(m[k]),measured=float(truth[k]) if m[k] else 'NA',
                            S=float(anchor[j,k]),Delta=float(y[j,k]),zoom=int(clip[k])))
    fig.text(.97,.047,'Raman shift (cm⁻¹)',ha='right',fontsize=9)
    for ext in ('svg','pdf','png'):fig.savefig(P/('cases.'+ext),dpi=220 if ext=='png' else 132)
    with (P/'cases.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
if __name__=='__main__':main()

"""Vector evidence figures for PhyEx v2; no choice or calibration updates."""
from pathlib import Path
from score_summary import ROOT,T,COND,DEG,PRIMARY,save
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.lines import Line2D
OUT=T.parent/'figures'
INK='#182d40'; GRAY='#536b79'; PALE='#eef4f7'
BLUE='#265682'; TEAL='#087f70'; ORANGE='#ad4b22'; ROSE='#993b4b'
COLORS={'R':BLUE,'F':TEAL,'P':ORANGE}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#bdccd4','axes.spines.right':False,
    'axes.spines.top':False,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlecolor':INK,
    'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})

def finish(fig,name):
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf','png','svg'):
        fig.savefig(OUT/(name+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)

def architecture():
    fig,ax=plt.subplots(figsize=(12,6.6))
    ax.set_xlim(0,12);ax.set_ylim(0,6.7);ax.axis('off')
    rows=[('A    Frozen whole-spectrum routing',BLUE,'#eaf1fb',[
        ('Measured IR','1,814 grid points + mask\nOne input view at a time'),
        ('Three experts','D, R1, R2 from fit-only donors\nFrozen background included'),
        ('PhysRoute-Former','OSA-Conformer · PO-FiLM\nSA-Delta · HBEGA'),
        ('R  /  original prediction','One selected 625-point curve\nD-distance percentile u')]),
        ('B    Response repair and constrained proposals',ORANGE,'#fff0e5',[
        ('P  /  fixed repair','u ≤ 0.25: pair-supported ADD\nu ≥ 0.75: attenuate up to 20%'),
        ('Eligibility','Lock any first-stage change\nOnly unchanged rows proceed'),
        ('Fit-bank evidence','≤12 donors × ≤24 families\nSupport vs. measured absence'),
        ('Trial spectra','Nonnegative pseudo-Voigt\nOne new peak; retain old peaks')]),
        ('C    Learned selection and held-out release',TEAL,'#e4f5ee',[
        ('IR query','Global patches + measured\nlocal window (±24 cm⁻¹)'),
        ('Dual-axis Transformer','Companions >16 cm⁻¹ away\nSupport − gated negatives'),
        ('Set choice + KEEP','Trial effects + gated prior\nOne score per eligible proposal'),
        ('F  /  released spectrum','Opposite-half mode and cut\nR, fixed repair or one ADD')])]
    coords=[]
    for k,(title,color,fill,boxes) in enumerate(rows):
        top=6.45-2.05*k
        ax.text(.07,top,title,ha='left',va='center',fontsize=12,color=color,weight='bold')
        for j,(label,body) in enumerate(boxes):
            x=.06+j*3.02;y=top-1.53;w=2.76;h=1.20
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.07',facecolor=fill,edgecolor=color,linewidth=.8))
            ax.text(x+.12,y+.9,label,weight='bold',fontsize=10,color=color,va='center')
            ax.text(x+.12,y+.45,body,fontsize=8.9,va='center',linespacing=1.45)
            if j<3:ax.add_patch(FancyArrowPatch((x+w+.01,y+.56),(x+w+.25,y+.56),arrowstyle='-|>',color=GRAY,mutation_scale=11,lw=1.2))
            coords.append(dict(stage=k+1,step=j+1,label=label,detail=body.replace('\n',' / ')))
    ax.text(.07,.28,'The selector receives the IR query, donor families and trial outcomes on the prediction grid. '
             'Measured query Raman enters supervision or scoring only.',color=GRAY,fontsize=9)
    save(pd.DataFrame(coords),'fig1_architecture')
    finish(fig,'fig1_architecture')

LABEL=['Clean','Mask10','Mask25','SNR20','SNR10','Degraded']
def effects():
    t=pd.read_csv(T/'by_fold.csv').query(PRIMARY).copy();t['fold']=t.fold.astype(str)
    allfold=pd.read_csv(T/'table1_performance.csv').query(PRIMARY).assign(fold='All')
    t=pd.concat([t,allfold],ignore_index=True)
    fields=['macro_f1','actual_fp','tp','fp','rmse','recall']
    z=t.set_index(['model','condition','fold'])[fields]
    q=z.loc['F']-z.loc['R']
    save(q.reset_index(),'fig2_effects')
    fig,axes=plt.subplots(1,2,figsize=(10,4.45))
    cmap=LinearSegmentedColormap.from_list('effect',[ORANGE,'#fafafa',TEAL])
    for m,ax,title,sign in zip(fields[:2],axes,['A    Δ macro peak F1','B    Δ false peaks per spectrum'],[1,-1]):
        h=q[m].unstack().reindex(index=COND+[DEG],columns=['0','1','2','3','All']).to_numpy()
        lim=max(np.max(np.abs(h)),.001)
        ax.imshow(sign*h,cmap=cmap,norm=TwoSlopeNorm(0,vmin=-lim,vmax=lim),aspect='auto')
        for i,j in np.ndindex(h.shape):
            x=h[i,j]
            text=f'{x:+.4f}' if abs(x)>5.e-5 else '0'
            ax.text(j,i,text,ha='center',va='center',fontsize=9,
                    weight='bold' if j==4 or i==5 else 'normal',color='white' if abs(x)>.65*lim else INK)
        ax.set_xticks(range(5),['Fold 0','Fold 1','Fold 2','Fold 3','All'])
        ax.set_yticks(range(6),LABEL)
        ax.set_title(title,loc='left',pad=13)
        ax.tick_params(length=0,pad=6)
        ax.axvline(3.5,c=INK,lw=.9);ax.axhline(4.5,c=INK,lw=.9)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=.1,right=.99,bottom=.17,top=.87,wspace=.36)
    fig.text(.01,.042,'Full system minus frozen route, fp130 / near. Teal indicates improvement, orange indicates deterioration. Independent color scales.',fontsize=8.7,color=GRAY)
    finish(fig,'fig2_effects')

def examples():
    x=pd.read_csv(T/'views.csv',float_precision='round_trip').query(PRIMARY+" and model=='F' and condition!='clean'").copy()
    ledger=pd.read_csv(T/'peaks.csv').query(PRIMARY)
    d=np.load(ROOT.parent/'rpa-former-20261212/cache/inputs2026.npz',allow_pickle=False)
    y=d['y'];mask=d['ym'];d.close()
    cases=[('A','Outside the expert union',x.outside.gt(0)),
           ('B','Recovered expert match',x.gained.gt(x.outside)),
           ('C','Favorable secondary ADD',x.edits.gt(0)&x.favorable.gt(0)),
           ('D','Loss or extra false peak',x.lost.gt(0)|x.net_fp.gt(0))]
    fig,axs=plt.subplots(4,1,figsize=(11,8.2),sharex=True,
                         gridspec_kw={'height_ratios':[1 if sel.any() else .23 for _,_,sel in cases]})
    axis=np.arange(180,1429,2);rows=[];source=[]
    for (letter,title,subset),ax in zip(cases,axs):
        q=x.loc[subset].copy()
        ax.set_xlim(180,1428)
        ax.set_yticks([]);ax.spines['left'].set_visible(False)
        if q.empty:
            ax.set_facecolor('#f2f6f8')
            ax.text(.5,.48,'No qualifying view (n = 0)',transform=ax.transAxes,va='center',ha='center',color=GRAY)
            ax.set_title(letter+'    '+title,loc='left',pad=5)
            rows.append(dict(panel=letter,category=title,n=0))
            continue
        median=q.delta_f1.median()
        q['gap']=abs(q.delta_f1-median)
        r=q.sort_values(['gap','sample_id','condition']).iloc[0]
        rows.append(dict(panel=letter,category=title,n=len(q),median_delta_f1=median,sample_id=r.sample_id,
                         species=r.species,condition=r.condition,action=r.action,delta_f1=r.delta_f1,
                         gain=r.gained,loss=r.lost,delta_fp=r.net_fp,seal=r.seal,row=r.row))
        k=int(r.i);j=int(r.row)
        with np.load(ROOT/'sealed'/r.seal) as f:
            lines=[np.where(mask[k],y[k],np.nan),f['R'][j],f['near_F'][j]]
        source.append(pd.DataFrame(dict(panel=letter,cm=axis,measured=lines[0],R=lines[1],F=lines[2],valid=mask[k])))
        scale=max(np.nanmax(t) for t in lines)
        for t,offset,col in zip(lines,[2.2,1.1,0],[INK,BLUE,TEAL]):
            ax.plot(axis,t/scale+offset,color=col,lw=1.15)
        for l,h in np.flatnonzero(np.diff(np.r_[False,~mask[k],False])).reshape(-1,2):
            ax.axvspan(axis[l]-1,axis[h-1]+1,color=GRAY,alpha=.11,lw=0)
        if np.isfinite(r.added_centre):
            ax.axvline(r.added_centre,color=ORANGE,ls='--',lw=1)
        if r.gained:
            got=ledger[ledger.sample_id.eq(r.sample_id)&ledger.condition.eq(r.condition)&ledger.gained.eq(1)]
            for _,peak in got.iterrows():
                pos=peak.F
                val=lines[2][int((pos-180)//2)]/scale
                ax.annotate(f'{int(peak.ref)} → {int(pos)}',xy=(pos,val),xytext=(pos+75 if pos<1150 else pos-140,.58),
                            arrowprops=dict(arrowstyle='->',color=TEAL,lw=.85),color=TEAL,fontsize=8.4)
        ax.set_ylim(-.12,3.37)
        ax.set_title(f'{letter}    {title}  ·  {r.species}  /  {r.sample_id}  /  {r.condition}',loc='left',pad=6,fontsize=10)
        ax.set_title(f'+{int(r.gained)} hit, −{int(r.lost)} hit, ΔFP {int(r.net_fp):+d}',loc='right',pad=6,fontsize=9,color=GRAY)
    axs[-1].set_xlabel('Raman shift (cm⁻¹)')
    axs[-1].set_xticks([180,400,600,800,1000,1200,1428])
    fig.legend(handles=[Line2D([],[],color=c,lw=1.5,ls=s,label=l) for c,s,l in
        [(INK,'-','Measured'),(BLUE,'-','Frozen route'),(TEAL,'-','Full system'),(ORANGE,'--','Added centre')]],
        ncol=4,loc='upper center',bbox_to_anchor=(.5,.996),frameon=False)
    fig.subplots_adjust(top=.925,bottom=.11,hspace=.59)
    fig.text(.12,.017,'Shared scale and offsets within panels. Arrows: reference → prediction (cm⁻¹). Shading: unmeasured. Cases nearest the class median ΔF1.',fontsize=8.5,color=GRAY)
    save(pd.DataFrame(rows),'fig3_cases')
    if source:save(pd.concat(source,ignore_index=True),'fig3_curves')
    finish(fig,'fig3_spectra')

def flow():
    funnel=pd.read_csv(T/'funnel.csv').query(PRIMARY+" and model=='F' and condition=='degraded_mean'").iloc[0]
    review=pd.read_csv(T/'table4_review.csv').query(PRIMARY+" and model in ['R','F'] and event=='misleading' and fold=='all'")
    review=review[review.condition.isin(COND[1:]+[DEG])]
    save(review,'fig4_review')
    entries=[('Degraded views',funnel.views),('Unlocked with proposals',funnel.legal_unlocked),
             ('Scored first choices',funnel.valid_choice),('Secondary releases',funnel.edits),('Favorable releases',funnel.good_release)]
    save(pd.DataFrame(entries,columns=['stage','views']),'fig4_flow')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.7,4.25),gridspec_kw={'width_ratios':[1,1.3]})
    y=np.arange(5)
    for i,(label,n) in enumerate(entries):
        ax.barh(i,n,height=.55,color=TEAL if i>2 else BLUE)
        ax.text(n+12,i,f'{int(n)}',va='center',fontsize=9,weight='bold')
    ax.set_xlim(0,funnel.views*1.18);ax.set_xlabel('Number of views')
    ax.set_yticks(y,[a for a,_ in entries]);ax.invert_yaxis();ax.tick_params(axis='y',length=0)
    ax.set_title('A    Proposal and release counts',loc='left',pad=15)
    ax.text(0,-.26,f"{int(funnel.legal_unlocked_candidates):,} legal proposals on unlocked views.",transform=ax.transAxes,color=GRAY,fontsize=8.5)
    for m,offset in [('R',-.13),('F',.13)]:
        x=review[review.model==m].set_index('condition').loc[COND[1:]+[DEG]]
        for i,(r,s) in enumerate(zip(x.yield_random,x.yield_review)):
            bx.plot([r*100,s*100],[i+offset]*2,color=COLORS[m],lw=1.5)
        bx.scatter(x.yield_random*100,y+offset,s=30,facecolor='white',edgecolor=COLORS[m],zorder=4)
        bx.scatter(x.yield_review*100,y+offset,s=30,c=COLORS[m],zorder=4)
    bx.set_xlim(0,102);bx.set_yticks(y,LABEL[1:]);bx.invert_yaxis();bx.tick_params(axis='y',length=0)
    bx.set_xlabel('Expected misleading views per 100 reviews')
    bx.set_title('B    Review of nonempty predictions',loc='left',pad=15)
    bx.legend(handles=[Line2D([],[],color=BLUE,label='R'),Line2D([],[],color=TEAL,label='F'),
              Line2D([],[],color=INK,marker='o',mfc='white',lw=0,label='Random'),
              Line2D([],[],color=INK,marker='o',lw=0,label='Distance')],ncol=4,loc='upper left',bbox_to_anchor=(-.05,-.16),
              fontsize=8.1,handlelength=1.6,columnspacing=1.3,frameon=False)
    for a in [ax,bx]:a.grid(axis='x',color=PALE,lw=.8);a.set_axisbelow(True)
    fig.subplots_adjust(bottom=.22,wspace=.45)
    finish(fig,'fig4_flow_review')

if __name__=='__main__':
    T.mkdir(exist_ok=True)
    architecture();effects();examples();flow()

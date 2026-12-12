"""Paper figures from the released data. All drawings export as SVG and 300 DPI PNG."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from types import SimpleNamespace
RUN=Path(__file__).resolve().parents[1]
RAMAN=np.arange(180.,1430.,2.)

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
FIG=RUN/'figures';TAB=RUN/'tables'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titleweight':'bold',
                     'savefig.facecolor':'white','axes.labelcolor':'#202d37','text.color':'#162833'})
TEAL='#087f80'; BLUE='#375e9b'; ORANGE='#b05c27'; GRAY='#657582';INK='#223441'
def save(fig,name):
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def architecture():
    fig,ax=plt.subplots(figsize=(10.8,4.3));ax.set(xlim=(0,11),ylim=(0,4.45));ax.axis('off')
    def box(x,y,w,h,title,sub,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.10',facecolor=color,edgecolor='#b6c5cc',linewidth=.8))
        ax.text(x+.14,y+h-.20,title,va='top',weight='bold',fontsize=10);ax.text(x+.14,y+h-.54,sub,va='top',fontsize=8.3,linespacing=1.35)
    def arrow(x,y,u,v):ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color='#48616b',lw=1.1,shrinkA=2,shrinkB=2))
    box(.10,2.55,1.83,1.05,'Measured IR','Intensity, coverage\nand wavenumber','#e4f1f2')
    box(2.40,2.55,2.05,1.05,'S4 donor library','Rank nearest ten\nKeep five species','#edf1f6')
    box(4.92,2.55,2.35,1.05,'Physical candidates','Linear / log shifts ≤24 cm⁻¹\nNonnegative area transport','#e4f1f2')
    box(7.80,2.55,2.85,1.05,'Query-conditioned scores','Conformer, local correlation,\ncross-donor attention','#edf1f6')
    box(2.40,.60,2.05,1.05,'Frozen B','SpectroGen 2D model\n10% of final spectrum','#f6eee5')
    box(5.25,.60,2.70,1.05,'Sparse selection','One band or full warp\nAbstention keeps S4 anchor','#e4f1f2')
    box(8.40,.60,2.25,1.05,'Raman prediction','625 points, 180–1428 cm⁻¹\nProtected 180–374 cm⁻¹','#edf1f6')
    arrow(1.93,3.05,2.4,3.05);arrow(4.45,3.05,4.92,3.05);arrow(7.27,3.05,7.80,3.05);arrow(1.04,2.55,2.4,1.25)
    arrow(8.85,2.55,7.1,1.65);arrow(4.45,1.09,5.25,1.09);arrow(7.95,1.09,8.40,1.09)
    ax.text(.1,4.16,'LogPhyMoE-Former',size=17,weight='bold',ha='left');ax.text(.1,3.83,'The 88-species deployment retains the frozen B background.',size=10,ha='left',color=GRAY)
    save(fig,'fig1_architecture')
def performance():
    x=pd.read_csv(TAB/'main_s2026.csv').query("point=='fp130'").set_index('method')
    arms=['B','B_G','S4_B10','historical27','challenger','samepool_det','MLP','Transformer']
    labels=['B','B_G','S4_B10','Historical 27','Locked deterministic','Same-pool rule','Matched MLP','Transformer']
    fig,axes=plt.subplots(1,4,figsize=(13.3,4.5),gridspec_kw={'width_ratios':[1.25,1,1,1]},layout='constrained')
    t=x.loc[arms].iloc[::-1];col=[TEAL if k=='Transformer' else (BLUE if k in ('historical27','challenger') else GRAY) for k in t.index]
    axes[0].barh(np.arange(len(t)),t.macro_f1,color=col,height=.58);axes[0].set_yticks(range(len(t)),labels[::-1]);axes[0].set(xlabel='Species-macro peak F1',title='a   Peak detection',xlim=(0,.235))
    for i,v in enumerate(t.macro_f1):axes[0].text(v+.003,i,f'{v:.3f}',va='center',fontsize=7.6)
    for i,(k,metric,title) in enumerate([('rmse','RMSE','b   Spectral error'),('actual_fp','False peaks per spectrum','c   False peaks'),('top1','Raman-only top-1 (%)','d   Retrieval')],1):
        v=t[k]*(100 if k=='top1' else 1);axes[i].scatter(v,np.arange(len(t)),color=col,s=37)
        axes[i].set_yticks(range(len(t)),['']*len(t));axes[i].set(xlabel=metric,title=title,ylim=(-.65,len(t)-.35))
        axes[i].grid(axis='x',alpha=.2); axes[i].tick_params(axis='y',length=0)
    axes[2].axvline(1.30,color=ORANGE,ls=':',lw=1)
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=4))
    ab=pd.read_csv(TAB/'table2_core_ablation.csv').query("point=='fp130' and method=='Transformer' and comparator=='challenger'").iloc[0]
    fig.suptitle(f"Internal cross-validation, seed 2026, fp130\nTransformer − locked deterministic: ΔF1 {ab.macro_f1_delta:+.3f} (paired 95% interval {ab.macro_f1_ci_low:+.3f} to {ab.macro_f1_ci_high:+.3f})",fontsize=12,weight='bold')
    save(fig,'fig2_performance')
def cases():
    source=load_npz(RUN/'cache/replay_internal_truth.npz')
    d=SimpleNamespace(raman=source['raman'],mask=source['mask'],index={s:i for i,s in enumerate(source['ids'])})
    e=pd.read_csv(TAB/'specimens_s2026.csv').query("point=='fp130'")
    def f1(p):return (2*p.tp/(2*p.tp+p.fp+p.fn)).fillna(1)
    t=e[e.method=='Transformer'].set_index('sample_id');base=e[e.method=='S4_B10'].set_index('sample_id')
    sp=pd.read_csv(TAB/'species_s2026.csv').query("point=='fp130'")
    sol=lambda m:sp[sp.method==m].set_index('species').macro_f1
    sd=sol('Transformer')-sol('S4_B10')
    rank=pd.DataFrame({'name':t.index,'species':t.species.values,'delta':(f1(t)-f1(base)).values}).set_index('name',drop=False)
    rank['species_delta']=rank.species.map(sd);rank=rank.reset_index(drop=True);middle=rank.species_delta.median()
    chosen=[]
    for label,by,asc in [('Improved',['species_delta','delta','name'],[False,False,True]),
                         ('Median',['median_gap','abs_delta','name'],[True,True,True]),('Declined',['species_delta','delta','name'],[True,True,True])]:
        rank['median_gap']=abs(rank.species_delta-middle);rank['abs_delta']=abs(rank.delta)
        pool=rank[~rank.species.isin([x[2] for x in chosen])];rec=pool.sort_values(by,ascending=asc).iloc[0]
        chosen.append((label,rec['name'],rec.species))
    pool=RUN/'cache/releases/seed2026/fp130'
    ys={arm:load_npz(pool/f'{arm}.npz')['pred'] for arm in ['B','S4_B10','challenger','Transformer']}
    marks=pd.read_csv(TAB/'peaks_s2026.csv').query("point=='fp130' and method=='Transformer'")
    decisions=pd.read_csv(TAB/'choices_s2026.csv').query("point=='fp130' and method=='Transformer'").set_index('id')
    fig,axes=plt.subplots(3,1,figsize=(9.5,7.5),sharex=True,layout='constrained')
    lines=[];source=[]
    for ax,(label,sid,species) in zip(axes,chosen):
        i=d.index[sid];curves={'Measured':np.where(d.mask[i],d.raman[i],np.nan),**{k:y[i] for k,y in ys.items()}}
        for k,c in [('Measured',INK),('B','#a7a3aa'),('S4_B10','#cc824d'),('challenger',BLUE),('Transformer',TEAL)]:
            lw=1.45 if k in ('Measured','Transformer') else .95
            ax.plot(RAMAN,curves[k],lw=lw,color=c,linestyle={'S4_B10':'--','challenger':':','B':'-.'}.get(k,'-'),label=k)
        p=marks[marks.sample_id==sid].true_cm.to_numpy()
        ax.plot(p,np.interp(p,RAMAN,d.raman[i]),'v',color=INK,ms=3)
        action=decisions.loc[sid]
        description='retained S4 anchor' if action.j==0 else f"donor #{int(action.pool_rank)}, {['full','low band','high band'][int(action.band)]}, {['zero','linear','log'][int(action['shape'])]} step {int(action.step):+d}"
        sub=marks[marks.sample_id==sid]
        gain=sub[sub.hit & ~sub.anchor_hit].true_cm.to_numpy()
        drop=sub[sub.anchor_hit & ~sub.hit].true_cm.to_numpy()
        for peaks,symbol,color in [(gain,'+',TEAL),(drop,'x',ORANGE)]:
            if len(peaks):ax.scatter(peaks,np.interp(peaks,RAMAN,d.raman[i])+.065,marker=symbol,color=color,s=30,zorder=5)
        ax.set_title(f'{label}   {species}   ·   {sid}   |   {description}',loc='left',fontsize=9.2)
        ax.set_ylabel('Relative intensity');ax.axvspan(180,374,color=GRAY,alpha=.08)
        source.append(pd.DataFrame({'case':label,'sample_id':sid,'species':species,'raman_cm':RAMAN,**curves}))
    axes[0].legend(loc='upper right',ncols=5,frameon=False,fontsize=7.5);axes[-1].set_xlabel('Raman shift (cm⁻¹)')
    fig.suptitle('Held-out examples   ·   ▼ measured peak   + newly matched   × lost vs S4_B10',fontsize=11,weight='bold')
    pd.concat(source).to_csv(FIG/'fig3_case_data.csv',index=False); save(fig,'fig3_alignment_cases')
def robustness():
    s=pd.read_csv(TAB/'stress.csv').query("point=='fp130'"); ext=pd.read_csv(TAB/'retrospective.csv',dtype={'wavelength':str}).query("point=='fp130' and population=='original_common_392'")
    fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    for arm,col in [('B',GRAY),('S4_B10',ORANGE),('Transformer',TEAL)]:
        g=s[s.method==arm].set_index('condition')
        for ax,conds,labels in [(axes[0],['clean','mask10','mask25'],['0','10','25']), (axes[1],['clean','snr20','snr10'],['Clean','20','10'])]:
            ax.plot(np.arange(3),g.loc[conds,'macro_f1'],color=col,marker='o',lw=1.5,label=arm);ax.set_xticks(range(3),labels)
        h=ext[ext.method==arm].set_index('wavelength')
        axes[2].plot(range(4),h.loc[['532','780','785','union'],'macro_f1'],marker='o',color=col,lw=1.5);axes[2].set_xticks(range(4),['532','780','785','Union'])
    for ax,title,lab in zip(axes,['a   Internal missing band','b   Internal noise','c   External retrospective'],['Low-end IR removed (%)','Signal-to-noise ratio (dB)','Excitation wavelength (nm)']):
        ax.set_title(title,loc='left',fontsize=10);ax.set_xlabel(lab);ax.set_ylabel('Species-macro peak F1');ax.grid(axis='y',alpha=.20)
    axes[0].legend(frameon=False,fontsize=8);save(fig,'fig4_robustness_external')
if __name__=='__main__':
    architecture();performance();cases()
    if (TAB/'stress.csv').is_file() and (TAB/'retrospective.csv').is_file():robustness()

"""Create a supplementary mechanism figure from anonymous, post-lock tables only."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'pdf.fonttype':42,'svg.fonttype':'none',
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,
 'axes.edgecolor':'#BACAD2','text.color':'#102A3B','axes.labelcolor':'#2E4A5B','xtick.color':'#2E4A5B',
 'ytick.color':'#2E4A5B','xtick.major.size':2,'ytick.major.size':0,'axes.labelpad':5})
navy='#173E63';green='#00786B';red='#AE4836';grey='#6C8292';grid='#DFE8ED';gold='#975614'
def inp(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
fig,axes=plt.subplots(2,2,figsize=(12.6,8.2))
fig.subplots_adjust(left=.161,right=.968,wspace=.55,hspace=.73,top=.87,bottom=.12)
def tag(ax,c,title,sub):
 ax.text(-.055,1.215,c,transform=ax.transAxes,color=green,weight='bold',size=13,ha='right')
 ax.text(0,1.215,title,transform=ax.transAxes,weight='bold',size=12)
 ax.text(0,1.09,sub,transform=ax.transAxes,size=9,color=grey)
 ax.grid(axis='x',c=grid,lw=.8)
def save(a,panel):
 a.assign(panel=panel).to_csv(F/f'S1{panel}.csv',index=False)
ax=axes[0,0]
tag(ax,'A','Where ranking gains occur','Matched development views  ·  neural blend minus fixed rule')
r=inp('ranking_depth').set_index('metric').loc[['auc','first','top3','top5','top10']]
save(r.reset_index(),'A')
for i,row in enumerate(r.itertuples()):
 y=4-i
 col=green if row.diff>0 else red
 ax.plot([row.lo*100,row.hi*100],[y,y],color=col,lw=1.65,solid_capstyle='round')
 ax.scatter(row.diff*100,y,s=41,c=col,zorder=4,edgecolor='white',lw=.7)
ax.set_yticks(range(4,-1,-1),['Pairwise AUC','Safe at rank 1','Safe within 3','Safe within 5','Safe within 10'])
ax.axvline(0,lw=.9,c=grey);ax.set(xlim=(-7.2,6.1),ylim=(-.67,4.66),xlabel='Difference × 100  (95% paired interval)')
ax=axes[0,1]
tag(ax,'B','One query changes feasibility','Clean spectra  ·  72 queries across 38 species')
a=inp('gallery_limits').set_index('pool').loc[['Delta','S','five_slots','five_plus_shortlist_templates','five_slots_and_templates']]
save(a.reset_index(),'B')
ax.set_xlim(.38,.635);ax.set_ylim(-.65,4.65)
ax.axvline(.515,c=red,lw=1.25,ls=(0,(4,3)))
for i,z in enumerate(a.itertuples()):
 y=4-i;col=navy if i<2 else green
 ax.hlines(y,.38,z.macro_top_max,colors=col,alpha=.33,lw=2)
 ax.scatter(z.macro_top_max,y,s=46,c=col if i<2 else 'white',edgecolors=col,lw=1.5,zorder=5)
 ax.text(z.macro_top_max+(.013 if i==2 else .007),y,f'{z.raw_query_hits_max} hits',va='center',ha='left',fontsize=8.6,color=col,bbox=dict(fc='white',ec='none',pad=.1))
ax.set_yticks(range(4,-1,-1),['Released Δ','Parent S','Five actions','+ both singles','+ all singles'])
ax.set_xticks([.40,.45,.515,.55,.60],['40','45','51.5','55','60'])
ax.set_xlabel('Species-macro Top-1 (%)')
ax=axes[1,0]
tag(ax,'C','Action limits in training folds','Deployment OOF  ·  constrained species-macro F1')
a=inp('capacity/capacity').query('panel==4').set_index('policy').loc[['locked','veto_cap','full_cap']]
cols=['clean','degraded','mask25','snr10'];targets=[.232,.176,.150,.136]
b=a[cols].T.copy();b['goal']=targets;save(b.rename_axis('metric').reset_index(),'C')
for i,(metric,z) in enumerate(b.iterrows()):
 y=3-i
 ax.hlines(y,z.locked,z.full_cap,lw=2,color='#C7D7DC')
 ax.scatter(z.locked,y,c=navy,s=39,zorder=5)
 ax.scatter(z.veto_cap,y,s=40,marker='s',facecolors='white',edgecolors=gold,lw=1.5,zorder=4)
 ax.scatter(z.full_cap,y,s=46,marker='D',facecolors='white',edgecolors=green,lw=1.5,zorder=3)
 ax.vlines(z.goal,y-.27,y+.27,color=red,lw=1.3)
ax.set_yticks(range(3,-1,-1),['Clean','Degraded','Mask25','SNR10'])
ax.set(xlim=(.106,.345),ylim=(-.63,3.55),xlabel='Peak F1')
ax.set_xticks([.12,.16,.20,.24,.28,.32])
ax.legend(handles=[Line2D([],[],ls='',marker=m,mfc=fc,mec=c,label=l,ms=6) for l,m,c,fc in
 [('Locked','o',navy,navy),('Veto','s',gold,'white'),('Reselect','D',green,'white'),('Goal','|',red,red)]],
 frameon=False,loc='lower center',bbox_to_anchor=(.5,-.44),ncol=4,fontsize=8.8,handletextpad=.2,columnspacing=1.15)
ax=axes[1,1]
tag(ax,'D','Minimum changes to triage','25% allocation  ·  160 slots across four conditions')
v=inp('voi/edits');save(v[['replaced_slots','maximum_f1','constrained_maximum_f1','minimum_fp','both_pass']],'D')
ax.plot(v.replaced_slots,v.maximum_f1,lw=1.8,ls='--',color=grey,label='No FP cap')
ax.plot(v.replaced_slots,v.constrained_maximum_f1,lw=2,c=green,label='FP ≤ 576')
ax.scatter(0,v.iloc[0].maximum_f1,s=35,c=navy,zorder=4,clip_on=False)
ax.axhline(.198,lw=1.1,ls=(0,(4,3)),color=red)
z=v.query('both_pass==1').iloc[0]
ax.plot([17,17],[.162,z.constrained_maximum_f1],c=green,lw=.8,ls=':')
ax.scatter(z.replaced_slots,z.constrained_maximum_f1,s=46,facecolor='white',edgecolor=green,lw=1.5,zorder=5)
ax.annotate('17 replacements',(17,z.constrained_maximum_f1),xytext=(9.6,.174),bbox=dict(fc='white',ec='none',pad=.8),
 arrowprops=dict(arrowstyle='->',color=green,lw=.9),fontsize=9,color=green)
ax.text(.75,.1998,'Goal  0.198',color=red,size=9)
ax.set_xticks([0,4,8,12,17,20,24]);ax.set(xlim=(-.25,24.4),ylim=(.162,.211),xlabel='Replacements at fixed quota',ylabel='Highest attainable F1')
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.44),ncol=2,fontsize=8.8,frameon=False)
for ext in ['pdf','svg','png']:
 fig.savefig(F/('S1.'+ext),dpi=330 if ext=='png' else 300,facecolor='white',bbox_inches='tight',pad_inches=.18)
fig.savefig(F/'preview.png',dpi=102,bbox_inches='tight',pad_inches=.18)
plt.close(fig)

"""Method figure from a single deterministic, target-free view."""
from om import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import pandas as pd
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
F=O/'figures';blue='#233B56';green='#087F83';orange='#C45B27';grey='#51647A';light='#F2F6F8'
def plot():
 assert (L/'SEALED.json').exists()
 d=read(P/'core/f0.npz','i c name slots slot_valid prebias action y slot_center slot_kind logits')
 b=read(paths(str(d['name']))['shared'],'x m')
 j=np.flatnonzero((d['c']==2)&d['slot_valid'].all(1))[0]
 df=pd.concat([pd.DataFrame(dict(grid='IR',nu=np.arange(374,4002,2),intensity=np.where(b['m'][j],b['x'][j],np.nan))),
             *[pd.DataFrame(dict(grid=h,nu=np.arange(180,1430,2),intensity=d['slots'][j,l],utility=d['logits'][j,l])) for l,h in enumerate('KTABC')]],ignore_index=True)
 df['specimen']=meta()['ids'][d['i'][j]];df.to_csv(F/'Fig1_source.csv',index=False)
 fig=plt.figure(figsize=(12,7.15));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,12),ylim=(0,7.15));ax.axis('off')
 def txt(x,y,s,sz=9,col=blue,weight='normal',ha='left'):
  ax.text(x,y,s,size=sz,color=col,ha=ha,va='center',weight=weight)
 def box(x,y,w,h,fc,ec='none'):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.075',facecolor=fc,edgecolor=ec,lw=.85))
 def arrow(x,y,X,Y,color=grey):
  ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',lw=1.15,color=color,mutation_scale=11))
 def trace(x,y,w,h,v,color):
  q=fig.add_axes([x/12,y/7.15,w/12,h/7.15]);q.axis('off');q.plot(v,lw=.85,c=color);q.set_xlim(0,len(v)-1)
 txt(.25,6.82,'a   Inference from an observed infrared spectrum',13,blue,'bold')
 cols=[(.23,'01   Observations'),(3.04,'02   Separate proposals'),(6.28,'03   Shared menu'),(9.41,'04   One release')]
 for x,l in cols:txt(x,6.29,l,10,green,'bold')
 box(.22,4.29,2.44,1.65,light);txt(.36,5.68,'IR and validity mask',10,blue,'bold')
 trace(.36,4.76,2.16,.66,np.where(b['m'][j],b['x'][j],np.nan),green)
 txt(.36,4.51,'Masked patches  ·  cross-attention',8,grey)
 box(.22,2.32,2.44,1.73,light)
 txt(.36,3.76,'Training library',10,blue,'bold');txt(.36,3.41,'Restricted retrieval and alignment',8.2)
 txt(.36,3.08,'Observed peak   /   absent   /   unknown',7.6);txt(.36,2.76,'Signed co-occurrence graph',8.6)
 for y,h,l1,l2 in [(4.88,'K    Smooth parent','Masked quality and expert mixing','Predict two failure risks'),(3.59,'T    Whole-spectrum exchange','Protect strong peaks and cap losses','Rank T0 and T1 by gain and cost'),(2.3,'ADD    Single-peak generation','Score families, refine within ±8 cm⁻¹','Render nonnegative pseudo-Voigt lines')]:
  box(3.04,y,2.84,1.06,'#EAF5F3')
  txt(3.18,y+.81,h,9.3,green,'bold');txt(3.18,y+.5,l1,8.3);txt(3.18,y+.22,l2,8.3)
 for y in [5.42,4.12,2.87]:arrow(2.66,y,3.04,y);arrow(5.88,y,6.27,y)
 box(6.29,2.3,2.7,3.64,light)
 for l,h in enumerate('KTABC'):
  y=5.54-l*.635
  if l==d['action'][j]:box(6.39,y-.26,2.48,.53,'#DAF0ED',green)
  txt(6.53,y,h,10,blue,'bold');trace(6.78,y-.18,1.42,.37,d['slots'][j,l],green if l==d['action'][j] else grey)
  txt(8.73,y,f"{d['logits'][j,l]:.2f}",8,blue,'normal','right')
 txt(6.5,2.54,'Full-axis checks',8,grey);txt(8.71,2.54,'Utility',8,grey,'normal','right')
 arrow(9,4.13,9.39,4.13);box(9.42,2.3,2.36,3.64,'#F1F5F9')
 txt(9.56,5.64,'Neural arbitration',10,blue,'bold');txt(9.56,5.27,'Shared ADD value function',8.5);txt(9.56,4.99,'One T utility and fixed K = 0',8.5)
 txt(9.56,4.56,'Three-seed mean',9,green,'bold');txt(9.56,4.26,'Unique winner or keep K',8.5)
 trace(9.57,3.05,2.04,.87,d['y'][j],green)
 txt(9.56,2.75,'Relative Raman intensity',8.5);txt(9.56,2.52,'180–1428 cm⁻¹',8.5,grey)
 ax.plot([.23,11.77],[2.05,2.05],color='#B6C7D3',lw=.9)
 txt(.25,1.76,'b   Training and calibration only',12,orange,'bold')
 for x,w,l1,l2 in [(.24,3.48,'Grouped cross-fitting','Redetect and match each held-out proposal'),(4.09,3.66,'Expected species F1','Exact count recursion with three FP constraints'),(8.12,3.65,'Frozen readout and follow-up','Train-only offsets, calibration and IR remeasurement')]:
  box(x,.35,w,1.09,'#FBF1EA');txt(x+.15,1.085,l1,9.8,orange,'bold');txt(x+.15,.68,l2,8.25)
 for x in (3.72,7.75):arrow(x,.87,x+.37,.87,orange)
 for ext in ['pdf','svg','png']:fig.savefig(F/('Fig1_method.'+ext),dpi=330,facecolor='white')
 plt.close(fig)
 (F/'Fig1_caption.md').write_text('**Figure 1. Physics-guided proposal and release.** The first fold-zero Mask25 input with five available slots illustrates the deterministic path. Each ADD trace is a separate whole spectrum. Numbers are post-offset utilities. The outline marks the released choice. The shaded training operations use matched reference spectra only in their authorized scopes. The design is illustrated independently of the outcome. Data are in [Fig1_source.csv](Fig1_source.csv).',encoding='utf8')
if __name__=='__main__':plot()


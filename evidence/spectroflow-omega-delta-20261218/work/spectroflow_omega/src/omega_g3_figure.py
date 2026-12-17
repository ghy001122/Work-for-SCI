"""Figure 3, conditional recovery and localization. All examples are mechanism strata."""
import os
from omega_g3_uq import O,P,A,T,AX,read,scored_refs
from omega_kit import physics as ph
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
INK='#233B56';GREEN='#087F83';RED='#C45B27';GRAY='#687889';LINE='#d7e0e6'
F=O/'figures'

def funnel():
    a=pd.read_csv(A/'g3_add_menu.csv.gz')
    v=pd.read_csv(A/'g3_views.csv')
    d=v[v.c>0]
    safe=a[(a.success==1)&(a.valid==1)]
    def views(x):return len(x[['i','c']].drop_duplicates())
    actual=d[(d.slot>=2)&(d.gained>0)&(d.lost==0)&(d.delta_fp<=0)]
    issued=d[d.slot>=2][['i','c','family','kind']].rename(columns={'family':'k','kind':'arm'})
    join=issued.merge(safe,on=['i','c','k','arm'],how='inner',validate='one_to_one')
    assert views(join)<=len(actual)
    return pd.DataFrame(dict(label=['Any valid family','Top family, any arm','Top family, regressor','Published ADD'],
        n=[views(safe),views(safe[safe.top==1]),views(safe[(safe.top==1)&(safe.arm=='reg')]),views(join)],
        denominator=[len(d)]*4))

def case_rows(ids):
    # Median change refers to |TP change| in the entire impacted view.
    # For fixed-family arms the corresponding template defines the baseline.
    d=pd.read_csv(A/'g3_views.csv')
    change=ids.merge(d[['i','c','delta_tp']],on=['i','c'],validate='many_to_one')
    new=(change.omega>0)&(change.S==0)
    reg=change[new&(change.reg_only==1)]
    loss=change[(change.omega==0)&(change.S>0)]
    if len(reg):
        group=reg;kind='published_reg'
    else:
        group=change[new&(change.slot>=2)];kind='published_add'
    rows=[]
    if len(group):
        rows.append((kind,group.copy()))
    else:
        shift=pd.read_csv(A/'g3_shift_views.csv.gz',dtype={'gained':str})
        shift=shift[(shift.arm=='reg')&(shift.n_gained>0)].copy()
        shift['nu']=shift.gained.map(lambda s:int(str(s).split('|')[0]))
        rows.append(('fixed_reg',shift))
    rows.append(('lost',loss.copy()))
    examples=[]
    for category,t in rows:
        if not len(t):
            examples.append(dict(category=category,available=0))
            continue
        t['distance']=(t.delta_tp.abs()-t.delta_tp.abs().median()).abs()
        q=t.sort_values(['distance','specimen','c','nu']).iloc[0]
        f=int(q.fold);j=int(q.j)
        z=read(P/f'core/f{f}.npz','i c y S mu width height shift name family'.split())
        assert z['i'][j]==int(q.i)
        tr=scored_refs(dict(i=z['i'][j:j+1]),{f})[int(q.i)]
        s=z['S'][j];y=z['y'][j]
        g=np.full_like(y,np.nan)
        if category!='lost':
            from omega_upstream import paths
            cap=float(read(paths(str(z['name']))['shared'],['amp'])['amp'])
            k=int(q.family)
            m,w,h=(float(z[t][j,k]) for t in ('mu','width','height'))
            g=ph.render_line(s,m,w,h,cap)[0]
            if category=='fixed_reg':
                y=ph.render_line(s,q.mu,w,h,cap)[0]
        data=pd.DataFrame(dict(wn=AX,reference=np.where(tr.mask,tr.y,np.nan),S=s,template=g,output=y))
        examples.append(dict(category=category,available=1,fold=f,j=j,i=q.i,specimen=q.specimen,
            condition=q.condition,species=q.species,nu=int(q.nu),delta_tp=int(q.delta_tp),class_n=len(t)))
        data.to_csv(F/f'g3_example_{category}.csv',index=False)
    pd.DataFrame(examples).to_csv(F/'g3_examples.csv',index=False)
    return examples

def spectrum(ax,row,idx):
    if not row['available']:
        text='No published peak was lost' if row['category']=='lost' else 'No qualifying ADD gain'
        ax.text(.5,.53,text,ha='center',va='center',transform=ax.transAxes)
        ax.set_xticks([]);ax.set_yticks([]);return
    typ=row['category'];nu=row['nu']
    q=pd.read_csv(F/f'g3_example_{typ}.csv')
    left=max(180.,min(nu-35,1358));right=left+70
    v=q[(q.wn>=left)&(q.wn<=right)]
    lab={'lost':'Lost match','fixed_reg':'Fixed-family gain','published_reg':'Released shift gain','published_add':'Released ADD gain'}
    output='Fixed reg.' if typ=='fixed_reg' else 'Ω'
    ax.axvspan(nu-8,nu+8,color=GREEN,alpha=.07,lw=0)
    ax.axvline(nu,color=GRAY,lw=.75,ls=':')
    ax.plot(v.wn,v.reference,color=INK,lw=1,label='Reference')
    ax.plot(v.wn,v.S,color=GRAY,ls='--',lw=1.2,label='S')
    if typ!='lost':ax.plot(v.wn,v.template,color=RED,lw=1,ls='-.',label='Template')
    ax.plot(v.wn,v.output,color=RED if typ=='lost' else GREEN,lw=1.25,label=output)
    ax.set_xlim(left,right);ax.set_ylim(0,max(.1,np.nanmax(v[['reference','output','S','template']].to_numpy()))*1.47)
    ax.set_title(f'{idx}   {lab[typ]} · {row["species"]}',loc='left',pad=6)
    ax.set_xlabel('Raman shift (cm⁻¹)');ax.set_ylabel('Relative intensity')
    ax.legend(loc='upper left',ncol=2,frameon=False,handlelength=1.5,columnspacing=1.2,handletextpad=.5,
              borderaxespad=.2,fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(4))

def calibration_plot():
    bins=pd.read_csv(T/'g3_calibration.csv',dtype={'bin':str})
    pc=pd.read_csv(T/'g3_precision_coverage.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.85),layout='constrained')
    a.set_title('A   Reliability of detected peaks',loc='left')
    a.plot([0,1],[0,1],ls='--',lw=.9,color=GRAY)
    b.set_title('B   Precision by retained fraction',loc='left')
    for k,color,marker,label in [('clean',INK,'o','Clean'),('degraded',GREEN,'s','Degraded')]:
        v=bins[(bins.scope==k)&(bins.bin!='all')]
        a.plot(v.predicted,v.observed,lw=.7,color=color,alpha=.7)
        a.scatter(v.predicted,v.observed,s=8+.17*v.n,color=color,marker=marker,label=label)
        p=pc[pc.scope==k]
        b.plot(p.coverage,p.precision,color=color,marker=marker,lw=1.2,ms=3,label=label)
    a.set(xlabel='Predicted probability',ylabel='Observed match frequency')
    b.set(xlabel='Fraction of detections retained',ylabel='Precision among assessable peaks')
    for ax in [a,b]:
        ax.set(xlim=(-.025,1.025),ylim=(-.025,1.025))
        ax.grid(color=LINE,lw=.6)
        ax.legend(loc='lower right',frameon=False,fontsize=7)
    for ext in ('png','pdf','svg'):
        fig.savefig(F/f'g3_reliability.{ext}',dpi=360)
    plt.close(fig)
    (F/'g3_reliability_caption.md').write_text(
        '**Supplementary figure. Reliability of the peak existence score.** '
        '(A) Equal-width probability bins of 0.1. The area of the markers increases with the number of assessable predictions in a bin. '
        'Empty bins are omitted. The dashed line indicates perfect agreement. '
        '(B) A decreasing score cutoff retains increasing fractions of all full-axis detections. '
        'Ties are kept together. Precision uses the retained detections assessable within a reference segment, '
        'with the formal matching tolerance of 8 cm⁻¹. See tables/g3_calibration.csv and tables/g3_precision_coverage.csv.\n',
        encoding='utf8')

def draw():
    assert (O/'locks/SEALED.json').is_file()
    F.mkdir(exist_ok=True,parents=True)
    funnel_data=funnel();funnel_data.to_csv(F/'g3_funnel.csv',index=False)
    ids=pd.read_csv(A/'g3_reference_peaks.csv.gz');examples=case_rows(ids)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8.6,'axes.titleweight':'bold',
        'axes.labelsize':7.6,'axes.edgecolor':LINE,'axes.labelcolor':INK,'axes.titlecolor':INK,'text.color':INK,
        'xtick.color':GRAY,'ytick.color':GRAY,'xtick.labelsize':7.1,'ytick.labelsize':7.1,'axes.linewidth':.7,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axes=plt.subplots(3,2,figsize=(7.2,7.15),layout='constrained')
    fig.get_layout_engine().set(w_pad=.045,h_pad=.06,hspace=.045,wspace=.035)
    a,b,c,d,e,f=axes.ravel()
    a.set_title('A   Safe additions by selection stage',loc='left',pad=7)
    v=funnel_data.n.to_numpy();y=np.arange(4)
    a.barh(y,v,color=[INK,GRAY,RED,GREEN],height=.57);a.set_yticks(y,labels=funnel_data.label);a.invert_yaxis()
    right=max(v.max(),1);a.set_xlim(0,right*1.22)
    for j,count in enumerate(v):a.text(count+right*.02,j,str(count),va='center',fontsize=7.5)
    a.set_xlabel('Degraded views (out of 640)');a.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    b.set_title('B   Gains and losses against S',loc='left',pad=7)
    raw=pd.read_csv(A/'g3_views.csv');v=raw[raw.c>0]
    vv=v.groupby('c')[['gained','lost','delta_fp']].sum().reset_index()
    vv.to_csv(F/'g3_changes.csv',index=False)
    for j,col in enumerate(('gained','lost')):
        b.barh(y+(j-.5)*.31,vv[col],height=.26,color=[GREEN,RED][j],label=['Gained','Lost'][j])
    b.set_yticks(y,labels=['Mask10','Mask25','SNR20','SNR10']);b.invert_yaxis()
    b.set_xlabel('Reference matches');b.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    b.set_xlim(0,max(1,vv[['gained','lost']].max().max())*1.35)
    b.legend(frameon=False,loc='upper right',handlelength=1,handletextpad=.4,fontsize=7)
    c.set_title('C   Fixed family, same peak width and height',loc='left',pad=7)
    source=pd.read_csv(T/'shift.csv',dtype={'fold':str});z=source[source.fold=='all'].set_index('arm').loc[['template','half','full','reg']]
    z.to_csv(F/'g3_fixed.csv');x=np.arange(4)
    c.bar(x,z.continuous_mae,color=[GRAY,INK,INK,GREEN],width=.58)
    c.set_xticks(x,labels=['Template','Half','Full','Regressor'])
    c.set_ylabel('Center MAE (cm⁻¹)');c.set_ylim(0,max(1,z.continuous_mae.max())*1.24)
    for j,q in enumerate(z.continuous_mae):c.annotate(f'{q:.2f}',(j,q),ha='center',xytext=(0,3),textcoords='offset points')
    c.set_xlabel(f'Unique local reference (n = {int(z["unique"].iloc[0])})')
    d.set_title('D   Conditional position coverage',loc='left',pad=7)
    source=pd.read_csv(T/'uq.csv',dtype={'fold':str})
    u=source[(source.scope=='degraded')&(source.fold=='all')]
    u.to_csv(F/'g3_coverage.csv',index=False)
    for j,(track,label,color) in enumerate([('empirical','Main, per peak',GREEN),('split_matched','Split, per species',INK)]):
        sub=u[u.track==track].sort_values('level')
        d.bar(np.arange(2)+(j-.5)*.33,sub.coverage*100,width=.28,color=color,label=label)
    for j,nom in enumerate([80,90]):d.hlines(nom,j-.37,j+.37,color=RED,lw=1.1,ls='--')
    d.set_ylim(0,115);d.set_xticks([0,1],labels=['80%','90%']);d.set_yticks([0,25,50,75,100])
    d.set_xlabel('Nominal coverage');d.set_ylabel('Observed coverage (%)')
    d.legend(frameon=False,fontsize=7,ncol=2,handlelength=1,handletextpad=.5,columnspacing=1.1,loc='upper center',borderaxespad=.18)
    spectrum(e,examples[0],'E');spectrum(f,examples[1],'F')
    for ax in [a,b]:ax.grid(axis='x',color=LINE,lw=.6)
    for ax in [c,d]:ax.grid(axis='y',color=LINE,lw=.6)
    for ext in ('png','pdf','svg'):fig.savefig(F/f'Fig3_recovery.{ext}',dpi=360)
    plt.close(fig)
    calibration_plot()
    (F/'g3_caption.md').write_text(
        '**Figure 3. From a physically legal proposal to a reference match.** '
        '(A) A safe addition gains a match, keeps all original matches and adds no false peak. '
        'The first three counts describe any valid family, the highest-ranked family before displacement, and its regression arm. '
        'The final count includes all actually released ADD slots, so the bars need not be nested. '
        '(B) Reference identities gained or lost against the same-track parent. '
        '(C) Continuous center error on a common target set fixed before comparing renderings. Failed trials retain the template center for localization. '
        '(D) Main empirical coverage per matched prediction and conditional split coverage per species with at least one wide association. '
        'Dashed lines show the nominal levels. The joint split results including misses appear in Table 3. '
        '(E–F) Paired examples selected within the indicated event class by the median absolute view-level TP change, then specimen ID. '
        'The Laumontite gain came from a full physical shift under Mask25. The Fluoro-richterite loss followed a T1 replacement under SNR20. '
        'Shading denotes the ±8 cm⁻¹ matching tolerance.\n',
        encoding='utf8')
if __name__=='__main__':draw()

"""§20 publication figures. Run only after the prediction manifest and final score tables."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from render import AX,components

R=Path(__file__).resolve().parents[1]
T,K,S,F=R/'tables',R/'configs',R/'sealed',Path.cwd()/'replayed_psg/figures'
D=F/'source_data'
INK='#142d46'; GREY='#50667a'; GHOST='#dbe4e9'; TEAL='#007c71'; GOLD='#af5a16'
RED='#ae4055'; BLUE='#315d99'; SOFT='#edf5f6'
METHODS={'PSG':TEAL,'PhysRoute':INK,'Det':GOLD,'MLP':BLUE,'R1':'#707070','R2':RED,'D':'#9b88a7','Rule*':'#707070'}
CONDS=['mask10','mask25','snr20','snr10']
NAMES=['Mask 10%','Mask 25%','SNR 20 dB','SNR 10 dB']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':INK,'xtick.color':GREY,
    'ytick.color':GREY,'axes.edgecolor':GHOST,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titlecolor':INK,'axes.titleweight':'bold','text.color':INK,'svg.fonttype':'none','svg.hashsalt':'psg'})
caps=[]

def frame(no,title,sub,height=5.8):
    fig=plt.figure(figsize=(11,height),facecolor='white')
    fig.text(.044,1-.47/height,title,fontsize=16,weight='bold')
    fig.text(.044,1-.77/height,sub,fontsize=10.2,color=GREY)
    return fig

def finish(fig,no,caption):
    for fmt in ('png','svg'):
        fig.savefig(F/f'Fig{no}.{fmt}',dpi=275,bbox_inches='tight',pad_inches=.13,facecolor='white')
    plt.close(fig)
    caps.append(f'**Figure {no}.** '+caption)

def subtitle(a,s):
    a.set_title(s,loc='left',fontsize=11,pad=12)
    a.set_axisbelow(True)

def source(df,name):
    df.to_csv(D/(name+'.csv'),index=False)

def rows(df,primary=True):
    keep=df.point.eq('fp130')
    if primary:keep &= df.budget.eq('near')
    return df[keep].copy()

def fig1(samples):
    p=samples[samples.model.eq('PSG') & samples.condition.isin(CONDS)]
    flow=p.groupby('fold').agg(views=('sample_id','size'),edits=('edits','sum'),
        changed=('changed','sum'),gained=('gained','sum'),lost=('lost','sum')).reset_index()
    source(flow,'Fig1_activity')
    fig=frame(1,'From a routed spectrum to local peak proposals',
        'One measured IR spectrum and its support mask enter both paths. Reference Raman peaks supervise fitting only.',5.7)
    a=fig.add_axes([.018,.03,.964,.79]);a.axis('off');a.set_xlim(0,100);a.set_ylim(0,100)
    def box(x,y,w,h,head,body,c=INK,fill='#f1f5f8'):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.3,rounding_size=1.4',
            facecolor=fill,edgecolor='none',lw=.8,zorder=1))
        a.plot([x+.4,x+.4],[y+2,y+h-2],lw=2.7,color=c)
        a.text(x+1.6,y+h-4,head,fontsize=10,color=c,weight='bold',va='top')
        a.text(x+1.6,y+h-11,body,fontsize=9,va='top',linespacing=1.46)
    def arrow(x,y,x1,y1,c=GREY):
        a.add_patch(FancyArrowPatch((x,y),(x1,y1),arrowstyle='-|>',mutation_scale=12,
                                    lw=1.35,color=c,shrinkA=0,shrinkB=0))
    box(2,41,17,35,'Input','IR: 374–4000 cm⁻¹\n1,814 grid points\nMeasured support\nOne view at a time')
    box(24,66,26,31,'Frozen PhysRoute','D, R1 and R2 include 0.1 B\nOSA-Conformer + PO-FiLM\nSA-Delta + graph routing')
    box(56,66,17,31,'Anchor','One complete\nexpert spectrum\n625 grid points')
    box(24,21,26,34,'M1   Donor evidence','Top 8 + two band lists\n≤12 other species\n≤24 measured peak families',TEAL,'#e3f3f0')
    box(56,21,17,34,'M2   Queries','Visible IR context\nDonor attention\nSet interactions',TEAL,'#e3f3f0')
    box(79,21,19,34,'M3   Renderer','Score × area\nShift ≤12 cm⁻¹\nFixed donor width',TEAL,'#e3f3f0')
    box(79,66,19,31,'Protected output','Sequential additions\nAnchor-peak veto\nNo rescaling',BLUE,'#eaf0f9')
    arrow(19.4,65,23.5,80);arrow(19.4,48,23.5,38,TEAL)
    arrow(50.5,81,55.5,81);arrow(73.5,81,78.5,81)
    arrow(50.5,38,55.5,38,TEAL);arrow(73.5,38,78.5,38,TEAL)
    arrow(64.5,65.4,64.5,55.5);arrow(88,55.5,88,65.4,TEAL)
    a.plot([10,10,64.5,64.5],[40.5,15,15,19],c=GREY,lw=1.2)
    arrow(64.5,18,64.5,20.6)
    a.text(36,11,'Direct IR features and explicit visibility',color=GREY,ha='center',fontsize=9)
    a.text(2,2,f"Four degradations  /  {len(p)} views     ·     {int(p.edits.sum())} added components     ·     "
           f"{int(p.changed.sum())} changed spectra     ·     {int(p.gained.sum())} gains and {int(p.lost.sum())} losses",
           color=TEAL,weight='bold',fontsize=10)
    finish(fig,1,'Frozen routing and the tested PSG branch. The selected add-only extension was enabled after inner selection on folds 2 and 3. The output is the anchor whenever a fold is inactive or no operation survives thresholding and peak protection. The annotation counts deployed changes on four degraded views at fp130, near budget. Fitting-side LP proxies do not replace the final anchor.')

def fig2(summary,paired):
    g=summary[summary.condition.eq('degraded_mean') & summary.model.isin(METHODS)].copy()
    g=g[g.budget.eq('near')|g.model.isin(['PSG','MLP','Det'])]
    source(g,'Fig2_operating_points')
    p=paired[(paired.model=='PSG')&(paired.reference=='PhysRoute')&(paired.metric=='macro_f1')]
    p=p[p.condition.isin(CONDS+['degraded_mean'])].copy()
    source(p,'Fig2_effects')
    r=p.set_index('condition');q=r.loc['degraded_mean']
    ylabels=['All degradations',*NAMES,*[f'Fold {i}' for i in range(4)]]
    dots=[q.delta,*r.loc[CONDS].delta,*[q[f'fold{i}'] for i in range(4)]]
    fig=frame(2,'Peak recovery at the observed false-peak cost',
              'Four degradations, 88 species and 640 views. Budgets were set on the opposite half of each held-out fold.',5.9)
    a=fig.add_axes([.09,.175,.35,.58]);b=fig.add_axes([.638,.175,.318,.58])
    subtitle(a,'a    Locked operating points');subtitle(b,'b    PSG minus PhysRoute, near budget')
    a.grid(True,color=GHOST,lw=.6);b.grid(True,axis='x',color=GHOST,lw=.6)
    for _,d in g.sort_values(['actual_fp','tp']).iterrows():
        a.scatter(d.actual_fp,d.tp,s=50,marker='o' if d.budget=='near' else 's',zorder=3,
            c=METHODS[d.model] if d.budget=='near' else 'white',edgecolor=METHODS[d.model],lw=1.4)
    # Combined labels for exactly coincident operating points.
    labs=[]
    for (x,y),d in g.groupby(['actual_fp','tp']):
        tags=[str(x.model)+('†' if x.budget=='strict' else '') for _,x in d.iterrows()]
        label='\n'.join(' / '.join(tags[k:k+2]) for k in range(0,len(tags),2))
        labs.append((x,y,label))
    a.margins(.2,.16);a.set_xlabel('False peaks per spectrum (species mean)');a.set_ylabel('True peaks, pooled count')
    a.xaxis.set_major_locator(MaxNLocator(5));a.yaxis.set_major_locator(MaxNLocator(6,integer=True))
    fig.canvas.draw()
    xy=a.transData.transform([(x,y) for x,y,_ in labs]);xa=a.transAxes.inverted().transform(xy)
    occupied=[]
    for (x,y,lab),(xx,yy) in zip(labs,xa):
        w=max(map(len,lab.splitlines()))*.018;h=.048*len(lab.splitlines())
        def cost(pos):
            u,v=pos
            bounds=(u,w+u,v-h/2,v+h/2)
            edge=(max(0,.02-u)+max(0,u+w-.98)+max(0,.02-v+h/2)+max(0,v+h/2-.98))*30
            overlap=sum(1 for l,r,t,z in occupied if u<r+.02 and u+w>l-.02 and v+h/2>t-.01 and v-h/2<z+.01)
            collides=sum(u-.04<u0<u+w+.04 and v-h/2-.04<v0<v+h/2+.04 for u0,v0 in xa)
            return edge+10*overlap+5*collides+((u+w/2-xx)**2+(v-yy)**2)**.5
        u,v=min(((u,v) for u in np.arange(.02,.97,.025) for v in np.arange(.02,.99,.035)),key=cost)
        occupied.append((u,w+u,v-h/2,v+h/2))
        a.annotate(lab,(x,y),xytext=(u,v),textcoords='axes fraction',va='center',ha='left',
                   fontsize=8.2,bbox=dict(facecolor='white',pad=.5,edgecolor='none',alpha=.95),
                   arrowprops=dict(arrowstyle='-',lw=.8,color=GREY,shrinkB=5))
    b.axvline(0,color=GREY,lw=.9)
    b.axhline(4.5,color=GHOST,ls='--',lw=1.)
    for j,x in enumerate(dots):
        color=TEAL if x>=0 else RED
        if j<5:
            rec=r.loc[(['degraded_mean']+CONDS)[j]]
            b.plot([rec.lo,rec.hi],[j,j],lw=1.9,color=color,solid_capstyle='round')
        b.scatter(x,j,c=color,marker='D' if j==0 else ('s' if j>4 else 'o'),s=36,zorder=4)
    b.set_yticks(np.arange(9),ylabels);b.set_ylim(8.65,-.65);b.set_xlabel('Difference in species-macro peak F1')
    b.tick_params(axis='y',length=0);b.xaxis.set_major_locator(MaxNLocator(4))
    lim=max(abs(b.get_xlim()[0]),abs(b.get_xlim()[1]),.002);b.set_xlim(-lim,lim)
    fig.text(.045,.039,'† Strict calibration budget. Unmarked points use near calibration or fixed references. Bars: paired 95% species intervals.',fontsize=9,color=GREY)
    finish(fig,2,'Actual paired operating points, not an interpolated performance curve. The abscissa averages false peaks within species, whereas true peaks are integer totals. Intervals resample species within folds (10,000 paired draws). Per-fold points are descriptive. Repeated development and single-seed fitting rule out independent confirmation.')
def choose_cases(c,a):
    g=c[(c.gained==1)&(c.outside==1)&(c.category=='direct')&(c.donor_count>=2)&(c.d_fp<=0)].copy()
    by=['sample_id','condition']
    lost=c.groupby(by).lost.sum()
    if not g.empty:
        g=g[[lost.loc[(x.sample_id,x.condition)]==0 for x in g.itertuples()]]
    def center(d,col):
        return d.loc[(d[col]-d[col].median()).abs().sort_values(kind='stable').index[0]]
    if not g.empty:
        candidate=center(g,'error');label='Direct multi-donor hit'
    else:
        h=c[c.outside.eq(1)]
        if not h.empty:
            candidate=center(h,'error');label='Other outside-three hit'
        else:
            h=c[c.gained.eq(1)]
            if not h.empty:
                candidate=center(h,'error');label='Other gain'
            else:
                h=c[(c.miss_reason.notna()) & c.mu.notna()].copy()
                h['gap']=(h.mu-h.ref).abs()
                h=h.sort_values(['gap','score'],ascending=[True,False],kind='stable')
                candidate=h.iloc[0];label='No gains: nearest missed reference'
    matched=c[(c.condition==candidate.condition)&(c.lost==1)]
    miss=a[(a.condition==candidate.condition)&(a.d_fp>0)&(a.accepted==1)&a.ref.isna()]
    if len(matched):
        e=matched.copy();e['gap']=(e.anchor_pos-e.ref).abs()
        failure=center(e,'gap');label2='Lost anchor hit'
    elif len(miss):
        failure=center(miss,'area');label2='Added false peak' if failure.independent else 'View with extra false peaks'
    else:
        h=c[(c.condition==candidate.condition)&(c.sample_id!=candidate.sample_id)&c.mu.notna()&c.miss_reason.notna()].copy()
        h['gap']=(h.mu-h.ref).abs()
        failure=center(h,'gap');label2='Other miss in same condition'
    return [(candidate,label),(failure,label2)],len(g),len(matched),len(miss)

def fig3(c,a):
    cases,ng,nl,nf=choose_cases(c,a)
    diagnostic=not c.gained.any()
    if diagnostic:
        rec=pd.read_csv(T/'validation_edits.csv').query('method=="PSG" and species=="Heulandite-Ca"').iloc[0]
        val=rec.copy()
        val['ref']=float(rec.gained.split(':')[0]);val['d_tp']=rec.netTP;val['d_fp']=rec.netFP
        val['reason']='accepted';val['tau']=rec.threshold
        h=c[(c.condition==rec.condition)&c.mu.notna()&c.miss_reason.notna() & (c.score>0)].copy()
        if h.empty:h=c[(c.condition==rec.condition)&c.mu.notna()&c.miss_reason.notna()].copy()
        h['gap']=(h.mu-h.ref).abs()
        miss=h.sort_values(['gap','score'],ascending=[True,False],kind='stable').iloc[0]
        cases=[(val,'Inner validation only: recovered peak'),(miss,'Formal fold: nearest missed reference')]
    with np.load(R.parent/'rpa-former-20261212/cache/inputs2026.npz',allow_pickle=False) as v:
        x,y,m,ym=(v[k] for k in ('x','y','mask','ym'))
    fig=frame(3,'Local evidence and the released spectrum',
       ('Formal PSG: zero gains and zero changed spectra in 640 degraded views. The left example is a training-side diagnostic.' if diagnostic else
        f'Eligible direct multi-donor gains: {ng}.  Same-condition lost hits: {nl}.  Unmatched proposals in views with excess false peaks: {nf}.'),6.7)
    records=[]; labels=[]
    for j,(candidate,label) in enumerate(cases):
        key=f"pub{int(candidate.fold)}_0"
        case=candidate.sample_id
        condition=candidate.condition
        ic=1+CONDS.index(condition)
        stream=3
        if diagnostic and j==0:
            from render import release
            stream=1
            key='val2'
            with np.load(R/'cache/val2_m1.npz',allow_pickle=False) as pack:
                z={k:pack[k] for k in ('ids','c','i','anchor')}
            n=np.flatnonzero((z['ids']==case)&(z['c']==ic))[0];i=int(z['i'][n])
            with np.load(R/'cache/val2_m1.npz') as d,np.load(R/'cache/val2_PSG_e8.npz') as pr:
                anchor=z['anchor'][n];initial=anchor
                published,act,_=release(anchor,pr['mu'][n],d['w'][n],pr['area'][n],pr['score'][n],
                      candidate.tau,d['valid'][n])
                matched=int(candidate.family)
                assert act[matched] and act.sum()==1
                delta=published-anchor
                mu=candidate.ref
                member=int(d['member_ok'][n,matched].sum())
                centers=d['members'][n,matched,d['member_ok'][n,matched],0]
        else:
          with np.load(S/(key+'.npz'),allow_pickle=False) as d:
            n=np.flatnonzero((d['ids']==case)&(d['c']==ic))[0];i=int(d['i'][n])
            anchor=d['anchor'][n];published=d['PSG_near_y'][n]
            initial=d['PSG_near_initial'][n] if 'PSG_near_initial' in d else anchor
            ids=np.flatnonzero(d['PSG_near_accepted'][n])
            delta=components(d['PSG_mu'][n,ids],d['w'][n,ids],d['PSG_area'][n,ids]).sum(0)
            mu=candidate.ref if pd.notna(candidate.ref) else candidate.mu
            if not np.isfinite(mu):raise RuntimeError('Missing case centre')
            matched=int(candidate.family) if pd.notna(candidate.family) else None
            member=int(d['member_ok'][n,matched].sum()) if matched is not None else 0
            centers=d['members'][n,matched,d['member_ok'][n,matched],0] if matched is not None else []
        l=.071+j*.493;wd=.396
        ir=fig.add_axes([l,.60,wd,.13]);ram=fig.add_axes([l,.22,wd,.32],sharex=ir)
        irpos=np.arange(374,4002,2)
        X=np.where(m[ic,i],x[stream,ic,i],np.nan)
        lane=np.full(625,np.nan);lane[AX>=374]=X[:int((AX>=374).sum())]
        start=max(180.,min(1428-180.,mu-90));end=start+180
        ir.plot(AX,lane,color=BLUE,lw=1.5)
        ir.fill_between(AX,0,1,where=np.isnan(lane),step='mid',color=GHOST,alpha=.65,transform=ir.get_xaxis_transform())
        ir.set_xlim(start,end);ir.tick_params(labelbottom=False)
        if not np.isfinite(lane[(AX>=start)&(AX<=end)]).any():
            ir.text(.5,.53,'No local IR support',ha='center',va='center',transform=ir.transAxes,color=GREY)
            ir.set_yticks([])
        else:
            low,high=np.nanpercentile(lane[(AX>=start)&(AX<=end)],[0,100])
            pad=max((high-low)*.14,.01)
            ir.set_ylim(low-pad,high+pad)
            ir.yaxis.set_major_locator(MaxNLocator(3))
        ir.set_ylabel('IR')
        ir.set_title(f"{'ab'[j]}    {label}",loc='left',pad=27,fontsize=10.6)
        ir.text(.001,1.12,f"{candidate.species}  ·  {str(case).replace('pair-','')}  ·  {NAMES[ic-1]}",
                fontsize=9,color=GREY,transform=ir.transAxes)
        truth=np.where(ym[i],y[i],np.nan)
        shown=(AX>=start)&(AX<=end)
        ram.axvspan(mu-8,mu+8,color='#faf1d9',zorder=-1)
        ram.plot(AX,truth,lw=1.5,color=INK,label='Measured Raman')
        ram.plot(AX,published,color=TEAL,lw=2.1,label='Released PSG')
        ram.plot(AX,anchor,color=GOLD,lw=1.4,ls='--',label='Original anchor')
        ram.fill_between(AX,0,delta,color=TEAL,alpha=.22,label='Accepted lines')
        if np.any(anchor!=initial):
            ram.fill_between(AX,initial,anchor,color=RED,alpha=.28)
        if len(centers):
            ram.scatter(centers,np.full(len(centers),.965),s=27,color=BLUE,marker='|',
                      transform=ram.get_xaxis_transform(),clip_on=True,zorder=4)
        ram.set_xlim(start,end)
        peak=max(np.nanmax(np.r_[truth[shown],published[shown],.12]),.12)
        ram.set_ylim(-.025*peak,1.18*peak)
        ram.set_ylabel('Relative intensity')
        ram.set_xlabel('Wavenumber (cm⁻¹)')
        ram.xaxis.set_major_locator(MaxNLocator(5,integer=True));ram.yaxis.set_major_locator(MaxNLocator(4))
        d_tp=int(candidate.d_tp); d_fp=int(candidate.d_fp)
        ram.text(0,-.39,f"Donor species: {member}   /   view ΔTP {d_tp:+d}, ΔFP {d_fp:+d}",fontsize=9.2,color=GREY,
                 transform=ram.transAxes)
        records.append(pd.DataFrame(dict(case=j,key=key,row=n,sample_id=case,condition=condition,
                     centre=mu,nu=AX,visible_ir=lane,anchor=anchor,measured=truth,accepted_delta=delta,suppressed=anchor-initial,
                     published=published,shown=shown)))
        labels.append(dict(case=j,label=label,sample_id=case,condition=condition,centre=mu,donors=member,
                        donor_centres=';'.join(str(v) for v in centers),d_tp=d_tp,d_fp=d_fp,
                        family=matched,reason=candidate.reason,score=candidate.score,tau=candidate.tau))
    handles,names=ram.get_legend_handles_labels()
    handles.append(Line2D([],[],marker='|',ls='',color=BLUE,markersize=9))
    fig.legend(handles,names+['Donor centres'],ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,.005),fontsize=9)
    source(pd.concat(records),'Fig3_spectra');source(pd.DataFrame(labels),'Fig3_cases')
    finish(fig,3,'Panel a shows the inner validation Heulandite-Ca case (fold 2, epoch 8, Mask10): two donor species supported a proposal that recovered a 608 cm⁻¹ peak. It is not a formal gain. Panel b shows a missed formal reference under Mask10, selected by minimum distance to a modelled centre, then maximum existence score. Shading marks ±8 cm⁻¹. The IR trace omits unsupported samples. The dashed anchor overlies the unchanged formal output.' if diagnostic else 'Examples from sealed fp130 near-budget outputs. A shaded band marks ±8 cm⁻¹ around the reference or unmatched proposal. The IR trace omits unsupported samples. Multi-donor gains require direct attribution, no lost anchor hits and no additional false peaks; use the median absolute error, or show the nearest remaining miss if gains are absent. Failures use the same condition, prioritising losses, then unmatched accepted lines in views with more false peaks. View-level count differences are not individual line effects. Coincident spectra are overplotted.')

def fig4(c):
    c=c.copy()
    c['group']=np.where(c.history==0,'Never reached','Reached elsewhere')
    by=['sample_id','segment','index']
    identity=c.groupby(by,as_index=False).agg(group=('group','first'),views=('ref','size'),
        gains=('gained','sum'),losses=('lost','sum'),outside=('outside','sum'),keep=('keep','sum'))
    assert identity.views.eq(4).all()
    labels=['Never reached','Reached elsewhere']
    groups=[]
    for k in labels:
        x=identity[identity.group==k]
        groups.append(dict(group=k,n=len(x),gained=(x.gains>0).sum(),lost=(x.losses>0).sum(),
                          outside=(x.outside>0).sum(),retained=(x.keep>0).sum(),
                          never_hit=((x.keep+x.gains)==0).sum(),gain_occurrences=x.gains.sum()))
    counts=pd.DataFrame(groups)
    source(counts,'Fig4_identities')
    source(identity,'Fig4_membership')
    reasons={'no_edge':'No candidate in range','reachable_not_generated':'Candidate not released',
             'merged':'Merged into old peak','veto':'Protection veto',
             'generated_not_detected':'No detection after release','generated_unmatched':'Detection not matched'}
    miss=c[c.miss_reason.notna()].groupby(['miss_reason','group']).size().unstack(fill_value=0)
    miss=miss.reindex(index=list(reasons),columns=labels,fill_value=0)
    source(miss.reset_index(),'Fig4_missed_views')
    fig=frame(4,'Which reference peaks remained out of reach?',
            'The same measured peak is tracked across four degradations. A peak reached elsewhere may still be missed in a given view.',5.7)
    a=fig.add_axes([.154,.22,.29,.51]);b=fig.add_axes([.695,.22,.255,.51])
    subtitle(a,'a    Distinct peak identities');subtitle(b,'b    Missed peak occurrences')
    colors=[BLUE,TEAL]
    fields=['retained','gained','outside','lost','never_hit']
    yy=np.arange(len(fields))
    names=['Retained','Gained','Outside three','Lost','Never hit by PSG']
    offsets=[-.16,.16]
    scaled=max(counts[fields].values.max(),1)
    for j,line in counts.iterrows():
        v=line[fields].astype(int).values
        a.barh(yy+offsets[j],v,height=.29,color=colors[j],label=f"{line.group} (n = {line.n})")
        for idx,num in enumerate(v):a.text(num+.023*scaled,idx+offsets[j],str(num),va='center',fontsize=8.5,color=colors[j])
    a.set_yticks(yy,names);a.invert_yaxis();a.set_xlim(0,scaled*1.2);a.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    a.set_xlabel('Peak identities')
    v=np.arange(len(miss));total=miss.sum(axis=1).to_numpy();scale=max(1,max(total))
    for j in range(2):
        b.barh(v,miss.iloc[:,j],left=0 if j==0 else miss.iloc[:,0],height=.53,color=colors[j])
    for j,num in enumerate(total):b.text(num+.026*scale,j,str(num),va='center',fontsize=9)
    b.set_yticks(v,list(reasons.values()),fontsize=9);b.set_xlim(0,scale*1.23)
    b.set_xlabel('Missed peak occurrences');b.xaxis.set_major_locator(MaxNLocator(4,integer=True));b.invert_yaxis()
    for x in (a,b):x.tick_params(axis='y',length=0)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.035),frameon=False,ncol=2)
    finish(fig,4,'Groups are assigned only after sealing, from the number of views with a hit by at least one of D, R1 or R2. “Never reached” means zero such views. Each left-hand category is counted at most once per specimen, segment and index; categories overlap across views. The right panel partitions unmatched reference occurrences, not independent reference peaks. Candidate range is geometric, not evidence of detectable amplitude.')

def subset(path):
    return pd.concat([rows(v[v.model.eq('PSG') & v.condition.isin(CONDS)]) for v in pd.read_csv(path,chunksize=20000,low_memory=False)],ignore_index=True)

def main():
    assert len(json.loads((K/'SEALS.json').read_text())['files'])==8
    D.mkdir(parents=True,exist_ok=True)
    samples=rows(pd.read_csv(T/'samples.csv'))
    summary=rows(pd.read_csv(T/'summary.csv'),False)
    paired=rows(pd.read_csv(T/'paired.csv'))
    c=subset(T/'peak_changes.csv');a=subset(T/'peak_actions.csv.gz')
    join=['sample_id','condition']
    missing=[x for x in ['d_tp','d_fp'] if x not in a]
    if missing:
        a=a.merge(samples[samples.model.eq('PSG')][join+missing],on=join,validate='many_to_one')
    fig1(samples);fig2(summary,paired);fig3(c,a);fig4(c)
    (F/'CAPTIONS.md').write_text('# PhysRoute-Former-PSG | Figure legends\n\n'+'\n\n'.join(caps)+'\n',encoding='utf8')
    print('Figure source tables:',len(list(D.glob('Fig*.csv'))))

if __name__=='__main__':main()

from finish import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F=Path('replayed_physroute/figures'); S=F/'source_data'; S.mkdir(parents=True,exist_ok=True)
ink='#132f44';teal='#007970';orange='#bd4a19';gold='#bf8123';gray='#607487';blue='#3867a2';cols=[gray,teal,orange,blue,gold,ink]
mpl.rcParams.update({'font.size':9,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdcbd0','text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'legend.frameon':False,'svg.fonttype':'none','svg.hashsalt':'physroute'})
labels=['Clean','Mask10','Mask25','SNR20','SNR10'];arms=['D','R1','R2','Rule','PhysRoute'];pal=[gray,blue,gold,'#794792',teal]
def savefig(fig,n):
    for ext in ['png','svg']:fig.savefig(F/('Fig%d.'%n+ext),dpi=320,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def section(n,label):
    d=rd(label);d=d[d.point=='fp130'] if 'point' in d else d;d.to_csv(S/('Fig%d_'%n+label+'.csv'),index=False);return d
def architecture():
    fig,ax=plt.subplots(figsize=(13,6));ax.set(xlim=(0,13),ylim=(0,6));ax.axis('off');b=pd.read_csv(P/'figures/source_data/Fig1_blocks.csv')
    for i,x,y,w,h,label in b.itertuples():
        c=orange if i>=8 else (ink if i in (0,2,4) else teal);ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.095',ec=c,fc=c+'0c',lw=1.3));ax.text(x+w/2,y+h/2,label,ha='center',va='center',color=c,weight='bold',fontsize=9,linespacing=1.5)
    def arr(x,y,X,Y,c=gray,sty='-'):
        ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=c,ls=sty,lw=1.3,shrinkA=4,shrinkB=4))
    ax.text(0,5.77,'PhysRoute-Former   /   From an observed IR spectrum to a single Raman candidate',fontsize=15,weight='bold');ax.text(0,5.35,'INFERENCE     •     All three physical candidates are computed. Only the selected spectrum is emitted.',color=gray)
    for j in range(3):
        y=4.545-j*1.14;arr(2.29,y,2.79,y);arr(5.11,y,5.71,3.405+.49*(1-j))
    arr(7.79,3.4,8.32,3.4);arr(10.38,3.4,10.92,3.4);ax.plot([0,12.9],[1.52,1.52],color=gray,ls=':');ax.text(0,1.11,'TRAINING ONLY',weight='bold',color=orange);arr(3.88,.415,4.43,.415,orange);arr(7.59,.415,8.32,.415,orange);arr(9.3,.79,9.3,2.45,orange,'--');savefig(fig,1)
def mechanism():
    fig,axs=plt.subplots(3,2,figsize=(12,9.2),layout='constrained');a,b,c,d,e,f=axs.flat
    dat=corpus();m=np.asarray(dat['mask']);u=pd.DataFrame({'ir_cm':IR,**{n:m[i].mean(0) for i,n in enumerate(COND[:3])}});u.to_csv(S/'Fig2_visibility.csv',index=False)
    for i,n in enumerate(COND[:3]):a.step(IR,u[n]+1.25*(2-i),color=cols[i])
    a.set(yticks=[.5,1.75,3],yticklabels=labels[:3][::-1],xlabel='IR wavenumber (cm⁻¹)   |   observed fraction, 0–1 per lane',xlim=(374,4000));a.axvspan(374,1428,color=teal,alpha=.06);a.set_title('a   Available IR support across 160 specimens')
    v=section(2,'mechanism_cross_replay');nm=['D','X00','X10','X11'];w=v[v.model.isin(nm)].groupby(['condition','model','fold']).mean(numeric_only=True).reindex(pd.MultiIndex.from_product([COND[1:3],nm,range(4)]));t=w[['term%d'%j for j in range(7)]].values.T;l=np.abs(t).max();im=b.imshow(t,aspect='auto',cmap='RdBu_r',vmin=-l,vmax=l);names=['D','R0a','X10','R1'];b.set(xticks=np.arange(8)*4+1.5,xticklabels=names*2,yticks=range(7),yticklabels=['T%d'%i for i in range(7)],xlabel='Mask10                                      Mask25');b.axvline(15.5,c=ink);b.set_title('b   Mean log-amplitude terms by fold (0–3 within block)');fig.colorbar(im,ax=b,shrink=.74)
    h=section(2,'cross_scores').query('subset=="common"').set_index(['condition','model']);xx=np.arange(4)
    for j,k in enumerate(COND[1:3]):
        q=h.loc[k].loc[nm];clr=[teal,orange][j];x=xx+(.36*j-.18);c.bar(x,q.low*100,.34,color=clr);c.bar(x,q.high*100,.34,bottom=q.low*100,color=clr,hatch='////',edgecolor='white');d.bar(x,q.tp,.34,color=clr);e.bar(x,q.zero_rate*100,.34,color=clr);f.plot(range(4),h.loc[k].loc[['X00','X01','X10','X11']].macro_f1,'o-',c=clr,label=labels[j+1]);
    for a,ttl,y in [(c,'c   Amplitude clipping (hatched: upper bound)','Specimens (%)'),(d,'d   Matched peaks out of 794','True positives'),(e,'e   No predicted peaks','Species mean (%)'),(f,'f   Retrieval × amplitude intervention','Macro F1')]:a.set_xticks(xx,names);a.set_title(ttl);a.set_ylabel(y);a.set_ylim(bottom=0);a.margins(y=.18)
    for a in (d,e):
        for bars in a.containers:a.bar_label(bars,fmt='%.0f',fontsize=8,padding=2)
    f.set_xticks(xx,['J0 a0','J0 a1','J1 a0','J1 a1']);f.legend();savefig(fig,2)
def decisions():
    fig=plt.figure(figsize=(14,10),layout='constrained');grid=fig.add_gridspec(3,6,height_ratios=[1,.9,1.15]);axes=[fig.add_subplot(grid[0,j:j+2]) for j in range(0,6,2)];v=section(3,'diversity_means');r=section(3,'routing_effects').query('reference=="Rule"').set_index('condition').loc[list(COND)];x=np.arange(5)
    for j,(a,col,ttl) in enumerate(zip(axes,['rms','amp_abs','switch_rate'],['a   RMS spectral difference','b   Absolute amplitude difference','c   Actual routing vs rule'])):
        if j<2:
            for i,(k,g) in enumerate(v.groupby('pair')):a.plot(x,g.set_index('condition').loc[list(COND),col],'o-',c=cols[i],label=k)
            a.legend(ncol=3,loc='upper center',fontsize=8);a.set_ylim(0,a.get_ylim()[1]*1.22)
        else:
            y=0
            for arm,color in zip(arms[:3],pal):a.bar(x,r['use_'+arm],bottom=y,color=color,label=arm);y+=r['use_'+arm]
            a.plot(x,r.changed,'-o',color=ink,label='Changed');a.set_ylim(0,198);a.legend(ncol=4,loc='upper center',fontsize=8,columnspacing=.7)
        a.set_xticks(x,labels);a.set_title(ttl)
    a=fig.add_subplot(grid[1,:2]);a.plot(x,r.mean_regret,'o-',c=teal,label='PhysRoute');a.plot(x,r.control_regret,'s--',c=gray,label='Rule');a.set_xticks(x,labels);a.set_title('d   Mean utility regret');a.legend()
    delta=section(3,'paired_species').query('population=="internal" and reference=="Rule"');a=fig.add_subplot(grid[1,2:]);t=delta.pivot(index='species',columns='condition',values='macro_f1')[list(COND)];l=t.abs().max().max();im=a.imshow(t.values.T,aspect='auto',cmap='BrBG',vmin=-l,vmax=l,interpolation='nearest');a.set_yticks(x,labels);a.set_title('e   Species ΔF1  /  PhysRoute minus rule');a.set_xlabel('88 species in alphabetical order');fig.colorbar(im,ax=a,shrink=.85)
    dm=t.mask25;rows=[];reps={};used=[];q=rd('route_decisions').query('point=="fp130" and condition=="mask25" and reference=="Rule"');y=release(loadpub(0));dat=corpus();axs=[fig.add_subplot(grid[2,i:i+2]) for i in range(0,6,2)]
    for j,g in [(0,dm[dm>0]),(2,dm[dm<0]),(1,dm)]:
        if g.empty:continue
        name=(g-g.median()).abs().drop(used,errors='ignore').sort_index().sort_values(kind='stable').index[0];used.append(name);u=q[q.species==name];row=u.assign(df=(u.net_tp-u.net_tp.mean()).abs()).sort_values(['df','sample_id']).iloc[0];reps[j]=row
    for j,(a,ttl) in enumerate(zip(axs,['f   Improvement','g   Overall median','h   Decline'])):
        a.set_title(ttl+'  /  Mask25');a.set_xlim(180,1428);a.set_ylim(-.045,1.28);a.set_xlabel('Raman shift (cm⁻¹)')
        if j not in reps:a.text(.5,.5,'No species with ΔF1 > 0\n0 / 88',transform=a.transAxes,ha='center',va='center',size=12,color=gray);continue
        row=reps[j];i=int(row['index'])%160;assert dat['ids'][i]==row.sample_id
        true=dat['y'][i];mask=dat['ym'][i].astype(bool);tr=truth(i);pp=y['PhysRoute'][320+i];rr=y['Rule'][320+i];hp=set(hits(i,pp));hr=set(hits(i,rr));pk={int(RAMAN[b]) for _,_,ix in tr.sections for b in ix};x=np.asarray(RAMAN)
        for line,clr,lab,st in [(true,ink,'Measured','-'),(rr,orange,'Rule','--'),(pp,teal,'PhysRoute','-')]:a.plot(x,np.where(mask,line,np.nan),st,c=clr,lw=1.25,label=lab)
        for w in pk:a.scatter(w,true[x==w]+.04,c=teal if w in hp-hr else orange if w in hr-hp else gray,marker='^' if w in hp-hr else 'v' if w in hr-hp else '|',s=44,zorder=9)
        a.text(.025,.95,'%s   /   %s   /   ΔF1 %+.3f\n%s %s vs %s %s   •   %s'%(row.species,row.sample_id[5:],dm[row.species],row.selected,row.chosen_donor[5:],row.control,row.control_donor[5:],row.fallback),transform=a.transAxes,va='top',fontsize=8.4);a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,.85),fontsize=8)
        rows.append(pd.DataFrame(dict(case=ttl,species=row.species,sample_id=row.sample_id,delta=dm[row.species],wavenumber=x,mask=mask,measured=true,rule=rr,physroute=pp,peak=np.isin(x,list(pk)),gained=np.isin(x,list(hp-hr)),lost=np.isin(x,list(hr-hp)),selected=row.selected,donor=row.chosen_donor,control=row.control,ref_donor=row.control_donor,fallback=row.fallback)))
    pd.concat(rows).to_csv(S/'Fig3_examples.csv',index=False);axs[0].set_ylabel('Intensity   |   ▲ gained, ▼ lost, tick: other real peak');savefig(fig,3)
def application():
    fig,axs=plt.subplots(2,2,figsize=(12,7.8),layout='constrained');a,b,c,d=axs.flat;v=section(4,'internal_scores');w=section(4,'external_scores').query('cohort==303');h=section(4,'risk_curves').query('population=="common392"');u=section(4,'native_cost');x=np.arange(5);wv=[532,780,785,0]
    for j,(arm,clr) in enumerate(zip(arms,pal)):
        a.plot(x,v.query('model==@arm').set_index('condition').loc[list(COND)].macro_f1,'o-',color=clr,label=arm,lw=2.4 if j==4 else 1.3);z=w[w.model==arm].set_index('wavelength').loc[wv];b.bar(np.arange(4)+.166*(j-2),z.macro_f1,.158,color=clr,label=arm)
    a.set_xticks(x,labels);a.set_title('a   Internal  /  88 species, 160 specimens');a.set_ylabel('Macro F1');a.set_ylim(0,.285);a.legend(ncol=5,loc='upper center',fontsize=8);b.set_xticks(range(4),['%s\n%d / %d'%(k or 'Union',z.loc[k,'n_species'],z.loc[k,'n_specimens']) for k in wv]);b.set_title('b   Retrospective  /  species and specimens by wavelength');b.set_ylabel('Macro F1');b.set_ylim(0,.17);b.legend(ncol=5,loc='upper center',fontsize=8)
    for j,(n,g) in enumerate(h.groupby('ranking')):c.plot(g.coverage,g.specimen_loss,c=cols[j],label=n,ls='--' if n=='random' else '-')
    c.set(xlabel='Retained fraction',ylabel='Mean specimen loss',xlim=(.1,1));c.set_title('c   External risk–coverage  /  392 specimens');c.legend(fontsize=8,ncol=3)
    y=u.set_index('arm').loc[['B','D','r','mlp','neural']];d.barh(x,y.p95_ms,color='#d2dce2',label='p95');bars=d.barh(x,y.p50_ms,color=teal,label='p50');d.set_yticks(x,['B','D','Rule','MLP','PhysRoute']);d.set_xlabel('End-to-end latency, ms   /   batch = 1');d.set_title('d   Tesla V100  /  40 queries per method');d.bar_label(bars,fmt='%.1f',padding=4);d.legend(loc='lower right');d.margins(x=.15);savefig(fig,4)
if __name__=='__main__':architecture();mechanism();decisions();application()

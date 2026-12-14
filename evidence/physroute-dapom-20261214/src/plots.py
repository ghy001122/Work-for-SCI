"""Final figures from archived CSVs only. No model code or target reopening."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

R = Path(__file__).resolve().parents[1]
F,T = Path.cwd()/"replayed_dapom"/"figures",R/"tables"
SRC = F/"source_data"
INK,GRAY,TEAL,ORANGE,BLUE,GOLD = "#183143","#526b79","#00776d","#ba461b","#3463a6","#a46914"
COND = ["clean","mask10","mask25","snr20","snr10"]
TICKS = ["Clean","Mask10","Mask25","SNR20","SNR10"]
CMAP = LinearSegmentedColormap.from_list("loss_gain",[ORANGE,"#fffefd",TEAL])
mpl.rcParams.update({"font.size":9.5,"axes.titleweight":"bold","axes.titlelocation":"left",
    "axes.titlepad":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bccad0","text.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK,
    "xtick.color":INK,"ytick.color":INK,"legend.frameon":False,"legend.fontsize":8.5,
    "svg.fonttype":"none","svg.hashsalt":"physroute-dapom-2026","axes.axisbelow":True})


def data(n,name,frame=None,source=None):
    if frame is None:
        frame = pd.read_csv(T/((source or name)+".csv"),low_memory=False,float_precision="round_trip")
    if "point" in frame:
        frame = frame[(frame.point=="fp130") | frame.point.isna()].copy()
    tmp = SRC/f"Final{n}_{name}.tmp"
    frame.to_csv(tmp,index=False)
    tmp.replace(tmp.with_suffix(".csv"))
    return frame


def save(fig,n):
    for ext in ("svg","png"):
        p = F/f"Fig{n}.{ext}"
        tmp = p.with_suffix(".partial")
        fig.savefig(tmp,dpi=300,facecolor="white",bbox_inches="tight",format=ext)
        tmp.replace(p)
    plt.close(fig)


def title(fig, headline):
    fig.suptitle(headline,x=.01,ha="left",fontsize=15,fontweight="bold",color=INK)


def block(ax,x,y,w,h,text,color=TEAL,style="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.04,rounding_size=.09",
        fc=color+"0a",ec=color,ls=style,lw=1.35))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",color=color,fontweight="bold",fontsize=9.4,linespacing=1.5)


def arrow(ax,x,y,X,Y,color=GRAY,style="-"):
    ax.annotate("",xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",color=color,
                shrinkA=4,shrinkB=4,lw=1.3,ls=style))


def architecture(verdict):
    selected = verdict["final_method"]=="Graph"
    status = "Selected training-side policy" if selected else "Retained three-expert model"
    fig,ax = plt.subplots(figsize=(14.1,6.65))
    ax.set(xlim=(0,14.1),ylim=(0,6.6))
    ax.axis("off")
    ax.text(.04,6.21,"PhysRoute-Former    /    "+status,fontsize=16,fontweight="bold")
    ax.text(.04,5.81,"One observed infrared spectrum    →    three physical experts    →    one predicted Raman spectrum",
            fontsize=11,color=GRAY)
    records=[]
    for j,(left,right) in enumerate([
        ("IR + native support\n1,814 points","OSA-Conformer\nvisible-band pooling"),
        ("Training donors + B\nretrieval and transport","SA-Delta\nD, R1, R2 spectra"),
        ("Operator state\namplitude and shift","PO-FiLM\nquality conditioning")]):
        y=4.57-1.21*j
        for x,w,txt,color in [(0.06,2.37,left,INK),(2.98,2.48,right,TEAL)]:
            block(ax,x,y,w,.86,txt,color)
            records.append(dict(x=x,y=y,width=w,height=.86,label=txt,included=True))
        arrow(ax,2.43,y+.43,2.98,y+.43)
        arrow(ax,5.46,y+.43,6.06,3.79+.64*(1-j))
    top = [(6.06,2.32,"HBEGA\n3 experts × 2 bands\n6 nodes, 48 channels"),
           (8.93,2.18,("PRIB + utility\n≤ 7 legal actions\nexpert + increment" if selected else
                         "Shared utility\n3 expert scores\nreference margin")),
           (11.65,2.34,"Hard release\n625 Raman points\n+ distance risk")]
    for x,w,txt in top:
        block(ax,x,2.93,w,1.72,txt,TEAL if x<11 else INK)
        records.append(dict(x=x,y=2.93,width=w,height=1.72,label=txt,included=True))
    arrow(ax,8.38,3.79,8.93,3.79)
    arrow(ax,11.11,3.79,11.65,3.79)
    ax.axhline(1.89,xmin=.003,xmax=.994,c=GRAY,ls=":",lw=.9)
    tag = "Training-side policy" if selected else "Evaluated extension only  /  excluded from the retained model"
    ax.text(.06,1.53,tag,weight="bold",color=TEAL if selected else ORANGE,fontsize=10.7)
    color = TEAL if selected else ORANGE
    folds = [f"F{f}: {v}" for f,v in verdict["menus"].items()]
    for x,w,label in [(0.06,4.12,"G7: bounded donor gain\nH7: relative exchange or gain"),
                      (4.75,4.34,"IR-neighborhood evidence + response\nPRIB: rank-four interaction"),
                      (9.67,4.32,"Locked menus in the tested policy\n"+"   ".join(folds))]:
        block(ax,x,.19,w,.99,label,color,"-" if selected else "--")
        records.append(dict(x=x,y=.19,width=w,height=.99,label=label,included=selected))
    if selected:
        arrow(ax,4.18,.68,4.75,.68,color)
        arrow(ax,9.09,.68,9.67,.68,color)
        arrow(ax,10.03,1.18,10.03,2.93,color)
    data(1,"architecture",pd.DataFrame(records))
    save(fig,1)


def heat(ax,frame,labels,columns,heading,span):
    ax.imshow(frame.values,aspect="auto",interpolation="nearest",cmap=CMAP,vmin=-span,vmax=span)
    for i,row in enumerate(frame.values):
        for j,val in enumerate(row):
            ax.text(j,i,f"{val:+.4f}" if val else "0",ha="center",va="center",fontsize=9,
                    color="white" if abs(val)>span*.6 else INK)
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xticks=np.arange(len(columns)),xticklabels=columns)
    ax.set_title(heading)
    ax.tick_params(length=0)
    for side in ("left","bottom"):
        ax.spines[side].set_visible(False)


def comparisons(verdict):
    fig,axes = plt.subplots(2,2,figsize=(13.5,8.2),layout="constrained",gridspec_kw={"hspace":.11,"wspace":.055})
    title(fig,"The tested graph policy    /    species-paired changes and false-peak costs")
    a,b,c,d = axes.flat
    names = ["PhysRoute","R1","R2","Rule*","MatchedSimple","MLP"]
    labels = ["Original","R1","R2","Rule*","Menu rule","MLP policy"]
    pairs = data(2,"official_paired")
    pairs = pairs[(pairs.metric=="macro_f1") & (pairs.subset=="policy") & pairs.reference.isin(names)]
    cond = pairs.pivot(index="reference",columns="condition",values="delta").loc[names,COND]
    avg = pairs[pairs.condition=="degraded_mean"].set_index("reference").loc[names]
    per = avg[[f"fold{j}" for j in range(4)]]
    span = max(.001,np.abs(cond.values).max(),np.abs(per.values).max())
    heat(a,cond,labels,TICKS,"a   Graph minus reference  /  macro F1",span)
    heat(b,per,labels,[f"Fold {f}" for f in range(4)],"b   Four-degradation mean  /  same color scale",span)
    y = np.arange(len(labels))
    c.axvline(0,color=GRAY,lw=.9,ls=":")
    for j,(name,row) in enumerate(avg.iterrows()):
        col = TEAL if row.delta>=0 else ORANGE
        c.plot([row.lo,row.hi],[j,j],color=col,lw=2)
        c.scatter(row.delta,j,color=col,zorder=2,s=37)
        c.text(1.026,j,f"{int(row.net_tp):+d}  /  {int(row.net_fp):+d}",ha="left",va="center",
               transform=c.get_yaxis_transform(),fontsize=9.1,color=col)
    c.text(1.026,1.015,"ΔTP / ΔFP",transform=c.transAxes,color=GRAY,fontsize=8.9)
    c.set(yticks=y,yticklabels=labels,ylim=(len(labels)-.5,-.5),xlabel="Δ macro F1  ·  88 species, 10,000 paired draws")
    c.grid(axis="x",alpha=.25)
    c.set_title("c   Descriptive 95% intervals  /  counts over 640 views")
    act = data(2,"fourstep_actions")
    uses = act.groupby(["condition","branch"]).size().unstack(fill_value=0).reindex(COND)
    bottom = np.zeros(len(COND))
    x = np.arange(5)
    for branch,col in [("relative",TEAL),("scalar",BLUE),("zero","#d5e0e5")]:
        v = uses[branch].values if branch in uses else np.zeros(5)
        d.bar(x,v,width=.64,bottom=bottom,label=branch.capitalize(),color=col)
        bottom += v
    for j,k in enumerate(COND):
        cnt = int(act.loc[act.condition==k,"changed"].sum())
        d.text(j,166,f"{cnt}/160",ha="center",fontsize=9.1)
    d.set(xticks=x,xticklabels=TICKS,ylabel="Released views",ylim=(0,202))
    d.set_title("d   Actual actions  /  labels count edits vs expert zero")
    d.legend(ncol=3,loc="upper center")
    save(fig,2)


def mechanism(verdict):
    fig = plt.figure(figsize=(14,10.5))
    title(fig,"From detectability to release    /    opportunity is distinct from recovered peaks")
    cells=fig.add_gridspec(3,6,height_ratios=[1,1.05,1.22],left=.067,right=.91,
                           top=.91,bottom=.057,wspace=1.13,hspace=.55)
    a,b,c = [fig.add_subplot(cells[0,j:j+2]) for j in (0,2,4)]
    d,e = [fig.add_subplot(cells[1,j:j+3]) for j in (0,3)]
    f,g = [fig.add_subplot(cells[2,j:j+3]) for j in (0,3)]
    cross = data(3,"mechanism",source="legacy/cross_scores")
    cross = cross[(cross.condition=="mask25") & (cross.subset=="common")].set_index("model")
    z = cross.loc[["D","X00","X10","X11"]]
    a.bar(range(4),z.low*100,color=BLUE,width=.66,label="Lower")
    a.bar(range(4),z.high*100,bottom=z.low*100,color=ORANGE,width=.66,label="Upper")
    a.set(xticks=range(4),xticklabels=z.index,ylabel="Specimens (%)",ylim=(0,105))
    a.set_title("a   Mask25  /  amplitude bounds")
    a.legend(ncol=1)
    for j,(x,y) in enumerate([("X00","X01"),("X10","X11")]):
        b.plot([0,1],cross.loc[[x,y],"macro_f1"],marker="o",lw=2.1,
               color=[GRAY,TEAL][j],label=f"Retrieval {j}")
    inter = sum(cross.loc[k,"macro_f1"]*sign for k,sign in [("X11",1),("X10",-1),("X01",-1),("X00",1)])
    b.set(xticks=[0,1],xticklabels=["Amplitude 0","Amplitude 1"],ylabel="Macro F1",xlim=(-.15,1.15))
    b.set_title(f"b   Interaction  /  {inter:+.5f} F1")
    b.margins(y=.25)
    b.legend(loc="best")
    gate = data(3,"inner_menu_gate").sort_values("fold")
    x=np.arange(4)
    c.bar(x-.19,gate.GA_delta_f1,.36,color=BLUE,label="G7")
    c.bar(x+.19,gate.HA_delta_f1,.36,color=TEAL,label="H7")
    c.set(xticks=x,xticklabels=[f"F{i} • {m}" for i,m in enumerate(gate.menu_gate)],ylabel="Δ macro F1 vs A3")
    c.set_title("c   Inner oracle  /  locked menus")
    c.margins(y=.33)
    c.legend(ncol=2,loc="upper left")
    acts = data(3,"fourstep_actions")
    sub = acts[acts.condition!="clean"]
    stats = ["available","opportunity","preferred_relative","released_relative"]
    u = sub.groupby("fold")[stats].sum().reindex(range(4),fill_value=0)
    for j,(field,label,color) in enumerate(zip(stats,["Available","Beyond bank","Preferred","Released"],
                                                   ["#c9d8e1",BLUE,GOLD,TEAL])):
        d.bar(x+.19*(j-1.5),u[field],width=.18,label=label,color=color)
    d.set(xticks=x,xticklabels=[f"Fold {k}" for k in x],ylabel="Degraded views")
    d.set_title("d   Relative actions  /  opportunity and uptake")
    d.set_ylim(0,max(4,u.values.max()*1.36))
    d.legend(loc="upper center",ncol=4,columnspacing=.9,fontsize=8)
    sums = data(3,"fourstep_summary")
    order=["zero-only","chosen-expert-zero","scale-shadow","released"]
    y = sums[(sums.subset=="all") & (sums.condition=="degraded_mean")].set_index("method").loc[order]
    yy = np.arange(4)[::-1]
    e.plot(y.macro_f1,yy,"o-",lw=1.8,c=TEAL,markersize=7)
    e.set(yticks=yy,yticklabels=["Zero only","Same expert, zero","Scale shadow","Released"],
          xlabel="Macro F1  •  four degradations",ylim=(-.5,3.7))
    e.set_title("e   Same-model replay  /  TP and FP are pooled")
    e.grid(axis="x",alpha=.3)
    e.margins(x=.26)
    e.ticklabel_format(axis="x",style="plain",useOffset=False)
    for r,k in zip(y.itertuples(),yy):
        e.text(1.025,k,f"{int(r.tp)} TP   {int(r.fp)} FP",ha="left",va="center",transform=e.get_yaxis_transform(),fontsize=8.7)
    examples = data(3,"fourstep_examples")
    froc = data(3,"fourstep_froc")
    for axis,label,letter in [(f,"gain","f"),(g,"loss","g")]:
        a = examples[examples.case==label]
        if not len(a):
            if label=="gain":
                for j,key in enumerate(order[1:]):
                    u = froc[(froc.subset=="all") & (froc.condition=="degraded_mean") &
                             (froc.method==key)].sort_values("threshold")
                    axis.plot(u.actual_fp,u.recall,marker=["o","s","^"][j],ls=["-",":","--"][j],
                              markersize=6-j,color=[GRAY,ORANGE,TEAL][j],label=key)
                axis.set(xlabel="False peaks per spectrum",ylabel="Macro recall")
                axis.legend()
                axis.set_title("f   No relative TP gain case  /  five-threshold replay")
            else:
                v = sub[sub.branch=="relative"]
                ref = ["Same expert, zero","Scale shadow"]
                vals = [int(v.chosen_net_tp.sum()),int(v.shadow_net_tp.sum())]
                fps = [int(v.chosen_net_fp.sum()),int(v.shadow_net_fp.sum())]
                axis.axhline(0,color=GRAY,lw=1)
                for pos,(tp,fp) in enumerate(zip(vals,fps)):
                    axis.bar(pos-.18,tp,.35,color=TEAL,label="Net TP" if not pos else None)
                    axis.bar(pos+.18,fp,.35,color=ORANGE,label="Net FP" if not pos else None)
                axis.set(xticks=[0,1],xticklabels=ref,ylabel="Released minus reference",xlim=(-.6,1.6))
                axis.set_title(f"g   No relative TP loss case  /  {len(v)} degraded releases")
                axis.legend(ncol=2)
                if not any(vals+fps):
                    axis.set_ylim(-1,1)
                    axis.text(.5,.31,"No net change in detected counts",ha="center",transform=axis.transAxes,color=GRAY)
                else:
                    axis.margins(y=.3)
            continue
        row = a.iloc[0]
        for name,tag,color,ls in [("target","Measured",INK,"-"),("chosen_zero","Zero",BLUE,"--"),
                                  ("shadow","Shadow",ORANGE,":"),("released","Released",TEAL,"-")]:
            axis.plot(a.wavenumber,a[name].where(a.target_valid),ls,c=color,lw=1.2,label=tag)
        for flag,col,shape,color in [("truth_peak","target","|",INK),("hit_released","released","^",TEAL),
                                     ("fp_released","released","x",ORANGE)]:
            q = a[a[flag]==1]
            axis.scatter(q.wavenumber,q[col]+.04,marker=shape,s=25,color=color,zorder=5)
        axis.set_xlim(180,1428)
        axis.set_ylim(0,max(float(a[["target","chosen_zero","shadow","released"]].max().max()),1)*1.35)
        axis.set_title(f"{letter}   {row.species}  /  {row.condition}   ΔTP {row.net_tp:+.0f}   ΔFP {row.net_fp:+.0f}")
        axis.legend(loc="upper center",ncol=4,columnspacing=1)
        axis.set(xlabel="Raman shift (cm⁻¹)",ylabel="Relative intensity")
    save(fig,3)


def transfer():
    fig,axs = plt.subplots(2,2,figsize=(13,8),layout="constrained",gridspec_kw={"hspace":.1,"wspace":.07})
    title(fig,"Original PhysRoute-Former    /    retrospective transfer and historical cost")
    a,b,c,d = axs.flat
    t = data(4,"transfer",source="Table4_transfer")
    y = t[t.panel=="performance"].set_index(["model","wavelength"])
    x = np.arange(4)
    for j,(model,col) in enumerate(zip(["D","R1","R2","Rule","PhysRoute"],[GRAY,BLUE,GOLD,ORANGE,TEAL])):
        z = y.loc[model].loc[[532,780,785,0]]
        a.bar(x+(j-2)*.166,z.macro_f1,.154,label=model,color=col)
    a.set(xticks=x,xticklabels=["532 nm","780 nm","785 nm","Union"],ylabel="Macro F1")
    a.set_title("a   303 species  /  392 specimens  /  734 observations")
    a.margins(y=.3)
    a.legend(loc="upper center",ncol=5,fontsize=8,columnspacing=.95)
    curves = data(4,"risk_curves",source="legacy/risk_curves")
    for j,k in enumerate(["distance","dual","triple","random"]):
        r=curves[(curves.population=="common392") & (curves.ranking==k)]
        b.plot(100*r.coverage,r.specimen_loss,label=k.capitalize(),c=[TEAL,BLUE,ORANGE,GRAY][j],lw=1.8,
               ls="--" if k=="random" else "-")
    b.set(xlim=(30,100),xlabel="Coverage of 392 specimens (%)",ylabel="Mean specimen loss")
    b.set_title("b   Risk ranking  /  original distance comparator")
    b.legend(ncol=2)
    risk=t[(t.panel=="risk") & (t.section=="threshold")].set_index("ranking")
    full=y.loc[("PhysRoute",0)]
    keep=risk.loc["distance"]
    panels=[("All",full),("Distance",keep),("Dual",risk.loc["dual"]),("Triple",risk.loc["triple"])]
    bars=c.bar(x,[r.macro_f1 for _,r in panels],width=.64,color=[GRAY,TEAL,BLUE,ORANGE])
    c.bar_label(bars,labels=[f"{int(r.n_species)} / {int(r.n_specimens)}" for _,r in panels],padding=3)
    c.set(xticks=x,xticklabels=[m for m,_ in panels],ylabel="Macro F1")
    c.set_title("c   Frozen cutoffs  /  retained species and specimens")
    c.margins(y=.23)
    native = data(4,"native_cost",source="legacy/native_cost").set_index("arm").loc[["B","D","r","neural","mlp"]]
    bars=d.barh(range(5),native.p50_ms,color=[GRAY,BLUE,ORANGE,TEAL,GOLD],height=.55)
    d.bar_label(bars,fmt="%.1f",padding=4)
    d.set(yticks=range(5),yticklabels=["B","D","Rule","PhysRoute","Matched MLP"],
          xlabel="Median latency (ms)  •  V100, batch one, 40 queries")
    d.margins(x=.2)
    d.invert_yaxis()
    d.set_title("d   Original end-to-end benchmark")
    save(fig,4)


def run():
    verdict = json.loads((R/"configs/verdict.json").read_text(encoding="utf-8-sig"))
    assert not verdict["deployment_precondition"]
    SRC.mkdir(parents=True,exist_ok=True)
    architecture(verdict)
    comparisons(verdict)
    mechanism(verdict)
    transfer()
    (F/"CAPTIONS.md").write_text(
        "# Figure notes · fp130, Seed 2026\n\n"
        "Use source_data/Final1_*.csv through Final4_*.csv for the current figures. "
        "The original panels are in the sibling physroute-former-20261213/figures/ directory.\n\n"
        "**1.** The retained pathway is solid. Dashed extensions, if shown, were evaluated only. "
        "The menu labels describe the tested policy after training-side protection. "
        "Hard release uses no knowledge of the measured target.\n\n"
        "**2.** Graph denotes the full tested policy including fallbacks; it is not necessarily the selected method. "
        "Positive differences favor the graph policy in F1. Conditions are equally weighted. "
        "The reference called Menu rule shares each enabled menu and uses original PhysRoute in disabled folds. "
        "Counts cover 640 views from 160 specimens, not 640 independent samples.\n\n"
        "**3.** Panels a–b use the historical Mask25 common-set replay, and c the separate inner diagnostic. "
        "Panels d–e use formal releases on the four degraded conditions. Beyond bank counts a view if an eligible "
        "relative action cannot be replicated by a positive prominence threshold on any original expert. "
        "Case selection, if possible, uses extreme signed net TP against the same selected expert at zero action, "
        "ties by specimen ID and condition. Vertical ticks indicate reference peaks; triangles and crosses mark "
        "matched and unmatched released peaks, respectively. Missing case directions are shown as such. "
        "A threshold sweep, when shown, changes only the prediction-side prominence.\n\n"
        "**4.** Original retrospective release only, not an external assessment of the new graph. "
        "Within a species, counts pool across specimens by excitation; available wavelengths receive equal weight "
        "before averaging species. Coverage and ranking loss use specimens. The repaired 305-species cohort is "
        "reported separately. Original GPU latency is not an estimate of the seven-action extension.\n",
        encoding="utf-8")


if __name__=="__main__":
    run()

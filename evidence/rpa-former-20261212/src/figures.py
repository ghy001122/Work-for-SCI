"""Publication figures from frozen source rows. Outputs SVG, 300 DPI PNG and plot data."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from base import *
from score_internal import assemble
O=RUN/"figures";S=O/"source_data"
blue="#196277";gold="#B45C28";ink="#253340";grey="#70808A";purple="#80578D";teal="#267A69"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#A8B0B3","axes.labelcolor":ink,"text.color":ink,"axes.titleweight":"bold","axes.titlesize":11,"svg.fonttype":"none","figure.facecolor":"white"})
def save(fig,name):
    for ext in ("svg","png"):fig.savefig(O/(name+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)
def architecture():
    fig,ax=plt.subplots(figsize=(11.5,4.0));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    boxes=[(.02,.55,.205,.30,"Observed IR","Native axis + mask\nFrozen normalization",blue),
           (.29,.55,.295,.30,"Physical anchor A","Distinct training-species donors\nAmplitude, bounded log transport\n90% donor + 10% frozen B",blue),
           (.66,.55,.305,.30,"Anchor-Delta Transformer","Query and donor IR, donor Raman\nAnchor, spectral change, window\nCross-donor attention; utility score",gold),
           (.29,.12,.295,.25,"Legal actions","Identity, undo, or one band edit\nAt most 18 spectra; no blind-zone edits",teal),
           (.66,.12,.305,.25,"Published spectrum","Edit above the calibrated threshold\nOtherwise publish A exactly",teal)]
    for x,y,w,h,t,sub,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.007,rounding_size=.016",facecolor="#F6F8F8",edgecolor=color,linewidth=1.4))
        ax.text(x+.014,y+h-.05,t,weight="bold",fontsize=10.2,va="top",color=color)
        ax.text(x+.014,y+h-.125,sub,va="top",fontsize=8.6,linespacing=1.4)
    for a,b in [((.23,.70),(.28,.70)),((.44,.54),(.44,.39)),((.585,.30),(.68,.53)),((.815,.54),(.815,.39))]:
        ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",lw=1.3,color=grey))
    fig.suptitle("RPA-Former   |   From measured IR to a single released Raman spectrum",fontsize=15,weight="bold",x=.5)
    ax.text(.02,.025,"Four species-held-out folds   •   Primary operating point fp130   •   Risk is reported after spectrum selection",color=grey,fontsize=8.5)
    pd.DataFrame(boxes,columns=["x","y","width","height","stage","inputs_operations","color"]).to_csv(S/"fig1_architecture.csv",index=False)
    save(fig,"fig1_architecture")
def amplitude():
    df=pd.read_csv(T/"step1_amplitude_diagnostic.csv",dtype={"fold":str});sel=df[df.arm.isin(["R0","R0a"])]
    sel.to_csv(S/"fig2_amplitude.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.0),layout="constrained");xx=np.arange(5)
    ax=axes[0,0]
    for arm,style in [("R0","-"),("R0a","--")]:
        for f,col in enumerate([blue,gold,teal,purple]):
            t=sel[(sel.arm==arm)&(sel.fold==str(f))].set_index("condition").loc[list(COND)]
            ax.plot(xx,t.median_term6+t.median_term7,style,marker="o" if arm=="R0" else ".",color=col,lw=1.3,label=f"Fold {f}" if arm=="R0" else None)
    ax.set_title("A   Coverage terms in log amplitude",loc="left");ax.set_ylabel("Sum of median contributions");ax.legend(ncol=2,fontsize=8,frameon=False);ax.axhline(0,lw=.7,color=grey)
    for ax,metric,title,ylabel in [(axes[0,1],"bounds","B   Amplitudes at a bound","Specimens / 160"),(axes[1,0],"zero_n","C   Spectra with no detected peak","Specimens / 160"),(axes[1,1],"macro_f1","D   Complete-spectrum peak score","Species-macro peak F1")]:
        for a,offset,col in [("R0",-.18,blue),("R0a",.18,gold)]:
            t=sel[(sel.arm==a)&(sel.fold=="all")].set_index("condition").loc[list(COND)]
            val=t.floor_n+t.ceiling_n if metric=="bounds" else t[metric]
            ax.bar(xx+offset,val,width=.34,label=a,color=col)
        ax.set_title(title,loc="left");ax.set_ylabel(ylabel);ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:ax.set_xticks(xx,["Clean","Mask10","Mask25","SNR20","SNR10"]);ax.grid(axis="y",alpha=.15)
    fig.suptitle("Amplitude repair on the same donors and alignment decisions",weight="bold",fontsize=15)
    fig.supxlabel("R0 solid and R0a dashed in A. Frozen peak prominence 0.10; amplitude bounds 0.025 and 2.0.",fontsize=9)
    save(fig,"fig2_amplitude_failure_and_repair")
def cases():
    sp=pd.read_csv(T/"internal_species.csv");ss=sp[(sp.point=="fp130")&sp.method.isin(["A","F"])].pivot(index=["species","condition"],columns="method",values="macro_f1")
    delta=(ss.F-ss.A).unstack().loc[:,list(COND)]@JW;delta=delta.sort_index().sort_values(kind="stable")
    delta.to_csv(S/"fig3_species.csv",header=["mixed_delta_f1"])
    ys,aux,_=assemble(0);d=corpus();sm=pd.read_csv(T/"internal_specimens.csv")
    sm=sm[(sm.point=="fp130")&sm.method.isin(["A","F"])].copy();sm["f1"]=np.divide(2*sm.tp,2*sm.tp+sm.fp+sm.fn,out=np.ones(len(sm)),where=(2*sm.tp+sm.fp+sm.fn)>0)
    pp=sm.pivot(index=["species","sample_id","condition"],columns="method",values="f1"); pp["delta"]=pp.F-pp.A
    ev=pd.read_csv(T/"internal_truth_peaks.csv");fig,ax=plt.subplots(2,2,figsize=(11.4,6.8),layout="constrained")
    ax[0,0].bar(np.arange(len(delta)),delta,color=np.where(delta>=0,teal,gold),width=.9);ax[0,0].axhline(0,lw=.6,color=grey)
    ax[0,0].set(xlabel="Held-out species, ordered",ylabel="Mixed peak F1 difference",title="A   Transformer minus physical anchor")
    selected=[("Largest gain",delta.index[-1],-1),("Median",delta.index[len(delta)//2],0),("Largest loss",delta.index[0],0)]
    data=[];events=[]
    for n,((title,species,k),a) in enumerate(zip(selected,[ax[0,1],ax[1,0],ax[1,1]])):
        t=pp.loc[species].sort_index().sort_values("delta",kind="stable");row=t.iloc[len(t)//2] if n==1 else t.iloc[k];sid,condition=row.name
        i=list(d["ids"]).index(sid);c=COND.index(condition);m=d["ym"][i];curves=[np.where(m,d["y"][i],np.nan),np.where(m,ys["A"][c,i],np.nan),np.where(m,ys["F"][c,i],np.nan)]
        for curve,key,col,ls in zip(curves,["Measured","A","F"],[ink,blue,gold],["-","-","--"]):
            a.plot(RAMAN,curve,color=col,ls=ls,lw=1.2,label=key)
        tmp=ev[(ev.sample_id==sid)&(ev.condition==condition)&ev.method.isin(["A","F"])].pivot(index="true_cm",columns="method",values="pred_cm")
        gain=tmp.index[tmp.F.notna()&tmp.A.isna()];lost=tmp.index[tmp.A.notna()&tmp.F.isna()]
        for peaks,mark,col in [(gain,"^",teal),(lost,"v",purple)]:
            a.scatter(peaks,[1.06]*len(peaks),marker=mark,color=col,s=21,transform=a.get_xaxis_transform(),clip_on=False)
        a.set_title(f"{'BCD'[n]}   {title}  |  {species}",loc="left");a.set_xlabel("Raman shift (cm⁻¹)");a.set_ylabel("Intensity")
        a.text(.99,.95,f"{sid} · {condition}\nGained {len(gain)}, lost {len(lost)}",ha="right",va="top",transform=a.transAxes,fontsize=8)
        if n==0:a.legend(frameon=False,loc="center right",fontsize=8)
        data.append(pd.DataFrame(dict(case=title,species=species,id=sid,condition=condition,axis=RAMAN,truth=curves[0],A=curves[1],F=curves[2],mask=m)))
        events.append(tmp.reset_index().assign(case=title))
    pd.concat(data).to_csv(S/"fig3_case_spectra.csv",index=False);pd.concat(events).to_csv(S/"fig3_case_peaks.csv",index=False)
    fig.suptitle("Species differences and measured spectral cases",weight="bold",fontsize=15)
    save(fig,"fig3_spectral_cases")
def risk_cost():
    robust=pd.read_csv(T/"table2_robustness.csv");r=robust[(robust.point=="fp130")&robust.method.isin(["D","A","F","MLP"])&robust.condition.isin(COND)]
    ext=pd.read_csv(T/"retrospective_results.csv");ex=ext[(ext.section=="retrospective")&(ext.population=="common392")&(ext.point=="fp130")&ext.method.isin(["D","F","S4_B10"])]
    risk=pd.read_csv(T/"risk_curves.csv");rc=risk[(risk.population=="common392")&(risk.point=="fp130")&(risk.coverage>=.295)]
    cost=pd.DataFrame(json.loads((T/"native_batch1.json").read_text()))
    for tag,t in [("conditions",r),("external",ex),("risk",rc),("cost",cost.drop(columns="times"))]:t.to_csv(S/("fig4_"+tag+".csv"),index=False)
    fig,aa=plt.subplots(2,2,figsize=(10.8,7.2),layout="constrained")
    for a,style,color in [("D","o-",grey),("A","s:",teal),("F","^-",gold),("MLP","x--",purple)]:
        t=r[r.method==a].set_index("condition").loc[list(COND)];aa[0,0].plot(range(5),t.macro_f1,style,label=a,color=color)
    aa[0,0].set_xticks(range(5),["Clean","Mask10","Mask25","SNR20","SNR10"]);aa[0,0].set(title="A   Internal robustness",ylabel="Species-macro peak F1");aa[0,0].legend(ncol=2,frameon=False)
    wave=["532","780","785","union"]
    for k,(a,col) in enumerate([("D",blue),("F",gold),("S4_B10",grey)]):
        t=ex[ex.method==a].set_index("wave").loc[wave];aa[0,1].bar(np.arange(4)+(k-1)*.25,t.macro_f1,.24,color=col,label=a)
    aa[0,1].set_xticks(range(4),["532 nm","780 nm","785 nm","Union"]);aa[0,1].set(title="B   External retrospective, 392 specimens",ylabel="Species-macro peak F1");aa[0,1].legend(ncol=3,fontsize=8,frameon=False)
    for a,col in [("risk",gold),("distance",blue),("random",grey)]:
        t=rc[rc.method==a];aa[1,0].plot(t.coverage,t.specimen_risk,label=a.capitalize(),color=col)
    aa[1,0].set(title="C   External selective risk",xlabel="Specimen coverage",ylabel="Mean specimen loss (1 − F1)");aa[1,0].legend(frameon=False,fontsize=8)
    t=cost[cost.arm.isin(["B","D","D_LP","MLP","F"])];x=np.arange(len(t));aa[1,1].bar(x,t.p50_ms,color=[grey,blue,teal,purple,gold],width=.6);aa[1,1].vlines(x,t.p50_ms,t.p95_ms,color=ink);aa[1,1].scatter(x,t.p95_ms,color=ink,s=12,label="p95")
    aa[1,1].set_xticks(x,t.arm);aa[1,1].set(title="D   End-to-end latency, V100, batch 1",ylabel="Milliseconds (bars show p50)");aa[1,1].legend(frameon=False)
    for a in aa.flat:a.grid(axis="y",alpha=.16)
    fig.suptitle("Robustness, retrospective transfer, selective risk and cost",weight="bold",fontsize=15)
    save(fig,"fig4_robustness_risk_cost")
if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=O)
    args = parser.parse_args()
    O = args.out
    S = O / "source_data"
    S.mkdir(parents=True, exist_ok=True)
    architecture()
    amplitude()
    cases()
    risk_cost()

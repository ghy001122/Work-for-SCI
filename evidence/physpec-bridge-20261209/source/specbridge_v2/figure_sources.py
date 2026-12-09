"""Create editable figures only from saved, registered predictions and score tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def figures(run):
    out=run/"reports/figures";out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"svg.fonttype":"none","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    matrix=pd.read_csv(run/"reports/matrix_2x2.csv")
    m=matrix[(matrix.seed==2026)&(matrix.point=="fp130")&(matrix.status=="completed")].copy()
    if set(m.arm)=={"S0","S0p","S1a","S1b"}:
        fig,axs=plt.subplots(1,3,figsize=(9.2,3.6),layout="constrained")
        cs=[("#116b89","S0","S1a","Legacy"),("#924c2f","S0p","S1b","Density-corrected")]
        for ax,(key,label) in zip(axs,[("rmse","Species-macro RMSE"),("macro_f1","Species-macro peak F1"),("actual_fp","False peaks per spectrum")]):
            for color,first,last,name in cs:
                y=m.set_index("arm").loc[[first,last],key]
                ax.plot([0,1],y,color=color,marker="o",lw=1.6,label=name)
            ax.set_xticks([0,1],["M2 off","M2 on"]);ax.set_ylabel(label);ax.set_xlim(-.2,1.2)
            if key=="actual_fp":ax.axhline(1.3,color="#626262",ls=":",lw=1)
        axs[0].legend(frameon=False,fontsize=8);fig.savefig(out/"donor_editor_fp130.svg");plt.close(fig)
    births=[]
    for name,label in (("S3a","Birth-NMF"),("S3b","Birth-LISTA")):
        p=run/"reports/seed-2026"/name/"paired.csv"
        if p.is_file():
            pair=pd.read_csv(p)
            births.append(pair[(pair.point=="fp130")&(pair.reference=="same_weights_birth_off")&
                               (pair.candidate=="correct")].assign(model=label))
    if len(births)==2:
        pairs=pd.concat(births)
        fig,axes=plt.subplots(1,2,figsize=(9.2,3.8),layout="constrained")
        for ax,key,title in zip(axes,["net_tp","delta_macro_fp"],["Net true peaks gained","Change in false peaks per spectrum"]):
            x=np.arange(2)
            for offset,(band,color,label) in enumerate([("all","#116b89","Full spectrum"),("800-1200","#924c2f","800–1200 cm⁻¹")]):
                selected=pairs[pairs.band==band].set_index("model").loc[["Birth-NMF","Birth-LISTA"]]
                ax.bar(x+(offset-.5)*.34,selected[key],width=.32,color=color,label=label)
            ax.axhline(0,color="#444",lw=.7);ax.set_xticks(x,["Birth-NMF","Birth-LISTA"]);ax.set_ylabel(title)
        axes[0].legend(frameon=False,fontsize=8);fig.savefig(out/"same_weights_birth_cost_fp130.svg");plt.close(fig)
    risk=run/"aux/seed-2026/risk-refresh/risk_coverage.csv"
    if risk.is_file():
        tab=pd.read_csv(risk)
        fig,axes=plt.subplots(1,4,figsize=(11,3.2),sharey=True,layout="constrained")
        for ax,(frac,sub) in zip(axes,tab.groupby("fraction")):
            for name,g in sub.groupby("proxy"):
                g=g.groupby("coverage",as_index=False).risk.mean()
                ax.plot(g.coverage,g.risk,label=name,lw=1.6)
            ax.set_title(f"{frac:.0%} missing");ax.set_xlabel("Coverage")
        axes[0].set_ylabel("Species-weighted risk");axes[-1].legend(frameon=False,fontsize=7)
        fig.savefig(out/"risk_coverage.svg");plt.close(fig)
    source=run/"reports/froc_source.csv"
    paired=run/"reports/paired_data_curve.csv"
    if paired.is_file():
        tab=pd.read_csv(paired)
        tab=tab[(tab.point=="fp130")&(tab.status=="measured")]
        fig,axes=plt.subplots(1,3,figsize=(10.1,3.5),layout="constrained")
        for ax,(metric,label) in zip(axes,[("rmse","Species-macro RMSE"),("macro_f1","Species-macro peak F1"),("actual_fp","False peaks per spectrum")]):
            for name,points in tab.groupby("arm",sort=False):
                y=points.set_index("pairs_per_training_fold")[metric].reindex([14,40,80,120])
                ax.plot(y.index,y,marker="o",label=name,lw=1.5)
            ax.set(xlabel="Training pairs per outer fold",ylabel=label,xticks=[14,40,80,120]);ax.legend(frameon=False,fontsize=8)
        fig.savefig(out/"nested_training_pairs_fp130.svg");plt.close(fig)
    if source.is_file():
        curves=pd.read_csv(source)
        for seed,grp in curves.groupby("seed"):
            fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
            for ax,(curve,title) in zip(axs,[("fixed_spectrum","Fixed published spectrum"),("event_rerender","Event re-rendering")]):
                for point,c in [("fp100","#116b89"),("fp130","#924c2f")]:
                    g=grp[(grp.point==point)&(grp.curve==curve)].sort_values("step")
                    ax.plot(g.actual_fp,g.recall,color=c,alpha=.8,label=point);f=g[g.frozen.astype(str).str.lower()=="true"]
                    ax.scatter(f.actual_fp,f.recall,s=52,color=c,edgecolor="white",zorder=4)
                    if curve=="event_rerender":
                        donor=grp[(grp.point==point)&(grp.curve=="full_budget_donor_only")]
                        ax.scatter(donor.actual_fp,donor.recall,marker="x",color=c,s=50,
                                   label="Full-budget donor only" if point=="fp130" else None,zorder=5)
                ax.set(title=title,xlabel="Actual false peaks per spectrum",ylabel="Species-macro recall");ax.legend(frameon=False)
            fig.savefig(out/f"froc_seed_{seed}.svg");plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True,type=Path);figures(p.parse_args().run)

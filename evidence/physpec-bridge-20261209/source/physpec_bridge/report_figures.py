"""Create per-arm conclusions, standalone figures and their numerical plot sources."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from specbridge_v2.scoring import write_table


COLORS={'S0p':'#126b67','S4':'#bd581f','other':'#43587d'}


def short(s):
    return (str(s).replace('PhyPeak-Net_','PhyPeak / ').replace('PeakAct-Attn_','Attn / ').replace('_B10_',' / ')
            .replace('S0p','S0′').replace('_full','').replace('_',' '))


def color(s):return COLORS['S0p' if 'S0p' in s else 'S4' if 'S4' in s else 'other']


def figure(dest,name,fig):
    import matplotlib.pyplot as plt
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');fig.savefig(dest/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)


def publish_md(path,text):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,suffix='.tmp',mode='w',encoding='utf-8') as f:
        f.write(text); p=f.name
    os.replace(p,path)


def arm_conclusion(run,arm,seed):
    source=run/'scores'/f'seed-{seed}'/arm;tab=pd.read_csv(source/'race_live.csv'); rows=tab[tab.scope=='macro']
    paired=pd.read_csv(source/'action_paired.csv') if (source/'action_paired.csv').is_file() else pd.DataFrame()
    lines=[f'# {arm} · 种子 {seed}', '', '工作点按当前方向 11 个适配种锁定。以下指标来自对侧冻结的逐件 625 点谱。','',
           '| 工作点 | 宏 RMSE | 宏 F1 | 实际 FP/谱 | 困难峰命中 | Raman 检索 Top‑1 | 正确减换 IR 宏 F1 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for _,s in rows.iterrows():
        diff=s.get('query_swap_delta_f1',np.nan);swap=f'{diff:+.6f}' if pd.notna(diff) else 'NA'
        lines.append(f'| {s.point} | {s.rmse:.6f} | {s.macro_f1:.6f} | {s.actual_fp:.6f} | {int(s.hard341)}/341 | {s.top1:.2%} | {swap} |')
    for _,s in rows.iterrows():
        if s.point not in ('fp130','fp100'):continue
        lines.extend(['',f'## {s.point}',''])
        budget=1.30 if s.point=='fp130' else 1.
        phrase='符合' if s.actual_fp<=budget else '超出'
        lines.append(f'评分侧实际宏 FP/谱为 {s.actual_fp:.6f}，{phrase}该档 {budget:.2f} 预算。')
        if paired.empty:continue
        for key,title in [('no_action_same_cg','相对同 c、g 的无动作底图'),('no_action_c1_same_g','相对 c=1、同 g 的无动作底图'),('correct_minus_swap','正确查询相对换 IR')]:
            v=paired[(paired['point']==s.point)&(paired.comparison==key)&(paired.band=='all')]
            if v.empty:continue
            v=v.iloc[0]; prefix={'no_action_same_cg':'action_net','no_action_c1_same_g':'total_gain'}.get(key)
            line=(f'{title}，新增 {int(v.gained)} 个真峰命中，丢失 {int(v.lost)} 个。未匹配预测峰由 {int(v.fp_ref)} 个变为 {int(v.fp_cand)} 个。'
                  f'困难真峰净变化 {int(v.hard_gained-v.hard_lost):+d} 个，Top‑1 检索进入 {int(v.top1_entered)}、退出 {int(v.top1_left)}。')
            if prefix:
                line+=f' 对应种等权 ΔRMSE {s[prefix+"_delta_rmse"]:+.6f}、ΔF1 {s[prefix+"_delta_macro_f1"]:+.6f}、ΔFP/谱 {s[prefix+"_delta_actual_fp"]:+.6f}。'
            lines+=['',line]
        if s.point=='fp130':
            failed=[label for label,ok in [('RMSE',s.rmse<=.122),('峰 F1',s.macro_f1>=.195),('实际 FP',s.actual_fp<=1.30),('Top‑1',s.top1>=.3684)] if not ok]
            lines+=['','四项同谱冲刺目标均达到。' if not failed else '未达到的同谱冲刺指标为'+'、'.join(failed)+'。']
    publish_md(source/'逐臂结论.md','\n'.join(lines)+'\n')


def make(run):
    os.environ.setdefault('MPLCONFIGDIR',str((run/'cache/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from .report_arm import training_tables, update_global
    names=set()
    for rec in sorted((run/'scores').glob('seed-*/*/SCORED.json')):
        if not rec.parent.name.startswith('archive_'):names.update(training_tables(run,rec.parent.name,int(rec.parent.parent.name.split('-')[-1])))
    update_global(run,names)
    dst=run/'figures';src=dst/'sources';src.mkdir(parents=True,exist_ok=True)
    lock=json.loads((run/'lock_physpec.json').read_text(encoding='utf-8-sig')) if (run/'lock_physpec.json').exists() else {}
    race=pd.read_csv(run/'race_live.csv',low_memory=False);race=race[(race.seed==2026)&(race.point=='fp130')]
    primary=['PhyPeak-Net_S0p_B10_full','PhyPeak-Net_S4_B10_full','PeakAct-Attn_S0p_B10_full'];primary+=([lock['neural_arm']] if lock.get('neural_arm') else [])
    primary=[s for s in dict.fromkeys(primary) if s in set(race.arm)]
    panorama=list(dict.fromkeys([*primary,*([lock['simple_arm']] if lock.get('simple_arm') else []),'PLS2','1D-CNN-Bridge','1D-VAE','1D-ResUNet']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'axes.axisbelow':True,'grid.color':'#cbd1d6','grid.alpha':.5,'pdf.fonttype':42})
    if (run/'confirmation.csv').is_file():
        cc=pd.read_csv(run/'confirmation.csv',low_memory=False)
        plot=cc[(cc.scope=='contrast')&(cc.point=='fp130')&cc.comparator.isin(['B','B_G','simple','no_query','no_action_same_cg','no_action_c1_same_g'])].copy()
        write_table(src/'paired_effects.csv',plot)
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True);order=['B','B_G','simple','no_query','no_action_same_cg','no_action_c1_same_g']
        labels=['Frozen B','Frozen B_G','Simple representative','No query (own calibration)','No action (same c,g)','No action (c=1, same g)']
        for ax,field in zip(axes,['rmse','macro_f1']):
            vals=plot[plot.endpoint==field].set_index('comparator').loc[order]
            for j,(_,row) in enumerate(vals.iterrows()):
                ax.plot([row.lower,row.upper],[j,j],color='#68778a');ax.scatter(row.delta,j,color='#126b67' if row.family=='primary' else '#43587d',zorder=3)
            ax.axvline(0,lw=1,color='black');ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xlabel('Candidate − reference');ax.set_title('RMSE (lower is better)' if field=='rmse' else 'Peak F1 (higher is better)')
        fig.suptitle('Species-paired effects at fp130 • matched seeds');figure(dst,'01_paired_effects',fig)
    if primary and (run/'action_paired.csv').is_file():
        data=pd.read_csv(run/'action_paired.csv');plot=data[(data.seed==2026)&(data.arm.isin(primary))&(data.comparison=='no_action_same_cg')&data.band.isin(['all','800-1200'])].copy()
        write_table(src/'peak_gains_costs.csv',plot);fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        for ax,band in zip(axes,['all','800-1200']):
            v=plot[(plot.band==band)&(plot.point=='fp130')].set_index('arm').reindex(primary);xx=np.arange(len(v));w=.25
            ax.bar(xx-w,v.gained,w,label='Gained TP',color='#217b70');ax.bar(xx,-v.lost,w,label='Lost TP',color='#a96631');ax.bar(xx+w,v.fp_cand-v.fp_ref,w,label='Net FP',color='#586c93')
            ax.set_xticks(xx,[short(x) for x in v.index],rotation=18,ha='right');ax.axhline(0,color='black',lw=.8);ax.set_ylabel('Peak count (160 spectra)');ax.set_title('Full spectrum' if band=='all' else '[800, 1200) cm⁻¹');ax.legend(fontsize=8)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        fig.suptitle('Per-peak changes against the identical no-action foundation • fp130');figure(dst,'02_peak_gains_costs',fig)
    if primary and (run/'froc.csv').is_file():
        froc=pd.read_csv(run/'froc.csv');plot=froc[(froc.seed==2026)&(froc.arm.isin(primary))&(froc.point=='fp130')].copy();write_table(src/'froc_paths.csv',plot)
        fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
        for ax,path in zip(axes,['fixed_spectrum','event_rerender']):
            for name,part in plot[plot.path==path].groupby('arm'):
                part=part.sort_values('prominence' if path=='fixed_spectrum' else 'threshold_slot_offset')
                actual=part[part.frozen.astype(str).str.lower()=='true'];label=f'{short(name)} · RMSE {actual.rmse.iloc[0]:.4f}'
                line=ax.plot(part.actual_fp,part.recall,'-',label=label,alpha=.85)[0]
                ax.scatter(actual.actual_fp,actual.recall,color=line.get_color(),marker='D',edgecolor='black',zorder=3)
            ax.axvline(1.3,ls='--',color='gray',lw=.8);ax.set_xlabel('Macro false positives per spectrum');ax.set_ylabel('Macro peak recall');ax.set_title('Fixed spectra • vary prominence' if path=='fixed_spectrum' else 'Re-rendered spectra • vary action threshold');ax.legend(fontsize=7)
        fig.suptitle('Frozen operating points marked with diamonds');figure(dst,'03_froc_paths',fig)
    if (run/'baseline_physics.csv').is_file():
        phy=pd.read_csv(run/'baseline_physics.csv',low_memory=False);ph=phy[(phy.fold.astype(str)=='all')&(phy.seed==2026)&phy.arm.isin(panorama)&(phy.point=='fp130')].copy();write_table(src/'physics_and_support.csv',ph)
        if len(ph):
            fig,axes=plt.subplots(1,2,figsize=(11,max(3.2,.4*len(ph)+1.4)),constrained_layout=True);idx=np.arange(len(ph))
            palette=[plt.get_cmap('tab10')(i%10) for i in idx]
            axes[0].barh(idx,ph.sigma_pred_over_sigma_true,color=palette);axes[0].axvline(1,color='black',ls='--');axes[0].set_xlabel('σ(prediction) / σ(measured)');axes[0].set_yticks(idx,[short(x) for x in ph.arm]);axes[0].invert_yaxis()
            axes[1].scatter(ph.matched_true_coverage,ph.appd_matched_cm,c=palette);axes[1].set(xlabel='Fraction of true peaks matched',ylabel='Matched center error (cm⁻¹)')
            fig.suptitle('Spectral contrast and matched peak geometry • fp130');figure(dst,'04_physics',fig)
    if (run/'efficiency.csv').is_file():
        ef=pd.read_csv(run/'efficiency.csv',low_memory=False)
        if {'p50_ms','p95_ms','arm','mode'}.issubset(ef):
            ep=ef[(ef['mode']=='end_to_end')&ef.arm.isin(panorama)&ef.p50_ms.notna()].copy();write_table(src/'inference_timing.csv',ep)
            if len(ep):
                fig,ax=plt.subplots(figsize=(7,max(2.5,.4*len(ep)+1.3)),constrained_layout=True);ids=np.arange(len(ep));ax.barh(ids,ep.p50_ms,color='#43587d');ax.scatter(ep.p95_ms,ids,marker='|',s=90,color='black')
                ax.set(yticks=ids,yticklabels=[short(a)+' · '+str(d) for a,d in zip(ep.arm,ep.device)],xlabel='Latency in ms • median and 95th percentile',title='Batch-one end-to-end inference');ax.invert_yaxis();figure(dst,'05_efficiency',fig)
    for receipt in sorted((run/'scores').glob('seed-*/*/SCORED.json')):
        if receipt.parent.name.startswith('archive_'):continue
        arm_conclusion(run,receipt.parent.name,int(receipt.parent.parent.name.split('-')[-1]))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',required=True,type=Path);a=p.parse_args();make(a.run)

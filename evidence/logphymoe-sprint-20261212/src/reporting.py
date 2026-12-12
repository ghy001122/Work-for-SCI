"""Write the paper-facing numbers and selection record from final source tables."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'tables'
REPORT=ROOT/'reports'

def write(name,sections):
    (REPORT/name).write_text('\n\n'.join(sections)+'\n',encoding='utf-8')

def md(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+ '|'.join(['---']*len(columns))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    main=pd.read_csv(T/'main_s2026.csv');p=main.query("point=='fp130'").set_index('method')
    pairs=pd.read_csv(T/'table2_core_ablation.csv').query("point=='fp130'").set_index(['method','comparator'])
    s=pd.read_csv(T/'stress.csv').query("point=='fp130'").set_index(['condition','method'])
    ext=pd.read_csv(T/'retrospective.csv',dtype={'wavelength':str}).query("point=='fp130'").set_index(['population','wavelength','method']).sort_index()
    cost=pd.read_csv(T/'table4_physics_and_efficiency.csv')
    bench=cost[cost.section.str.startswith('isolated deployment')].set_index('method')
    chosen=pd.read_csv(T/'choices_s2026.csv').query("point=='fp130' and method=='Transformer'")
    t=p.loc['Transformer'];lite=p.loc['S4-Lite10'];base=p.loc['S4_B10'];chall=p.loc['challenger']
    names={'B':'SpectroGen B','B_G':'SpectroGen B_G','S4_B10':'S4_B10','historical27':'历史 27 候选','challenger':'训练侧预选确定性对照','samepool_det':'同候选池确定性排序','MLP':'同输入 MLP','Transformer':'LogPhyMoE-Former'}
    row=lambda key:[names[key],f'{p.loc[key].macro_f1:.5f}',f'{p.loc[key].rmse:.5f}',f'{p.loc[key].actual_fp:.3f}',
                    str(int(p.loc[key].tp)),f'{100*p.loc[key].top1:.2f}%',f'{t.macro_f1-p.loc[key].macro_f1:+.5f}' if key!='Transformer' else '—']
    data=pairs.loc['Transformer','S4_B10'];comp=pairs.loc['Transformer','challenger']
    q=main[(main.method=='Transformer')&(main.point=='fp100')].iloc[0]
    ex=ext.loc['original_common_392','union'];expanded=ext.loc['coordinate_repair_394','union']
    match=pairs.loc['multi_log_displacement_matched','multi_linear_displacement_matched']
    nmatched=int(cost[cost.section.str.startswith('one-bin')].iloc[0].matched_paired_maps)
    documents=[
        '# LogPhyMoE-Sprint 论文数字与研究裁决',
        '**停止扩种子，可以进入论文写作。** 完成查询 IR 驱动的候选 Raman 谱选择器。四折中，它比复现 B、B_G 多找回真峰，检索也更好。相对 S4_B10 有检索和净真峰收益，相对预选确定性对照的宏峰 F1 较低。三条工程晋级线均未通过。',
        '内部主工作点为 fp130，Seed 2026。四折覆盖 88 种、160 件、794 个参考真峰。Top-1 按 38 种、72 个独立标本查询取物种宏平均，每折图库含 22 种。最后一列为 LogPhyMoE-Former 减对应方法的宏峰 F1。',
        md(['方法','宏峰 F1','宏 RMSE','假峰/谱','TP','Top-1','ΔF1'],[row(k) for k in names]),
        f"**真峰与定位。** 与 S4_B10 配对，新增 {int(data.gained)} 峰、丢失 {int(data.lost)} 峰，F1 差 {data.macro_f1_delta:+.5f}，按折分层的 10,000 次物种配对 95% 区间 [{data.macro_f1_ci_low:+.5f}, {data.macro_f1_ci_high:+.5f}]。{int(data.common_truth)} 个共同真峰的平均绝对峰位误差从 {t.anchor_common_appd:.3f} 增至 {t.appd:.3f} cm⁻¹，物种胜／平／负为 {int(data.win)}/{int(data.tie)}/{int(data.loss)}。相对预选确定性对照，F1 差 {comp.macro_f1_delta:+.5f} [{comp.macro_f1_ci_low:+.5f}, {comp.macro_f1_ci_high:+.5f}]，RMSE 差 {comp.rmse_delta:+.5f}。次工作点 fp100 的模型 F1 为 {q.macro_f1:.5f}，RMSE 为 {q.rmse:.5f}，假峰为 {q.actual_fp:.3f}/谱。",
        f"**可主张的物理与神经作用。** 多尺度卷积、Patch-Conformer、局部频移相关和跨供体注意力，在守面积、保序和盲区保护约束下至多替换一个波段或执行一次全谱配准。160 件中 {sum(chosen.j.eq(0))} 件保留锚点，{sum(chosen.pool_rank.gt(1))} 件选其他供体，{sum(chosen['shape'].eq(2))} 件选对数频移。冻结候选池后，三组异种 IR 置换使 Transformer 的 F1 分别降至 "+'、'.join(f"{p.loc['Transformer_perm'+str(i)].macro_f1:.5f}" for i in (1,2,3))+f"。五供体确定性对数相对线性 ΔF1 为 {pairs.loc['multi_log','multi_linear'].macro_f1_delta:+.5f}。位移分布在一个网格步长内匹配、两臂共用阈值后，{nmatched:,} 对单带映射上的 ΔF1 为 {match.macro_f1_delta:.5f}。这些结果支持真实查询参与排序，对数坐标、多供体与注意力各自的独立优势仍缺乏一致证据。",
        f"**缺带与噪声。** 低端遮挡 10% 和 25% 时，模型 F1 分别为 {s.loc['mask10','Transformer'].macro_f1:.5f}、{s.loc['mask25','Transformer'].macro_f1:.5f}，S4_B10 为 {s.loc['mask10','S4_B10'].macro_f1:.5f}、{s.loc['mask25','S4_B10'].macro_f1:.5f}。SNR 20/10 dB 时，模型为 {s.loc['snr20','Transformer'].macro_f1:.5f}/{s.loc['snr10','Transformer'].macro_f1:.5f}，10 dB 时冻结 B 为 {s.loc['snr10','B'].macro_f1:.5f}。",
        f"**已揭盲外部回顾。** 原共同队列 303 种／392 件／734 条，模型与 S4_B10 的并集 F1 分别为 {ex.loc['Transformer'].macro_f1:.5f}、{ex.loc['S4_B10'].macro_f1:.5f}，RMSE 为 {ex.loc['Transformer'].rmse:.5f}、{ex.loc['S4_B10'].rmse:.5f}，假峰为 {ex.loc['Transformer'].actual_fp:.3f}、{ex.loc['S4_B10'].actual_fp:.3f}/谱。模型 532、780、785 nm 的 F1 为 "+'、'.join(f"{ext.loc['original_common_392',w,'Transformer'].macro_f1:.5f}" for w in ['532','780','785'])+f"。仅修复 R250003、R250132 的降序坐标后，305 种／394 件／736 条上的 F1 为 {expanded.loc['Transformer'].macro_f1:.5f}、{expanded.loc['S4_B10'].macro_f1:.5f}。外部 Top-1 缺独立图库，记 NA。封存前检查文件形状曾将一条已揭盲旧 Raman 数组读入内存，未展示数值或用其训练、选模、调阈值。外部评分发生在新预测封存之后。[访问记录](../logs/retrospective_access.json)",
        f"**部署与稿件取舍。** 新排序器 67,578 参数，保留 405,267,203 参数的冻结 B。隔离进程 V100、原生 IR、batch=1 的 40 件计时中，模型 p50/p95 为 {bench.loc['Transformer'].p50_ms:.1f}/{bench.loc['Transformer'].p95_ms:.1f} ms。18,240 参数的 S4-Lite10 为 {bench.loc['S4-Lite10'].p50_ms:.1f}/{bench.loc['S4-Lite10'].p95_ms:.1f} ms，假峰 {lite.actual_fp:.3f}/谱，Top-1 {100*lite.top1:.2f}%，未通过替代门槛。保留冻结 B，结束新网络 2027/2028 扩种子。稿件可围绕约束候选、真实 IR 依赖、真峰得失和强确定性对照组织。",
        '[表 1 主比较](../tables/table1_main_comparison.csv) · [表 2 配对与消融](../tables/table2_core_ablation.csv) · [表 3 应用](../tables/table3_stress_and_retrospective.csv) · [表 4 物理与成本](../tables/table4_physics_and_efficiency.csv) · [四幅图](../figures) · [复算](REPLAY.md)'
    ]
    write('FINAL_PAPER_NUMBERS.md',documents)
    foldrows=[]
    for f in range(4):
        cfg=json.loads((ROOT/'configs'/f'branch_s2026_f{f}.json').read_text())
        fit=json.loads((T/f'fit_s2026_f{f}.json').read_text())
        foldrows.append([f,cfg['pool'],{'both':'线性、对数','linear':'线性'}[cfg['kind']],cfg['challenger']['kind'],
                         *[fit[m]['epochs'] for m in ['Transformer','MLP','Lite']]])
    cal=pd.read_csv(T/'calibration_s2026.csv').query("method=='Transformer'")
    metrics=lambda pt:cal[cal.point==pt].actual_fp
    write('MODEL_SELECTION.md',[
        '# LogPhyMoE-Sprint 模型选择',
        '每个外折 66 个训练种按原分组留出。内选用第 0 组验证，第 1、2 组相互提供供体库、重排器和幅度拟合。确定轮数后在三个训练侧留出组的全部标签上重拟。四折各用同一判据选择分支。每折余下 22 个物种按原 11/11 双向发布，评分种的 IR 可检索该折训练库，Raman 仅参与评分。[预先固定的设计](../configs/design.json)',
        md(['外折','最大供体数','形变候选','训练侧确定性对照','Transformer 轮数','MLP 轮数','Lite 轮数'],foldrows),
        'A 配置 D=48、LR=4×10⁻⁴、β=1.5、合成频移辅助损失权重 0.15。AdamW、batch=8、最多 30 轮，按内层留种选择。B 配置为非有限损失或无可用检查点时的后备，四折均使用 A。两种排序器共享信息、候选、标签及训练预算，参数分别为 67,578 与 53,466。MLP 使用独立训练的同设计卷积编码和池化读出。Lite 单独按训练侧融合输出拟合。',
        f"供体和幅度继承 S4。同种完全留出，内层用 LP10，正式谱用同折 B。新增拒绝阈值按对侧 11 种选择。Transformer 八个适配半折的实际 FP/谱范围为 fp130 {metrics('fp130').min():.3f}–{metrics('fp130').max():.3f}、fp100 {metrics('fp100').min():.3f}–{metrics('fp100').max():.3f}。全部对侧标本与阈值见[标定源表](../tables/calibration_s2026.csv)。B、B_G 保持原预测读出。",
        f"fp130 相对预选确定性对照，Transformer ΔF1 {comp.macro_f1_delta:+.5f}、ΔRMSE {comp.rmse_delta:+.6f}、ΔTop-1 {comp.top1_delta*100:+.2f} 个百分点。TP 净多 {int(t.tp-chall.tp)} 个，退化物种少 3 个，{int(comp.common_truth)} 个共同真峰的 APPD 差 {comp.common_appd_delta:+.3f} cm⁻¹。路线 A、B、C 全部未通过。S4-Lite10 对 S4_B10 的 ΔF1 {lite.macro_f1-base.macro_f1:+.5f}、ΔRMSE {lite.rmse-base.rmse:+.5f}、实际 FP {lite.actual_fp:.3f}、ΔTop-1 {(lite.top1-base.top1)*100:+.2f} 个百分点，也未通过。[原始判定](../configs/gate_2026.json)",
        '发布唯一回顾性神经代表时，按训练侧规则在原 88 种上取 5 供体、线性与对数候选。完整训练 1 轮，两个工作点拒绝阈值均为 0.15，分别在 160 个训练侧折外读出上确定。g/c_base 在 fp130 为 0.85/1.00，在 fp100 为 0.65/0.92。既有四折基线 2026–2028 的三种子重放与本轮新网络的种子数量分别记录。[全量部署锁](../configs/final_lock.json) · [三种子历史逐行](../tables/frozen_three_seed_history.csv)',
        '四折正式结果中的单供体对数确定性 F1 为 '+f"{p.loc['single_log'].macro_f1:.5f}"+'，单供体线性为 '+f"{p.loc['single_linear'].macro_f1:.5f}"+'。这两项是保留的正式对照。后验观察未用于更换预定主挑战者或外部模型。',
        '物理位移敏感性在正式网络锁定后执行。原线性匹配了中位位移，但单调缩减使部分候选的尾部不同。因此按相同供体、波段和有符号档位，仅保留位移中位数、P95 和最大值都相差不超过一个 2 cm⁻¹ 网格的成对映射。两臂复用原多供体线性分支对侧阈值，效用选择不读目标。同一附属分析同时报告 fp130 与 fp100。[匹配源表](../tables/matched_budget_summary.csv)',
        '候选菜单实际用绝对中位位移参与平手排序，预设文件写的是位移均方根。事后逐项检查四折、两个工作点的 4,560 次新候选正式发布选择，含真实和置换 IR。通过拒绝阈值的最高分精确并列数为 0，两种平手写法给出的正式候选编号全部一致。[平手复核](../tables/tie_order_audit.csv)',
        'Patch-Conformer 借鉴卷积增强的注意力编码，局部相关借鉴光流的相关匹配思想，本轮改为对数波数上的窄窗一维匹配。自注意力、卷积与相关匹配分别归属既有方法。本轮实现的是将它们用于查询条件化的物理候选选择、稀疏发布与弃权。[Conformer](https://arxiv.org/abs/2005.08100) · [RAFT](https://arxiv.org/abs/2003.12039) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)'
    ])
if __name__=='__main__':main()

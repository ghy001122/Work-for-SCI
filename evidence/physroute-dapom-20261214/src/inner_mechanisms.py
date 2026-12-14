"""S1 supplementary summaries, derived after all four decisions.

Input is limited to inner count and match records. Nothing here feeds a menu
choice, training trajectory, strong-rule setting or formal publication.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COND = ('clean', 'mask10', 'mask25', 'snr20', 'snr10')
METHODS = ('A3', 'G7', 'H7')


def _save(t, name, records):
    frame = pd.DataFrame.from_records(records)
    dest = t/(name+'.csv')
    tmp = dest.with_suffix('.tmp'+str(os.getpid()))
    frame.to_csv(tmp, index=False, encoding='utf-8')
    os.replace(tmp, dest)
    return frame


def _paired(l, r):
    return dict(gained=int((l & ~r).sum()), lost=int((~l & r).sum()),
                net_tp=int(l.sum()-r.sum()), common=int((l & r).sum()))


def _scope(category, c):
    if category == 'degraded_mean':
        return c.isin(COND[1:])
    if category == 'all_five':
        return c.isin(COND)
    return c == category


def _summaries(roles, t):
    sp = pd.read_csv(t/'inner_species.csv', keep_default_na=False)
    pv = pd.read_csv(t/'inner_peak_identity.csv', keep_default_na=False)
    vi = pd.read_csv(t/'inner_view.csv', keep_default_na=False)
    sp['recall'] = pd.to_numeric(sp.recall, errors='coerce')
    vi = vi[vi.method == 'R1_ref']
    assert not sp.duplicated(['role', 'fold', 'method', 'species', 'condition']).any()
    assert not pv.duplicated(['role', 'fold', 'sample_id', 'condition', 'segment', 'position']).any()
    table, comparison, gains = [], [], []
    for role in roles:
        s = sp[sp.role == role]
        p = pv[pv.role == role]
        v = vi[vi.role == role]
        assert set(s.fold) == set(p.fold) == set(v.fold) == set(range(4))
        for label in (*COND, 'degraded_mean', 'all_five'):
            data = s[_scope(label, s.condition)]
            peaks = p[_scope(label, p.condition)]
            views = v[_scope(label, v.condition)]
            n = views[['fold', 'sample_id']].drop_duplicates().shape[0]
            key = dict(point='fp130', role=role, condition=label,
                       species_roles=len(views[['fold', 'species']].drop_duplicates()),
                       unique_species=views.species.nunique(), specimen_roles=n,
                       unique_specimens=views.sample_id.nunique(), views=len(views), truth_ids=len(peaks))
            groups = {}
            for name, g in data.groupby('method', sort=False):
                groups[name] = g.set_index(['fold', 'species', 'condition']).sort_index()
                assert g.specimens.sum() == len(views)
                assert g.tp.sum()+g.fn.sum() == len(peaks)
                hit = peaks['hit_'+name].astype(bool)
                assert g.tp.sum() == hit.sum()
                old = peaks['union_A3'].astype(bool)
                metrics = g.groupby('condition')[['f1','rmse','recall','actual_fp','zero_rate']].mean().mean()
                row = dict(**key, method=name, kind=g.kind.iloc[0], menu=g.menu.iloc[0],
                           **metrics.to_dict(), tp=int(g.tp.sum()), fp=int(g.fp.sum()), fn=int(g.fn.sum()),
                           zero_views=int(g.zero.sum()), scalar=int(g.scalar.sum()),
                           relative=int(g.relative.sum()), in_A3=int((hit & old).sum()),
                           outside_A3=int((hit & ~old).sum()))
                if name in METHODS:
                    reachable = peaks['union_'+name].astype(bool)
                    maximum = int(data.loc[data.method == name+'_maxTP', 'tp'].sum())
                    assert int(g.tp.sum()) <= maximum <= int(reachable.sum())
                    row.update(peak_union=int(reachable.sum()), max_tp=maximum,
                               union_gain_vs_A3=int((reachable & ~old).sum()),
                               combinations=int(pd.to_numeric(g.combinations).sum()),
                               feasible=int(pd.to_numeric(g.feasible).sum()))
                table.append(row)
            pairs = [('G7', 'A3'), ('H7', 'A3'), ('H7', 'G7'), ('H7', 'H7_restore_relative'),
                     ('Rule*', 'R1_ref'), ('G7-simple', 'Rule*'), ('H7-simple', 'Rule*'),
                     ('H7-simple', 'G7-simple')]
            for lhs, rhs in pairs:
                if lhs not in groups or rhs not in groups:
                    continue
                a, b = groups[lhs], groups[rhs]
                assert a.index.equals(b.index)
                counts = _paired(peaks['hit_'+lhs].astype(bool), peaks['hit_'+rhs].astype(bool))
                tp = a.tp-b.tp
                assert tp.sum() == counts['net_tp']
                net = tp.groupby(level=['fold', 'species']).sum()
                comparison.append(dict(**key, lhs=lhs, rhs=rhs,
                                      **{'delta_'+m:(a[m]-b[m]).groupby(level='condition').mean().mean()
                                         for m in ('f1','rmse','recall','actual_fp','zero_rate')},
                                      **counts, net_fp=int((a.fp-b.fp).sum()),
                                      net_tp_positive_species_roles=int((net > 0).sum()),
                                      net_tp_negative_species_roles=int((net < 0).sum())))
            for lhs, rhs in [('G7','A3'),('H7','A3'),('H7','G7')]:
                left = peaks['union_'+lhs].astype(bool)
                right = peaks['union_'+rhs].astype(bool)
                rel = peaks.relative_reachable.astype(bool)
                count = _paired(left, right)
                gains.append(dict(**key, lhs=lhs, rhs=rhs,
                                  lhs_union=int(left.sum()), rhs_union=int(right.sum()),
                                  lhs_only=count['gained'], rhs_only=count['lost'],
                                  shared=count['common'], relative_reachable=int(rel.sum()),
                                  relative_outside_A3=int((rel & ~peaks.union_A3.astype(bool)).sum()),
                                  relative_outside_G7=int((rel & ~peaks.union_G7.astype(bool)).sum())))
    return table, comparison, gains


def opportunity(root=ROOT):
    """Optional LP-domain diagnostic. Sources are cached predictions and counts.

    No outer spectra, corpus, target masks or score calls are needed. All
    counts are action events relative to each expert's own original spectrum.
    """
    t, cache = Path(root)/'tables', Path(root)/'cache'
    frame = pd.read_csv(t/'inner_view.csv', keep_default_na=False)
    zero = np.array([0,1,1,1,4,4,4])
    rows = []
    for (role, f), subset in frame.groupby(['role','fold']):
        k = role+str(f)
        files = [cache/(k+tail+'.npz') for tail in ('','_actions','_counts')]
        if not all(p.is_file() for p in files):
            continue
        with np.load(files[0], allow_pickle=False) as zz:
            ids, c = zz['i'], zz['c']
        keyed = subset.set_index(['method','i','condition'])
        assert keyed.index.is_unique
        with np.load(files[1], allow_pickle=False) as aa, np.load(files[2], allow_pickle=False) as mm:
            for b in ('G','H'):
                opts = aa[b+'_legal'] & (aa[b+'_type'] != 0)
                beyond = ~aa[b+'_any']
                changed = aa[b+'_changed']
                types = aa[b+'_type']
                sig = aa[b+'_y'].astype('d')
                met = mm[b+'_met']
                hits = mm[b+'_hits']
                menu = b+'7'
                simple = menu+'-simple'
                has_simple = simple in keyed.index.levels[0]
                for i, j in zip(*np.nonzero(opts)):
                    key = (int(ids[i]), COND[c[i]])
                    ref = zero[j]
                    oracle = keyed.loc[(menu,*key), :]
                    published = int(keyed.loc[(simple,*key),'slot'] == j) if has_simple else None
                    yy, y0 = sig[i,j], sig[i,ref]
                    denom = y0 @ y0
                    shadow = y0*((yy @ y0)/denom) if denom > 0 else np.zeros_like(y0)
                    counts = _paired(hits[i,j], hits[i,ref])
                    assert counts['net_tp'] == met[i,j,0]-met[i,ref,0]
                    rows.append(dict(point='fp130', role=role, fold=f, sample_id=oracle.sample_id,
                                     species=oracle.species, condition=COND[c[i]], menu=menu,
                                     branch='relative' if types[i,j] == 2 else 'scalar', slot=j,
                                     zero_slot=ref, changed=int(changed[i,j]), beyond_any=int(beyond[i,j]),
                                     constrained_selected=int(oracle.slot == j), simple_selected=published,
                                     **counts, net_fp=int(met[i,j,1]-met[i,ref,1]),
                                     zero_silent=int(met[i,ref,:2].sum() == 0),
                                     action_silent=int(met[i,j,:2].sum() == 0),
                                     delta_rmse=met[i,j,3]-met[i,ref,3],
                                     response_rms=np.sqrt(np.mean((yy-y0)**2)),
                                     beyond_scale_rms=np.sqrt(np.mean((yy-shadow)**2))))
    if rows:
        _save(t, 'inner_action_deltas', rows)
    elif not (t/'inner_action_deltas.csv').exists():
        return
    actions = pd.read_csv(t/'inner_action_deltas.csv', keep_default_na=False)
    records = []
    for label in ('clean', 'degraded_mean', 'all_five'):
        part = actions[_scope(label, actions.condition)]
        for (role, menu, branch, flag), sub in part.groupby(['role','menu','branch','beyond_any']):
            for kind in ('candidate', 'constrained_selected', 'simple_selected'):
                if kind != 'candidate' and (sub[kind].astype(str) == '').all():
                    continue
                g = sub if kind == 'candidate' else sub[pd.to_numeric(sub[kind], errors='coerce') == 1]
                records.append(dict(point='fp130', role=role, condition=label, menu=menu, branch=branch,
                                    beyond_any=flag, subset=kind, action_events=len(g),
                                    views=len(g[['fold','sample_id','condition']].drop_duplicates()),
                                    specimens=g.sample_id.nunique(),
                                    **{k:int(g[k].sum()) for k in ('gained','lost','net_tp','net_fp','action_silent','zero_silent')},
                                    **{k:g[k].mean() for k in ('delta_rmse','response_rms','beyond_scale_rms')}))
    _save(t, 'SI_inner_opportunity', records)


def run(root=ROOT):
    t = Path(root)/'tables'
    gates = pd.read_csv(t/'inner_menu_gate.csv')
    assert len(gates) == 4 and set(gates.fold) == set(range(4)) and (gates.role == 'val').all()
    expr = pd.read_csv(t/'inner_expressivity.csv')
    roles = [r for r,g in expr.groupby('role') if set(g.fold) == set(range(4))]
    assert 'val' in roles
    table, comparison, gains = _summaries(roles, t)
    metrics = _save(t, 'SI_inner_methods', table)
    deltas = _save(t, 'SI_inner_deltas', comparison)
    unions = _save(t, 'SI_inner_union', gains)
    counts = ['views', 'specimens', 'eligible_experts', 'relative_pre_experts']
    flags = ('available','changed','beyond_own','beyond_any')
    counts.extend(flag+'_'+suffix for flag in flags for suffix in ('actions','views','specimens'))
    e = expr[expr.role.isin(roles)].groupby(['point','role','condition','menu','branch'])[counts].sum().reset_index()
    for flag in flags:
        e[flag+'_view_rate'] = e[flag+'_views']/e.views
        e[flag+'_action_rate'] = e[flag+'_actions']/e.available_actions.replace(0,np.nan)
    e = e.rename(columns={c:c.replace('specimens','specimen_roles') for c in counts if 'specimens' in c})
    _save(t,'SI_inner_expressivity',e.to_dict('records'))
    det = pd.read_csv(t/'inner_detectability.csv')
    causes = ['same_expert_gained','no_nearby_local_max','below_prominence','separation_or_assignment']
    det = det[det.role.isin(roles)]
    assert (det[causes[1:]].sum(axis=1) == det.same_expert_gained).all()
    deg = det[det.condition != 'clean'].assign(condition='degraded')
    g = pd.concat([det,deg]).groupby(['point','role','condition','menu'])[causes].sum().reset_index()
    _save(t,'SI_inner_causes',g.to_dict('records'))
    opportunity(root)
    out = Path(root)/'reports'
    out.mkdir(parents=True, exist_ok=True)
    parts = ['# Inner-menu evidence / 内层机制证据', '',
             '本表从四个独立内选决定落锁后的逐件计数汇总；不能将合并数用于准入或替代正式表现。'
             '条件内先按种合并标本计峰，再对折内物种等权；四折物种数相同，退化平均对四条件等权。'
             'TP、FP、视图、峰身份等整数为求和。一个物种或标本可在多个折角色出现，'
             '也可在多个工况重复；species_roles 和 specimen_roles 按折内去重，不是独立个体数。', '',
             'A3/G7/H7 是共享 R1 优先参照预算下的事后上界；_maxTP 是逐件无预算最大 TP；'
             '_legacyU 是沿用旧首个合法 D/R1/R2 参照的效用上界；_U 用新 R1 优先参照。'
             'H7_restore_relative 在 H7 最优组合里只还原相对动作，保留其余件及专家不变。'
             'Rule* 与 simple 为实际规则。规则得分均属内层开发证据。', '',
             '## Four degraded views / 四退化（内选）', '']
    def filtered(df, cond='degraded_mean'):
        return df[(df.role == 'val') & (df.condition == cond)]
    sample = filtered(metrics).iloc[0]
    parts.extend([f"覆盖 {sample.species_roles} 个折×种（{sample.unique_species} 个不同种）、"
                  f"{sample.specimen_roles} 个折×标本（{sample.unique_specimens} 件不同标本）、"
                  f"{sample.views} 个折×视图、{sample.truth_ids} 条折×视图参考峰身份。", '',
                  '|方法|宏F1|RMSE|宏FP|宏召回|宏静默|TP|FP|旧并集外命中|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in filtered(metrics).itertuples():
        if r.method in [*METHODS, 'Rule*','R1_ref','H7_restore_relative','G7-simple','H7-simple']:
            parts.append(f'|{r.method}|{r.f1:.5f}|{r.rmse:.5f}|{r.actual_fp:.5f}|{r.recall:.5f}|'
                         f'{r.zero_rate:.5f}|{r.tp}|{r.fp}|{r.outside_A3}|')
    parts.extend(['', '|比较|ΔF1|新增|丢失|净TP|净FP|','|---|---:|---:|---:|---:|---:|'])
    for r in filtered(deltas).itertuples():
        parts.append(f'|{r.lhs} − {r.rhs}|{r.delta_f1:+.5f}|{r.gained}|{r.lost}|{r.net_tp:+d}|{r.net_fp:+d}|')
    u = filtered(unions).iloc[-1]
    rel = filtered(e, 'degraded')
    rel = rel[(rel.menu == 'H7') & (rel.branch == 'relative')].iloc[0]
    parts.extend(['', f"H7 相对分支有 {rel.available_views}/{rel.views} 个视图可选；其中 "
                  f"{rel.beyond_any_views} 个视图至少有一个相对动作无法由原三个专家任意正突出度阈值复现。"
                  f"H7 和 G7 的真实命中并集分别有 {u.lhs_union} 和 {u.rhs_union} 条，"
                  f"H7 独有 {u.lhs_only}，G7 独有 {u.rhs_only}。"
                  f"相对动作总共可达 {u.relative_reachable} 条，其中 {u.relative_outside_A3} 条在 A3 并集之外。"
                  "这些是候选可达性，不是可部署的增益。", '',
                  '## Sources / 复算', '',
                  '运行 python src/inner_mechanisms.py（已有四折计数时）。'
                  '表位于 tables/SI_inner_*.csv，筛选 role=val；条件总计用 degraded_mean，'
                  '表达性与新增线索表用 degraded。train 若齐四折另列，只作拟合域诊断。'
                  'SI_inner_causes 对同一专家由零谱改为各动作后的新命中分型，计数单位是峰×动作，'
                  '同一参考峰可由多个动作命中，不能直接与去重并集相加。近邻指同一参考有效段内±4格；'
                  '阈下极大、间距/匹配竞争、无局部极大仅为检出条件线索。', ''])
    if (t/'SI_inner_opportunity.csv').is_file():
        parts.extend(['SI_inner_opportunity 用预测全轴上任意三专家调阈能否复现（beyond_any）'
                      '交叉列出同专家、同件、同工况相对零动作的增失和 FP 代价。candidate 逐动作计，'
                      'constrained_selected 仅计事后预算最优组合所选动作，simple_selected 仅计锁定简单规则所选动作。'
                      '各子集均为数据描述，不是正式发布成绩。response_rms 为完整轴上动作相对原谱的均方根变化，'
                      'beyond_scale_rms 为去掉最近纯尺度影子后的均方根变化；两者均不读目标。'
                      '轻量复算起点为 inner_action_deltas.csv；完整输入存在时直接复算自本折候选和计数缓存。', ''])
    tmp = out/'INNER_MECHANISMS.partial'
    tmp.write_text('\n'.join(parts), encoding='utf-8')
    os.replace(tmp,out/'INNER_MECHANISMS.md')
    return '\n'.join(parts)


if __name__ == '__main__':
    print(run())

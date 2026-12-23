"""V5 按种区组的全谱区间与窄义峰定位诊断。

严格轨每外折用预先固定配方在 44 种上训练，同一冻结生成器在独立 22 种上
校准，最后评估 22 种。配方与两个预测文件的 model ID 都应来自封存记录。
未接触校准标签前固定目标视图集合（默认四退化），不得跳过空谱、困难视图
或按测得结果筛选。相同采样协议下的物种可交换是边际覆盖的条件。

  cal = spectrum_scores(pc, yc, mc, species_c)
  test = spectrum_scores(pt, yt, mt, species_t)
  rows = split_conformal(cal, test, fit_species=fit, validation_species=inner,
                         cal_model=cal_checkpoint_id, test_model=test_checkpoint_id)
  lower, upper = band(pt, rows[1]["radius"])

默认 scale=1 给定宽半径。若用训练侧固定的正尺度（如预测的局部噪声），
提供形状可广播至 [样本,625] 的 scale。半径仍是统一标准化半径，转回
原单位后的宽度随尺度变化。无效点只从评分中排除，生成和区间不看目标。
经验轨可调用 empirical(oof_scores, test_scores)，用于 66 种训练内折外
汇总；生成器不同，无严格覆盖保证。峰位诊断调用 position_diagnostics，
输入两组 (species, [真实峰位], {真实峰位:匹配预测峰位}) 的可迭代对象，
使用真实重检后的一对一匹配，miss 留在联合指标。只匹配到的定位结果
不代表漏峰可靠性。无穷半径与无匹配均单列，禁止报告成有效有限保证。
"""
from fractions import Fraction
from math import ceil
import numpy as np

LEVELS = (.8, .9)


def _ids(labels):
    z = list(labels)
    if any(s is None or str(s).strip().lower() in ("", "nan", "none", "<na>") for s in z):
        raise ValueError("missing species")
    return [str(t) for t in z]


def _scales(pred, scale):
    p = np.asarray(pred, float)
    if p.ndim != 2 or p.shape[-1] != 625 or not np.isfinite(p).all():
        raise ValueError("expected finite complete predictions [rows,625]")
    s = np.broadcast_to(np.asarray(scale,float),p.shape)
    if not np.isfinite(s).all() or (s<=0).any():
        raise ValueError("scale must be finite and positive")
    return p,s


def spectrum_scores(pred,y,valid,species,scale=1.0):
    p,s = _scales(pred,scale)
    y = np.asarray(y,float)
    valid = np.asarray(valid,bool)
    ids = _ids(species)
    if valid.shape != p.shape or y.shape != p.shape or len(ids) != len(p):
        raise ValueError("shape mismatch")
    if not valid.any(axis=1).all() or not np.isfinite(y[valid]).all():
        raise ValueError("missing reference view or nonfinite valid values")
    score = (np.abs(np.where(valid,y,p)-p)/s).max(axis=1)
    by_species = {}
    for k,d in zip(ids,score):
        by_species[k] = max(by_species.get(k,0.),float(d))
    return by_species


def band(pred, radius, scale=1.0):
    p,s = _scales(pred,scale)
    if radius<0 or np.isnan(radius):
        raise ValueError("invalid radius")
    return p-radius*s,p+radius*s


def _check_scope(cal,test,fit_species,validation_species,cal_model,test_model,strict):
    a,b = set(_ids(cal)),set(_ids(test))
    f,v = set(_ids(fit_species)),set(_ids(validation_species))
    if len(a)!=len(cal) or len(b)!=len(test) or a&b or a&f or b&f or not v.issubset(f):
        raise ValueError("species overlap, ambiguous ID or invalid validation scope")
    if not f or not a or not b:
        raise ValueError("empty split")
    if strict and (len(f),len(a),len(b))!=(44,22,22):
        raise ValueError("expected 44/22/22 species")
    if not cal_model or cal_model != test_model:
        raise ValueError("calibration and test must share one frozen generator")


def _summary(cal,test,track):
    c = np.sort(np.asarray(list(cal.values()),float))
    t = np.asarray(list(test.values()),float)
    if any((u<0).any() or np.isnan(u).any() for u in (c,t)):
        raise ValueError("invalid nonconformity score")
    rows = []
    for level in LEVELS:
        rank = ceil((len(c)+1)*Fraction(str(level)))
        q = float(c[rank-1]) if rank<=len(c) else float('inf')
        covered = t<=q
        rows.append(dict(track=track,level=level,rank=rank,n_cal=len(c),n_test=len(t),
                         radius=q,uninformative=not np.isfinite(q),
                         coverage=float(covered.mean()) if len(t) else None,
                         observed_coverage=float((covered & np.isfinite(t)).mean()) if len(t) else None,
                         finite_cal=int(np.isfinite(c).sum()),finite_test=int(np.isfinite(t).sum())))
    return rows


def split_conformal(cal,test,*,fit_species,cal_model,test_model,validation_species=(),strict=True):
    _check_scope(cal,test,fit_species,validation_species,cal_model,test_model,strict)
    return _summary(cal,test,'split_full_spectrum')


def empirical(oof_scores,test_scores):
    if set(_ids(oof_scores)) & set(_ids(test_scores)) or not oof_scores or not test_scores:
        raise ValueError("empirical OOF and test require distinct nonempty species")
    return _summary(oof_scores,test_scores,'empirical_only')


def _positions(rows):
    joint,matched,all_ids = {},{},set()
    n = misses = empty = 0
    for sp,refs,hits in rows:
        k = _ids([sp])[0]
        all_ids.add(k)
        refs = list(refs)
        if len(set(refs))!=len(refs) or not set(hits)<=set(refs) or len(set(hits.values()))!=len(hits):
            raise ValueError("reference identities and matches must be unique")
        if not np.isfinite(refs+list(hits.values())).all():
            raise ValueError("invalid reference or match")
        empty += int(not refs)
        for nu in refs:
            n+=1
            if nu in hits:
                d=abs(float(nu)-float(hits[nu]))
                matched[k]=max(matched.get(k,0.),d)
            else:
                misses+=1
                d=float('inf')
            joint[k]=max(joint.get(k,0.),d)
    meta=dict(species=len(all_ids),targets=n,misses=misses,empty_views=empty,
              species_no_reference=len(all_ids)-len(joint),species_no_match=len(all_ids)-len(matched))
    return all_ids,joint,matched,meta


def position_diagnostics(cal_rows,test_rows,*,fit_species,cal_model,test_model,validation_species=(),strict=True):
    ac,jc,mc,ic=_positions(cal_rows)
    at,jt,mt,it=_positions(test_rows)
    _check_scope(ac,at,fit_species,validation_species,cal_model,test_model,strict)
    return dict(cal=ic,test=it,joint=_summary(jc,jt,'position_joint'),
                matched_only=_summary(mc,mt,'matched_position_diagnostic'))

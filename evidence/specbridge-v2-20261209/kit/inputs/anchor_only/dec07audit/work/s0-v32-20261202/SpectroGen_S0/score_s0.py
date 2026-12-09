"""Score aligned training OOF spectra. Example:
python score_s0.py --data train.npz --prediction B=runs/B/b_oof.npz --prediction BG=runs/BG/bg_oof.npz --out scores
Use NAME=archive.npz::array_key to score a named array instead of 'pred'.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from reference_metrics import spectrum_metrics
from stage0_common import resolve_folds

def strings(x,name):
    if x.ndim!=1 or x.dtype.kind not in "SU":
        raise ValueError(f"{name}: expected a vector of text identifiers")
    text=x.astype(str)
    if any(not item.strip() for item in text):
        raise ValueError(f"{name}: empty identifier")
    return text

def join_predictions(path,key,truth,ids,species,fold):
    with np.load(path,allow_pickle=False) as p:
        other=strings(p['sample_id'],'prediction IDs')
        if len(set(other))!=len(other) or set(other)!=set(ids):
            raise ValueError(f"{path}: OOF IDs are missing, repeated or external to truth")
        idx={sid:i for i,sid in enumerate(other)}
        order=[idx[sid] for sid in ids]
        pred_species=strings(p['species'],'OOF species')
        pred_fold=p['fold']
        if pred_species.shape!=ids.shape or pred_fold.shape!=ids.shape or pred_fold.dtype.kind not in "iu":
            raise ValueError(f"{path}: malformed OOF identifiers")
        if not np.array_equal(species,pred_species[order]) or not np.array_equal(fold,pred_fold[order]):
            raise ValueError(f"{path}: species or fold mismatch")
        if not np.array_equal(truth['raman_axis'],p['raman_axis']):
            raise ValueError(f"{path}: Raman coordinates differ")
        if 'raman_mask' in p and (p['raman_mask'].shape!=truth['raman_mask'].shape
                or p['raman_mask'].dtype!=np.dtype(bool) or not np.array_equal(truth['raman_mask'],p['raman_mask'][order])):
            raise ValueError(f"{path}: supplied observation mask disagrees with reference")
        # Model-dependent readability or support flags never shrink the truth mask.
        pred=p[key]
        if pred.shape!=truth['raman'].shape:
            raise ValueError(f"{path}: incompatible prediction shape")
        fraction=float(p['missing_fraction'].item()) if 'missing_fraction' in p else 0.
        if not 0<=fraction<=1:
            raise ValueError("expected missing_fraction in [0,1]")
        return pred[order], fraction

def defined_mean(values):
    selected=[v for v in values if v is not None]
    return float(np.mean(selected)) if selected else None

def score(y,axis,mask,ids,species,fold,pred,tag):
    rows=[]
    for i,sid in enumerate(ids):
        m=spectrum_metrics(y[i],pred[i],axis,mask[i],prominence=.10,min_distance_cm=8.,tolerance_cm=8.)
        tp=m['n_matched_peaks']
        rows.append(dict(**tag,sample_id=sid,species=species[i],fold=int(fold[i]),n_valid=m['n_valid'],
                         tp=tp,fp=m['n_pred_peaks']-tp,fn=m['n_true_peaks']-tp,rmse=m['rmse']))
    groups=defaultdict(list)
    for r in rows: groups[r['species']].append(r)
    by_species=[]
    for s,group in sorted(groups.items()):
        tp,fp,fn=[sum(r[k] for r in group) for k in ('tp','fp','fn')]
        denom=2*tp+fp+fn
        by_species.append(dict(**tag,species=s,fold=group[0]['fold'],n=len(group),tp=tp,fp=fp,fn=fn,
            peak_f1=2*tp/denom if denom else 1., empty_both=int(not denom),
            precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
            fp_per_spectrum=fp/len(group),rmse=defined_mean(r['rmse'] for r in group)))
    summary=dict(**tag,n_species=len(groups),n_spectra=len(rows),
                 tp_total=sum(r['tp'] for r in rows),fp_total=sum(r['fp'] for r in rows),
                 fn_total=sum(r['fn'] for r in rows),n_empty_both=sum(s['empty_both'] for s in by_species))
    for field in ('peak_f1','rmse','fp_per_spectrum','precision','recall'):
        summary[field]=defined_mean(s[field] for s in by_species)
    for field in ('precision','recall'):
        summary['n_defined_'+field]=sum(s[field] is not None for s in by_species)
    summary['peak_f1_excl_empty_both']=defined_mean(s['peak_f1'] for s in by_species if not s['empty_both'])
    return rows,by_species,summary

def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--prediction',action='append',required=True,metavar='NAME=FILE[::KEY]')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with np.load(a.data,allow_pickle=False) as z:
        d={k:z[k] for k in ('sample_id','species','raman','raman_mask','raman_axis')}
        if 'split' in z and not np.all(z['split']=='train'): raise ValueError("Expected train-only OOF truth")
        ids=strings(d['sample_id'],'truth IDs'); species=strings(d['species'],'truth species')
        fold=resolve_folds(ids,species,z['fold'] if 'fold' in z else None)
    if d['raman'].shape!=(len(ids),len(d['raman_axis'])) or d['raman_mask'].shape!=d['raman'].shape:
        raise ValueError('Truth ID and target shapes disagree')
    samples=[]; species_rows=[]; summaries=[]; seen=set(); fraction=None
    for arg in a.prediction:
        name,sep,location=arg.partition('=')
        if not (sep and name.strip() and location) or name in seen:
            p.error('Each prediction needs a distinct NAME=FILE[::KEY]')
        seen.add(name)
        file,sep,key=location.partition('::')
        arr,f=join_predictions(Path(file),key if sep else 'pred',d,ids,species,fold)
        if fraction is not None and f!=fraction: raise ValueError('Compare the same missing_fraction; score differing conditions separately')
        fraction=f
        r,s,m=score(d['raman'],d['raman_axis'],d['raman_mask'],ids,species,fold,arr,{'model':name,'missing_fraction':f})
        samples.extend(r);species_rows.extend(s);summaries.append(m)
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/'sample.csv',samples);write_csv(a.out/'species.csv',species_rows);write_csv(a.out/'summary.csv',summaries)
    fields=['peak_f1','peak_f1_excl_empty_both','rmse','fp_per_spectrum','precision','recall']
    lines=['# Stage 0 折外评分','',
           '在真值的有效 Raman 掩码内按固定相对强度刻度评分；未对预测谱再归一化。突出度 0.10，最小峰距及一对一容差均为 8 cm⁻¹。种内先合并各标本的 TP、FP、FN，再求该种 F1；全体种等权。三项均为零时记 1，同时报告剔除该类物种的 F1。RMSE 先在种内平均标本，再平均物种。Precision、recall 在各自有定义的种上等权平均，分母种数见 summary.csv。','',
           '| 模型 | F1 | 剔除双方无峰种 F1 | RMSE | FP/谱 | Precision | Recall | 双方无峰种 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        scores=['—' if s[k] is None else f'{s[k]:.5f}' for k in fields]
        model=s['model'].replace('|','\\|')
        lines.append('| '+' | '.join([model,*scores,str(s['n_empty_both'])])+' |')
    (a.out/'scores.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
if __name__=='__main__':main()

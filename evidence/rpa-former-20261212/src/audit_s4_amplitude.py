"""复算 LogPhyMoE-Sprint 的 S4_B10 供体幅度，仅需 NumPy 和公开快照。

python audit_s4_amplitude.py evidence/logphymoe-sprint-20261212
可加 --csv audit.csv 导出 800 行诊断。无训练、无外部目标读取。仅 fp130。
固定来源 https://github.com/ghy001122/Work-for-SCI/tree/3987cf6bed4edf38c2291fd7697171643b1e87a1/evidence/logphymoe-sprint-20261212
依据 src/apply_locked.py、src/original/src/preprocess.py 与 src/original/specbridge_v2/data.py
独立实现。B 沿用同工况已归档的输出。TP、FP 取逐件表，无重新用目标检峰或改动模型。
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

IR = np.arange(374., 4002., 2.)
CONDITIONS = ("clean", "mask10", "mask25", "snr20", "snr10")


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def preprocess(xy, condition, sample_id):
    x, y = xy.T
    r = np.searchsorted(x, IR).clip(0, len(x) - 1)
    l = (r - 1).clip(0)
    m = (IR >= x[0]) & (IR <= x[-1])
    m &= ((x[r] - x[l]) <= 5 * np.median(np.diff(x))) | (x[r] == IR)
    if condition.startswith('mask'):
        end = IR[0] + int(condition[4:]) / 100 * (IR[-1] - IR[0])
        l = np.where(x[r] == IR, r, l)
        m &= ~((x[r] >= IR[0]) & (x[l] <= end))
    if condition.startswith('snr'):
        digest = hashlib.blake2b(str(sample_id).encode(), digest_size=8).digest()
        rng = np.random.default_rng(20261211 ^ int.from_bytes(digest, 'little'))
        obs = (x >= IR[0]) & (x <= IR[-1])
        v = y - y[obs].min()
        eps = rng.standard_normal(len(y))
        eps *= np.sqrt(np.mean(v[obs]**2) / np.mean(eps[obs]**2)) * 10**(-int(condition[3:]) / 20)
        y = y + eps
    t = np.interp(IR[m], x, y)
    p = np.zeros(len(IR), 'f')
    if np.ptp(t) > 0:
        p[m] = (t - t.min()) / np.ptp(t)
    return p, m


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=float)))


def log_ratio(a, b):
    return np.log((rms(a) + 1e-5) / (rms(b) + 1e-5))


def choose(x, m, lib, fixed_id=None):
    d = lib['ir']
    cm = m & lib['ir_mask']
    den = cm.sum(1)
    numer = np.where(cm, (d.astype(float) - x.astype(float))**2, 0).sum(1)
    distances = np.sqrt(np.divide(numer, den, out=np.full(len(den), np.inf), where=den > 0))
    order = np.lexsort((lib['ids'], distances))
    short = order[np.isfinite(distances[order])][:10]
    if fixed_id is not None:
        short = np.flatnonzero(lib['ids'] == fixed_id)
    features, spectra = [], []
    for j in short:
        z, c = d[j], cm[j]
        adj = c[1:] & c[:-1]
        w = np.where(lib['mask'][j], lib['raman'][j], lib['mean'])
        spectra.append(w)
        features.append([
            log_ratio(x[c], z[c]),
            log_ratio(np.diff(x)[adj], np.diff(z)[adj]) if adj.any() else 0.,
            rms(x[c] - z[c]), np.log(rms(w) + 1e-5), lib['mask'][j].mean(),
            m.mean(), c.mean()
        ])
    feat = np.array(features)
    logits = ((feat - lib['rank_mu']) / lib['rank_sd']) @ lib['rank_coef'] + lib['rank_intercept']
    s = -2 * distances[short] + lib['density'][short] + .25 * np.ptp(distances[short]) * np.tanh(logits)
    best = np.lexsort((lib['ids'][short], -s))[0]
    z = (feat[best] - lib['scale_mu']) / lib['scale_sd']
    terms = z * lib['scale_b'][1:]
    raw = lib['scale_b'][0] + terms.sum()
    amp = np.exp(np.clip(raw, np.log(.025), np.log(2.)))
    return lib['ids'][short[best]], amp, raw, terms, z, spectra[best]


def replay(root):
    with (root / 'tables' / 'stress_specimens.csv').open(encoding='utf-8-sig', newline='') as fh:
        counts = {(r['sample_id'], r['condition']): r for r in csv.DictReader(fh)
                  if r['point'] == 'fp130' and r['method'] == 'S4_B10'}
    if len(counts) != 800:
        raise ValueError("需要四折 fp130 的 800 个标本与工况组合")
    rows = []
    for f in range(4):
        prefix = root / 'cache' / f'stress_s2026_f{f}'
        q, lib, out = (load_npz(str(prefix) + suffix + '.npz') for suffix in ('', '_library', '_output'))
        if tuple(q['conditions']) != CONDITIONS:
            raise ValueError('工况次序变化')
        clean = {}
        for ic, c in enumerate(CONDITIONS):
            for n, sid in enumerate(q['ids']):
                i = ic * len(q['ids']) + n
                if out['ids'][i] != sid or out['condition'][i] != c:
                    raise ValueError('归档输入与输出未对齐')
                lo, hi = q['offset'][n:n+2]
                x, m = preprocess(q['native'][lo:hi], c, sid)
                j, a, raw, t, z, d = choose(x, m, lib)
                g, k, _ = q['controller'][n, 0]
                y = .9 * g * k * (a * d.astype(float)) + .1 * out['B'][i]
                err = np.max(abs(y - out['S4_B10'][i, 0]))
                if not np.isfinite(err) or err > 1e-7:
                    raise ValueError(f'发布谱不一致 {sid} {c} {err}')
                if ic == 0:
                    clean[sid] = (j, raw, t)
                j0, raw0, t0 = clean[sid]
                # 事后固定干净首供体，仅分解幅度头，禁止用此路径在部署中择优。
                fixed_raw = raw if j == j0 else choose(x, m, lib, fixed_id=j0)[2]
                without_cov = raw - t[5:].sum()
                met = counts[sid, c]
                if int(met['fold']) != f:
                    raise ValueError('折号不一致')
                tp, fp = int(met['tp']), int(met['fp'])
                row = dict(fold=f, condition=c, sample_id=sid, donor=j, changed=int(j != j0),
                           amp=a, floor=int(raw <= np.log(.025)), ceiling=int(raw >= np.log(2.)),
                           tp=tp, fp=fp, no_peaks=int(tp + fp == 0), raw_log_amp=raw,
                           delta_raw=raw - raw0, cov_term=t[5:].sum(), abs_error=err,
                           delta_fixed_donor=fixed_raw - raw0, delta_reselect=raw - fixed_raw,
                           hits_bound_if_cov_at_mean=int(without_cov <= np.log(.025) or without_cov >= np.log(2.)))
                for b in range(7):
                    row[f'z{b+1}'] = z[b]
                    row[f'term{b+1}'] = t[b]
                    row[f'delta_term{b+1}'] = t[b] - t0[b]
                rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", nargs="?", type=Path, default=Path("evidence/logphymoe-sprint-20261212"))
    p.add_argument("--csv", type=Path, help="可选。导出逐标本的诊断数值，不能覆盖已有文件")
    args = p.parse_args()
    rows = replay(args.snapshot)
    print('n', len(rows), 'max abs error', max(r['abs_error'] for r in rows))
    print('condition fold n changed floor ceiling no_peaks tp fp median_amp median_cov_term median_z7')
    for c in CONDITIONS:
        for f in (0, 1, 2, 3, 'all'):
            g = [r for r in rows if r['condition'] == c and (f == 'all' or r['fold'] == f)]
            print(c, f, len(g),
                  *(sum(r[k] for r in g) for k in ('changed', 'floor', 'ceiling', 'no_peaks', 'tp', 'fp')),
                  *(round(float(np.median([r[k] for r in g])), 5) for k in ('amp', 'cov_term', 'z7')))
        print('hits bound if z6=z7=0 (diagnostic only)', sum(r['hits_bound_if_cov_at_mean'] for r in g))
        print('mean log-amp change given clean donor, then reselect',
              np.mean([[r['delta_fixed_donor'], r['delta_reselect']] for r in g], axis=0).round(6))
        print('mean paired changes (log amplitude before clip, terms 1 to 7)')
        print(np.mean([[r['delta_raw']] + [r[f'delta_term{i}'] for i in range(1, 8)]
                       for r in rows if r['condition'] == c], axis=0).round(6))
    if args.csv:
        with args.csv.open('x', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()


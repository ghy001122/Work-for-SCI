"""Cost and input-compatibility evidence only. No scores or targets are read.

Reads the historical timing table, configuration/trajectory metadata, and
one scalar per CPU-inference archive. No forward pass or timing rerun.
"""
from pathlib import Path
import csv
import json
import numpy as np

R = Path(__file__).resolve().parents[1]
K,T = R/'configs',R/'tables'
ARMS = dict(att='Graph', mlp='MLP')


def config(name):
    return json.loads((K/name).read_text(encoding='utf-8-sig'))


def collect():
    with (T/'legacy/native_cost.csv').open(encoding='utf-8-sig') as f:
        old = {q['arm']:q for q in csv.DictReader(f)}
    result = []
    for arm,name in [('B','B'),('D','D'),('r','Rule'),('neural','PhysRoute'),('mlp','MatchedMLP')]:
        r = old[arm]
        result.append(dict(kind='legacy_native',version='20261213',arm=name,fold=0,
            input='raw IR to output',device=r['device'],n=r['n'],batch=r['batch'],warmup=r['warmup'],
            native_p50_ms=r['p50_ms'],native_p95_ms=r['p95_ms'],native_output_max_abs=r['max_abs'],
            frozen_B=r['backbone'],neural=r['neural'],heads=r['physical_heads'],system=r['parameters'],
            source='tables/legacy/native_cost.csv#'+arm))
    backbone,heads = int(old['neural']['backbone']),int(old['neural']['physical_heads'])
    def params(n):
        return dict(frozen_B=backbone,heads=heads,neural=n,system=backbone+heads+n)
    for arm in ('Rule*','G7-simple','H7-simple'):
        result.append(dict(kind='parameters',version='DAPOM',arm=arm,**params(0),
                           source='tables/legacy/native_cost.csv#r; src/select_menu.py'))
    sizes = {}
    for f in range(4):
        lock = config(f'lock{f}.json')
        enabled = lock['menu']!='A3'
        for role in (('fit','refit') if enabled else ('fit',)):
            path = f'{role}{f}_logs.json'
            log = config(path)
            for arm,rows in log.items():
                if not rows:
                    continue
                assert len(rows)==(6 if role=='fit' else lock[arm]['epoch'])
                assert [r['epoch'] for r in rows]==list(range(1,len(rows)+1))
                assert all(r['seed']==2026 and r['params']==rows[0]['params'] for r in rows)
                last = rows[-1]
                n = last['params']
                assert sizes.setdefault(arm,n)==n
                first,after = last['first_batch'],last['connected_batch']
                assert np.isfinite([first['head'],after['U'],after['V']]).all()
                assert min(first['head'],after['U'],after['V'])>0
                result.append(dict(kind='inner_fit' if role=='fit' else 'refit',version='DAPOM',
                    arm=ARMS[arm],fold=f,menu=last['menu'],effective_menu=lock['menu'],
                    input='cached features to optimizer updates',device=last['device'],
                    species=44 if role=='fit' else 66,batch=40,epochs=len(rows),
                    train_seconds=sum(r['seconds'] for r in rows),seed=2026,**params(n),
                    delta_neural_vs_legacy=n-int(old['neural' if arm=='att' else 'mlp']['neural']),
                    grad_head_first=first['head'],grad_U_after=after['U'],grad_V_after=after['V'],
                    source='configs/'+path+'#'+arm))
    for role in ('formal','cal'):
        for path in sorted(K.glob(role+'*_roles.json')):
            m = config(path.name)
            err = m.get('native_replay_max_abs')
            source = 'configs/'+path.name
            if err is None:
                # This lone initial input passed array_equal before the logging
                # switch; retain the test provenance rather than invent a log.
                assert path.name=='cal1_0_0_roles.json'
                err = [0.,0.,0.,0.]
                source += '; initial strict array_equal passed'
            assert err[2:]==[0,0] and max(err)<=1e-7
            result.append(dict(kind='input_replay',version='DAPOM',fold=m['fold'],menu=m['menu'],
                input='frozen grid IR to 4x1024 channels',role=role,n=m['views'],
                destination_half=m['destination_half'] if role=='cal' else 'both',
                point=['fp130','fp100'][m['point']],signal_max_abs=err[0],
                derivative_max_abs=err[1],mask_max_abs=err[2],boundary_max_abs=err[3],source=source))
    for f in range(4):
        lock = config(f'lock{f}.json')
        if lock['menu']=='A3':
            continue
        for arm,name in ARMS.items():
            ep = lock[arm]['epoch']
            if not ep:
                continue
            for p in (0,1):
                path = R/'cache'/f'formal{f}_{p}_-1_{arm}_e{ep}_scores.npz'
                if path.is_file():
                    with np.load(path,allow_pickle=False) as timing:
                        elapsed = float(timing['normal_seconds'])
                    n = config(f'formal{f}_{p}_-1_roles.json')['views']
                    result.append(dict(kind='cached_forward',version='DAPOM',arm=name,
                        menu=lock['menu'],fold=f,role='formal',n=n,batch=64,warmup=0,
                        input='cached features to scores; normal only',device='CPU',**params(sizes[arm]),
                        point=['fp130','fp100'][p],forward_seconds=elapsed,
                        amortized_ms_per_view=elapsed*1000/n,
                        source='cache/'+path.name+'#normal_seconds'))
    return result


def report(rows):
    def subset(kind):
        return [r for r in rows if r['kind']==kind]
    native = {r['arm']:r for r in subset('legacy_native')}
    replay = subset('input_replay')
    inner,refit = subset('inner_fit'),subset('refit')
    info = {q['arm']:q for q in inner}
    current = subset('cached_forward')
    out = ['# 推理代价、训练预算与输入复演','',
           '本轮没有重测新模型从原生 IR 到最终谱的端到端时延。旧版 V100 单件基准和新模型 CPU 缓存前向分列，不能相减或计算加速比。','',
           '## 参数与训练','',
           '| 方法 | 神经参数 | 相对同类旧读出增加 | 含冻结 B 与三专家物理头 |',
           '|---|---:|---:|---:|']
    for arm,x in info.items():
        out.append(f"| {arm} | {x['neural']:,} | {x['delta_neural_vs_legacy']:+,} | {x['system']:,} |")
    out += ['',f"本轮每条完整新路径复用 B 的 {x['frozen_B']:,} 个参数和按原计数口径的 {x['heads']} 个物理头参数。Rule*、G7-simple、H7-simple 没有额外神经参数。新路由器替换旧路由器，二者不叠加；A3 回退折仍使用原版权重。图库、缓存、优化器状态和固定数值阈值不计为神经参数。",'',
            '| 训练阶段 | 轨迹数 | 累计轮数 | 训练循环累计秒数 |',
            '|---|---:|---:|---:|']
    for name,r in [('44 种拟合',inner),('66 种重拟',refit)]:
        out.append(f"| {name} | {len(r)} | {sum(q['epochs'] for q in r)} | {sum(q['train_seconds'] for q in r):.3f} |")
    out += ['',f"以上为 {inner[0]['device']} 各轮日志的训练循环计时之和，不含候选构建、上传、初始化、验证与存盘。每批上限 8 件 × 5 视图，尾批保持同件分组。所有轨迹的首个有监督批次末层梯度及后续 PRIB 上游 U/V 梯度均有限且非零。",'',
            '## 旧版原生 V100 计时','',
            '旧版折 0 的 40 件正常输入，batch 1，预热 3 件。以下均为历史测量；旧 Rule 与本轮 Rule* 不同。','',
            '| 历史路径 | 中位数 (ms) | P95 (ms) |',
            '|---|---:|---:|']
    for name,v in native.items():
        out.append(f"| {name} | {float(v['native_p50_ms']):.2f} | {float(v['native_p95_ms']):.2f} |")
    out += ['','## 新版 CPU 缓存前向','']
    if current:
        out += ['每次以缓存特征起算，包含标准化、张量转换及常规前向，batch 上限 64。总秒数除以视图数给出摊销耗时，无预热和重复计时。不含原生 IR 预处理、冻结 B、检索配准、分量分解、投票、调阈枚举、硬发布、置换和文件读写。','',
                '| 折 | 菜单 | 工作点 | 路径 | 视图数 | 总秒数 | 摊销 ms/视图 |','|---|---|---|---|---:|---:|---:|']
        for v in current:
            out.append(f"| {v['fold']} | {v['menu']} | {v['point']} | {v['arm']} | {v['n']} | {v['forward_seconds']:.4f} | {v['amortized_ms_per_view']:.3f} |")
    else:
        out.append('暂无已封存的常规前向计时。')
    out += ['','## 原生 IR 输入一致性','',
            f"共 {len(replay)} 个标定或正式预测输入块，{sum(r['n'] for r in replay):,} 行次（含工作点与角色重复，不是独立样本）。从冻结原生轴 IR 和原掩码复演 4×1024 输入。强度、导数、可见性、段边界四通道绝对误差最大值分别为 "+'、'.join(f"{max(r[k+'_max_abs'] for r in replay):.6g}" for k in ('signal','derivative','mask','boundary'))+'。保留归档输入，不改动预测侧原值。首个 cal1_0_0 通过逐位断言；其他块以数值通道 ≤1e−7、掩码和段边界逐位相等验收。这是输入通道的一致性，不是新输出谱的原生推理复测。','',
            '来源：[cost.csv](../tables/cost.csv)，包括各项相对路径与适用口径；旧版原生基准见 [native_cost.csv](../tables/legacy/native_cost.csv)。只汇总配置、训练日志与计时标量，不读取评分或真值。']
    return '\n'.join(out)+'\n'


def run():
    rows = collect()
    p = T/'cost.csv'
    q = R/'reports'/'COST.md'
    with p.with_suffix('.partial').open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    q.with_suffix('.partial').write_text(report(rows),encoding='utf-8')
    p.with_suffix('.partial').replace(p)
    q.with_suffix('.partial').replace(q)
    print(len(rows),'rows;',sum(r['kind']=='cached_forward' for r in rows),'CPU timing records')


if __name__=='__main__':
    run()

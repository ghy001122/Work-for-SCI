"""Independent post-seal G1 reconstruction from three row-level CSVs and four sealed archives.

Run with python -B evidence/spectroflow-repair-20261216/src/recheck_core.py. This reads
neither primary summary tables nor original reference spectra. No pipeline
imports, fitting, reselection or changes to released predictions.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from collections import defaultdict,Counter
from pathlib import Path
import csv
import json
import math
import numpy as np

R=Path(__file__).resolve().parents[1]
T=R/'tables'
COND=('clean','mask10','mask25','snr20','snr10')
METRICS=('f1','macro_fp','recall','top1','zero','rmse','zero_hit')
ACTION=('Repair','probe','MLP','MLPprobe')
COMPARE={'Repair':['S','W','Wplus','guard','old','MLP','R','B','B_G','probe'],
         'guard':['old','S'],'probe':['S','MLPprobe'],'MLP':['S']}
B=10000


def rows(key):
    with (T/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def key(r):
    return int(r['fold']),int(r['row'])


def coords(r):
    return int(r['i']),r['specimen'],r['species'],r['condition']


def unpack(col):
    points=[int(t) for t in col.split('|') if t]
    assert len(points)==len(set(points)) and all(x%2==0 and 180<=x<=1428 for x in points)
    return set(points)


def load():
    views=defaultdict(dict)
    meta={}
    ids={}
    species={}
    gallery={}
    for row in rows('views'):
        k=key(row)
        i,sid,sp,c=coords(row)
        assert meta.setdefault(k,coords(row))==coords(row)
        assert ids.setdefault(i,(sid,sp,k[0]))==(sid,sp,k[0])
        assert species.setdefault(sp,k[0])==k[0]
        assert gallery.setdefault(i,bool(row['top1']))==bool(row['top1'])
        m=row['model']
        assert m not in views[k]
        tp,fp,n=map(int,(row['tp'],row['fp'],row['truth']))
        assert n>=tp and tp>=0 and fp>=0
        a,b=unpack(row['matched']),unpack(row['unmatched'])
        assert len(a)==tp and len(b)==fp and a.isdisjoint(b)
        assert int(row['zero'])==int(not a and not b)
        assert int(row['zero_hit'])==int(not a)
        assert row['top1'] in ('','0.0','1.0') and math.isfinite(float(row['rmse']))
        views[k][m]=dict(tp=tp,fp=fp,n=n,matched=a,extra=b,changed=int(row['changed_S']),
                         zero=int(row['zero']),zero_hit=int(row['zero_hit']),rmse=float(row['rmse']),
                         top1=float(row['top1']) if row['top1'] else None)
    models=sorted({m for v in views.values() for m in v})
    assert len(meta)==800 and len(ids)==len({v[0] for v in ids.values()})==160
    assert len(species)==88 and list(sorted(Counter(species.values()).values()))==[22]*4
    assert {(i,c) for i,_,_,c in meta.values()}=={(i,c) for i in ids for c in COND}
    for k,v in views.items():
        assert set(v)==set(models)-({'B_G'} if meta[k][-1]!='clean' else set())
    assert sum(gallery.values())==72 and len({ids[i][1] for i in ids if gallery[i]})==38
    hit={k:{m:{} for m in v} for k,v in views.items()}
    truth=defaultdict(set)
    all_miss=defaultdict(list)
    reported={}
    for row in rows('identities'):
        k=key(row)
        assert meta[k]==coords(row)
        i,_,_,c=meta[k]
        nu=int(row['nu'])
        assert nu%2==0 and 180<=nu<=1428 and nu not in truth[k]
        truth[k].add(nu)
        for m in views[k]:
            y=int(float(row[m]))
            if y:
                assert y%2==0 and 180<=y<=1428 and abs(y-nu)<=8
                hit[k][m][nu]=y
        outside=all(nu not in hit[k][m] for m in ('D','R1','R2'))
        assert outside==(row['outside']=='True')
        if c!='clean':all_miss[i,nu].append(outside)
        reported[k,nu]=(row['all_miss']=='True')
    assert all(len(v)==4 for v in all_miss.values())
    hard={z for z,v in all_miss.items() if all(v)}
    assert len(hard)==537
    for (k,nu),mark in reported.items():
        assert mark==(meta[k][-1]!='clean' and (meta[k][0],nu) in hard)
    byid={}
    for k,models_here in views.items():
        assert byid.setdefault(meta[k][0],truth[k])==truth[k]
        for m,data in models_here.items():
            assert len(truth[k])==data['n']
            assert len(hit[k][m])==data['tp'] and set(hit[k][m].values())==data['matched']
    acts=defaultdict(dict)
    for row in rows('actions'):
        k=key(row)
        assert coords(row)==meta[k] and row['model'] not in acts[k]
        m=row['model']
        acts[k][m]=row
        before=set(hit[k]['S'])
        now=set(hit[k][m])
        check=dict(gained=len(now-before),lost=len(before-now),retained=len(now&before),
                   old_n=len(before),delta_fp=views[k][m]['fp']-views[k]['S']['fp'])
        assert all(int(row[col])==n for col,n in check.items())
        dz=views[k][m]['zero']-views[k]['S']['zero']
        assert (row['to_zero']=='True')==(dz==1) and (row['from_zero']=='True')==(dz==-1)
        assert int(row['positive'])==max(int(row['positive_ADD']),int(row['positive_ALT']))
        assert int(row['success'])==int(row['top_success'])*int(row['published'])
        assert int(row['success'])<=int(row['positive'])
    assert set(acts)==set(meta) and all(set(vals)==set(ACTION) for vals in acts.values())
    return views,meta,ids,species,models,hit,hard,acts


def verify_sealed(views,meta,acts):
    manifest=json.loads((R/'SEALED.json').read_text(encoding='utf-8-sig'))
    assert manifest['schema']=='SF-Repair-01'
    result={}
    for f in range(4):
        tag='t'+''.join(str(q) for q in range(4) if q!=f)+f'_q{f}'
        lock=manifest['archives'][tag]
        with np.load(R/'predictions'/(tag+'.npz'),allow_pickle=False) as a:
            ar={k:a[k] for k in a.files}
        assert len(ar['i'])==lock['count']==200
        assert np.array_equal(ar['guard'],np.where(ar['guard_mask'][:,None],ar['S'],ar['old']))
        computed={}
        for model,y in ar.items():
            if model not in views[f,0]:continue
            assert y.shape==(200,625) and np.isfinite(y).all() and y.min()>=-1.e-6
            changed=np.any(y!=ar['S'],axis=1)
            assert all(views[f,j][model]['changed']==x for j,x in enumerate(changed))
            if 'pick_'+model in ar:
                assert np.array_equal(ar['pick_'+model]>=0,changed)
            computed[model]=int(changed.sum())
        assert computed['Repair']==lock['changed']
        rowlocks={}
        scores={m:z.mean(0,dtype=np.float64) for m,z in
                [('Repair',ar['logits_Repair']),('MLP',ar['logits_MLP'])]}
        for j in range(200):
            k=(f,j)
            assert meta[k][0]==ar['i'][j] and meta[k][-1]==COND[ar['c'][j]]
            for m in ACTION:
                action=acts[k][m]
                mode=action['mode']
                assert rowlocks.setdefault(m,(mode,action['cut']))==(mode,action['cut'])
                assert int(action['guard'])==ar['guard_mask'][j]
                rank,gate=scores['MLP' if m.startswith('MLP') else 'Repair'][:,j]
                eligible=ar['legal'][j] & (~ar['is_alt'][j] if mode=='ADD' else True)
                assert int(action['eligible'])==int(eligible.sum())
                top=int(np.where(eligible,rank,-np.inf).argmax()) if eligible.any() else -1
                assert int(action['top'])==top
                if top>=0:
                    prob=1./(1.+math.exp(-float(gate[top])))
                    assert abs(prob-float(action['prob']))<1.e-7
                    assert action['top_kind']==('ALT' if ar['is_alt'][j,top] else 'ADD')
                p=top if top>=0 and mode!='KEEP' and prob>=float(action['cut']) else -1
                assert p==int(ar['pick_'+m][j])==int(action['pick'])
                assert int(action['published'])==int(p>=0)
                assert action['action']==('KEEP' if p<0 else 'ALT' if ar['is_alt'][j,p] else 'ADD')
        result[tag]=dict(views=200,changed_S=computed,gate_parameters=rowlocks)
    return result


def changes(keys,m,ref,meta,hit,views,hard):
    add=lose=kept=delta=to_zero=from_zero=0
    new=set()
    lost=set()
    rescues=set()
    existing=set()
    for k in keys:
        i,_,sp,c=meta[k]
        got=set(hit[k][m])
        base=set(hit[k][ref])
        add+=len(got-base)
        lose+=len(base-got)
        kept+=len(base&got)
        if got-base:new.add(sp)
        if base-got:lost.add(sp)
        delta+=views[k][m]['fp']-views[k][ref]['fp']
        dz=views[k][m]['zero']-views[k][ref]['zero']
        to_zero+=int(dz==1)
        from_zero+=int(dz==-1)
        if c!='clean':
            rescues.update((i,nu) for nu in got if (i,nu) in hard)
            existing.update((i,nu) for nu in base if (i,nu) in hard)
    assert sum(views[k][m]['tp']-views[k][ref]['tp'] for k in keys)==add-lose
    return dict(views=len(keys),gain=add,loss=lose,retained=kept,net_tp=add-lose,delta_fp=delta,
                retention=kept/(kept+lose) if kept+lose else None,gain_species=len(new),loss_species=len(lost),
                to_zero=to_zero,from_zero=from_zero,hard_recovered=len(rescues),hard_new=len(rescues-existing),
                hard_lost=len(existing-rescues),hard_retained=len(existing&rescues))


def mean(xs):
    x=[z for z in xs if z is not None]
    return math.fsum(x)/len(x) if x else None


def results(views,meta,models,spfold,hit,hard,acts):
    order=sorted(spfold,key=lambda x:(spfold[x],x))
    sidx={s:j for j,s in enumerate(order)}
    groups=defaultdict(list)
    for k,(_,_,s,c) in meta.items():
        groups[s,c].append(k)
    rng=np.random.default_rng(2026)
    weights=np.zeros((B,88))
    for f in range(4):
        # Convert each stratified draw to cluster multiplicities. No stage
        # of a condition or a model is resampled independently.
        z=rng.integers(0,22,size=(B,22))
        for j in range(22):weights[:,22*f+j]=(z==j).sum(1)
    assert np.all(weights.sum(1)==88)
    performance={}
    fold_metrics={}
    contrasts={}
    transition={}
    funnel={}
    subset={}
    for cond in (*COND,'degraded'):
        cases=COND[1:] if cond=='degraded' else (cond,)
        keys=[k for k,c in meta.items() if c[-1] in cases]
        available=[m for m in models if m!='B_G' or cond=='clean']
        bymodel={}
        performance[cond]={}
        fold_metrics[cond]={}
        for m in available:
            cells=[]
            for sp in order:
                prof=[]
                for c in cases:
                    batch=[views[k][m] for k in groups[sp,c]]
                    tp,fp,n=(sum(d[field] for d in batch) for field in ('tp','fp','n'))
                    prof.append([2*tp/(tp+fp+n) if tp+fp+n else 1.,fp/len(batch),tp/n if n else None,
                                 *(mean(d[k] for d in batch) for k in METRICS[3:])])
                cells.append([mean(vals) for vals in zip(*prof)])
            data=bymodel[m]=np.asarray(cells,dtype=float)
            def summary(samples,matrix):
                stats={name:float(np.nanmean(x)) if np.isfinite(x).any() else None for name,x in zip(METRICS,matrix.T)}
                stats.update(views=len(samples),species=len(matrix),gallery_species=int(np.isfinite(matrix[:,3]).sum()),
                             gallery_views=sum(views[k][m]['top1'] is not None for k in samples))
                for col in ('tp','fp','n','changed','zero'):
                    name={'n':'truth','zero':'no_detect'}.get(col,col)
                    stats[name]=sum(views[k][m][col] for k in samples)
                return stats
            performance[cond][m]=summary(keys,data)
            fold_metrics[cond][m]=[summary([k for k in keys if k[0]==f],data[f*22:(f+1)*22]) for f in range(4)]
        contrasts[cond]={}
        for m,refs in COMPARE.items():
            for ref in refs:
                if ref not in available:continue
                diffs=bymodel[m]-bymodel[ref]
                tag=m+'-'+ref
                contrast=contrasts[cond][tag]={}
                valid=np.isfinite(diffs)
                summ=weights@np.where(valid,diffs,0.)
                count=weights@valid.astype(float)
                sampled=np.divide(summ,count,out=np.full_like(summ,np.nan),where=count>0)
                for j,name in enumerate(METRICS):
                    d=diffs[:,j]
                    lo,hi=np.nanpercentile(sampled[:,j],[2.5,97.5])
                    ci=dict(n=int(valid[:,j].sum()),difference=float(np.nanmean(d)),lower=float(lo),upper=float(hi),
                            win=int((d>1.e-12).sum()),loss=int((d< -1.e-12).sum()),ties=int((abs(d)<=1.e-12).sum()))
                    best=int(np.nanargmax(d if name in ('f1','recall','top1') else -d))
                    largest=int(np.nanargmax(abs(d)))
                    ci.update(best_species=order[best],drop_best=float(np.nanmean(np.delete(d,best))),
                              largest_species=order[largest],drop_largest=float(np.nanmean(np.delete(d,largest))))
                    for f in range(4):ci['drop_fold'+str(f)]=float(np.nanmean(np.delete(d,np.s_[22*f:22*(f+1)])))
                    contrast[name]=ci
        tr=transition[cond]={}
        for m in ['Repair','probe','MLP','MLPprobe','old','S','guard','W','R']:
            for ref in ['old','S','guard','W','R']:
                if m!=ref:tr[m+'-'+ref]=changes(keys,m,ref,meta,hit,views,hard)
        funnel[cond]={}
        subset[cond]={}
        for m in ACTION:
            aa=[acts[k][m] for k in keys]
            funnel[cond][m]={col:sum(int(q[col]) for q in aa) for col in
                            ('positive','positive_ADD','positive_ALT','top_success','published','success','gained','lost','retained','old_n','delta_fp')}
            subset[cond][m]={}
            for action in ('KEEP','ADD','ALT'):
                chosen=[k for k in keys if acts[k][m]['action']==action]
                d=changes(chosen,m,'S',meta,hit,views,hard)
                d.update(success=sum(int(acts[k][m]['success']) for k in chosen),
                         species=len({meta[k][2] for k in chosen}))
                subset[cond][m][action]=d
            for field in ('gain','loss','delta_fp','retained'):
                assert sum(z[field] for z in subset[cond][m].values())==tr[m+'-S'][field]
    return dict(performance=performance,by_fold=fold_metrics,paired=contrasts,transitions=transition,
                funnel=funnel,action_subsets=subset)


def main():
    views,meta,ids,species,models,hit,hard,acts=load()
    sealed=verify_sealed(views,meta,acts)
    out=results(views,meta,models,species,hit,hard,acts)
    hard_sets={}
    for m in models:
        if m=='B_G':continue
        found={(meta[k][0],nu) for k in hit if meta[k][-1]!='clean' for nu in hit[k][m] if (meta[k][0],nu) in hard}
        hard_sets[m]=dict(n=len(found),identities=[[ids[i][0],nu] for i,nu in sorted(found)])
    report=dict(passed=True,sources=['tables/views.csv','tables/identities.csv','tables/actions.csv',
                      'SEALED.json','predictions/t{outer training groups}_q{outer fold}.npz'],
                command='python -B evidence/spectroflow-repair-20261216/src/recheck_core.py',
                verification='Reconstructed all reported aggregates from raw rows without summary tables. TP is derived independently from one-to-one reference identities. FP checks count the reported unmatched peaks. RMSE and gallery outcomes use the supplied per-view entries. No separate rescoring of original Raman intensities.',
                interval='10,000 paired species draws stratified within the four outer folds, RNG 2026. Quantiles at 2.5 and 97.5 percent. Raw difference signs are counted for every metric.',
                sealed=sealed,view_rows=sum(map(len,views.values())),action_rows=sum(map(len,acts.values())),
                identity_rows=sum(views[k]['Repair']['n'] for k in views),n_species=len(species),n_specimens=len(ids),
                hard_denominator=len(hard),hard_sets=hard_sets,**out)
    p=T/'core_check.json'
    print('Reconstructed',report['view_rows'],'rows,',report['identity_rows'],'reference observations,',report['action_rows'],'action records.')
    print('Complete-data and degradation results',*[report['performance'][k]['Repair'] for k in ('clean','degraded')])
    print('Repair minus S',report['transitions']['degraded']['Repair-S'],report['paired']['degraded']['Repair-S']['f1'])
    print('Three-expert misses',len(hard),{m:hard_sets[m]['n'] for m in ('Repair','old','S','W','guard','MLP','probe')})
    return report


if __name__=='__main__':main()

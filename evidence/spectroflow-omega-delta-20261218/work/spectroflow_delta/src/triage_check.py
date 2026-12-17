"""Independent G5 point reconstruction with exact tie expectations, stdlib only.
Adapted from omega_voi_check.py. The G5 interval source is triage_score.py.
"""
from pathlib import Path
from itertools import product
from math import comb,fsum
from collections import defaultdict
import csv,json

DIR=Path(__file__).resolve().parents[1]
METRICS=('f1','macro_fp','total_fp','total_tp','macro_recall')
CONDITIONS=('mask10','mask25','snr20','snr10')


def load(name):
    with (DIR/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def one(items,method,rate):
    m=len(items)
    k=round(rate*m) if method!='none' else 0
    rank=[float(row[method]) if method not in ('none','random') else 0. for row in items]
    edge=sorted(rank,reverse=True)[k-1] if k else float('inf')
    t=sum(v==edge for v in rank);b=k-sum(v>edge for v in rank)
    probs={}
    groups=defaultdict(list)
    for row,x in zip(items,rank):
        probs[row['specimen']]=float(x>edge) if x!=edge else b/t
        groups[row['species']].append((row,x))
    out=[]
    total_den=comb(t,b)
    species_values={}
    for species,members in groups.items():
        first=len(out)
        ng=len(members)
        local=sum(x==edge for _,x in members)
        opts=[(0,1) if x==edge else (int(x>edge),) for _,x in members]
        nt=sum(int(row['ref_count']) for row,_ in members)
        ways=0
        for bits in product(*opts):
            chosen=sum(bb for bb,(_,x) in zip(bits,members) if x==edge)
            if not 0<=b-chosen<=t-local:continue
            freq=comb(t-local,b-chosen)
            ways+=freq
            def count(metric):
                return sum(int(row[('restored_' if bb else 'initial_')+metric])
                      for (row,_),bb in zip(members,bits))
            tp,fp=count('tp'),count('fp')
            f1=(2*tp/(tp+fp+nt)) if tp+fp+nt else 1.
            out.append([freq/total_den*v for v in (f1/88,fp/(88*ng),fp,tp,(tp/nt)/88)])
        assert ways==total_den
        species_values[species]=[fsum(q)*w for q,w in zip(zip(*out[first:]),(88,88,1,1,88))]
    return [fsum(q) for q in zip(*out)],probs,species_values


def run():
    src=list(load('scores/voi_views.csv'))
    assert len(src)==640
    for row in src:
        pred=float(row['pred_df1'])+.05*(float(row['p_zero_to_hit'])-float(row['p_hit_to_zero']))+.02*float(row['pred_dt'])-float(row['price'])*float(row['pred_dfp'])
        fp=float(row['pred_restored_n'])+float(row['pred_axis_excess'])-float(row['full_axis_peaks'])-float(row['pred_dt'])
        assert abs(fp-float(row['pred_dfp']))<1.e-9
        assert abs(float(row['pred_gain'])-float(row['pred_loss'])-float(row['pred_dt']))<1.e-9
        assert abs(pred-float(row['triage']))<1.e-6
        assert abs(fsum(float(row['priority_'+str(s)]) for s in (2026,2027,2028))/3-float(row['triage']))<1.e-10
        assert int(row['initial_tp'])+int(row['gained'])-int(row['lost'])==int(row['restored_tp'])
        assert int(row['full_axis_peaks'])==-int(float(row['few']))
    rows=list(load('tables/voi.csv'))
    assert len(rows)==210
    point={}
    allocation={}
    errors=[];scores={}
    def key(row):return row['mode'],row['method'],int(row['budget_pct']),row['condition']
    for r in rows:
        mode,policy,pct,c=key(r)
        if c=='four':continue
        cases=[x for x in src if x['condition']==c]
        queues=[cases] if mode=='global' else [[x for x in cases if int(x['fold'])==f] for f in range(4)]
        blocks=[]
        for items in queues:
            values,p,cells=one(items,policy,pct/100)
            for species,part in cells.items():
                assert (key(r),species) not in scores
                scores[key(r),species]=part
            blocks.append(values)
            for sid,prob in p.items():
                assert (key(r),sid) not in allocation
                allocation[key(r),sid]=prob
        point[key(r)]=[fsum(vals) for vals in zip(*blocks)]
    for row in load('scores/voi_allocation.csv'):
        expect=allocation.pop((key(row),row['specimen']))
        errors.append(abs(expect-float(row['p_select'])))
    assert not allocation
    for r in rows:
        mode,policy,pct,c=key(r)
        if c=='four':
            point[key(r)]=[fsum(q)/d for q,d in zip(zip(*(point[mode,policy,pct,a] for a in CONDITIONS)),(4,4,1,1,4))]
            for species in {v['species'] for v in src}:
                scores[key(r),species]=[fsum(q)/d for q,d in zip(
                    zip(*(scores[(mode,policy,pct,a),species] for a in CONDITIONS)),(4,4,1,1,4))]
    for r in rows:
        mode,policy,pct,c=key(r)
        a=point[key(r)]
        z=point[mode,'random',pct,c]
        for j,name in enumerate(METRICS):
            errors.append(abs(float(r[name])-a[j]))
            if name!='macro_recall':errors.append(abs(float(r['delta_'+name])-a[j]+z[j]))
        assert int(r['grid_points'])==int(r['actions'])*1814
    for r in load('tables/voi_paired.csv'):
        mode,_,pct,c=key(r)
        x=point[mode,'triage',pct,c];y=point[mode,r['comparator'],pct,c]
        for j,name in enumerate(METRICS[:-1]):
            errors.append(abs(float(r['delta_'+name])-x[j]+y[j]))
    assert max(errors)<1.e-9,max(errors)
    fold={r['species']:r['fold'] for r in src}
    assert len(fold)==88 and len(scores)==len(point)*88
    with (DIR/'scores/voi_species.csv').open('w',newline='',encoding='utf8') as s:
        writer=csv.writer(s)
        writer.writerow(['mode','method','budget_pct','condition','fold','species',*METRICS,
            'delta_f1_random','macro_f1_contribution','delta_tp_random','delta_fp_random'])
        for (idx,species),val in sorted(scores.items()):
            mode,method,bpct,cond=idx
            base=scores[(mode,'random',bpct,cond),species]
            writer.writerow([*idx,fold[species],species,*val,val[0]-base[0],(val[0]-base[0])/88,
                val[3]-base[3],val[2]-base[2]])
    for idx,vals in point.items():
        for i,factor in enumerate((88,88,1,1,88)):
            errors.append(abs(vals[i]-fsum(scores[idx,s][i] for s in fold)/factor))
    assert max(errors)<1.e-9,max(errors)
    out=dict(passed=True,scope='G5 point estimates, tie probabilities and pairwise differences. Intervals require the full score command.',
          compared=len(errors),max_abs_error=max(errors),method='Explicit species subset enumeration under each quota without replacement.',
          metrics=METRICS,global25=point['global','triage',25,'four'],within25=point['within_fold','triage',25,'four'])
    (DIR/'scores/voi_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print('G5 independent reconstruction',out,flush=True)
    return point


def endpoints(point):
    interval=json.loads((DIR/'scores/voi_interval_check.json').read_text(encoding='utf8'))
    assert interval['passed'] and interval['draws']==10000
    fp=interval['estimates']['global_25']
    values={'voi25':point['global','triage',25,'four'][0],
            'voi25_fp_delta':fp['delta'],'voi25_fp_upper95':fp['hi95']}
    for b in (10,25,50):
        for suffix,control in [('risk','distance'),('few','few'),('random','random')]:
            values[f'voi{b}_vs_{suffix}']=point['global','triage',b,'four'][0]-point['global',control,b,'four'][0]
    expected=list(load('tables/voi_endpoints.csv'))
    assert len(expected)==len(values)==12 and {r['metric'] for r in expected}==set(values)
    out=[]
    for row in expected:
        name=row['metric'];ref=float(row['value']);v=values[name]
        assert abs(v-ref)<1.e-12
        out.append(dict(metric=name,source_value=ref,independent=v,error=v-ref))
    with (DIR/'tables/voi_replay.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader();w.writerows(out)
    print('G5 12 endpoint reconstruction',max(abs(a['error']) for a in out),flush=True)


if __name__=='__main__':endpoints(run())

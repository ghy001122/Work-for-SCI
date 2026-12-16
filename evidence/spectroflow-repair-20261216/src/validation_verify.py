"""Independent arithmetic reconstruction of G2 and G4 from recorded matches.

No model, detector, target archive or score-generation module is imported.
Run after validation.py stress and validation.py external.
"""
from pathlib import Path
import json,csv
from collections import Counter,defaultdict
import numpy as np

T=Path(__file__).resolve().parents[1]/'tables'
CELLS=['Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20']
WEIGHT=dict(zip(CELLS,[1/12,1/12,1/12,1/8,1/8,1/4,1/4]))

def rows(name):
    with (T/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream)

def close(a,b):
    diff=abs(float(a)-float(b))
    if not diff<1e-10:raise ValueError((a,b,diff))
    return diff

def verify(tag):
    ext=tag=='external'
    scores=list(rows('external_scores' if ext else 'stress'))
    names=sorted({r['model'] for r in scores})
    def event(d):
        return d['observation_id'] if ext else (d['fold'],d['unit'],d['repeat'],d['specimen_id'])
    ids=defaultdict(lambda:defaultdict(set))
    for line in rows(tag+'_identities'):
        hit=ids[event(line)];nu=line['reference_cm']
        assert nu not in hit['ref'];hit['ref'].add(nu)
        for k in names:
            if line[k]!='NA':hit[k].add(nu)
    groups=defaultdict(lambda:[0]*4);seen=set()
    old=Counter();paired={};model_sp=defaultdict(dict)
    for obs in rows('external_observations' if ext else 'stress_views'):
        k=obs['model'];key=event(obs);s=obs['species'];spec=obs['specimen_id']
        assert (k,key) not in seen;seen.add((k,key))
        ledger=ids[key];tp=len(ledger[k]);nt=len(ledger['ref'])
        fp=len([v for v in obs['unmatched_prediction_cm'].split(';') if v])
        assert (tp,fp,nt)==tuple(int(obs[q]) for q in ('tp','fp','reference_peaks'))
        assert len(ledger[k]-ledger['S'])==int(obs['from_S_gain']) and len(ledger['S']-ledger[k])==int(obs['from_S_loss'])
        if ext:
            wave=int(obs['wave'])
            cohort=(305,) if spec in ('R250003','R250132') else (303,305)
            keys=[(k,n,s,wave) for n in cohort]
            paired[k,s,spec,wave]=2*tp/(tp+fp+nt) if tp+fp+nt else 1.
        else:
            if obs['unit'] not in WEIGHT:continue
            keys=[(k,0,s,(obs['unit'],obs['repeat']))]
        for group in keys:
            for i,x in enumerate([tp,fp,nt,1]):groups[group][i]+=x
            for field in ('tp','fp','from_S_gain','from_S_loss','changed_S'):
                old[k,group[1],field]+=int(obs[field])
    for (m,n,s,key),(tp,fp,nt,total) in groups.items():
        model_sp[m,n,s][key]=(2*tp/(nt+tp+fp) if nt+tp+fp else 1.,fp/total)
    pool=defaultdict(dict)
    for (m,n,s),values in model_sp.items():
        if ext:
            pool[m,n][s]=np.mean(list(values.values()),axis=0)
        else:
            assert len(values)==11
            for k in ('four_category','seven_unit'):
                pool[m,k][s]=np.sum([np.asarray(v)*(WEIGHT[c] if k=='four_category' else 1/7)/(3 if c in CELLS[-2:] else 1)
                                     for (c,_),v in values.items()],axis=0)
    errors=[];checked=0
    for row in scores:
        if ext and int(row['wavelength'])!=0:continue
        if not ext and row['unit'] not in ('four_category','seven_unit'):continue
        k=row['model'];n=int(row['cohort']) if ext else row['unit']
        v=pool[k,n];assert len(v)==(n if ext else 88)
        f1,rate=np.mean(list(v.values()),axis=0)
        errors.append(close(f1,row['macro_f1' if ext else 'f1']))
        errors.append(close(rate,row['actual_fp']))
        for field in ('tp','fp','from_S_gain','from_S_loss','changed_S'):
            close(row[field],old[k,n if ext else 0,field])
        checked+=1
    for row in rows(tag+'_paired'):
        if ext and row['wavelength']!='0' or not ext and row['unit'] not in ('four_category','seven_unit'):continue
        if row['metric'] not in ('f1','macro_f1'):continue
        n=int(row['cohort']) if ext else row['unit']
        v=pool['Repair',n]
        a=np.array([y[0]-pool[row['reference'],n][s][0] for s,y in v.items()])
        errors.append(close(a.mean(),row['delta']))
        assert (a>1e-12).sum()==int(row['wins']) and (a< -1e-12).sum()==int(row['losses'])
        assert (abs(a)<=1e-12).sum()==int(row['ties'])
    if ext:
        for row in rows('external_wavelength_summary'):
            if row['metric']!='f1':continue
            ref=row['reference'];wave=int(row['wave']);d=defaultdict(list)
            for (k,s,i,w),score in paired.items():
                if k=='Repair' and w==wave and (k,s,i,532) in paired:
                    gain=score-paired[k,s,i,532]
                    d[s].append([gain,gain-paired[ref,s,i,w]+paired[ref,s,i,532]])
            assert len(d)==int(row['n_species']) and sum(map(len,d.values()))==int(row['n_specimens'])
            v,dd=np.mean([np.mean(t,axis=0) for t in d.values()],axis=0)
            errors.extend([close(v,row['within_repair']),close(dd,row['delta_gain'])])
    else:
        grid=defaultdict(list)
        for row in rows('stress_pareto'):
            grid[row['model'],row['unit']].append(tuple(float(row[k]) for k in ('scale','actual_fp','f1')))
        for row in rows('stress_matched'):
            a=sorted(grid[row['model'],row['unit']])
            for (_,fp1,u),(_,fp2,v) in zip(a,a[1:]):
                if fp1<=.97<=fp2 and fp1<fp2:
                    errors.append(close(np.interp(.97,[fp1,fp2],[u,v]),row['f1']))
                    break
            else:assert row['f1']=='NA'
    return dict(methods=len(names),method_observations=len(seen),aggregate_rows=checked,max_abs_error=max(errors),
                level='Independent arithmetic from recorded identities and unmatched predictions, with ratio, pairing and sensitivity checks. Same upstream detector.')

if __name__=='__main__':
    for tag in ('stress','external'):
        result=verify(tag)
        print(tag,result,flush=True)

"""Independent standard-library recalc of primary statistics from two CSV ledgers."""
import sys,json,csv,math
from collections import defaultdict
from statistics import fmean
from pathlib import Path
ROOT=Path(__file__).resolve().parent
T=ROOT/'tables'
sys.path.insert(0,str(ROOT/'PhyExV2/ops'))
from grade import grade

def rows(name):
    with (T/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['point']=='fp130' and row['budget']=='near':
                yield row

def key(r):
    return r['sample_id'],r['condition']

def check():
    arms=['F','R','P','L','D','R1','R2','Vote','Prior']
    truth=defaultdict(set); matched=defaultdict(lambda:defaultdict(set))
    for r in rows('peaks'):
        k=key(r);nu=int(r['ref'])
        assert nu not in truth[k]
        truth[k].add(nu)
        for m in arms:
            if r[m]!='':
                assert abs(float(r[m])-nu)<=8
                matched[m][k].add(nu)
    cells=defaultdict(list)
    n=defaultdict(int); species={}; eligible=set()
    for r in rows('views'):
        m=r['model']
        if m not in arms:continue
        k=key(r)
        assert species.setdefault(k[0],r['species'])==r['species']
        cell=(m,r['species'],r['condition'])
        tp=len(matched[m][k]);fp=len([nu for nu in r['false_positions'].split(';') if nu])
        count=len(truth[k]);rmse=float(r['rmse'])
        assert (tp,fp,count-tp)==tuple(int(r[x]) for x in ('tp','fp','fn'))
        assert len(json.loads(r['hit_map']))==tp
        top=float(r['top1']) if r['top1'] else None
        if top is not None and r['condition']=='clean':eligible.add(k[0])
        cells[cell].append((tp,fp,count,rmse,top))
        if r['condition']!='clean' and m=='F':
            old,now=matched['R'][k],matched['F'][k]
            all3=matched['R1'][k]|matched['R2'][k]|matched['D'][k]
            for label,ids in [('gained',now-old),('lost',old-now),('keep',now&old),('outside',now-all3)]:
                n[label]+=len(ids)
    spec=set(species.values());cases=['mask10','mask25','snr20','snr10']
    q=json.loads((ROOT/'PhyExV2/ops/primary_template.json').read_text(encoding='utf8'))
    q['counts']=dict(n_species=len(spec),n_specimens=len(species),
        observations=sum(len(cells['F',s,c]) for s in spec for c in cases),
        n_top1=len(eligible),n_top1_species=len({species[k] for k in eligible}))
    def per(raw):
        t,p,a,e,j=zip(*raw)
        v=sum(t);w=sum(p);z=sum(a);den=v+w+z
        return dict(tp=v,fp=w,macro_f1=2*v/den if den else 1.,recall=v/z if z else None,
                    actual_fp=fmean(p),zero_rate=fmean(tt+pp==0 for tt,pp in zip(t,p)),
                    rmse=fmean(e),top1=fmean(h for h in j if h is not None) if any(h is not None for h in j) else None)
    internal={k:per(raw) for k,raw in cells.items()}
    for subset,conditions in [('clean',['clean']),('degraded',cases)]:
        for m,recipe in q[subset].items():
            for name in recipe:
                if name in n:recipe[name]=n[name];continue
                values=[internal[m,s,c][name] for s in spec for c in conditions]
                recipe[name]=(sum(values) if name in ('tp','fp') else fmean(v for v in values if v is not None))
    q['positive_species']=sum(fmean(internal['F',s,c]['macro_f1']-internal['R',s,c]['macro_f1'] for c in cases)>1e-12 for s in spec)
    v=json.loads((T/'verdict.json').read_text(encoding='utf8'))
    actual=json.loads((T/'full_precision.json').read_text(encoding='utf8'))
    differences=[]
    def compare(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for k in a:compare(a[k],b[k])
        elif isinstance(a,float):
            differences.append(abs(a-b))
        else:assert a==b
    compare(q,actual)
    decision=grade(q)
    compare(decision,v)
    assert max(differences)<1e-12
    receipt=dict(source=['views.csv','peaks.csv'],replay='Independent CSV aggregation; same grade.py',
                 primary='fp130_near',passed=True,max_abs_error=max(differences),
                 grade_A=decision['A'],grade_B=decision['B'],counts=q['counts'])
    assert receipt['passed']
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':check()

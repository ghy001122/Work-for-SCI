"""Replay the native CPU benchmark, or rebuild tables from the archived cycles."""
import csv,sys,json,statistics,subprocess,math
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
def read(file):
    with file.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(p,v):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=v[0].keys());w.writeheader();w.writerows(v)
def derived(path,batchfile):
    env=json.loads((path/'host.json').read_text(encoding='utf8'))
    obs=read(path/'timings.csv');n=env['cycles']
    assert len(obs)==n*6 and n==6
    assert env['stream']==3 and env['seeds']==[2026,2027,2028]
    group={}
    for row in obs:
        k=(row['arm'],int(row['sim_rows']))
        assert row['identical_S']==row['n']==row['matching_peak_sets']=='8'
        assert row['identical_actions'] in ('8','')
        if k!=('Delta',8):assert row['different_points']=='0'
        assert float(row['max_abs_error'])<1e-6
        assert float(row['elapsed_s'])>=sum(float(row[z+'_s']) for z in ['upstream','base','candidates','menu','decision'])
        assert abs(float(row['ms_per_input'])-1000*float(row['elapsed_s'])/8)<1e-11
        group.setdefault(k,[]).append(float(row['ms_per_input']))
    assert len(group)==6 and all(len(v)==n for v in group.values())
    arms={};summ=read(path/'summary.csv')
    for row in summ:
        k=(row['arm'],int(row['sim_rows']));vals=group[k]
        assert all(float(row[f'{tag}_ms_per_input'])==func(vals) for tag,func in [('first',lambda v:v[0]),('min',min),('max',max),('median',statistics.median)])
        arms[k]=statistics.median(vals)
    comparisons=[]
    for a,b in [(('Delta',8),('Rule',8)),(('Delta',8),('S',0)),(('Rule',8),('S',0)),(('Omega',0),('S',0)),
                (('Delta',200),('Rule',200)),(('Delta',200),('S',0)),(('Delta',200),('Delta',8))]:
        v=[x-y for x,y in zip(group[a],group[b])]
        comparisons.append(dict(model=a[0],sim_rows=a[1],reference=b[0],reference_sim_rows=b[1],cycles=n,
            difference_of_medians_ms=arms[a]-arms[b],median_of_paired_differences_ms=statistics.median(v),
            minimum_difference_ms=min(v),maximum_difference_ms=max(v),slower_cycles=sum(q>0 for q in v)))
    save(path/'paired.csv',comparisons)
    check=read(batchfile)
    for r in check:
        if r['case'] in ('archive_similarity','simpad','both','saved_obs') or r['field']=='action':
            assert int(r['differences'])==0 and float(r['max_abs'])==0
    native=next(r for r in check if r['case']=='natural' and r['field']=='y')
    assert native['elements']=='5000'
    assert len(check)>=20
    result=dict(verified=6*6,first_clean_queries=8,replicates=6,delta_native_points_changed=int(native['differences']),
                delta_native_abs_error=float(native['max_abs']),peak_disagreements=0,archive_shape_differences=0,
                policy_changes=0,new_fits=0,measured_results=path.name,numerics=batchfile.name)
    (path/'verified.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result)
if __name__=='__main__':
    if sys.argv[1:]==['--tables-only']:
        derived(R,R/'batch_check.csv')
    else:
        assert len(sys.argv)==1
        def call(file):
            cmd=[sys.executable,'-B','-X','utf8','-u',str(R/file)]
            out=subprocess.run(cmd,check=True,capture_output=True,encoding='utf8')
            print(out.stdout[-500:])
            return out.stdout.strip().splitlines()[-1]
        path=Path(call('measure.py'))
        assert path.is_relative_to(R) and (path/'summary.csv').is_file()
        batchfile=Path(call('batch_check.py'))
        assert batchfile.parent==R and batchfile.is_file()
        derived(path,batchfile)

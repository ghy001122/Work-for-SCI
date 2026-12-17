"""Recompute the primary contrast and identities from the single event. No archive I/O."""
import csv,json,itertools,math,sys
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
P=Path(__file__).resolve().parent
D=P.parent
sys.path.insert(0,str(P.parents[2]))
from physpec_bridge.geometry import Truth,RAMAN
def records(name):
    with (P/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(name):return json.loads((P/(name+'.json')).read_text(encoding='utf-8'))
def check():
    event=read('UNBLIND_EVENT');seal=read('SEAL');result=read('RESULT')
    assert event['sequence']==result['n_events']==1 and result['event_id']==event['event_id']
    assert sha256((P/'SEAL.json').read_bytes()).hexdigest()==event['binding']['seal_sha256']
    assert dict(seal['binding'],seal_sha256=event['binding']['seal_sha256'])==event['binding']
    for name,value in event['binding']['source_hashes'].items():assert sha256((D/name).read_bytes()).hexdigest()==value
    roster=records('roster')
    status={r['specimen_id']:r for r in records('target_manifest')}
    ids=[r['specimen_id'] for r in roster]
    assert set(ids)==set(status) and len(ids)==len(set(ids))==9
    with np.load(P/'predictions.npz',allow_pickle=False) as y,np.load(P/'B.npz',allow_pickle=False) as b,np.load(P/'shared.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(y['axis'],RAMAN)
        np.testing.assert_array_equal(y['ids'],ids)
        np.testing.assert_array_equal(b['ids'],ids)
        pred=dict(Delta=y['y'],Simple=y['Simple'],Rule=y['Rule'],NoShift=y['no_shift'],S=d['smooth'],W=d['W'],B=b['B'])
    ledger=records('identities');obs=records('observations')
    assert len(obs)==result['scorable_specimens']*len(pred)
    rows={(r['specimen_id'],r['model']):r for r in obs}
    assert len(rows)==len(obs)
    findings=defaultdict(list);npeaks=0;errors=[]
    for j,r in enumerate(roster):
        sid=r['specimen_id']
        if status[sid]['scorable']=='0':
            failure=read('quarantine/'+sid)
            assert failure['event']==event['event_id'] and failure['reason']==status[sid]['reason']
            continue
        with np.load(P/'quarantine'/(sid+'.npz'),allow_pickle=False) as q:
            assert str(q['event'])==event['event_id'] and str(q['ids'])==sid
            np.testing.assert_array_equal(q['axis'],RAMAN)
            t=Truth(q['raman'],q['mask'])
        ref=[int(RAMAN[k]) for _,_,a in t.sections for k in a]
        peaks=[a for a in ledger if a['specimen_id']==sid]
        assert ref==[int(a['reference_cm']) for a in peaks]
        npeaks+=len(ref)
        h0=dict(t.evaluate(pred['S'][j],True)[1])
        for m,v in pred.items():
            row=rows[sid,m]
            (tp,fp,e),pairs,bad=t.evaluate(v[j],True)
            h=dict(pairs)
            assert h=={int(a['reference_cm']):int(float(a[m])) for a in peaks if a[m]!='NA'}
            assert [int(k) for k in bad]==[int(k) for k in row['unmatched_cm'].split('|') if k]
            assert int(row['gain'])==len(h.keys()-h0.keys()) and int(row['lost'])==len(h0.keys()-h.keys())
            assert int(row['kept'])==len(h0.keys()&h.keys())
            assert int(row['tp'])==tp and int(row['fp'])==fp and int(row['fn'])==len(ref)-tp
            errors.append(abs(float(row['rmse'])-math.sqrt(e)))
            findings[m,r['species']].append((int(tp),int(fp),len(ref),math.sqrt(e)))
    assert npeaks==len(ledger)
    species=sorted({s for _,s in findings})
    assert len(species)==result['scorable_species']
    sumrows={r['model']:r for r in records('summary') if r['stratum']=='all'}
    combined={}
    for nm in pred:
        f1=[];rmse=[];a=b=0
        for s in species:
            t,fp,n,e=zip(*findings[nm,s])
            den=sum(n)+sum(t)+sum(fp)
            f1.append(2*sum(t)/den if den else 1.)
            rmse.append(math.fsum(e)/len(e));a+=sum(t);b+=sum(fp)
        assert int(sumrows[nm]['tp'])==a and int(sumrows[nm]['fp'])==b
        for col,values in [('f1',f1),('rmse',rmse)]:
            errors.append(abs(float(sumrows[nm][col])-math.fsum(values)/len(values)))
        combined[nm]=f1
    diffs=[a-b for a,b in zip(combined['Delta'],combined['S'])]
    d=math.fsum(diffs)/len(diffs)
    errors.append(abs(d-result['primary']['delta']))
    if len(diffs)>1:
        count=0
        for signs in itertools.product([-1.,1.],repeat=len(diffs)):
            if abs(math.fsum(a*b for a,b in zip(diffs,signs))/len(diffs))>=abs(d)-1e-12:count+=1
        assert result['primary']['exact_p']==count/2**len(diffs)
    assert max(errors)<1e-12
    note=dict(event_id=event['event_id'],event_sequence=1,old_geometry='physpec_bridge.geometry.Truth',
        compared='Frozen predictions, all observations and peak identities, seven overall macros, raw counts, paired primary contrast and exact test',
        n_species=len(species),n_models=len(pred),n_observations=len(obs)//len(pred),n_reference_peaks=npeaks,
        counts_and_peak_matches_identical=True,maximum_absolute_numeric_difference=max(errors),primary_delta=d)
    if (P/'verification.json').exists():assert read('verification')==note
    else:
        with (P/'verification.json').open('x',encoding='utf-8') as fp:json.dump(note,fp,indent=2)
    print(note)
if __name__=='__main__':check()

"""Species holdout scoring. 'selftest' uses synthetic data only.
'seal' reads the locked predictions and ZIP central directories only.
'open-once' is the unique event and the ONLY path that reads new Raman members.
'replay' recomputes from the quarantined event and never opens a ZIP.
"""
from inventory import P,Z,ROOT,get,digest
import argparse
from datetime import datetime,timezone
import io
import itertools
import json
import stat
import sys
from pathlib import Path
from zipfile import ZipFile
import tempfile
from filelock import FileLock
import numpy as np
import pandas as pd
from physpec_bridge.table4_unblind import commit_once,parse_target,json_file,atomic_bytes
sys.path.insert(0,str(ROOT/'runs/PhysRoute-Former-PSG/src'))
from frozen_geometry import RAMAN,Truth
D=P.parent
MODELS={'Delta':'y','Simple':'Simple','Rule':'Rule','NoShift':'no_shift'}
SEED=20261217
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).isoformat()
def write(frame,name):
    out=P/(name+'.csv')
    raw=frame.to_csv(index=False,na_rep='NA',float_format='%.17g',lineterminator='\n').encode('utf-8')
    if out.exists():assert out.read_bytes()==raw, name+' disagrees with the previously saved table'
    else:atomic_bytes(out,raw)
def arrays():
    info=js(P/'ROSTER_LOCK.json')
    assert digest(P/'roster.csv')==info['roster_sha256']
    roster=get(P/'roster.csv')
    ids=[r['specimen_id'] for r in roster]
    assert len(roster)==len(set(ids))==info['n_specimens']==9
    assert len({r['species'] for r in roster})==info['n_species']==8
    assert not any(r['issues'] for r in roster)
    assert {int(r['wavelength_nm']) for r in roster}==set(info['registered_waves'])
    assert js(P/'INPUT_READY.json')['roster']==info['roster_sha256']
    with np.load(P/'upstream.npz',allow_pickle=False) as u,np.load(P/'shared.npz',allow_pickle=False) as s,np.load(P/'B.npz',allow_pickle=False) as b,np.load(P/'predictions.npz',allow_pickle=False) as yp:
        for o in [u,b,yp]:np.testing.assert_array_equal(o['ids'],ids)
        for o in [yp,b]:np.testing.assert_array_equal(o['axis'],RAMAN)
        np.testing.assert_array_equal(u['i'],s['i'])
        np.testing.assert_array_equal(u['c'],s['c'])
        assert not s['c'].any()
        yy={nm:yp[col] for nm,col in MODELS.items()}
        yy.update(S=s['smooth'],W=s['W'],B=b['B'])
        for nm in ('S','W'):
            if nm in yp:np.testing.assert_array_equal(yp[nm],yy[nm])
        for nm,y in yy.items():assert y.shape==(9,625) and np.isfinite(y).all() and y.min()>=-1.e-6,nm
    return roster,yy
def binding(roster,yy,check_zip=True):
    main=D/'locks/SEALED.json'
    if not main.is_file() or not js(main):raise RuntimeError('Joint Delta seal required.')
    inputs=[P/n for n in ('ROSTER_LOCK.json','roster.csv','INPUT_READY.json','upstream.npz','shared.npz','B.npz','predictions.npz')]
    inputs += [main,D/'protocol/PLAN.md',Path(__file__)]
    hashes={p.relative_to(D).as_posix():digest(p) for p in inputs}
    members=[]
    if check_zip:
        for r in roster:
            assert r['raman_zip'] in ('excellent_unoriented.zip','fair_unoriented.zip')
            with ZipFile(Z/r['raman_zip']) as z:
                entry=z.getinfo(r['raman_member'])
                members.append(dict(specimen_id=r['specimen_id'],archive=r['raman_zip'],member=entry.filename,
                    bytes=entry.file_size,crc32=int(entry.CRC),wave=int(r['wavelength_nm'])))
    else:
        members=js(P/'SEAL.json')['binding']['members']
    return dict(models=sorted(yy),source_hashes=hashes,members=members,primary='all Delta minus S species macro F1',
                interval='paired species bootstrap, percentile 95%, n=10000, seed=20261217. Description only.',
                exact='all species sign vectors, two-sided absolute paired mean, ties inclusive, tolerance 1e-12')
def validate_seal(roster,yy,op):
    bind=binding(roster,yy,op!='replay')
    seal=P/'SEAL.json'
    if not seal.exists():
        if op!='seal':raise RuntimeError('Missing independent seal')
        assert not (P/'UNBLIND_EVENT.json').exists() and not (P/'quarantine').exists()
        json_file(seal,dict(utc=now(),binding=bind,targets_parsed=False))
        seal.chmod(stat.S_IREAD)
        (P/'predictions.npz').chmod(stat.S_IREAD)
    assert js(seal)['binding']==bind
    return dict(seal_sha256=digest(seal),**bind)
def parse(buf,r):
    # RRUFF uses comma, whitespace, or semicolon. Preserve all header fields.
    if any(b';' in line for line in buf.splitlines() if line and not line.startswith(b'#')):
        buf=b'\n'.join(line if line.startswith(b'#') else line.replace(b';',b',') for line in buf.splitlines())
    y,m=parse_target(buf,r)
    if not np.isfinite(y).all() or not m.any():raise ValueError('nonfinite_grid_or_empty_support')
    return y,m
def quarantined(event,r,index,op):
    assert js(P/'UNBLIND_EVENT.json')==event
    member=event['binding']['members'][index]
    assert member['specimen_id']==r['specimen_id'] and member['member']==r['raman_member']
    dest=P/'quarantine'/(r['specimen_id']+'.npz')
    fail=dest.with_suffix('.json')
    if not dest.exists() and not fail.exists():
        if op!='open-once':raise RuntimeError('Incomplete event. Only the original access path can resume.')
        with ZipFile(Z/member['archive']) as z:
            info=z.getinfo(member['member'])
            assert info.CRC==member['crc32'] and info.file_size==member['bytes']
            body=z.read(info)
        try:y,m=parse(body,r)
        except ValueError as exc:json_file(fail,dict(event=event['event_id'],status='unscorable',reason=str(exc)))
        else:
            stream=io.BytesIO()
            np.savez_compressed(stream,raman=y,mask=m,axis=RAMAN,ids=r['specimen_id'],event=event['event_id'])
            atomic_bytes(dest,stream.getvalue());dest.chmod(stat.S_IREAD)
    assert dest.exists()!=fail.exists()
    if fail.exists():
        f=js(fail);assert f['event']==event['event_id'];return None,f['reason']
    with np.load(dest,allow_pickle=False) as a:
        assert str(a['event'])==event['event_id'] and str(a['ids'])==r['specimen_id']
        np.testing.assert_array_equal(a['axis'],RAMAN)
        return Truth(a['raman'],a['mask']),''
def rows(tr,ys,j,meta):
    refs=[int(RAMAN[k]) for _,_,ids in tr.sections for k in ids]
    panel={};obs=[]
    for nm,y in ys.items():
        (tp,fp,e),hits,false=tr.evaluate(y[j],True)
        assert len(hits)==tp and len(false)==fp
        panel[nm]=dict(hits=dict(hits),unmatched='|'.join(str(int(k)) for k in false),tp=int(tp),fp=int(fp),rmse=float(np.sqrt(e)))
    anchor=set(panel['S']['hits'])
    for nm,d in panel.items():
        h=set(d['hits']);n=len(refs);den=n+d['tp']+d['fp']
        obs.append(dict(**meta,model=nm,tp=d['tp'],fp=d['fp'],fn=n-d['tp'],nref=n,rmse=d['rmse'],f1=2*d['tp']/den if den else 1.,
                        gain=len(h-anchor),lost=len(anchor-h),kept=len(h&anchor),changed=int(not np.array_equal(ys[nm][j],ys['S'][j])),
                        support_points=int(tr.mask.sum()),unmatched_cm=d['unmatched']))
    ledger=[dict(**meta,reference_cm=r,**{nm:v['hits'].get(r) for nm,v in panel.items()}) for r in refs]
    return obs,ledger
def flips(d):
    d=np.asarray(d,float);assert 0<len(d)<=8
    signs=np.asarray(list(itertools.product([-1,1],repeat=len(d))))
    return float((np.abs(signs@d/len(d))>=abs(d.mean())-1.e-12).mean())
def metrics(obs):
    # Each registered species has one nominal wavelength. Counts pool before species means.
    assert obs.groupby('species').wave.nunique().max()==1
    keys=['species','wave','model']
    gb=obs.groupby(keys,sort=True)
    sp=gb[['tp','fp','nref','gain','lost','kept','changed']].sum()
    sp['n']=gb.size()
    sp['f1']=(2*sp.tp/(sp.nref+sp.tp+sp.fp)).fillna(1.)
    sp['rmse']=gb.rmse.mean();sp['mfp']=sp.fp/sp.n;sp['recall']=sp.tp/sp.nref
    sp=sp.reset_index()
    cols=['f1','rmse','mfp','tp','fp']
    anchor=sp[sp.model=='S'][['species',*cols]].set_index('species')
    for c in cols:sp['d_'+c]=sp[c]-sp.species.map(anchor[c])
    assert (sp.d_tp==sp.gain-sp.lost).all()
    totals=[];contrasts=[]
    for label,waves in [('all',[514,515,632,633]),('514-515',[514,515]),('632-633',[632,633])]+[(str(w),[w]) for w in [514,515,632,633]]:
        sub=sp[sp.wave.isin(waves)]
        if not len(sub):continue
        grouped=sub.groupby('model')
        for nm,z in grouped:
            totals.append(dict(stratum=label,model=nm,n_species=len(z),n_specimens=z.n.sum(),n_recall_species=z.recall.count(),**z[['f1','rmse','mfp','recall']].mean().to_dict(),**z[['tp','fp','nref','gain','lost','kept','changed']].sum().to_dict()))
        for ref in ('S','W','B','Simple','Rule','NoShift'):
            if ref not in grouped.groups:continue
            a,b=[grouped.get_group(name).set_index('species').sort_index() for name in ('Delta',ref)]
            assert a.index.equals(b.index)
            n=len(a);ix=np.random.default_rng(SEED).integers(n,size=(10000,n))
            for col in cols:
                d=(a[col]-b[col]).to_numpy()
                stat=np.sum if col in ('tp','fp') else np.mean
                lo,hi=np.quantile(stat(d[ix],axis=1),[.025,.975]) if n>1 else (np.nan,np.nan)
                contrasts.append(dict(stratum=label,comparison='Delta - '+ref,metric=col,species=n,specimens=int(a.n.sum()),
                    delta=stat(d),lower95=lo,upper95=hi,exact_p=flips(d) if n>1 else np.nan,
                    positive=int((d>0).sum()),zero=int((d==0).sum()),negative=int((d<0).sum())))
    return sp,pd.DataFrame(totals),pd.DataFrame(contrasts)
def run(op):
    with FileLock(str(P/'access.lock')):
        roster,yy=arrays()
        bound=validate_seal(roster,yy,op)
        if op=='seal':
            print('Sealed and verified; no Raman values read.');return
        if op=='open-once':
            event=commit_once(P,bound)
        elif op=='replay':
            event=js(P/'UNBLIND_EVENT.json')
        else:raise RuntimeError(op)
        assert event['sequence']==1 and event['binding']==bound
        obs=[];hits=[];status=[]
        for index,r in enumerate(roster):
            tr,reason=quarantined(event,r,index,op)
            meta=dict(specimen_id=r['specimen_id'],species=r['species'],wave=int(r['wavelength_nm']),quality=r['quality'])
            status.append(dict(**meta,scorable=int(tr is not None),reason=reason))
            if tr is None:continue
            a,b=rows(tr,yy,index,meta);obs.extend(a);hits.extend(b)
        write(pd.DataFrame(status),'target_manifest')
        if not obs:raise RuntimeError('No evaluable targets; see target_manifest.csv')
        df=pd.DataFrame(obs)
        assert (df.groupby('model').size()==sum(s['scorable'] for s in status)).all()
        write(df,'observations');write(pd.DataFrame(hits,columns=['specimen_id','species','wave','quality','reference_cm',*yy]),'identities')
        sp,totals,ct=metrics(df)
        write(sp,'species');write(totals,'summary');write(ct,'contrasts')
        primary=ct[(ct.comparison=='Delta - S')&(ct.metric=='f1')&(ct.stratum=='all')].iloc[0].to_dict()
        receipt=dict(event_id=event['event_id'],n_events=1,registered_specimens=len(roster),registered_species=len({r['species'] for r in roster}),
                     scorable_specimens=len(df.specimen_id.unique()),scorable_species=len(df.species.unique()),unscorable=[s for s in status if not s['scorable']],
                     primary={k:None if pd.isna(v) else v for k,v in primary.items()})
        if (P/'RESULT.json').exists():
            assert js(P/'RESULT.json')==receipt
        else:json_file(P/'RESULT.json',json.loads(json.dumps(receipt,allow_nan=False,default=lambda q:q.item())))
        print(totals[totals.stratum=='all'].to_string(index=False))
        print(ct[(ct.comparison=='Delta - S')&(ct.stratum=='all')].to_string(index=False))
def selftest():
    # No ZIP or real observations. Test impossible repeated events and no-op replay.
    with tempfile.TemporaryDirectory(dir=P) as d:
        a=commit_once(Path(d),{'synthetic':True})
        b=commit_once(Path(d),{'synthetic':True})
        assert a==b
        try:commit_once(Path(d),{'synthetic':False})
        except ValueError:pass
        else:raise AssertionError('Different binding accepted')
    y=np.zeros(625);m=np.ones(625,bool);m[120:126]=False;y[[16,200]]=1
    tr=Truth(y,m)
    z=y.copy();z[200]=0;z[123]=1
    allobs=[]
    for j,(sp,w) in enumerate([('a',514),('a',514),('b',632)]):
        a,b=rows(tr,dict(S=np.tile(z,(3,1)),Delta=np.tile(y,(3,1))),j,dict(species=sp,wave=w))
        assert len(b)==2 and a[0]['tp']==1 and a[0]['fp']==0 and a[1]['gain']==1
        allobs.extend(a)
    _,_,c=metrics(pd.DataFrame(allobs));main=c[c.stratum=='all'].set_index('metric')
    assert abs(main.at['f1','delta']-1/3)<1e-12 and main.at['f1','exact_p']==.5 and main.at['tp','delta']==3
    assert np.isnan(c[(c.stratum=='514')&(c.metric=='f1')].iloc[0].exact_p)
    null=np.zeros((1,len(RAMAN)))
    nohit,_=rows(Truth(null[0],m),dict(S=null,Delta=null),0,dict(species='a',wave=514))
    sp,_,ct=metrics(pd.DataFrame(nohit));assert (sp.f1==1).all() and (ct.delta==0).all()
    numeric=b'##RRUFFID=synthetic\n##RAMAN WAVELENGTH=514\n180;0\n182;1\n184;0\n'
    y,m=parse(numeric,dict(specimen_id='synthetic',wavelength_nm='514'))
    assert m.sum()==3 and y[1]==1
    print('Synthetic masked geometry, clustered counts, exact paired test and event protection passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['selftest','seal','open-once','replay'])
    operation=p.parse_args().action
    if operation=='selftest':selftest()
    else:run(operation)

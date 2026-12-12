"""Separate post-lock scoring entry. Receipted predictions must exist before any truth loading."""
import argparse,hashlib,json,datetime
from pathlib import Path
import numpy as np
import pandas as pd
from common import RUN,ROOT,load_npz,save_json,atomic_frame
from physpec_bridge.geometry import Truth,RAMAN
OLD=ROOT/'runs/physpec-final-11-table4'
OUTPUT=RUN/'cache/external_s2026_f4_output.npz'
SEAL=RUN/'configs/RETROSPECTIVE_SEAL.json'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seal():
    z=load_npz(OUTPUT)
    oldids=None;diff={}
    for j,pt in enumerate(['fp130','fp100']):
        for role,arm in [('B','B'),('locked_simple','S4_B10')]:
            a=load_npz(OLD/'external/sealed_available_392'/role/f'{pt}.npz')
            ix={s:i for i,s in enumerate(z['ids'])};order=[ix[s] for s in a['sample_id']]
            y=z[arm][order] if arm=='B' else z[arm][order,j]
            err=np.max(np.abs(y-a['pred']))
            if err>1e-6:raise ValueError(f'Historical parity {arm}, {pt}, {err}')
            diff[role+'_'+pt]=float(err);oldids=set(a['sample_id'])
    assert len(set(z['ids']))==len(z['ids'])==394 and not set(z['ids'])-oldids-{'R250003','R250132'} and np.array_equal(RAMAN,z['raman_axis'])
    for k in ['B','S4_B10','Transformer']:
        assert np.isfinite(z[k]).all() and z[k].min()>=-1e-8
    info=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        stage='Post-unblinding retrospective cross-wavelength analysis',forecast_sha256=digest(OUTPUT),
        protocol_sha256=digest(RUN/'configs/final_lock.json'),new_model='Transformer only',n_primary=392,n_with_repair=394,normal_input_max_difference=diff,
        prelock_schema_access='logs/retrospective_access.json')
    if SEAL.exists():
        if json.loads(SEAL.read_text())['forecast_sha256']!=info['forecast_sha256']:raise ValueError('Existing receipt mismatch')
    else:save_json(SEAL,info)
    print('sealed',diff,flush=True)
def score():
    rec=json.loads(SEAL.read_text())
    if digest(OUTPUT)!=rec['forecast_sha256']:raise ValueError('Prediction changed after seal')
    z=load_npz(OUTPUT);ix={s:i for i,s in enumerate(z['ids'])}
    targets=pd.read_csv(OLD/'external/target_manifest.csv',dtype={'observation_id':str});assert len(targets)==736
    rows=[]
    for o in targets.itertuples():
        raw=load_npz(OLD/'external/quarantine'/o.registered_target_file)
        assert str(raw['observation_id'])==o.observation_id and np.array_equal(raw['raman_axis'],RAMAN)
        truth=Truth(raw['raman'],raw['raman_mask']);nt=sum(len(p) for _,_,p in truth.sections)
        for j,pt in enumerate(['fp130','fp100']):
            for role in ['B','S4_B10','Transformer']:
                p=z[role][ix[o.specimen_id]]
                if role!='B':p=p[j]
                vals,hits,miss=truth.evaluate(p,True)
                rows.append(dict(observation_id=o.observation_id,specimen_id=o.specimen_id,species=o.species,wave=int(o.wavelength_nm),quality=o.quality_level,
                      point=pt,method=role,tp=int(vals[0]),fp=int(vals[1]),fn=nt-int(vals[0]),rmse=np.sqrt(vals[2]),mask_n=int(raw['raman_mask'].sum()),
                      repaired=o.specimen_id in ('R250003','R250132')))
    detail=pd.DataFrame(rows);out=[];ledger=[];tab=RUN/'tables'
    for version,data in [('original_common_392',detail[~detail.repaired]),('coordinate_repair_394',detail)]:
        for (pt,arm),part in data.groupby(['point','method']):
            for wave in [532,780,785,'union']:
                dd=part if wave=='union' else part[part.wave==wave]
                orig=targets if wave=='union' else targets[targets.wavelength_nm==wave]
                h=dd.groupby(['species','wave'])
                m=h[['tp','fp','fn']].sum();m['rmse']=h.rmse.mean();m['actual_fp']=m.fp/h.size()
                den=2*m.tp+m.fn+m.fp;m['macro_f1']=(2*m.tp/den).fillna(1.);m['recall']=m.tp/(m.tp+m.fn)
                per=m.groupby(level=0)[['rmse','actual_fp','macro_f1','recall']].mean()
                k=dict(evidence='Post-unblinding retrospective cross-wavelength analysis',population=version,point=pt,method=arm,wavelength=str(wave))
                out.append(dict(**k,**per.mean().to_dict(),registered_species=orig.species.nunique(),registered_specimens=orig.specimen_id.nunique(),registered_observations=len(orig),
                     n_species=len(per),n_specimens=dd.specimen_id.nunique(),n_observations=len(dd),n_recall_species=per.recall.count(),top1=np.nan,top1_reason='no independent Raman retrieval library'))
                ledger.append(per.reset_index().assign(**k))
    frame=pd.DataFrame(out)
    historical=pd.read_csv(OLD/'tables/Table4A.csv')
    # Publication control verified independently of the new neural scores.
    v=frame.query("population=='original_common_392' and point=='fp130' and method=='S4_B10' and wavelength=='union'").iloc[0]
    if abs(v.macro_f1-.109347)>1e-6 or abs(v.rmse-.145177)>1e-6:raise ValueError('Prior Table 4 aggregate differs')
    atomic_frame(tab/'retrospective_observations.csv',detail);atomic_frame(tab/'retrospective_species.csv',pd.concat(ledger));atomic_frame(tab/'retrospective.csv',frame)
    print(frame[(frame.point=='fp130')&(frame.wavelength=='union')][['population','method','macro_f1','rmse','actual_fp','recall']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['seal','score']);a=p.parse_args();(seal if a.action=='seal' else score)()

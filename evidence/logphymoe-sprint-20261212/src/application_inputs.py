"""Only query IR and the frozen training library enter application processes."""
from pathlib import Path
from zipfile import ZipFile
import sys,json,shutil
import pandas as pd
import numpy as np
from common import RUN,ROOT,OLD,DESIGN,cohort,pool_assets,load_npz,save_npz,save_json
from physpec_bridge.table4_ir import ir_record,regrid
from specbridge_v2.data import distance
KIT=ROOT/'work/s0-v32-20261202/SpectroGen_S0'
sys.path.insert(0,str(KIT))
from build_source_params import project_column,calc,parse_native
from src.preprocess import grid_and_mask

def library(d,rows,bank,scale,folder):
    rr,mu,density,support=bank.pool(None)
    assert np.array_equal(rr,rows)
    save_npz(folder,ids=d.ids[rr],species=d.species[rr],ir=d.ir[rr],ir_mask=d.ir_mask[rr],raman=d.raman[rr],mask=d.mask[rr],mean=mu,
             density=density,**{'scale_'+k:v for k,v in scale.items()},**{'rank_'+k:v for k,v in bank.ranker.items()})
def main():
    d,r=cohort(2026);lock=json.loads((RUN/'configs/final_lock.json').read_text())
    for rel in ['specbridge_v2/data.py','specbridgex/a_data.py','physpec_bridge/geometry.py','src/preprocess.py']:
        dest=RUN/'src/original'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    for file in ['build_source_params.py','gpu_codec.py','stage0_gpu.py','gpu_upstream_74869bf.py']:
        dest=RUN/'src/original'/file;shutil.copyfile(KIT/file,dest)
    pairs=pd.read_csv(ROOT/'data/pairs.csv').set_index('pair_id')
    raw=load_npz(KIT/'train_with_source_params.npz');rawpar=dict(zip(raw['sample_id'],raw['src_params_raw']))
    cuts=pd.read_csv(RUN/'tables/calibration_s2026.csv')
    inv=[k for k in (RUN/'logs/stress_B_inventory.txt').read_text().splitlines() if k.endswith('epoch_200/model.pth')]
    if len(inv)!=4:raise ValueError('Missing fold weights')
    for f in range(4):
        job=f'stress_s2026_f{f}'; fit=np.flatnonzero(d.folds!=f);held=np.flatnonzero(d.folds==f)
        bank,scale,_=pool_assets(d,fit);library(d,fit,bank,scale,RUN/'cache'/f'{job}_library.npz')
        regs=pd.read_csv(OLD/'releases/seed-2026/S4_B10'/f'fold{f}'/'thresholds.csv')
        gc=np.zeros((len(held),2,3));native=[]
        for n,i in enumerate(held):
            rec=pairs.loc[d.ids[i]];xy=parse_native((ROOT/rec.ir_path).read_bytes(),rec.specimen_id)
            assert np.array_equal(calc(project_column(xy,True)[0]),rawpar[d.ids[i]])
            checked,mm=grid_and_mask(xy[:,0],xy[:,1],d.ir_axis,5)
            assert np.array_equal(mm,d.ir_mask[i]) and np.allclose(checked,d.ir[i],atol=1e-7)
            native.append(xy)
            for b,pt in enumerate(DESIGN['workpoints']):
                c=regs[(regs.point==pt)&(regs.score_half==d.halves[i])].iloc[0]
                ct=cuts[(cuts.method=='Transformer')&(cuts.fold==f)&(cuts.point==pt)&(cuts.score_half==d.halves[i])].iloc[0]
                gc[n,b]=c.g,c.c_base,ct.cut
        br=json.loads((RUN/'configs'/f'branch_s2026_f{f}.json').read_text())
        save_npz(RUN/'cache'/f'{job}.npz',ids=d.ids[held],native=np.concatenate(native),offset=np.r_[0,np.cumsum([len(n) for n in native])],
                 controller=gc,pool=br['pool'],kind=br['kind'],weight=next(x for x in inv if f'/fold_{f}/' in x),conditions=lock['stress'])
    # Preserve the original comparison denominator and preregister the two-row engineering sensitivity.
    qroot=ROOT/'runs/physpec-final-11-table4';qz=qroot/'external';ir=load_npz(qz/'ir_grid_all.npz')
    roster=pd.read_csv(qroot/'external_ir_roster.csv').set_index('specimen_id');given=load_npz(qz/'ir_with_native_params.npz')
    known=dict(zip(given['sample_id'],given['src_params_raw']));arr=[];rep=[]
    with ZipFile(ROOT/'work/rruff_external_preflight/RAW.zip') as z:
        for n,sid in enumerate(ir['sample_id']):
            _,rr=ir_record(z.read(roster.loc[sid,'ir_member']),sid)
            x,m=regrid(rr);assert np.array_equal(x,ir['ir'][n]) and np.array_equal(m,ir['ir_mask'][n])
            if sid in known:
                val=calc(project_column(rr,True)[0]);assert np.array_equal(val,known[sid]);rep.append(False)
            else:
                assert sid in ('R250003','R250132') and (np.diff(rr[:,0])<0).all()
                val=calc(project_column(rr[::-1].copy(),True)[0]);rep.append(True)
            arr.append(val)
    assert sum(rep)==2
    job='external_s2026_f4';lib=load_npz(OLD/'deployment/S4_B10/library.npz')
    from physpec_bridge.asset import FastDonors
    rr=lib['fit_rows'];bank=FastDonors(d,rr,'S4',{k[7:]:v for k,v in lib.items() if k.startswith('ranker_')})
    library(d,rr,bank,{k[6:]:v for k,v in lib.items() if k.startswith('scale_')},RUN/'cache'/f'{job}_library.npz')
    gc=np.zeros((len(arr),2,3))
    for b,pt in enumerate(DESIGN['workpoints']):
        g=lock['release'][pt];gc[:,b]=[g['g'],g['c_base'],lock['reject'][pt]['cut']]
    import re
    info=json.loads((qz/'native_readouts/B-592304c743f2.json').read_text())
    fr=next(v for v in info.values() if isinstance(v,str) and v.endswith('frozen.json'))
    save_npz(RUN/'cache'/f'{job}.npz',ids=ir['sample_id'],x=ir['ir'],mask=ir['ir_mask'],params=arr,repaired=rep,controller=gc,pool=lock['branch']['pool'],kind=lock['branch']['kind'],frozen_contract=fr,conditions=['clean'])
    save_json(RUN/'configs/coverage_sensitivity.json',dict(primary='original 392 specimens and 303 species',sensitivity='ascending coordinate codec applied only to two previously descending native IR records; retain separately only after all 392 original B readouts pass numerical parity',new_ids=['R250003','R250132'],timeline='IR only, before external scoring'))
    print('application inputs ready; 160 internal, 392 original plus 2 IR-only sensitivity',flush=True)
if __name__=='__main__':main()

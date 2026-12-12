"""Make the frozen query/gallery rosters and archived measurements portable for offline replay."""
import io
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from common import RUN,ROOT,OLD,cohort,load_npz,save_npz
from retrospective import SEAL,OUTPUT,digest

def main():
    receipt=json.loads(SEAL.read_text())
    assert digest(OUTPUT)==receipt['forecast_sha256']
    existing=ROOT/'runs/physpec-final-11-table4/external'
    d,roster=cohort(2026)
    save_npz(RUN/'cache'/'replay_internal_truth.npz',ids=d.ids,species=d.species,fold=d.folds,
             gallery_query=np.isin(d.ids,list(roster.queries)),raman=d.raman,mask=d.mask,axis=d.axis)
    registry=pd.read_csv(existing/'target_manifest.csv',dtype={'observation_id':str})
    ys=[];ms=[]
    for o in registry.itertuples():
        a=load_npz(existing/'quarantine'/o.registered_target_file)
        assert str(a['observation_id'])==o.observation_id and np.array_equal(a['raman_axis'],d.axis)
        ys.append(a['raman']);ms.append(a['raman_mask'])
    save_npz(RUN/'cache'/'replay_external_truth.npz',observation=registry.observation_id.to_numpy('U'),
             ids=registry.specimen_id.to_numpy('U'),species=registry.species.to_numpy('U'),
             wave=registry.wavelength_nm.to_numpy(int),quality=registry.quality_level.to_numpy('U'),raman=ys,mask=ms,axis=d.axis)
    with ZipFile(ROOT/'review of GPT/NN_for_Opt_Internal_Pilots.zip') as z:
        with np.load(io.BytesIO(z.read('warp_diag/s4_all/predictions.npz'))) as p:
            warp={(int(s),k):v for s,k,v in zip(p['seed'],p['sample_id'],p['warp'])}
    files=json.loads((OLD/'baseline_paths.json').read_text());old={}
    for seed in (2026,2027,2028):
        dd,_=cohort(seed)
        assert np.array_equal(d.ids,dd.ids)
        gg=load_npz(files[str(seed)]['bg']);bg=dict(zip(gg['sample_id'],gg['pred']))
        orig={}
        for f in range(4):
            a=load_npz(OLD/'releases'/f'seed-{seed}/S4_B10'/f'fold{f}/fp130.npz')
            orig.update(zip(a['sample_id'],a['pred']))
        for method,p in [('B',dd.b),('B_G',[bg[i] for i in d.ids]),('S4_B10',[orig[i] for i in d.ids]),('historical27',[warp[seed,i] for i in d.ids])]:
            old[f'{method}_{seed}']=p
    save_npz(RUN/'cache'/'replay_frozen_three_seeds.npz',ids=d.ids,**old)
    print('Internal 160, external 736 and twelve archived three-seed prediction panels are ready.')
if __name__=='__main__':main()

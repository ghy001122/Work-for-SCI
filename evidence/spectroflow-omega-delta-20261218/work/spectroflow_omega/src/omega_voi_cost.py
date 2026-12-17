"""CPU allocation cost over cached degraded spectra. No query outcomes or restored arm accessed."""
import csv,json,sys,time
from pathlib import Path
import omega_voi as v
import numpy as np


def run():
    sys.path.insert(0,str(v.O/'src'))
    import voi as old
    profile=json.loads((v.L/'priorities.json').read_text(encoding='utf8'))['timings']
    archived=v.load(v.L/'historical.npz')
    locked=dict(zip(zip(archived['i'],archived['c']),archived['priority']))
    with (v.O/'tables/release_timing.csv').open(encoding='utf8',newline='') as stream:
        times={row['name']:row for row in csv.DictReader(stream)}
    records=[]
    for f in v.FOLDS:
        key='t'+'0123'.replace(str(f),'')+f'_q{f}'
        start=time.perf_counter()
        X,i,c=old.derived(f,f,False)
        middle=time.perf_counter()
        p=old.predict(f,X)
        rank=p['df'][:,0]-.01*p['dp'][:,0]+.02*(p['risk']-.5)
        stop=time.perf_counter()
        np.testing.assert_allclose(rank,[locked[t] for t in zip(i,c)],rtol=1.e-6,atol=1.e-7)
        assert len(i)==160 and np.all(c>0)
        current=profile[f]
        assert current['fold']==f and current['views']==160
        records.append(dict(method='triage',**current,extra_predictor='none',additional_release_ms=np.nan,additional_release_views=0))
        records.append(dict(method='fixed',fold=f,views=len(i),feature_seconds=middle-start,head_seconds=stop-middle,
              total_seconds=stop-start,ms_per_view=1000*(stop-start)/len(i),extra_predictor='archived SpectroFlow',
              additional_release_ms=times[key]['per_view_ms'],additional_release_views=times[key]['views']))
    v.write(v.T/'voi_timing.csv',records)
    (v.T/'voi_timing.md').write_text(
       'Both priorities require current IR. Timings are CPU wall time from cached predictions and input features, including file access and head loading. '
       'The historical comparator also requires a separate generator. The additional milliseconds per view come from the archived 200-view core runs '
       'in spectroflow_final/tables/release_timing.csv, which start with cached upstream data. '
       'The archive reports a separate 8-view CPU benchmark including SpectroGen B in spectroflow_final/tables/native_timing.json. '
       'That stress batch has a different input and is excluded from these times. No cached timing is an end-to-end deployment estimate. '
       'Sorting and physical acquisition time are excluded. Each restored view costs one simulated acquisition over 1,814 nominal positions. '
       'Reusing a cached clean prediction implements the same deterministic model under the restored input.\\n'.replace('\\n','\n'),encoding='utf8')


if __name__=='__main__':run()

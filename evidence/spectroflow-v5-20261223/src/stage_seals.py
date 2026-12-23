"""Preserve the numerical stages independently of the manuscript and supplementary tables."""
from pathlib import Path
import hashlib, json, datetime, sys
A_files=['criteria.json','recipes.json','locks/phase_a.json','locks/deployment.json',
         'legacy_L/L_core.npy','legacy_L/L_stress.npy','scoring/frozen_core.npz',
         *[f'locks/fold{q}.json' for q in range(4)],
         *[f'replay/phase_a_{k}' for k in ('independent.json','all_gates.csv','tiers.json')],
         *[f'scores/{k}.csv' for k in ('core_views','stress_views','g3_reference_views','g3_shift_views','external_observations')],
         *[f'tables/{k}.csv' for k in ('contrast','paired_wavelength','uq','specificity','specificity_by_specimen','route_effects','route_by_view')]]
B_files=['scores/voi_views.csv','locks/phase_b_scores.csv','tables/voi_equal_fold.csv','locks/phase_a_sha256.json']
def manifest(out,stage):
    if stage not in ('a','b'):raise ValueError(stage)
    keys=set(A_files if stage=='a' else B_files)
    if stage=='a':
        dirs=['models/full','models/pointwise','models/no_birth','models/no_warp','predictions','inner','inner_controls']
        audit=list((out/'tables').glob('identity_*.csv'))
        if not audit:raise ValueError('missing identity audit')
        keys.update(p.relative_to(out).as_posix() for p in audit)
    else:dirs=['models/phase_b']
    for name in dirs:
        subset=[p.relative_to(out).as_posix() for p in (out/name).rglob('*') if p.is_file()]
        if not subset:raise ValueError('empty stage subtree '+name)
        keys.update(subset)
    ans={}
    for k in sorted(keys):
        f=out/k
        if not f.stat().st_size or out not in f.resolve().parents:raise ValueError(k)
        with f.open('rb') as fp:ans[k]=[f.stat().st_size,hashlib.file_digest(fp,'sha256').hexdigest()]
    return ans
def seal(out,stage,create=False):
    out=Path(out).resolve()
    path=out/'locks'/f'phase_{stage}_sha256.json'
    if not create and not path.is_file():raise FileNotFoundError(path)
    data=manifest(out,stage)
    if not path.exists():
        with path.open('x',encoding='utf-8') as f:
            json.dump({'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       'stage':stage,'files':data},f,indent=1,sort_keys=True)
    prev=json.loads(path.read_text(encoding='utf-8'))['files']
    if prev!=data:
        raise ValueError('sealed files changed: '+str([k for k in prev.keys()|data.keys() if prev.get(k)!=data.get(k)][:16]))
    print('verified phase',stage,len(data),'files',sum(v[0] for v in data.values()),'bytes',flush=True)
if __name__=='__main__':
    for x in ('a','b'):seal(sys.argv[1],x)

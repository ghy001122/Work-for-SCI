"""Read-only CPU replay: rebuild in a temporary directory, compare to delivered CSV."""
import sys, tempfile, shutil, contextlib, io, time
from finish import *
import evaluate, analysis_tables, panels, transfer, finish as fin

def main():
    if not __debug__: raise RuntimeError('Run without -O; integrity checks require assertions')
    start=time.monotonic(); original=T
    assert (G/'retrospective_access.json').is_file()
    with tempfile.TemporaryDirectory(prefix='physroute-', dir=Path.cwd()) as tmp:
        dest=Path(tmp)
        for mod in (evaluate,analysis_tables,panels,transfer,fin):mod.T=dest;mod.R=dest
        for path in original.glob('native_*.json'):shutil.copyfile(path,dest/path.name)
        def obs():
            if '--offline-targets' in sys.argv:transfer.external();return
            transfer.seal();src=original/'external_observations.csv';shutil.copyfile(src,dest/src.name)
            transfer.aggregate_obs(pd.read_csv(src,float_precision='round_trip'))
        stages=[evaluate.internal,obs,analysis_tables.pair_tables,panels.cross_table,analysis_tables.menu_analysis,panels.risk_tables,fin.finish]
        for stage in stages:
            print(stage.__name__,round(time.monotonic()-start,1),flush=True)
            with contextlib.redirect_stdout(io.StringIO()):stage()
        checks={};errors=[]
        expected = {p.name for p in original.glob('*.csv')}
        produced = {p.name for p in dest.glob('*.csv')}
        if len(expected) != 35 or produced != expected:
            raise ValueError(('unexpected CSV coverage', sorted(expected ^ produced)))
        for p in sorted(dest.glob('*.csv')):
            if p.stem=='external_observations' and '--offline-targets' not in sys.argv:continue
            a=pd.read_csv(original/p.name,low_memory=False);b=pd.read_csv(p,low_memory=False)
            try:pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-7)
            except AssertionError as exc:errors.append([p.name,str(exc)[:240]]);continue
            checks[p.name]=len(b)
        print(json.dumps(dict(replay='external measured observations' if '--offline-targets' not in sys.argv else 'archived external targets',verified=checks,errors=errors,seconds=round(time.monotonic()-start,2)),indent=2))
        assert not errors and len([k for k in checks if k.startswith('Table')])==4
if __name__=='__main__':main()

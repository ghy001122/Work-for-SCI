"""End-to-end synthetic release, independent of the real roster and archives."""
import csv
import contextlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile
import numpy as np
import paired
import verify
def main():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent,prefix='synthetic-') as t:
        d=Path(t).resolve()
        p=d/'sandbox'
        z=d/'fixtures'
        assert p!=paired.P and z!=paired.Z
        for name in (p,z,d/'locks',d/'protocol'):name.mkdir()
        (d/'locks/SEALED.json').write_text('{"synthetic":true}')
        (d/'protocol/PLAN.md').write_text('Synthetic test only.')
        code=p/'mock_code.txt';code.write_text('Synthetic test only.')
        paired.P=verify.P=p;paired.Z=z;paired.D=verify.D=d;paired.__file__=str(code)
        ids=[f'test-{i}' for i in range(9)];waves=[514,514,514,514,514,515,632,632,633]
        cols=['specimen_id','species','wavelength_nm','issues','raman_zip','raman_member','quality']
        fixture='fair_unoriented.zip'
        with (p/'roster.csv').open('w',newline='') as f,ZipFile(z/fixture,'x') as a:
            w=csv.writer(f);w.writerow(cols)
            for j,(sid,wave) in enumerate(zip(ids,waves)):
                member=sid+'.txt'
                w.writerow([sid,'species'+str(max(j,1)),wave,'',fixture,member,'fair'])
                body=f'##RRUFFID={sid}\n##RAMAN WAVELENGTH={wave}\n'
                if j<8:
                    body+='\n'.join(f'{x},{int(x==404 or x==810)}' for x in range(180,1400,2))
                a.writestr(member,body)
        roster=paired.digest(p/'roster.csv')
        (p/'ROSTER_LOCK.json').write_text(json.dumps(dict(roster_sha256=roster,n_specimens=9,n_species=8,registered_waves=sorted(set(waves)))))
        (p/'INPUT_READY.json').write_text(json.dumps(dict(roster=roster)))
        base=np.zeros((9,625));base[:,112]=1.;base[:,270]=.5
        y=base.copy();y[:,315]=1.;y[2,112]=0.
        axis=paired.RAMAN
        np.savez(p/'B.npz',ids=ids,B=base,axis=axis)
        shared=dict(i=np.arange(9),c=np.zeros(9,int))
        np.savez(p/'shared.npz',**shared,smooth=base,W=y)
        np.savez(p/'upstream.npz',**shared,ids=ids)
        np.savez(p/'predictions.npz',axis=axis,ids=ids,y=y,Simple=base,Rule=base)
        try:paired.arrays()
        except KeyError:pass
        else:raise AssertionError('Incomplete controls accepted')
        assert not (p/'UNBLIND_EVENT.json').exists()
        np.savez(p/'predictions.npz',axis=axis,ids=ids,y=y,Simple=base,Rule=base,no_shift=y)
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            paired.run('seal')
            assert not (p/'UNBLIND_EVENT.json').exists() and not (p/'quarantine').exists()
            paired.run('open-once')
            event=verify.read('UNBLIND_EVENT')
            assert event['sequence']==1 and verify.read('RESULT')['scorable_species']==7
            paired.run('open-once')
            assert verify.read('UNBLIND_EVENT')==event
            paired.Z=z/'nonexistent'
            paired.run('replay');verify.check()
        assert verify.read('verification')['n_models']==7
        print('Synthetic nine-row run with repeated species, missing control, failed target, unique event, restart, archive-free replay and independent score reconstruction passed.')
if __name__=='__main__':main()

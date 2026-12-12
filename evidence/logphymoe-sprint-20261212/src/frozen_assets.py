"""Register existing SpectroGen files once, or verify them when moving the application."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

RUN=Path(__file__).resolve().parents[1]
SOURCE=Path('runs/autodl/s0-v32-seed2026-20261202/stripe/seed-2026')
CATALOG=RUN/'configs/frozen_provenance'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','verify']);p.add_argument('project',type=Path);a=p.parse_args()
    if a.action=='verify':
        rows=json.loads((CATALOG/'checkpoint_index.json').read_text())
        for e in rows:
            path=a.project/e['project_relative_weight']
            if sha(path)!=e['sha256']:raise ValueError(path)
        print('All five inherited B checkpoints match the registered byte identities.')
        return
    CATALOG.mkdir(parents=True,exist_ok=True)
    old=a.project/'runs/physpec-final-11-table4'
    for src,dest in [('external_ir_roster.csv','historical_ir_roster.csv'),('external/target_manifest.csv','historical_target_manifest.csv'),
                     ('external/UNBLIND_EVENT.json','historical_Table4_event.json'),('external/native_readouts/B-592304c743f2.json','historical_full_B_receipt.json')]:
        shutil.copyfile(old/src,CATALOG/dest)
    rows=[]
    for f in range(5):
        tag=f'fold_{f}' if f<4 else 'full'
        base=SOURCE/('B' if f<4 else 'B_full')/tag
        path=base/'epoch_200/model.pth'
        receipt=sha(a.project/path)
        for file in (['run.json'] if f<4 else ['run.json','frozen.json']):
            shutil.copyfile(a.project/base/file,CATALOG/(tag+'_'+file))
        if f==4:
            prior=json.loads((CATALOG/'historical_full_B_receipt.json').read_text())
            assert prior['checkpoint_sha256']==receipt
        rows.append(dict(role='B',seed=2026,scope=tag,project_relative_weight=path.as_posix(),
                         remote_weight='/root/autodl-tmp/Work_for_SCI/'+path.as_posix(),bytes=(a.project/path).stat().st_size,sha256=receipt))
    (CATALOG/'checkpoint_index.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    print('Five frozen asset identities registered, full B agrees with its historical receipt.')
if __name__=='__main__':main()

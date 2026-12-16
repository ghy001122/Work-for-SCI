"""Recompute the five review endpoints offline. No fits, updates or downloads."""
from pathlib import Path
import json
import recheck_core
import validation_verify
import archives
import voi_verify
import g3replay

T=Path(__file__).resolve().parents[1]/'tables'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def crosscheck(a):

 import pandas as pd,numpy as np
 err=[];ci=[]
 for r in pd.read_csv(T/'performance.csv').to_dict('records'):
  b=a['performance'][r['condition']][r['model']]
  for key in ['f1','tp','fp','macro_fp','recall','rmse','zero','zero_hit','views','species','no_detect','changed','top1']:
   err.append(abs(r[key]-b[key]))
 for r in pd.read_csv(T/'paired.csv').query('model=="Repair" and metric=="f1" and reference in ["S","W","old","guard"]').to_dict('records'):
  b=a['paired'][r['condition']]['Repair-'+r['reference']]['f1']
  ci.extend([abs(r[k]-b[k]) for k in ['difference','lower','upper','win','loss','ties']])
 assert a['passed'] and np.max(err)<1e-10 and np.max(ci)<1e-10
 assert load(T/'voi_check.json')['passed']
 for k in ['stress','external']:assert load(T/(k+'_verified.json'))['max_abs_error']<1.e-10
 summary=pd.read_csv(T/'targets.csv')
 assert len(summary)==29
 return dict(core_values=len(err),max_error=max(err),paired_values=len(ci),max_paired_error=max(ci),target_passes=int(sum(summary.status=='PASS')),target_total=len(summary))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    archives.verify()
    print('Core', crosscheck(recheck_core.main()), flush=True)
    for tag in ('stress','external'):
        result=validation_verify.verify(tag)
        assert result['max_abs_error']<1.e-10
        print(tag, result, flush=True)
    g3replay.run()
    assert voi_verify.verify()['passed']
    print('PASS. See review.py for the separate target and lock checks.')

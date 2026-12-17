"""Assemble the result-table locators, preserving native precision."""
from delta_inputs import D as O,load,write,np,sys
T=O/'tables'
import csv,shutil,subprocess
def compile_goals():
 keys=[r['key'] for r in load(O/'protocol/criteria.json')['rules']]
 rows={}
 for part in ['core','g24','g3','voi']:
  with (T/(part+'_endpoints.csv')).open(encoding='utf-8-sig') as h:
   for r in csv.DictReader(h):
    k=r['metric']
    assert k not in rows and np.isfinite(float(r['value'])),k
    rows[k]=r
 assert set(keys)==set(rows),(set(keys)-set(rows),set(rows)-set(keys))
 with (T/'endpoints.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,'metric value source row_key column denominator track comparator'.split(),extrasaction='ignore')
  w.writeheader()
  for k in keys:w.writerow(rows[k])
 shutil.copyfile(O/'scores/metrics.template.json',O/'scores/metrics.json')
 rc=subprocess.run([sys.executable,'-B',str(O/'protocol/check_goal.py'),'--run',str(O)]).returncode
 if rc not in [0,1]:raise RuntimeError('Incomplete metric extraction')
 print('Original check_goal.py exit code',rc)
 write(O/'evidence/checker.json',dict(exit_code=rc,rules=len(keys)))
if __name__=='__main__':compile_goals()


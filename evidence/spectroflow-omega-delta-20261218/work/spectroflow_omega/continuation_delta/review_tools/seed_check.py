"""Optional CPU forward pass from the locked Δ scores and weights. Never changes saved scores."""
from pathlib import Path
import sys,importlib.util,os
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
orig=R/'seed_evidence'
def main():
 if not __debug__:raise RuntimeError('Assertions must be enabled.')
 spec=importlib.util.spec_from_file_location('seed_replay',orig/'replay.py')
 mod=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 import pandas as pd
 out=R/'receipts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')/'seeds'
 out.mkdir(parents=True,exist_ok=False)
 mod.R=out
 mod.main()
 for filename in ('agreement.csv','retention.csv','scores.csv','species.csv'):
  a,b=[pd.read_csv(p/filename,float_precision='round_trip') for p in (orig,out)]
  pd.testing.assert_frame_equal(a,b,atol=1e-12,rtol=0,check_exact=False)
 print('Verified four seed tables in',out)
if __name__=='__main__':main()

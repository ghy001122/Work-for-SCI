"""The original UQ estimands. Use a training-only fixed policy on the split track."""
from delta_inputs import *
import omega_g3_uq as uq
uq.O=D;uq.P=P;uq.A=D/'scores';uq.T=D/'tables';uq.L=L/'g3_uq'
if __name__=='__main__':
 if sys.argv[1]=='calibrate':
  assert not (L/'SEALED.json').exists()
  uq.calibrate()
 elif sys.argv[1]=='score':
  uq.score_uq()
 else:uq.test()

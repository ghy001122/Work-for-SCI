"""Attach the geometric search budget to the training-only diagnostic rows."""
from pathlib import Path
import pandas as pd

def budgets(frame):
    cap={'zero':0,'linear':24,'log':24,'historical27':8}
    levels={'zero':1,'linear':7,'log':7,'historical27':27}
    rule={'zero':'fixed coordinates','linear':'matched seven signed steps before monotonicity shrink',
          'log':'seven signed steps, delta=0.025*k/3 before saturation and monotonicity shrink',
          'historical27':'three interior knots independently chosen from -8,0,+8 cm-1'}
    frame['shift_budget_cm']=frame['shape'].map(cap)
    frame['nominal_shape_states']=frame['shape'].map(levels)
    frame['coordinate_rule']=frame['shape'].map(rule)
    if frame.shift_budget_cm.isna().any():raise ValueError('Unregistered family')
    return frame

if __name__=='__main__':
    tab=Path(__file__).resolve().parents[1]/'tables'
    for file in [tab/'step1_diagnostic.csv',*sorted(tab.glob('diagnostic_seed2026_fold*.csv'))]:
        frame=pd.read_csv(file,float_precision='round_trip')
        budgets(frame).to_csv(file,index=False)

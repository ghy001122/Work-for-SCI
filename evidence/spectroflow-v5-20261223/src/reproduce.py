"""Post-lock independent calculation, V5. Never use to select a recipe on outer data."""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
import ledger_rules as lr
from ledger_rules import require,CONDITIONS,_ints,_bool,_peaks,_read,_equal,KEY

def tokens(v):
    return [] if pd.isna(v) or str(v)=='' else [int(float(x)) for x in str(v).split('|')]

def _recover(path,core,out):
    # The only intervention is zeroing shifts before rebuilding the SAME chosen path.
    r=_read(path,'g3_reference_views',KEY+['fold','species','nu','historical','V5_hit','NoShift_hit'])
    r['historical']=_bool(r.historical,'historical')
    r['nu']=_ints(r.nu,'nu')
    require(len(r)==3176 and not r.duplicated(KEY+['nu']).any() and set(r.condition)==set(CONDITIONS[1:]),'G3 panel')
    group=r.groupby(['specimen_id','nu'])
    require(group.size().eq(4).all() and group.historical.nunique().eq(1).all() and group.historical.first().sum()==537,'G3 identities')
    require(set(group.historical.first()[lambda s:s].index)==history(),'historical 537 identity mismatch')
    z=core.loc[core.condition!='clean']
    before=z[z.method=='NoShift'].set_index(KEY).sort_index()
    after=z[z.method=='V5'].set_index(KEY).sort_index()
    move=_read(path,'g3_shift_views',KEY+['fold','species','path','fixed_path','moved','tp','fp','fixed_tp','fixed_fp'])
    _equal(after.reset_index(),move,['fold','species','tp','fp'],KEY)
    _equal(before.reset_index(),move.rename(columns={'tp':'new_tp','fp':'new_fp','fixed_tp':'tp','fixed_fp':'fp'}),['tp','fp'],KEY)
    move=move.set_index(KEY).sort_index()
    require(np.array_equal(_ints(move.path,'path',4),_ints(move.fixed_path,'fixed_path',4)),'path changed')
    moved=_bool(move.moved,'moved')
    require(not (moved & move.path.isin([0,3])).any(),'unmovable path')
    def paired(row):
        a,b=map(tokens,[row.matched_reference_cm,row.matched_prediction_cm])
        require(len(a)==len(b)==len(set(a))==len(set(b))==row.tp,'pairing length')
        require(all(180<=k<=1428 and k%2==0 and abs(j-k)<=8 for j,k in zip(a,b)),'paired coordinates')
        return dict(zip(a,b))
    D={}
    for arm,df in [('NoShift',before),('V5',after)]:
        m={k:paired(v) for k,v in df.iterrows()}; D[arm]=m
        bits=_bool(r[arm+'_hit'],arm)
        expect=[]
        for row in r.itertuples():
            key=row.specimen_id,row.condition
            v=df.loc[key]
            require(v.species==row.species and v.fold==row.fold and row.nu in _peaks(v.reference_cm),'reference mapping')
            expect.append(row.nu in m[key])
        require(np.array_equal(bits,expect) and sum(expect)==df.tp.sum(),'hit mismatch')
    eps=[]
    for k,m in D['V5'].items():
        b=D['NoShift'][k]
        if not moved[k]:require(b==m and before.loc[k].fp==after.loc[k].fp,'no-shift discrepancy')
        eps.extend(abs(m[j]-j)-abs(b[j]-j) for j in m.keys()&b.keys())
    u=lambda arm:{(s,j) for (s,c),v in D[arm].items() for j in v}
    a,b=u('V5'),u('NoShift')
    out.update(shift_mae_diff=float(np.mean(eps)) if eps else None,shift_common=len(eps),
               shift_net_tp=int(after.tp.sum()-before.tp.sum()),shift_release_unique=len(a-b),
               unique_U=len(a),hard537=len(a&history()),repeat_R=int(after.tp.sum()-len(a)))

def history():
    t=pd.read_csv(Path(__file__).with_name('history537.csv'))
    return set(zip(t.specimen_id,t.nu))

def recompute(path,stage='B'):
    path=Path(path);out={}
    core,lock=lr._core(path,'V5',out)
    lr._stress(path,'V5',lock,out)
    _recover(path,core,out)
    if stage in ('A','B'):lr._external(path,'V5',out)
    if stage=='B':lr._voi(path,'V5',core,out)
    z=lr._cells(core,['method','condition','species']).groupby(['method','condition'])[['f1','mfp']].mean()
    for arm in ['V5','L','S']:
        out[arm+'_minus_snr10']=z.loc[arm].loc[['mask10','mask25','snr20'],'f1'].mean()
    out['clean_mfp_diff_L']=out['clean_mfp']-z.loc[('L','clean'),'mfp']
    out['deg_mfp_diff_L']=out['deg_mfp']-z.loc['L'].loc[list(CONDITIONS[1:]),'mfp'].mean()
    out['deg_fp_diff_L']=out['deg_fp']-core[(core.method=='L')&(core.condition!='clean')].fp.sum()
    out['deg_without_snr10_vs_L']=out['V5_minus_snr10']-out['L_minus_snr10']
    return {k:v.item() if isinstance(v,np.generic) else v for k,v in out.items()}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['internal','A','B'],default='B');a=p.parse_args()
    d=recompute(a.out/'scores',a.stage);s=json.dumps(d,indent=2,allow_nan=False)
    o=a.out/'replay';o.mkdir(exist_ok=True,parents=True)
    (o/'independent.json').write_text(s+'\n',encoding='utf-8');print(s)

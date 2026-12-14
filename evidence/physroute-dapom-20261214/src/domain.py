"""LP vs B action-domain evidence. Only prediction-side files are opened.

The seven-slot menu probes are run on every fold even when the deployed policy
falls back to A3. Availability is not use. Full-axis silence is not target-mask
silence. A shift in these data is descriptive, not an isolated effect of B.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COND = ('clean','mask10','mask25','snr20','snr10')
ZERO = np.array([0,1,1,1,4,4,4])
FLAGS = ('available','changed','beyond_own','beyond_any','shifted','changed_exact')


def _save(root,name,x):
    target=root/'tables'/(name+'.csv')
    tmp=target.with_suffix('.tmp'+str(os.getpid()))
    x.to_csv(tmp,index=False)
    os.replace(tmp,target)


def _roles(root):
    for f in range(4):
        for role in ('train','val','refit','formal'):
            for p in ((0,1) if role=='formal' else (0,)):
                stem=f'{role}{f}' + (f'_{p}_-1' if role=='formal' else '')
                yield f,role,p,stem


def _source(root):
    from actions import peaks
    cache=root/'cache'
    rows=[]
    for f,role,p,stem in _roles(root):
        path=cache/(stem+'_actions.npz')
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as a:
            if role=='formal':
                i,c=a['_i'],a['_c']
            else:
                with np.load(cache/(stem+'.npz'),allow_pickle=False) as z:
                    i,c=z['i'],z['c']
            assert len(i)==len(set(zip(i,c)))==len(np.unique(i))*5
            pre=a['relative'][:,1:].sum(1)
            eligible=a['G_legal'][:,[1,4]].sum(1)
            hit_cache=[{} for _ in i]
            for b in 'GH':
                bank={k:a[b+'_'+k] for k in ('legal','type','changed','own','any','shifted','changed_exact','y')}
                for typ in ([1] if b=='G' else [1,2]):
                    avail=bank['legal'] & (bank['type']==typ)
                    flags={'available':avail,'changed':bank['changed'],'beyond_own':~bank['own'],
                           'beyond_any':~bank['any'],'shifted':bank['shifted'],'changed_exact':bank['changed_exact']}
                    for n,idx in enumerate(i):
                        record=dict(point='fp130' if p==0 else 'fp100',fold=f,role=role,
                                    background='B' if role=='formal' else 'LP', i=idx,
                                    condition=COND[c[n]],menu=b+'7',branch='scalar' if typ==1 else 'relative',
                                    eligible_experts=eligible[n],relative_pre_experts=pre[n] if b=='H' else 0)
                        for label,flag in flags.items():
                            record[label]=int((flag[n]&avail[n]).sum())
                        silence=[0,0]
                        rms=shape=0.
                        for slot in np.flatnonzero(avail[n]):
                            y=bank['y'][n,slot].astype(float)
                            x=bank['y'][n,ZERO[slot]].astype(float)
                            for k,v in enumerate((x,y)):
                                key=v.tobytes()
                                if key not in hit_cache[n]:
                                    hit_cache[n][key]=int(len(peaks(v))==0)
                                silence[k]+=hit_cache[n][key]
                            scale=(x@y)/(x@x) if x@x>0 else 0.
                            rms+=np.sqrt(np.mean((y-x)**2))
                            shape+=np.sqrt(np.mean((y-scale*x)**2))
                        record.update(zero_silent=silence[0],action_silent=silence[1],
                                      sum_rms=rms,sum_beyond_scale_rms=shape)
                        rows.append(record)
    return pd.DataFrame(rows)


def _summary(x):
    keys=['point','fold','role','background','menu','branch','condition']
    combined=[]
    for tag in ('by_condition','degraded','all'):
        z=x if tag=='by_condition' else x[x.condition!='clean'].assign(condition=tag) if tag=='degraded' else x.assign(condition=tag)
        combined.append(z)
    df=pd.concat(combined,ignore_index=True)
    terms=['eligible_experts','relative_pre_experts','zero_silent','action_silent',
           'sum_rms','sum_beyond_scale_rms']
    by=df.groupby(keys)
    result=by[terms].sum()
    result['views']=by.i.size()
    result['specimen_roles']=by.i.nunique()
    for flag in FLAGS:
        subset=df.loc[df[flag]>0].groupby(keys)
        result[flag+'_actions']=by[flag].sum()
        result[flag+'_views']=subset.i.size().reindex(result.index,fill_value=0)
        result[flag+'_specimen_roles']=subset.i.nunique().reindex(result.index,fill_value=0)
    result=result.reset_index()
    totals=result.groupby([k for k in keys if k!='fold'],as_index=False).sum(numeric_only=True)
    result=pd.concat([result,totals.assign(fold=-1)],ignore_index=True)
    n=result.available_actions.replace(0,np.nan)
    for flag in FLAGS:
        result[flag+'_action_rate']=result[flag+'_actions']/n
        result[flag+'_view_rate']=result[flag+'_views']/result.views
    result['response_rms']=result.sum_rms/n
    result['beyond_scale_rms']=result.sum_beyond_scale_rms/n
    result['action_silence_rate']=result.action_silent/n
    result['zero_silence_rate']=result.zero_silent/n
    assert (result.beyond_any_actions<=result.beyond_own_actions).all()
    return result


def run(root=ROOT):
    root=Path(root)
    source=root/'tables/action_domain_views.csv'
    if source.exists():
        x=pd.read_csv(source,float_precision='round_trip')
    else:
        x=_source(root)
        if not len(x):
            return None
        _save(root,'action_domain_views',x)
    y=_summary(x)
    _save(root,'SI_action_domain',y)
    z=y[(y.role=='formal')&(y.fold==-1)]
    if len(z):
        _save(root,'SI_formal_expressivity',z)
    return z


if __name__=='__main__':
    run()

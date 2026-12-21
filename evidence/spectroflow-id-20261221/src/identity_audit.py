"""Post-lock descriptive peak-identity comparisons. Never import into model selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from reproduce import _ints, _bool, _peaks, require, CONDITIONS

VIEWS=CONDITIONS[1:]
ARMS=('S','IDPlus','B','B_G','Simple','NoShift','W','R2')
KEY=['fold','species','specimen_id']
RID=KEY+['nu']

def audit(core,ref,*,official=True):
    """The CLI always uses the fixed cohort. Small artificial tests exercise the same counts."""
    require(core.method.notna().all() and core.condition.isin(CONDITIONS).all(),'bad arm or condition')
    d=core.loc[core.condition.isin(VIEWS)].copy()
    g=ref.copy()
    for z in (d,g):
        z['fold']=_ints(z.fold,'fold',3)
        require(z[KEY].notna().all().all(),'missing keys')
    d['tp']=_ints(d.tp,'tp'); d['n_ref']=_ints(d.n_ref,'n_ref')
    g['nu']=_ints(g.nu,'nu')
    g['historical']=_bool(g.historical,'historical')
    require(g.condition.isin(VIEWS).all() and not g.duplicated(RID+['condition']).any(),'bad g3 rows')
    require(g.nu.between(180,1428).all() and (g.nu%2==0).all(),'bad reference axis')
    rg=g.groupby(RID)
    require(rg.size().eq(4).all() and rg.historical.nunique().eq(1).all(),'inconsistent identity or historical flag')
    refs=rg.historical.first().sort_index()
    keys=refs.index.tolist()
    lookup={k:i for i,k in enumerate(keys)}
    by_sid=refs.reset_index().groupby(KEY).nu.apply(set).to_dict()
    specimens=d[KEY].drop_duplicates()
    require(not specimens.specimen_id.duplicated().any() and
            specimens.groupby('species').fold.nunique().eq(1).all(),'inconsistent specimen or species')
    expected=set(map(tuple,specimens.values))
    require(set(by_sid)<=expected,'g3 specimen absent from core')
    species=sorted(set(zip(specimens.fold,specimens.species)))
    if official:
        require(len(refs)==794 and refs.sum()==537 and len(species)==88 and
            specimens.groupby('fold').size().eq(40).all() and
            specimens.groupby('fold').species.nunique().eq(22).all(),'wrong cohort')
    require(set(ARMS)<=set(d.method),'missing reference methods')
    arms=list(ARMS)+sorted(set(d.method)-set(ARMS))
    mask={}
    for a in arms:
        rows=d[d.method==a]
        require(len(rows)==4*len(expected) and not rows.duplicated(KEY+['condition']).any(),'incomplete panel '+a)
        m=np.zeros((len(keys),4),bool)
        for row in rows.itertuples(index=False):
            sid=(row.fold,row.species,row.specimen_id)
            refset=by_sid.get(sid,set())
            hits=_peaks(row.matched_reference_cm)
            require(row.n_ref==len(refset) and len(hits)==row.tp and hits<=refset,'TP/reference disagreement '+a)
            if hasattr(row,'reference_cm'):
                require(_peaks(row.reference_cm)==refset,'reference drift '+a)
            col=VIEWS.index(row.condition)
            for nu in hits:m[lookup[sid+(nu,)],col]=True
        if a+'_hit' in g:
            z=g[RID+['condition']].assign(hit=_bool(g[a+'_hit'],a+'_hit'))
            require(np.array_equal(z.pivot(index=RID,columns='condition',values='hit').loc[refs.index,list(VIEWS)].to_numpy(),m),
                    'g3/core identity disagreement '+a)
        mask[a]=m
    ix={k:i for i,k in enumerate(species)}
    owner=np.array([ix[k[:2]] for k in keys],int)
    rng=np.random.default_rng(2026)
    w=np.zeros((10000,len(species)),dtype=np.int32)
    for fold in sorted(set(k[0] for k in species)):
        positions=np.array([j for j,k in enumerate(species) if k[0]==fold])
        draws=rng.choice(positions,(10000,len(positions)),replace=True)
        np.add.at(w,(np.arange(10000)[:,None],draws),1)
    hist=refs.to_numpy(bool)
    counts=[];pairs=[];freq=[];conditions=[];by_species=[]
    for name,sub in [('all',np.ones(len(keys),bool)),('historical',hist),('other',~hist)]:
        for a in arms:
            n=mask[a].sum(1)
            T=int(n[sub].sum()); U=int((n[sub]>0).sum()); R=int(np.maximum(n[sub]-1,0).sum())
            require(T==U+R,'identity sum')
            counts.append(dict(scope=name,method=a,references=int(sub.sum()),T=T,U=U,R=R))
            if a=='IDPlus':continue
            m=mask['IDPlus'].sum(1)
            changes=dict(events=m-n,distinct=(m>0).astype(int)-(n>0),repeat=np.maximum(m-1,0)-np.maximum(n-1,0),
                gained=(m>0)&(n==0),lost=(m==0)&(n>0),lost_single=(m==0)&(n==1),
                shared=(m>0)&(n>0),comparator_only_outside_S=(m==0)&(n>0)&~mask['S'].any(1))
            vals=np.stack([np.bincount(owner[sub],weights=v[sub],minlength=len(species)) for v in changes.values()],axis=1).astype(int)
            require(np.array_equal(vals[:,0],vals[:,1]+vals[:,2]) and np.array_equal(vals[:,1],vals[:,3]-vals[:,4]),'net accounting')
            row=dict(scope=name,model='IDPlus',comparator=a)
            for j,(f,s) in enumerate(species):
                by_species.append(dict(**row,fold=f,species=s,**dict(zip(changes,vals[j]))))
            ci=np.quantile(w@vals,[.025,.975],axis=0)
            for j,k in enumerate(changes):
                row[k]=int(vals[:,j].sum());row[k+'_lo'],row[k+'_hi']=ci[:,j]
            pairs.append(row)
        s=mask['S'][sub];p=mask['IDPlus'][sub]
        cross=np.zeros((5,5),int)
        np.add.at(cross,(s.sum(1),p.sum(1)),1)
        for (x,y),num in np.ndenumerate(cross):
            freq.append(dict(scope=name,S=x,IDPlus=y,identities=num))
        for c,k in enumerate(VIEWS):
            gain=p[:,c]&~s[:,c]; loss=s[:,c]&~p[:,c]
            items=dict(gain=gain,gain_in_other_S=gain&s.any(1),gain_outside_S=gain&~s.any(1),
                loss=loss,loss_in_other_IDPlus=loss&p.any(1),loss_outside_IDPlus=loss&~p.any(1))
            v=np.stack([np.bincount(owner[sub],weights=a,minlength=len(species)) for a in items.values()],axis=1).astype(int)
            ci=np.quantile(w@v,[.025,.975],axis=0)
            details=dict(scope=name,condition=k)
            for j,z in enumerate(items):
                details[z]=int(v[:,j].sum());details[z+'_lo'],details[z+'_hi']=ci[:,j]
            conditions.append(details)
    return {k:pd.DataFrame(v) for k,v in dict(counts=counts,paired=pairs,frequency=freq,
           condition_overlap=conditions,by_species=by_species).items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    root=p.parse_args().out
    def read(k):
        return pd.read_csv(root/'scores'/(k+'.csv'),dtype={'species':str,'specimen_id':str},float_precision='round_trip')
    tables=audit(read('core_views'),read('g3_reference_views'))
    target=root/'tables';target.mkdir(exist_ok=True,parents=True)
    for key,t in tables.items():t.to_csv(target/('identity_'+key+'.csv'),index=False,encoding='utf-8-sig')
    print(tables['counts'].to_string(index=False))

if __name__=='__main__':main()

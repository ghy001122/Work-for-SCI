"""Fold-independent CRD admission and visible-domain information matrices."""
from dataclasses import replace
import csv
import importlib
import json
import pickle
import re
import sys
from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from specbridgex import b_crd


def chemistry(formula):
    elements=set(re.findall('[A-Z][a-z]?',str(formula)))
    if 'O' in elements:
        # Broad oxyanion families: group substitutions within the network former.
        for atom,family in [('Si','silicate'),('P','phosphate'),('B','borate'),('C','carbon_oxide'),
                            ('S','sulfur_oxide'),('As','arsenate'),('Te','tellurium_oxide'),
                            ('Se','selenium_oxide'),('Ge','germanate'),('Sb','antimony_oxide')]:
            if atom in elements:
                return family
        return 'other_oxides'
    for atoms,family in [({'S','Se','Te'},'chalcogenide'),({'F','Cl','Br','I'},'halide'),
                         ({'N'},'nitride'),({'P','As','Sb'},'pnictide'),({'Si','Ge'},'silicide_germanide')]:
        if elements & atoms:
            return family
    return 'other_nonoxide'


def fingerprint(record,values):
    def coordinates(value):
        while isinstance(value,dict) and 'array' in value:
            value=value['array']
        return values(value).astype(float)
    xyz=coordinates(record['positions'])
    cell=coordinates(record['cell'])
    if xyz.ndim!=2 or xyz.shape[1]!=3 or cell.shape!=(3,3) or abs(np.linalg.det(cell))<1e-8:
        raise ValueError('invalid periodic coordinates')
    frac=xyz @ np.linalg.inv(cell)
    xyz=(frac-np.floor(frac))@cell
    offsets=np.array(list(product(range(-1,2),repeat=3)))@cell
    distances=cdist(xyz,(xyz[None]+offsets[:,None]).reshape(-1,3))
    distances[distances<1e-6]=np.inf
    shells=np.sort(distances,axis=1)[:,:8]
    shells/=np.median(shells[:,0])
    return np.quantile(shells,[.1,.5,.9],axis=0).ravel()


def scaled_information(case):
    vis=b_crd.HISTORICAL
    ends=np.asarray(case.endpoints[:,:,vis],dtype=float)
    n=ends.shape[-1]
    nd=len(ends)
    z0=case.endpoint_nuisance[vis].reshape(n,nd,15)*np.sqrt(2*nd)
    zs=[]
    v=[]
    covariance=np.zeros((n,n))
    offset_error=gain_error=0.
    switches=0
    rng=np.random.default_rng(374+int(case.source_record))
    flags=[]
    for d,(lo,hi) in enumerate(ends):
        normalized=[]
        transformed=[]
        switched=np.argmin(lo)!=np.argmin(hi) or np.argmax(lo)!=np.argmax(hi)
        switches+=int(switched)
        direction_cov=np.zeros_like(covariance)
        for j,x in enumerate((lo,hi)):
            i0,i1=int(x.argmin()),int(x.argmax())
            span=float(x[i1]-x[i0])
            if span<1e-10:
                flags.append('flat_endpoint')
                normalized.append(np.zeros(n))
                transformed.append(np.zeros((n,5)))
                continue
            y=(x-x[i0])/span
            normalized.append(y)
            # Exact min-max Jacobian away from an extremum switch.
            jac=np.eye(n)
            jac[:,i0]+=y-1
            jac[:,i1]-=y
            jac/=span
            offset_error=max(offset_error,float(abs(jac.sum(1)).max()))
            gain_error=max(gain_error,float(abs(jac@x).max()))
            nuisance=z0[:,d,5:10]*-2 if j==0 else z0[:,d,10:]*2
            transformed.append(jac@nuisance)
            # Direct endpoint simulations resolve the nonsmooth min/max when the
            # endpoint pair switches extrema. The diagonal shrinkage target is
            # the analytic propagated covariance (preserves its null directions).
            analytic=(jac@jac.T)*b_crd.NOISE**2
            if switched:
                draws=x+rng.normal(0,b_crd.NOISE,size=(256,n))
                draws=(draws-draws.min(1,keepdims=True))/np.maximum(np.ptp(draws,axis=1,keepdims=True),1e-12)
                analytic=.5*analytic+.5*np.cov(draws,rowvar=False)
            direction_cov+=analytic/4
        covariance+=direction_cov/nd
        minus,plus=transformed
        zs.extend(((plus-minus)/2,-minus/2,plus/2))
        v.append((normalized[1]-normalized[0])/2)
    values,vectors=eigh(covariance)
    limit=max(float(values.max())*1e-9,1e-16)
    keep=values>limit
    white=vectors[:,keep].T/np.sqrt(values[keep])[:,None]
    features=white@np.asarray(v).T
    nuis=white@np.column_stack(zs)/np.sqrt(2*nd)
    raw=features.T@features
    def marginalized(nuisance):
        cross=nuisance.T@features
        result=raw-cross.T@np.linalg.solve(np.eye(nuisance.shape[1])+nuisance.T@nuisance,cross)
        return (result+result.T)/2
    schur=marginalized(nuis)
    zero_error=float(np.max(abs(raw-marginalized(np.zeros_like(nuis)))))
    min_eig=float(np.linalg.eigvalsh(schur).min())
    if offset_error>1e-7 or gain_error>1e-7 or zero_error>1e-8 or min_eig < -1e-6*max(1,np.max(abs(raw))):
        raise ValueError(f'Normalization/PSD invariants failed for {case.identity}')
    diagnostics=dict(offset_error=offset_error,gain_error=gain_error,schur_min_eigenvalue=min_eig,
                     zero_nuisance_raw_schur_delta=zero_error,noise_rank=int(sum(keep)),truncation=limit,
                     extremum_switches=switches,flat_endpoints=len(flags),covariance='mean endpoint covariance of central half difference',
                     extremum_switch_noise_draws=256,switched_covariance_analytic_weight=.5)
    return raw,schur,diagnostics


def theory(a):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _theory(a)


def theory_check(a):
    from threadpoolctl import threadpool_limits
    source=a.dest.parent/'theory/teacher_cases.pkl'
    with source.open('rb') as f:
        fit,hold,matrices=pickle.load(f)
    audit=[]
    with threadpool_limits(limits=1):
        for c in fit+hold:
            raw,schur,d=scaled_information(c)
            diff=max(float(np.max(abs(raw-matrices[c.identity]['raw']))),
                     float(np.max(abs(schur-matrices[c.identity]['schur']))))
            if not np.allclose(raw,matrices[c.identity]['raw'],atol=1e-6,rtol=1e-6) or not np.allclose(
                    schur,matrices[c.identity]['schur'],atol=1e-6,rtol=1e-6):
                raise ValueError('Reconstructed teacher information disagrees: '+c.identity)
            audit.append(dict(material=c.identity,raw_schur_zero=d['zero_nuisance_raw_schur_delta'],
                              information_replay_error=diff,method='same nuisance marginalization function called with zero Z'))
    pd.DataFrame(audit).to_csv(a.dest/'normalization_regression.csv',index=False)
    return dict(materials=len(audit),max_zero_effect=max(v['raw_schur_zero'] for v in audit),
                max_replay_difference=max(v['information_replay_error'] for v in audit))


def _theory(a):
    old_train,old_test,proof=b_crd.build_crd_cases(a.bundle,a.seed)
    cases=old_train+old_test
    historical=a.bundle/'dec07_physics_check'
    sys.path.insert(0,str(historical))
    try:
        scan=importlib.import_module('crd_prefix_scan')
    finally:
        sys.path.remove(str(historical))
    with b_crd.prefix_path(a.bundle).open('rb') as f:
        records={str(k):r for k,r in scan.records(f.read(b_crd.PREFIX_BYTES))}
    identity=pd.read_csv(a.bundle/'physics_identity.csv').fillna('')
    cohort=pd.read_csv(a.bundle/'dec07audit/runs/v32_independent_preflight/metadata_disposition.csv')
    protected=identity[identity.specimen_id.isin(cohort.specimen_id)]
    protected_groups=set(protected.formula.map(chemistry))
    rows={r['material']:dict(r) for r in proof['roster']}
    signatures={}
    for case in cases:
        row=rows[case.identity]
        row['chemical_family']=chemistry(case.formula)
        try:
            signatures[case.identity]=fingerprint(records[case.source_record],scan.values)
        except (KeyError,TypeError,ValueError,np.linalg.LinAlgError) as e:
            row['status']='missing_periodic_structure'
            row['structure_error']=str(e)
        if row['chemical_family'] in protected_groups and not protected[protected.formula.map(chemistry)==row['chemical_family']].structure_id.astype(bool).all():
            row['status']='unresolved_directional_contact_same_broad_family'
    valid=[c for c in cases if rows[c.identity]['status']=='accepted']
    links={c.identity:{c.identity} for c in valid}
    for i,c in enumerate(valid):
        for k in valid[:i]:
            dist=float(np.max(abs(signatures[c.identity]-signatures[k.identity])))
            if rows[c.identity]['chemical_family']==rows[k.identity]['chemical_family'] or dist<=.08:
                component=links[c.identity]|links[k.identity]
                for key in component:
                    links[key]=component
    groups=sorted({min(comp) for comp in links.values()})
    rng=np.random.default_rng(a.seed)
    held=set(rng.permutation(groups)[:max(1,round(.2*len(groups)))]) if len(groups)>=2 else set()
    train=[]; test=[]; matrices={}; norm=[]
    for c in valid:
        group=min(links[c.identity])
        row=rows[c.identity]
        row['group']=group
        row['partition']='hold' if group in held else 'fit'
        raw,schur,diagnostics=scaled_information(c)
        matrices[c.identity]=dict(raw=raw,schur=schur)
        norm.append(dict(material=c.identity,**diagnostics))
        (test if group in held else train).append(replace(c,family=group))
    pd.DataFrame(rows.values()).to_csv(a.dest/'crd_groups.csv',index=False)
    pd.DataFrame(norm).to_csv(a.dest/'normalization.csv',index=False)
    with (a.dest/'teacher_cases.pkl.pending').open('wb') as f:
        pickle.dump((train,test,matrices),f,protocol=4)
    (a.dest/'teacher_cases.pkl.pending').replace(a.dest/'teacher_cases.pkl')
    return dict(historical_cases=43,historical_deficient=26,accepted=len(valid),fit=len(train),hold=len(test),
                families_joined_structure_groups=len(groups),empirical_with_structure_id=int(identity.structure_id.astype(bool).sum()),
                protected_chemistry=sorted(protected_groups),structure_rule='8 nearest normalized periodic distances, 10/50/90th site percentiles, L-infinity <= .08; same broad family linked',
                scope='metadata grouped frequency-only teacher; protected unresolved matching broad families excluded; no universal empirical structural independence claim')

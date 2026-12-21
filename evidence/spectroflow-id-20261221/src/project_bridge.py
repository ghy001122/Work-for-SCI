"""Read-only adapter for the local project layout at abdaf14. No score imports."""
from pathlib import Path
from dataclasses import dataclass
import re,zipfile
import numpy as np
from wide_pool import build_pool

EXPERTS=('Q1','Q2','R','P','R2','G7','D','R1')
def load_fields(path,fields):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in fields.split()}

def read_rows(source,key,ix,n,width):
    """Match historical common.rows: decode requested rows only.

    The first axis is the specimen axis, including on column-major files.
    NPZ decompression can advance over intervening bytes but never converts
    an unapproved row into a numerical tensor, even in the export process.
    """
    ix=np.asarray(ix)
    if ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any(ix<0) or np.any(ix>=n):
        raise ValueError('bad scoped row index')
    with zipfile.ZipFile(source) as z, z.open(key+'.npy') as f:
        v=np.lib.format.read_magic(f)
        if v==(1,0):read_header=np.lib.format.read_array_header_1_0
        elif v==(2,0):read_header=np.lib.format.read_array_header_2_0
        else:raise ValueError('unsupported matrix header')
        shape,fortran,dt=read_header(f)
        if shape!=(n,width) or dt.kind not in 'fbiu':
            raise ValueError('expected numeric specimen matrix: '+key)
        start=f.tell()
        size=width*dt.itemsize
        out=np.empty((len(ix),width),dtype=dt)
        order=np.argsort(ix)
        if not fortran:
            for j in order:
                f.seek(start+int(ix[j])*size)
                out[j]=np.frombuffer(f.read(size),dt,count=width)
        elif len(order):
            # Fortran-strided storage is unusual in this project. Read
            # contiguous authorized row runs in each column independently.
            groups=np.split(order,np.flatnonzero(np.diff(ix[order])!=1)+1)
            for col in range(width):
                for group in groups:
                    f.seek(start+(col*n+int(ix[group[0]]))*dt.itemsize)
                    out[group,col]=np.frombuffer(f.read(len(group)*dt.itemsize),dt)
        return out

def paths(project,role):
    if not re.fullmatch(r't[0123]{1,4}_(q[0-4]|half[01])(_(strict|oof|stress))?(_jtrain|_j[012])?',role):
        raise ValueError('unexpected role')
    t,k,*tail=role.split('_')
    t=t[1:]
    half=k.startswith('half')
    q=k[-1]
    suffix=tail[0] if tail and tail[0] in ('oof','strict','stress') else ''
    if t!=''.join(sorted(set(t))) or (half and (len(t)!=1 or suffix)):
        raise ValueError('bad role code')
    if not half:
        if q in t or (len(t)==4)!=(q=='4') or (q=='4' and tail):
            raise ValueError('query overlap or deployment role')
        if (len(t)==3 and not suffix) or (len(t)!=3 and suffix and not (len(t)==2 and suffix=='strict')):
            raise ValueError('unscoped fit or wrong role suffix')
    w=Path(project)/'work'
    if any(b in role for b in ('_strict','_stress','_j')):
        q=w/'spectroflow_omega'/'cache'/'upstream'/role
        return {k:q/(k+'.npz') for k in ('shared','a0','upstream')}
    s=w/'spectroflow_final'
    return dict(shared=s/'inputs'/role/'shared.npz',a0=s/'inputs'/role/'a0.npz',upstream=s/'upstream'/(role+'.npz'))

@dataclass
class Prepared:
    parent:np.ndarray
    experts:dict
    pool:object
    cap:float
    donor_ids:np.ndarray
    baseline_w:object=None
    companion:object=None
    condition:object=None

def _fit_ir(project,role,fit,meta_ids,n):
    """Read visible donor IR only after this role's exact fit was verified.

    Primary IR shares its specimen axis with the validated split metadata.
    If the local inputs cache has neither IR key, a trusted legacy exporter
    may supply a read-only, identity-checked slice for this exact role.
    Missing both sources preserves compatibility with IR-free legacy tests.
    """
    source=Path(project)/'runs/RPA-Former-Final/cache/inputs2026.npz'
    with np.load(source,allow_pickle=False) as z:
        if 'ir' in z.files or 'im' in z.files:
            if 'ir' not in z.files or 'im' not in z.files:raise ValueError('partial IR cache')
            return tuple(read_rows(source,key,fit,n,1814) for key in ('ir','im'))
    p=Path(project)/'work/spectroflow_id/slices'/('ir_'+role+'.npz')
    if not p.exists():return None
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!={'fit','ids','ir','im'} or meta_ids is None:
            raise ValueError('scoped IR needs fit, ids, ir, im and trusted metadata')
        if (z['fit'].dtype.kind not in 'iu' or not np.array_equal(z['fit'],fit)
                or not np.array_equal(z['ids'],meta_ids[fit])):
            raise ValueError('scoped IR fit order or specimen identity mismatch')
        return z['ir'],z['im']

class RoleReader:
    """Provide getbank(fit) from the existing project or a compatible training-only loader.

    permitted_roles comes from a precommitted role manifest for this phase.
    This reader checks IDs and species scopes, never reads a query reference.
    """
    def __init__(self,project,role,permitted_roles,getbank):
        if role not in set(permitted_roles):raise ValueError('role is not unlocked')
        p=paths(project,role)
        meta=load_fields(Path(project)/'runs/RPA-Former-Final/cache/inputs2026.npz','fold species half')
        sp=meta['species']
        with np.load(Path(project)/'runs/RPA-Former-Final/cache/inputs2026.npz',allow_pickle=False) as z:
            self.meta_ids=z['ids'] if 'ids' in z else None
            self.meta_query=z['gallery_query'] if 'gallery_query' in z else None
        if (sp.ndim!=1 or not len(sp) or any(v.shape!=sp.shape for v in meta.values())
                or not np.isin(meta['fold'],range(4)).all() or not np.isin(meta['half'],[0,1]).all()
                or any(not str(v).strip() for v in sp)
                or (self.meta_ids is not None and (self.meta_ids.shape!=sp.shape or len(set(map(str,self.meta_ids)))!=len(sp)))
                or (self.meta_query is not None and self.meta_query.shape!=sp.shape)):
            raise ValueError('invalid study metadata')
        if any(len(set(meta['fold'][sp==k]))!=1 for k in set(sp)):
            raise ValueError('same mineral in different folds')
        t=role.split('_')[0][1:]
        if ''.join(sorted(set(t)))!=t:raise ValueError('noncanonical role')
        half='_half' in role
        q=int(role.split('_')[1][-1])
        if not half and str(q) in t:raise ValueError('overlapping role')
        if half and len(t)!=1:raise ValueError('half role')
        if not half and (q==4)!=(len(t)==4):raise ValueError('deployment scope')
        if len(t)==3 and not any(k in role for k in ('_oof','_strict','_stress')):raise ValueError('unscoped outer role')
        u=load_fields(p['upstream'],'i c fit donor expert_ids')
        if any(u[key].dtype.kind not in 'iu' for key in ('i','fit','donor','expert_ids')):
            raise ValueError('nonintegral specimen key')
        n=len(u['i'])
        if not n or u['i'].shape!=(n,) or u['c'].shape!=(n,) or any(u[k].shape[0]!=n for k in ('donor','expert_ids')):
            raise ValueError('broken row layout')
        if q<4 and '_stress' not in role:
            keys=set(zip(u['i'].tolist(),u['c'].tolist()))
            if not np.isin(u['c'],range(5)).all() or len(keys)!=n or n!=len(np.unique(u['i']))*5:
                raise ValueError('must contain five unique views per specimen')
        fit=np.asarray(u['fit'],int)
        keep=np.isin(meta['fold'],list(map(int,t)))
        if half:keep&=(meta['half']!=q)
        if not np.array_equal(np.flatnonzero(keep),fit):raise ValueError('unexpected library')
        for key in ('donor','expert_ids'):
            d=u[key]
            if not np.isin(d[d>=0],fit).all():raise ValueError('donor leakage')
        if half or q<4:
            query=(meta['fold']==(int(t) if half else q))
            if half:query&=meta['half']==q
            if not np.array_equal(np.flatnonzero(query),np.unique(u['i'])) or set(sp[fit])&set(sp[query]):
                raise ValueError('query leakage')
        s=load_fields(p['shared'],'i c x m smooth bases width amp')
        with np.load(p['shared'],allow_pickle=False) as z:
            self.w=z['W'] if 'W' in z.files else None
            if 'source' in z and not np.array_equal(z['source'],u['donor']):
                raise ValueError('donor rows do not match shared cache')
        b=load_fields(p['a0'],'nu valid')
        if (s['x'].shape!=(n,1814) or s['m'].shape!=(n,1814) or s['smooth'].shape!=(n,625)
                or s['bases'].shape!=(n,8,625) or s['width'].shape!=(n,24)
                or b['nu'].shape!=(n,8,24) or b['valid'].shape!=b['nu'].shape
                or not np.isin(b['valid'],[0,1]).all() or s['amp'].size!=1
                or (self.w is not None and self.w.shape!=(n,625))):
            raise ValueError('upstream geometry layout')
        with np.load(p['upstream'],allow_pickle=False) as z:
            for label,local in [('input_x',s['x']),('input_mask',s['m']),('input_w',s['width']),
                                ('input_mu',b['nu'][:,0])]:
                if label in z and not np.array_equal(z[label],local,equal_nan=True):
                    raise ValueError('upstream row drift '+label)
        if (s['i'].dtype.kind not in 'iu' or not np.isin(s['m'],[0,1]).all()):
            raise ValueError('invalid input keys or IR mask')
        if not all(np.array_equal(s[k],u[k]) for k in ['i','c']):raise ValueError('misaligned inputs')
        # getbank receives only authorized donor specimen indices.
        y,mask,_,_=getbank(fit.copy())
        if y.shape!=(len(fit),625) or mask.shape!=y.shape:raise ValueError('donor bank must preserve fit order')
        from wide_pool import DonorTable
        self.table=DonorTable(y,mask,sp[fit])
        from donor_condition import ConditionBank
        ir_bank=_fit_ir(project,role,fit,self.meta_ids,len(sp))
        self.condition_bank=None if ir_bank is None else ConditionBank(self.table,*ir_bank)
        self.role=role;self.fit=fit;self.index={int(k):j for j,k in enumerate(fit)}
        self.y,self.mask,self.sp=y,mask,sp[fit];self.meta_sp=sp
        self.s,self.b,self.u=s,b,u
        self.keys=list(zip(u['i'].tolist(),u['c'].tolist())) # scatter outputs only

    def prepare(self,j):
        s,b=self.s,self.b
        d=np.asarray(self.u['donor'][j]).ravel()
        ids=np.array(list(dict.fromkeys(int(v) for v in d if v>=0)),int)
        # Emit all eligible training lines, not just lines from the retrieval shortlist.
        # Preserve the upstream retrieval prior as a soft species-level weight.
        weight=1.+np.isin(self.fit,ids).astype(float)
        valid=b['valid'][j,0].astype(bool)
        mu=b['nu'][j,0,valid];w=s['width'][j,valid]
        extra=np.stack([mu,w],axis=1)
        if s['bases'][j].shape!=(8,625):raise ValueError('expert layout')
        experts=dict(zip(EXPERTS,s['bases'][j]))
        cap=float(np.asarray(s['amp']).item())
        pool=build_pool(s['x'][j],s['m'][j],s['smooth'][j],experts,self.y,self.mask,
                        self.sp,cap=cap,extra=extra,donor_weights=weight,table=self.table)
        from companion import consensus
        from sup_menu import sup_pool
        parent=s['smooth'][j]
        local={p.index:consensus(parent,self.y,self.mask,self.sp,p.index,table=self.table) for p in sup_pool(parent)}
        cond=None if self.condition_bank is None else self.condition_bank.condition(s['x'][j],s['m'][j],pool.index)
        object.__setattr__(pool,'condition',cond)
        return Prepared(parent,experts,pool,cap,self.fit.copy(),None if self.w is None else self.w[j],local,cond)

def training_rows(reader,allowed_indices,training_truth):
    """Build only labeled training roles, never strict/stress/deploy data.

    training_truth receives exactly this disjoint pseudo-holdout's ids and
    returns (y,ym,ids,species,gallery_query) in the supplied order. No label
    for an actual outer query is needed. An incomplete gallery omits that loss.
    """
    from geometry_labels import Labeler,training_gallery
    from role_fit import TrainRow
    names=set(map(int,allowed_indices))
    if not hasattr(reader,'role') or any(k in reader.role for k in ('_strict','_stress','_q4','_j')):
        raise ValueError('only training roles may create labels')
    q=np.unique(reader.u['i']).astype(int)
    expected={(int(i),c) for i in q for c in range(5)}
    if not set(q)<=names or not set(reader.fit)<=names or set(reader.keys)!=expected or len(reader.keys)!=len(expected):
        raise ValueError('incomplete, overlapping or forbidden training indices')
    y,ym,ids,sp,queries=map(np.asarray,training_truth(q))
    if y.shape!=(len(q),625) or ym.shape!=y.shape or any(v.shape!=(len(q),) for v in (ids,sp,queries)):
        raise ValueError('training label shapes')
    if not np.array_equal(reader.meta_sp[q].astype(str),sp.astype(str)):raise ValueError("unverified species map")
    if len(set(ids))!=len(q) or not np.isin(queries,[0,1]).all():raise ValueError('training label ids')
    if reader.meta_ids is not None and not np.array_equal(reader.meta_ids[q].astype(str),ids.astype(str)):
        raise ValueError('mix-up between specimens of the same species')
    if reader.meta_query is not None and not np.array_equal(reader.meta_query[q],queries):
        raise ValueError('gallery and query assignments disagree')
    ix={v:k for k,v in enumerate(q)}
    g=sorted(np.flatnonzero(~queries.astype(bool)),key=lambda i:str(sp[i]))
    if not g or len(set(sp[g]))!=len(g) or set(sp[g])!=set(sp):raise ValueError('pseudo-gallery')
    for j,(i,c) in enumerate(reader.keys):
        row=ix[i]
        gallery=None
        if c==0 and queries[row] and sp[row] in sp[g] and len(g)>1:
            gallery=training_gallery(y[g],ym[g],ids[g],sp[g],query_id=ids[row],query_species=sp[row],role_ids=ids,
                donor_ids=() if reader.meta_ids is None else reader.meta_ids[reader.fit],donor_species=reader.sp)
        yield TrainRow(str(ids[row]),str(sp[row]),reader.role.split('_')[1],int(c),
                       reader.prepare(j),Labeler(y[row],ym[row],gallery=gallery))

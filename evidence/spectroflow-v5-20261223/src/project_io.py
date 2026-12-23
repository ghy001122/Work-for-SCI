"""Read-only adapter for the local project layout at abdaf14. No score imports."""
from pathlib import Path
from dataclasses import dataclass
import re,zipfile
import numpy as np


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
    # V4 projected only the authenticated upstream columns on AutoDL. Keep the
    # role suffix intact, including the 44-species conformal test role.
    if (w/'spectroflow_v5/src/project_io.py').resolve()==Path(__file__).resolve():
        v=w/'spectroflow_id'
        origin=w/'spectroflow_final'
        def location(k):
            direct=v/'incoming'/(role+('' if k=='upstream' else '_'+k)+'.npz')
            if direct.is_file():return direct
            if tail and suffix in ('strict','stress'):
                strict=v/'upstream'/role/(k+'.npz')
                if strict.is_file():return strict
                return w/'spectroflow_omega/cache/upstream'/role/(k+'.npz')
            if k=='upstream':return origin/'upstream'/(role+'.npz')
            return origin/'inputs'/role/(k+'.npz')
        return {k:location(k) for k in ('upstream','shared','a0')}
    if any(b in role for b in ('_strict','_stress','_j')):
        q=w/'spectroflow_omega'/'cache'/'upstream'/role
        return {k:q/(k+'.npz') for k in ('shared','a0','upstream')}
    s=w/'spectroflow_final'
    return dict(shared=s/'inputs'/role/'shared.npz',a0=s/'inputs'/role/'a0.npz',upstream=s/'upstream'/(role+'.npz'))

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


def folds(t):
    if not t or ''.join(x for x in '0123' if x in t)!=t:raise ValueError('bad fit fold code')
    return [int(i) for i in t]
def train_roles(t):
    folds(t)
    return [f't{t}_half{j}' for j in '01'] if len(t)==1 else [
        't'+t.replace(j,'')+'_q'+j+('_oof' if len(t)==4 else '') for j in t]

def load_role(project,role,*,allowed,labels=False,locked=False,k=6,augment_seed=None):
    """Read the role-local S, visible IR, in-scope bank. Never return evaluation Raman.
    allowed = fit block code of the current model or training slice, NOT the outer index.
    """
    from field_data import build_features
    base=Path(project); permitted=folds(allowed)
    files=paths(base,role)
    t,q,*tail=role.split('_');train=t[1:]
    if not set(train)<=set(allowed):raise ValueError('fit scope exceeds authorized fold set')
    if labels and role not in train_roles(allowed):raise ValueError('no query truth in this role')
    if not labels and train!=allowed:raise ValueError('prediction scope mismatch')
    if (len(train)>=3 or tail and tail[0] in ['stress','strict']) and not locked:
        raise ValueError('requires fold/deployment lock')
    if augment_seed is not None and not labels:raise ValueError('augmentation for training only')
    src=base/'runs/RPA-Former-Final/cache/inputs2026.npz'
    mt=load_fields(src,'ids species fold half')
    sp=mt['species'];fd=mt['fold'];ids=mt['ids']
    if len(set(ids))!=len(ids) or any(len(set(fd[sp==s]))!=1 for s in set(sp)):raise ValueError('species/ID integrity')
    half=q.startswith('half');target=int(q[-1])
    incl=np.isin(fd,folds(train))
    if half:incl&=(mt['half']!=target)
    ix=np.flatnonzero(incl)
    d=load_fields(files['shared'],'x m smooth i c')
    u=load_fields(files['upstream'],'fit i c')
    if not (np.array_equal(u['fit'],ix) and all(np.array_equal(u[j],d[j]) for j in ('i','c'))):
        raise ValueError('cache row alignment')
    i=d['i'];c=d['c'];n=len(i)
    if i.shape!=(n,) or c.shape!=(n,) or i.dtype.kind not in 'iu' or d['x'].shape!=(n,1814) or d['smooth'].shape!=(n,625):
        raise ValueError('view schema')
    if half or target!=4:
        qq=incl if half else (fd==target)
        if half:qq=(fd==int(train)) & (mt['half']==target)
        if not np.array_equal(np.unique(i),np.flatnonzero(qq)) or set(sp[i])&set(sp[ix]):raise ValueError('query overlap')
        if 'stress' not in tail and (n!=5*qq.sum() or set(zip(i,c))!={(a,b) for a in np.flatnonzero(qq) for b in range(5)}):
            raise ValueError('incomplete views')
    slices=base/'work/spectroflow_v5/inputs'
    if not slices.exists():slices=base/'work/spectroflow_id/slices'
    data=load_fields(slices/('truth_t'+train+'.npz'),'i y ym ids species')
    where=np.searchsorted(data['i'],ix)
    if (not np.array_equal(data['i'][where],ix) or not np.array_equal(data['ids'][where],ids[ix])
            or not np.array_equal(data['species'][where],sp[ix])):
        raise ValueError('bank order')
    bank_file=slices/('bank_'+role+'.npz')
    if bank_file.exists():
        bk=load_fields(bank_file,'fit y mask')
        if not np.array_equal(bk['fit'],ix):raise ValueError('bank leak')
        by,bm=bk['y'],bk['mask']
    else:
        by,bm=data['y'][where],data['ym'][where]
    irbank=_fit_ir(base,role,ix,ids,len(sp))
    if irbank is None:raise FileNotFoundError('export scoped donor IR (see execution guide)')
    x,mask=d['x'],d['m'].astype(bool)
    ans=dict(i=i,c=c,s=d['smooth'].copy())
    if augment_seed is not None:
        import torch
        from lg_rel_router import augment_ir
        gen=torch.Generator().manual_seed(int(augment_seed))
        x0=x.copy();m0=mask.copy()
        rng=np.random.default_rng(augment_seed)
        # Clean only. Rebuild all features; S is deliberately excluded from the augmented loss.
        a=np.flatnonzero(c==0)
        for r,p in enumerate(np.array_split(rng.permutation(a),4)):
            if not len(p):continue
            snr=[float(rng.uniform(8,22)),float(rng.uniform(8,22)),None,18.][r]
            # Stratify over the registered scales within each shuffled, correlated
            # subset. One draw per entire block omitted sigma 2 and 4 on 40 IDs.
            scales=[0.] if r in (0,2) else list(rng.permutation([1.,2.,4.,5.]))
            for ix0,sig in zip(np.array_split(p,len(scales)),scales):
                if not len(ix0):continue
                z,mm=augment_ir(torch.tensor(x[ix0]),torch.tensor(mask[ix0]),snr_db=snr,sigma=float(sig),
                              gap=0 if r<2 else float(rng.uniform(.05,.30)),generator=gen)
                x[ix0]=z.numpy();mask[ix0]=mm.numpy()
        # Augmented S has no valid provenance. Its shift loss and route loss are masked.
        ans['s'][a]=0
        ans.update(ir_clean=x0,clean_mask=m0&mask)
    ans['feed']=build_features(x,mask,*irbank,by,bm,sp[ix],k=k)
    if labels:
        lab=load_fields(slices/('truth_t'+allowed+'.npz'),'i y ym ids species gallery_query')
        if not np.array_equal(lab['i'],np.flatnonzero(np.isin(fd,permitted))):raise ValueError('wrong label scope')
        pos=np.searchsorted(lab['i'],i)
        if not np.array_equal(lab['ids'][pos],ids[i]) or not np.array_equal(lab['species'][pos],sp[i]):
            raise ValueError('wrong target ID')
        ans.update({j:lab[j][pos] for j in ('y','ym','ids','species','gallery_query')})
    return ans


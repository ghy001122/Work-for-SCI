"""Cache one scope-local, three-seed neural proposal fit only.

A1 and A2 differ downstream, as do A3, A4_SUP and A4_NOISE within their group.
Their neural fits can be reused in either order
when the role, effective network configuration, inputs and device agree.
Routes, intervention outcomes, supervision heads and policies are never loaded
from this cache. Refuse a changed role instead of mixing runs.
"""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import scipy
import proposal_fit as pf
import role_fit


def _rows_digest(rows):
    """Fingerprint only the current training role. Never inspect other files/roles."""
    h=sha256()
    def marker(value):
        h.update(json.dumps(value,allow_nan=False,sort_keys=True).encode()+b'\n')
    def array(a):
        a=np.asarray(a)
        if a.dtype.hasobject:raise ValueError('non-numeric proposal input')
        marker([a.dtype.str,a.shape])
        if a.size:h.update(np.ascontiguousarray(a).view(np.uint8).reshape(-1))
    # _Inputs expands its graph lazily. Its read-only 625^2 table is common to
    # all views of one bank. Record it once, with per-view indices below.
    tables={}
    for row in rows:
        pre=row.pre; p=pre.pool; lab=row.label
        marker([str(row.sp),str(row.sid),str(row.block),int(row.view),float(pre.cap)])
        for a in (pre.parent,pre.donor_ids,p.keep,p.index,p.mu,p.width,p.height,p.family,
                  p.simple,p.panel,lab.y,lab.mask,lab.reference_cm):
            array(a)
        for name in sorted(p.inputs):
            marker(name)
            if name=='graph' and type(p.inputs) is pf.wide_pool._Inputs:
                raw=p.inputs
                array(raw._index);array(raw._mu)
                if raw._edges is None:
                    marker('panel');array(raw._panel)
                else:
                    key=id(raw._edges)
                    if key not in tables:
                        a=np.ascontiguousarray(raw._edges)
                        tables[key]=(a.dtype.str,a.shape,sha256(a.view(np.uint8)).hexdigest())
                    marker(tables[key])
            else:array(p.inputs[name])
        g=lab.gallery
        marker(g is not None)
        if g is not None:
            marker(int(g.positive));array(g.support);array(g.vectors)
        # Supplemental visible inputs are kept aligned too. The split heads
        # using them are fitted fresh, not stored in the checkpoint.
        c=getattr(pre,'condition',None)
        marker(c is not None)
        if c is not None:
            array(c.global_x);array(c.local_x);array(c.uniform_local)
    return h.hexdigest()


def _runtime(device):
    torch=pf.torch
    d=torch.device(device)
    cfg=dict(device=str(d),torch=str(torch.__version__),dtype=str(torch.get_default_dtype()),
             numpy=np.__version__,scipy=scipy.__version__,
             deterministic=torch.are_deterministic_algorithms_enabled(),
             precision=torch.get_float32_matmul_precision())
    if d.type=='cuda':
        ix=d.index if d.index is not None else torch.cuda.current_device()
        gpu=torch.cuda.get_device_properties(ix)
        cfg.update(index=ix,model=gpu.name,uuid=str(getattr(gpu,'uuid','')),
                   cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                   cudnn_tf32=torch.backends.cudnn.allow_tf32,
                   cudnn_deterministic=torch.backends.cudnn.deterministic,
                   benchmark=torch.backends.cudnn.benchmark)
    elif d.type=='cpu':
        cfg.update(threads=torch.get_num_threads(),cpu=torch.backends.cpu.get_cpu_capability())
    return cfg


def _source():
    h=sha256()
    for stem in ('proposal_cache','role_fit','proposal_fit','geometry_labels','dfine_shift',
                 'lightglue_spec','wide_pool','sup_menu'):
        h.update(Path(__file__).with_name(stem+'.py').read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def cache_group(preset):
    """Only the trainable proposal is cached. Full training keys must also match."""
    number=preset['round']
    variant=preset.get('variant')
    if type(number) is int:
        if number in (1,2,3) and variant is None:return 'A12' if number<3 else 'A3'
        if number==4 and variant in ('A4_SUP','A4_NOISE'):return 'A3'
        if number==5 and variant in ('A5_SHIFT','A5_UNION'):return variant
    raise ValueError('unregistered proposal round/variant')


def cached_proposal(root,scope,t,rows,allowed,preset,device):
    """Return (FittedRole, event). The caller has freshly built the scoped rows."""
    if (not scope or scope!=''.join(k for k in '0123' if k in scope)
            or not t or t!=''.join(k for k in scope if k in t)):
        raise ValueError('outside cache scope')
    number=preset['round']
    group=cache_group(preset)
    original=pf.TrainConfig(**preset['proposal'])
    base=replace(original,hierarchical=False,dense_sup=False)
    z=role_fit._panel(rows,allowed)
    expected=dict(schema=1,scope=scope,t=t,group=group,seeds=list(pf.SEEDS),
                  config=asdict(base),allowed=sorted(map(str,allowed)),rows=len(z),
                  runtime=_runtime(device),implementation=_source(),inputs=_rows_digest(z))
    dest=Path(root)/('scope_'+scope)/('t'+t)/group
    if dest.exists():
        file=dest/'proposal.npz'
        doc=json.loads((dest/'fit.json').read_text(encoding='utf8'))
        if (doc['key']!=expected or file.is_symlink()
                or sha256(file.read_bytes()).hexdigest()!=doc['checkpoint']):
            raise ValueError('proposal cache mismatch, isolate runs before continuing: '+str(dest))
        neural=pf.load_role(dest,device)
        if (neural.config!=base or neural.allowed!=frozenset(expected['allowed'])
            or neural.effect is not None or neural.hierarchy is not None
            or [(r['seed'],r['epoch']) for r in neural.history]!=
               [(s,e+1) for s in pf.SEEDS for e in range(base.epochs)]):
            raise ValueError('incomplete or mixed proposal role')
        event='reused'
    else:
        neural=role_fit.train_proposal(z,allowed,base,device=device)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            sub=Path(tmp)/'ready'
            file=pf.save_role(neural,sub)
            doc=dict(key=expected,checkpoint=sha256(file.read_bytes()).hexdigest())
            (sub/'fit.json').write_text(json.dumps(doc,sort_keys=True,allow_nan=False),
                                        encoding='utf8')
            sub.rename(dest)
        event='trained'
    current=replace(neural,config=original)
    if original.hierarchical:
        import hierarchy
        current=replace(current,hierarchy=hierarchy.split_fit(z,allowed))
    elif original.dense_sup:
        import sup_effect
        current=replace(current,effect=sup_effect.train(z,allowed))
    summary=dict(scope=scope,t=t,round=number,group=group,action=event,
                 checkpoint=doc['checkpoint'],seeds=list(pf.SEEDS),epochs=base.epochs,
                 views=len(z),n_species=len(allowed))
    return current,summary

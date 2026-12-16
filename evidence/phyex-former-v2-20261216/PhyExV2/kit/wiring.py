"""Bridge for PhyEx-Former. Inputs: prediction-side batch plus separate scoring roles.
No filesystem or global database accesses. The caller owns role isolation.
"""
import numpy as np
import torch
from phyex import conditional_loss,paired_consistency,dispatch

def make_batch(z, expert_ids, bank, fit, x, mask, device='cpu'):
    """Single scope only. z['donor'] is M1, expert_ids is the separate [B,3] array.
    bank=(Raman, support, species) indexed by global specimen id, restricted in build().
    No query Raman, reference support, specimen ID or condition is a model feature.
    """
    from build_pool import build,trial_evidence
    h=build(z,*bank,fit)
    e=trial_evidence(z,h,expert_ids,bank[2],fit)
    a={k:z[k] for k in ('valid','mu','w','members','member_ok','anchor')}
    a.update(h,evidence=e,x=x,mask=mask)
    flags={'valid','member_ok','mask','off','ok'}
    return {k:torch.as_tensor(v,dtype=torch.bool if k in flags else torch.float32,device=device)
            for k,v in a.items()}

def direct_ir_pair(a,permutation):
    """Apply within an externally verified, same-fold, same-half permutation.
    Both runs have identical usable IR support. The historical retrieval stays fixed.
    """
    b=a['x'].size(0)
    ix=torch.as_tensor(permutation,dtype=torch.long,device=a['x'].device)
    if ix.shape!=(b,) or not torch.equal(ix.sort()[0],torch.arange(b,device=ix.device)):
        raise ValueError('not a permutation')
    joint=a['mask']&a['mask'][ix]
    def side(x):
        return dict(a,mask=joint,x=x.masked_fill(~joint,0.))
    return side(a['x']),side(a['x'][ix]),joint.any(-1)

def forecast(a,first,scores,point):
    """Choose for a group with a single frozen working point. No scoring input.
    Use point=dict(mode='cascade',tau=-np.inf) to export top proposals pre-calibration.
    Return the output spectrum, accepted action index, top score, and top validity flag.
    """
    if point['mode'] not in ('base','cascade'):raise ValueError('bad mode')
    if not scores.is_floating_point():raise ValueError('floating scores required')
    tau=float(point['tau'])
    if np.isnan(tau):raise ValueError('NaN cutoff')
    top,j,_=dispatch(a,first,scores,-np.inf)
    valid=j>=0
    val=torch.where(valid,scores.gather(1,j.clamp_min(0)[:,None])[:,0],0.)
    if point['mode']=='base':
        return a['anchor'],torch.full_like(j,-1),val,valid
    accept=valid & (val>=tau)
    return torch.where(accept[:,None],top,first),torch.where(accept,j,-1),val,valid

def counts(truth,spectrum):
    cnt,hits,_=truth.evaluate(spectrum,details=True)
    ids={int(r) for r,_ in hits}
    if int(cnt[0])!=len(ids):raise ValueError('nonunique reference hit')
    return ids,int(cnt[1])

def train_targets(role,truths,experts,a,first):
    """Compute once for a *training* scope after building input tensors.
    truths: sequence of frozen_geometry.Truth. experts: NumPy [B,3,625].
    Cache the outputs separately. Never make them network features.
    """
    if role not in ('train','refit'):raise ValueError('train/refit only')
    if len(truths)!=len(first) or len(experts)!=len(first):raise ValueError('row count')
    b,q=a['ok'].shape
    y=a['anchor'].detach().cpu().numpy()
    trial=a['trial'].detach().cpu().numpy()
    ok=a['ok'] & a['valid'] & a['member_ok'].any(-1) & a['mask'].any(-1)[:,None]
    eligible=(first==a['anchor']).all(-1)
    valid=(ok&eligible[:,None]).cpu().numpy()
    labels={k:np.zeros((b,q),np.float32) for k in ['gain','lost','dfp','outside']}
    identities={}
    for i,t in enumerate(truths):
        if not valid[i].any():continue
        base,fp=counts(t,y[i])
        union=set().union(*(counts(t,p)[0] for p in experts[i]))
        if not base<=union:raise ValueError('anchor must be one of the three experts')
        for j in np.flatnonzero(valid[i]):
            hit,f=counts(t,trial[i,j])
            labels['gain'][i,j]=len(hit-base)
            labels['lost'][i,j]=len(base-hit)
            labels['dfp'][i,j]=f-fp
            labels['outside'][i,j]=len(hit-union)
            if hit-base and not base-hit and f<=fp:
                identities[i,int(j)]=tuple(sorted(hit-base))
    out={k:torch.as_tensor(v,device=first.device) for k,v in labels.items()}
    return dict(out,votes=a['member_ok'].sum(-1),eligible=eligible),identities

def batch_loss(model,a,targets,row_weights,pair_indices=None,pair_weights=None):
    """Only train/refit. row_weights are externally assigned species-balanced
    weights per row (shared across multiple anchors). Return a scalar.
    pair_indices shape [N,2,2] gives row and family for each positive pair.
    For rare pairs balance by specimen, with effective weights fixed by caller.
    """
    out=model(**a)
    losses=conditional_loss(out,**targets)
    def weighted(y,w):
        w=torch.as_tensor(w,dtype=y.dtype,device=y.device)
        if (w.shape!=y.shape or not torch.isfinite(w).all() or (w<0).any()
                or w.sum()<=0):raise ValueError('invalid weights')
        return (w*y).sum()/w.sum()
    loss=weighted(losses,row_weights)
    if pair_indices is not None and len(pair_indices):
        ij=torch.as_tensor(pair_indices,dtype=torch.long,device=loss.device)
        if ij.ndim!=3 or ij.shape[1:]!=(2,2):raise ValueError('invalid pairing')
        if pair_weights is None:raise ValueError('pair weights required')
        loss=loss+.05*weighted(paired_consistency(out,ij[:,0],ij[:,1]),pair_weights)
    return loss

def calibration_frame(role,meta,truths,experts,a,first,scores):
    """After predictions only. selection.py never accepts pub.
    meta supplies sample, species, condition, plus half for pubcal.
    """
    import pandas as pd
    if role not in ('inner','pubcal'):raise ValueError('calibration roles only')
    top,_,val,valid=forecast(a,first,scores,dict(mode='cascade',tau=-np.inf))
    ys=[x.detach().cpu().numpy() for x in (a['anchor'],first,top)]
    if not len(meta)==len(truths)==len(experts)==len(first):raise ValueError('row count')
    if role=='pubcal' and 'half' not in meta:raise ValueError('missing half')
    columns=['sample','species','condition']+(['half'] if role=='pubcal' else [])
    rows=[]
    for i,t in enumerate(truths):
        original=ys[0][i]
        if not any(np.array_equal(original,s) for s in experts[i]):
            raise ValueError('base not an expert')
        union=set().union(*(counts(t,s)[0] for s in experts[i]))
        row=dict(meta.iloc[i][columns])
        row.update(role=role,truth=sum(len(p[2]) for p in t.sections),
                   valid=bool(valid[i]),score=float(val[i].detach()))
        for k,spectrum in zip(('base','first','top'),ys):
            hit,f=counts(t,spectrum[i])
            row.update({k+'_tp':len(hit),k+'_fp':f,k+'_new3':len(hit-union),
                        k+'_edit':int(not np.array_equal(original,spectrum[i]))})
        rows.append(row)
    return pd.DataFrame(rows)

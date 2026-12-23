"""Training-only local retain/warp/birth supervision. No target in decoding."""
import numpy as np
from redetect import target,score
from warp_dp_synth import micro_warp

def base_triplet(row,cfg,mode):
    """Recursion floor: anchors, a vote warp and a donor barycentre.
    Entire donor bank is from the opposite species half. No fitted field here.
    """
    f=row['feed'];s=np.asarray(row['s'])
    votes=f['features'][...,0]
    # Evidence is the valid donor fraction, not the observed query Raman mask.
    supp=f['features'][...,29].clip(0.,1.)
    w=s if mode=='no_warp' else np.stack([
        micro_warp(a,v,u,shift_margin=cfg['shift_margin']) for a,v,u in zip(s,votes,supp)])
    new=s if mode=='no_birth' else np.einsum('bk,bkf->bf',f['donor_weight'],f['donor_raman'])
    return np.stack([s,w,new],axis=1)

def route_targets(triplet,y,ym,cfg,mode='full'):
    """Compare locally after the *whole segment* has been redetected and matched.
    Entries are 0/1/2. -1 ignores missing, nondiscriminative or augmented cells.
    """
    y=np.asarray(y);ym=np.asarray(ym,bool)
    if (y.ndim!=2 or y.shape[1]!=625 or ym.shape!=y.shape or
        triplet.shape!=(len(y),3,625) or not np.isfinite(triplet).all() or
        not np.isfinite(y[ym]).all()):raise ValueError('route panel')
    keep=np.array([0,1] if mode=='no_birth' else [0,2] if mode=='no_warp' else [0,1,2])
    result=np.full(y.shape,-1,np.int8)
    for n,(paths,z,mask) in enumerate(zip(triplet,y,ym)):
        truth=target(z,mask)
        reward=np.zeros((len(keep),625))
        strongest=max((i for _,jj in truth for i in jj),key=lambda i:z[i],default=None)
        for k,j in enumerate(keep):
            _,hits,fp=score(paths[j],truth)
            for ref,pred in hits.items():
                loc=(ref-180)//2
                reward[k,loc]+=1.+cfg['dominant_price']*(loc==strongest)-.02*abs(pred-ref)/8.
            for pred in fp:reward[k,(pred-180)//2]-=cfg['fp_price']
        # 17 cells = centre +/-16 cm^-1. No window bridges a missing segment.
        for ix,_ in truth:
            if len(ix)<3:continue
            a=np.arange(len(ix))
            prefix=np.pad(reward[:,ix].cumsum(1),((0,0),(1,0)))
            u=prefix[:,np.minimum(len(ix),a+9)]-prefix[:,np.maximum(0,a-8)]
            use=(np.ptp(u,axis=0)>1e-8)
            # For equivalent actions prefer S, then warp. Quantize ties only.
            result[n,ix[use]]=keep[np.round(u[:,use],10).argmax(0)]
    return result


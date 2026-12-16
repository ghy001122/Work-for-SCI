"""Train/scoring-side only. Never import from the prediction entry point."""
import numpy as np
def labels_for_fit(s,menus,refs,species,condition,specimen):
    n=len(s)
    if not n==len(menus)==len(refs)==len(species)==len(condition)==len(specimen):
        raise ValueError('misaligned panel')
    out=dict(species=species,condition=condition,specimen=specimen,known=np.zeros((n,80),bool))
    for k in ['keep_tp','keep_fp','n_ref']:out[k]=np.zeros(n,np.int64)
    for k in ['gained','lost','edit_fp']:out[k]=np.zeros((n,80),np.int64)
    for i,(ref,menu) in enumerate(zip(refs,menus)):
        (tp,fp,_),hits,_=ref.evaluate(s[i],True)
        old=set(dict(hits))
        out['keep_tp'][i]=tp;out['keep_fp'][i]=fp
        out['n_ref'][i]=sum(len(indices) for _,_,indices in ref.sections)
        for j,a in enumerate(menu):
            (_,fp,_),matched,_=ref.evaluate(a['y'],True)
            new=set(dict(matched))
            out['edit_fp'][i,j]=fp
            out['gained'][i,j]=len(new-old)
            out['lost'][i,j]=len(old-new)
            # For a local ADD, require supported detected center, not just an
            # in-range original proposal. ALT is judged on all available segments.
            out['known'][i,j]=(a['kind']=='alt' or bool(ref.mask[int(round((a['detected']-180)/2))]))
    return out

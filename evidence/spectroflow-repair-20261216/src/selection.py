"""Use only pooled INNER OOF scores. Evaluate locked releases with predict() and no targets."""
import numpy as np
from policy import select_candidates,cuts_from_inner,publish,summarize,inner_utility

def readout(rank,gate,legal,is_alt,mode):
    if mode not in ('ADD','JOINT'): raise ValueError('unknown mode')
    return select_candidates(rank,gate,legal if mode=='JOINT' else legal & ~is_alt)

def predict(rank,gate,legal,is_alt,lock):
    # Scores have same order / eligibility as fit. No quantiles computed on evaluation data.
    if lock['mode']=='KEEP': return np.full(len(rank),-1,int)
    return publish(*readout(rank,gate,legal,is_alt,lock['mode']),lock['cut'])

def choose_inner(rank,gate,legal,is_alt,score):
    """score(index) -> summarize(...) on entire INNER OOF panel, including all KEEP rows.
    Explicitly export locked thresholds, then predict on other panels. Thresholds are
    derived only from top-1 scores on inner rows. Optional tie groups are not split.
    """
    base=np.full(len(legal),-1,int)
    s=score(base)
    rows=[]
    def add(mode,cut,action):
        v=score(action)
        if np.isfinite(v['top1'])!=np.isfinite(s['top1']):
            raise ValueError('top1 scope must be the same across OOF candidates')
        rows.append(dict(mode=mode,cut=cut,utility=inner_utility(v,s),
                         n_actions=int((action>=0).sum()),**v))
    add('KEEP',None,base)
    probe=None
    for mode in ('ADD','JOINT'):
        win,p=readout(rank,gate,legal,is_alt,mode)
        if mode=='JOINT':
            cs=cuts_from_inner(p,(.06,))
            probe=dict(mode=mode,cut=cs[0]) if cs else dict(mode='KEEP',cut=None)
        for cut in cuts_from_inner(p):
            add(mode,cut,publish(win,p,cut))
    best=max(rows,key=lambda r:(r['utility'], -r['n_actions'], r['mode']=='KEEP', r['mode']=='ADD'))
    return dict(mode=best['mode'],cut=best['cut']),probe,rows

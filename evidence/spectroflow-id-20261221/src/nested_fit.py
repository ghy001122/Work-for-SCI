"""Nested, one outer fold at a time. Training callbacks never see the final test role."""
from pathlib import Path
import json
import numpy as np
from study import plan, train_roles, OUTER
from project_bridge import RoleReader, training_rows, load_fields
from role_fit import (Generator, train_route, train_proposal, train_decision,
                      queues_from_oof, train_voi_ensemble)
from toppush_union_dp import Weights

def recipes():
    return json.loads(Path(__file__).with_name('recipes.json').read_text(encoding='utf8'))

def role_loader(project, allowed, getbank, training_truth):
    """For an allowed set of folds, restrict individual row loads to their own scope.
    Supply getbank(fit) and training_truth(indices) as in project_bridge.py.
    Use a separate process or a materialized private slice for each training scope.
    """
    project=Path(project)
    meta=load_fields(project/'runs/RPA-Former-Final/cache/inputs2026.npz','fold species')
    def load(t):
        if not set(t)<=set(allowed) or not t:raise ValueError('fold not authorized')
        roles=train_roles(t)
        ix=np.flatnonzero(np.isin(meta['fold'],list(map(int,t))))
        for role in roles:
            reader=RoleReader(project,role,roles,getbank)
            yield from training_rows(reader,ix,training_truth)
    return load

class StudyFit:
    """Bound to one outer scope and one preset. No validation labels enter model.fit.
    load(t) yields all TrainRows from the leave-block-out roles of t.
    Stores models only. Do not cache all full-bank dense training panels in RAM.
    """
    def __init__(self, scope, load, preset, device='cpu', cache_root=None):
        if scope not in [''.join(x for x in OUTER if x in scope)] or not scope:raise ValueError('scope')
        if preset['menu'].get('retrieval_reserve',False):
            if (preset['proposal'].get('reserve_shift_options',{})!=preset['menu'].get('shift_options',{})
                or preset['proposal'].get('loss_weights',{}).get('reserve',0.)<=0):
                raise ValueError('inconsistent reserve training and release geometry')
        self.scope=scope;self.load=load;self.cfg=preset;self.device=device
        self.cache_root=cache_root
        self.cache_events=[]
        self.proposals={};self.routes={};self.generators={};self.floor={}

    def _check(self,t):
        if not t or t!=''.join(x for x in self.scope if x in t):raise ValueError('outside training scope')

    def _rows(self,t):
        self._check(t)
        rows=list(self.load(t))
        expected={r.split('_')[1] for r in train_roles(t)}
        if {r.block for r in rows}!=expected:raise ValueError('missing OOF blocks')
        return rows,{r.sp for r in rows}

    def first(self,t):
        self._check(t)
        if t not in self.proposals:
            r,sp=self._rows(t)
            self.routes[t]=train_route(r,sp,**self.cfg['route'])
            if self.cache_root is None:
                self.proposals[t]=train_proposal(r,sp,self.cfg['proposal'],device=self.device)
            else:
                from proposal_cache import cached_proposal
                self.proposals[t],evt=cached_proposal(self.cache_root,self.scope,t,r,sp,self.cfg,self.device)
                self.cache_events.append(evt)
        return self.proposals[t],self.routes[t]

    def generator(self,t):
        self._check(t)
        if len(t)<2:raise ValueError('need nested folds')
        if t not in self.generators:
            inner={f'q{k}':self.first(t.replace(k,'')) for k in t}
            model,route=self.first(t)
            rows,sp=self._rows(t)
            fitted={'audit_mixed':getattr(self,'audit_mixed',False)}
            h,r,floor=train_decision(rows,sp,{k:v[0] for k,v in inner.items()},
                                     {k:v[1] for k,v in inner.items()},
                                     menu_options=self.cfg['menu'],fitted=fitted,weights=Weights(**self.cfg['weights']),
                                     device='cpu',**self.cfg['head'])
            self.floor[t]=floor
            self.generators[t]=Generator(model,route,r,h,dict(self.cfg['menu']),fitted.get('head'))
            if 'mixed' in fitted:self.generators[t].mixed=fitted['mixed']
        return self.generators[t]

    def inner_predictions(self):
        """Yield (TrainRow, (draft,predictions)) for pooled OOF validation only.
        The caller's primary scorer uses that row's label AFTER prediction.
        """
        t=self.scope
        if len(t)!=3:raise ValueError('use the 66-species parent')
        models={f'q{k}':self.generator(t.replace(k,'')) for k in t}
        rows,sp=self._rows(t)
        for k,gen in models.items():
            block=[r for r in rows if r.block==k]
            if set(gen.proposal.allowed)!=sp-{r.sp for r in block}:raise ValueError('inner leakage')
            preds=gen.predict([r.pre for r in block],[r.sp for r in block],audit=True)
            yield from zip(block,preds,strict=True)

    def _final_roles(self):
        t=self.scope
        if len(t)<3:raise ValueError('need a complete outer training or deployment scope')
        return (t,*(t.replace(k,'') for k in t))

    def finalize_a(self):
        """Fit every A generator needed for final release AND training-side VOI.

        Call before sealing A outputs. Persist the returned mapping one role per
        directory. Another process can restore self.generators from these fitted
        generators; a missing role never causes Phase B to retrain Phase A.
        """
        return {u:self.generator(u) for u in self._final_roles()}

    def phase_b(self,heldout_species,**options):
        """Call only after recipe and A outputs lock. No external or outer-score inputs."""
        t=self.scope
        roles=self._final_roles()
        if any(self.generators.get(u) is None for u in roles):
            raise ValueError('restore complete frozen A generators before Phase B')
        gens={f'q{k}':self.generators[u] for k,u in zip(t,roles[1:],strict=True)}
        rows,allowed=self._rows(t)
        queues=queues_from_oof(rows,allowed,gens)
        return train_voi_ensemble(queues,{r.sp:r.block for r in rows},allowed,set(heldout_species),**options)

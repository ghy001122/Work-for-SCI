"""One role at a time. User project supplies scoped tables, not pooled test rows."""
from dataclasses import dataclass
import numpy as np
import proposal_fit as pf
import pipeline as pp
from optiqual_route import train_cutoff,quality
from voi_poisson import TrainingQueue,fit_voi

@dataclass
class TrainRow:
    """pre is project_bridge.Prepared. label is for TRAINING only."""
    sid:str
    sp:str
    block:str
    view:int
    pre:object
    label:object

def _panel(rows,allowed):
    x=sorted(list(rows),key=lambda r:(str(r.sid),int(r.view)))
    if not x or len(x)%5 or set(r.sp for r in x)!=set(allowed):
        raise ValueError('expected complete training scope')
    if any(len({r.block for r in x if r.sp==s})!=1 for s in set(allowed)):
        raise ValueError('species across blocks')
    for j in range(0,len(x),5):
        t=x[j:j+5]
        if (len({(r.sid,r.sp) for r in t})!=1 or [r.view for r in t]!=list(range(5))
                or any(getattr(r.label,'gallery',None) is not None for r in t[1:])):
            raise ValueError('view alignment or gallery leakage')
    return x

def train_proposal(rows,allowed,config,device='cpu'):
    """Run with train_roles(t) for a fit role t. Reusable within this exact scope."""
    z=_panel(rows,allowed)
    y=[r.label.family_targets(r.pre.parent,r.pre.pool,r.pre.cap) for r in z]
    from sup_effect import train
    from dataclasses import replace
    trained=pf.fit_role([r.pre.pool for r in z],y,[r.sp for r in z],sorted(allowed),
                       specimen=[r.sid for r in z],config=config,device=device)
    if trained.config.hierarchical:
        import hierarchy
        return replace(trained,hierarchy=hierarchy.split_fit(z,allowed))
    return replace(trained,effect=train(z,allowed)) if trained.config.dense_sup else trained

def train_route(rows,allowed,power=1.,mult=1.):
    if not np.isfinite(mult) or mult<=0:raise ValueError('route multiplier')
    v=[r for r in _panel(rows,allowed) if r.view in (3,4)]
    hc=[quality(r.pre.pool.inputs['ir'],r.pre.pool.inputs['observed']) for r in v]
    # Augmentation membership is a training target only. Inference sees H,C.
    route=train_cutoff(hc,[r.view-3 for r in v],[r.sp for r in v],allowed,power)
    return type(route)(route.sigma_cut*mult,power)

def _pred(model,pools,sp=None):
    if hasattr(model,'compact'):return model.compact(pools,sp)
    return pf.predict_role(model,pools,query_species=sp)

def _propose(pre,pred,route,model,**kwargs):
    return pp.propose(pre.parent,pre.experts,pre.pool,pred,route,pre.cap,
              pre=pre,hierarchy=getattr(model,'hierarchy',None),effect=model.effect,
              companion=getattr(pre,'companion',None),**kwargs)

def oof_drafts(rows,allowed,submodels,subroutes,*,fitted=None,**menu_options):
    """submodels[k] and subroutes[k] must be fitted excluding training block k.
    Specifically prepare each view with the donor library for t excluding k.
    """
    z=_panel(rows,allowed)
    drafts=[None]*len(z); outputs=[None]*len(z)
    for k in sorted(set(r.block for r in z)):
        ix=[j for j,r in enumerate(z) if r.block==k]
        pools=[z[j].pre.pool for j in ix]
        expected={str(r.sp) for r in z if r.block!=k}
        if set(submodels[k].allowed)!=expected:raise ValueError('unexpected upstream role')
        pred=_pred(submodels[k],pools,[z[j].sp for j in ix])
        for j,out in zip(ix,pred):
            a=z[j].pre
            outputs[j]=out
            drafts[j]=_propose(a,out,subroutes[k],submodels[k],**menu_options)
    if menu_options.get('marginal'):
        # Prefix and shifts are predictions from the leave-block-out proposal.
        # Train the meta-level on OOF actions only. No validation fold enters t.
        import marginal,menu_model
        samples=[]
        for row,d in zip(z,drafts):
            m=d.menu
            if d.design is not None:
                y=marginal.targets(row.label,m.spectra[:5][m.allowed[:5]],m.third_choices)
                samples.append((row.block,(row.sp,row.sid,d.design,y)))
        # Query-only supervision for nomination, all views for downstream risks and DP.
        # Never branch on a query/gallery flag at inference time.
        all_rows=samples
        samples=[(k,s) for k,s in samples if np.isfinite(s[3][:,1]).all()]
        for block in sorted(set(r.block for r in z)):
            scope={r.sp for r in z if r.block!=block}
            head=menu_model.fit([s for k,s in samples if k!=block],scope)
            for j,r in enumerate(z):
                if r.block==block:
                    drafts[j]=_propose(r.pre,outputs[j],subroutes[block],submodels[block],
                        cached=drafts[j].menu,menu_head=head,**menu_options)
        if fitted is None:raise ValueError('no destination for marginal head')
        fitted['head']=menu_model.fit([s for _,s in samples],allowed)
        if fitted.get('audit_mixed'):
            fitted['mixed']=menu_model.fit([s for _,s in all_rows],allowed)
        del samples,all_rows
    return z,drafts

def train_decision(rows,allowed,submodels,subroutes,*,menu_options=None,fitted=None,**head_options):
    z,drafts=oof_drafts(rows,allowed,submodels,subroutes,fitted=fitted,**(menu_options or {}))
    labels=[r.label for r in z]
    x,risks=pp.crossfit_risks(drafts,labels,[r.sp for r in z],[r.block for r in z],set(allowed))
    t=[lab.menu_targets(d.menu) for lab,d in zip(labels,drafts)]
    panel=pp.panel_from_labels([r.sp for r in z[::5]],[t[j:j+5] for j in range(0,len(t),5)])
    eligible=np.stack([pp.effective(d,f) for d,f in zip(drafts,x)]).reshape(len(t)//5,5,6)
    panel=panel.restrict(eligible)
    heads=pp.fit_heads(x.reshape(len(t)//5,5,6,-1),panel,**head_options)
    return heads,risks,np.array(panel.floor,copy=True)

@dataclass
class Generator:
    proposal:object
    route:object
    risks:dict
    heads:dict
    menu_options:dict
    menu_head:object=None

    def predict(self,prepared,check_species=None,*,audit=False):
        """No truth, metadata or other views. check_species is a scope check only."""
        pre=list(prepared)
        output=_pred(self.proposal,[r.pool for r in pre],check_species)
        for r,pred in zip(pre,output):
            if self.menu_options.get('marginal') and self.menu_head is None:raise ValueError('missing margin model')
            def build(**kw):
                return _propose(r,pred,self.route,self.proposal,menu_head=self.menu_head,
                                **kw,**self.menu_options)
            draft=build(trace_third=audit)
            out={name:pp.release(draft,self.risks,hs) for name,hs in self.heads.items()}
            if audit:
                out['BlockedSUP']=pp.release(draft,self.risks,self.heads['IDPlus'],without_sup=True)
                base=draft
                if self.menu_head is not None or self.menu_options.get('retrieval_reserve'):
                    base=build(ordinary_third=True,cached=draft.menu if self.menu_head is not None else None)
                out['OrdinaryThird']=pp.release(base,self.risks,self.heads['IDPlus'])
                out['OrdinaryThird']['menu']=base.menu
                original=draft
                if self.proposal.effect is not None or getattr(self.proposal,'hierarchy',None) is not None:
                    # Do not silently change the third ADD in the SUP shadow.
                    original=build(keep_sup=True,force_third=draft.menu.spectra[5])
                out['KeepSUP']=pp.release(original,self.risks,self.heads['IDPlus'])
                out['KeepSUP']['menu']=original.menu
            yield draft,out

def queues_from_oof(rows,allowed,generators):
    """Pair same specimen across views for supervision only. Use after A locks."""
    z=_panel(rows,allowed)
    out=[None]*len(z)
    for k,gen in generators.items():
        ix=[i for i,r in enumerate(z) if r.block==k]
        if not ix or set(gen.proposal.allowed)!={str(r.sp) for r in z if r.block!=k}:
            raise ValueError('B requires matching training-side A leave-group-out generator')
        for i,(_,v) in zip(ix,gen.predict([z[j].pre for j in ix],[z[j].sp for j in ix])):
            y=v['IDPlus'];sc=z[i].label.score(y['spectrum'])
            out[i]=(y['voi_x'],[sc.tp,sc.fp,sc.n_ref],set(sc.hits))
    if any(x is None for x in out):raise ValueError('missing B pairs')
    parts=[]
    for k in range(1,5):
        u=out[k::5];c=out[0::5]
        parts.append(TrainingQueue({name:np.array([e[0][name] for e in u]) for name in u[0][0]},
            np.array([r.sid for r in z[k::5]]),np.array([r.sp for r in z[k::5]]),
            np.array([j[1] for j in u]),np.array([j[1] for j in c]),
            np.array([len(b[2]-a[2]) for a,b in zip(u,c)]),np.array([len(a[2]-b[2]) for a,b in zip(u,c)])))
    return parts

def train_voi_ensemble(queues,inner_group,allowed,heldout,**options):
    if len(queues)!=4:raise ValueError('need four complete degradation queues')
    return [fit_voi(queues,inner_group=inner_group,train_species=allowed,heldout_species=heldout,
                    seed=s,**options) for s in pp.SEEDS]

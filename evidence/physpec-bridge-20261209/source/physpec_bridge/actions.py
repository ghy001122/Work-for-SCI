"""Atomic edits, full-spectrum re-rendering and a bounded exact/beam decoder."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .geometry import RAMAN, Truth, profile


@dataclass
class Atom:
    kind: str
    level: int
    index: int
    uid: str
    sources: tuple
    width: float
    height: float
    support_species: int
    prior: float
    delta: np.ndarray
    parent: str

    @property
    def center(self):
        return float(RAMAN[self.index])

    @property
    def component(self):
        return int((self.center-180)//16)


class ActionSet:
    def __init__(self,base,support,atoms,features,query,donor,proposals):
        self.base = np.asarray(base)
        self.support = support
        self.atoms = atoms
        self.features = np.asarray(features, dtype=np.float32).reshape(-1,64)
        self.valid = np.ones(len(atoms), bool)
        self.query, self.donor, self.proposals = query, donor, proposals
        self._compat = None

    def render(self,indices,eta=.40):
        result = self.base.copy()
        for i in indices:
            a = self.atoms[i]
            if a.kind=="Insert" and eta!=.4:
                result += profile(a.index, a.height, a.width, self.support, eta)
            else:
                result += a.delta
        return result

    def label(self,target,target_mask):
        truth = Truth(target,target_mask)
        base = truth.evaluate(self.base)
        return np.array([truth.evaluate(self.base+a.delta)-base for a in self.atoms],dtype=float).reshape(-1,3)

    @property
    def compatible(self):
        if self._compat is None:
            n=len(self.atoms)
            self._compat=np.zeros((n,n),bool)
            if n:
                masks=np.packbits(np.stack([a.delta!=0 for a in self.atoms]),axis=1)
                centers=np.array([a.center for a in self.atoms])
                parents=np.array([a.parent for a in self.atoms])
                for i in range(n):
                    self._compat[i] = ((np.abs(centers-centers[i])>16)&(parents!=parents[i])&
                                       ~(masks&masks[i]).any(axis=1))
        return self._compat

    def best_by_k(self,U,pred_fp):
        U, pred_fp = np.asarray(U), np.asarray(pred_fp)
        if len(U)!=len(self.atoms) or len(U)!=len(pred_fp) or not np.isfinite(U).all() or not np.isfinite(pred_fp).all():
            raise ValueError("Invalid atomic utility table")
        def order(ix):
            return (-sum(float(U[i]) for i in ix),sum(float(pred_fp[i]) for i in ix),
                    tuple(sorted(self.atoms[i].uid for i in ix)))
        singles = [(i,) for i in range(len(U))]
        pairs=list(zip(*np.nonzero(np.triu(self.compatible,1))))
        pairs.sort(key=order)
        triples=set()
        for i,j in pairs[:32]:
            for k in np.flatnonzero(self.compatible[i]&self.compatible[j]):
                triples.add(tuple(sorted((i,j,int(k)))))
        return ((),min(singles,key=order,default=None),pairs[0] if pairs else None,
                min(triples,key=order,default=None))

    def choose(self,best,U,pred_fp,tau,max_k=3):
        if np.isposinf(tau):
            return ()
        def order(ids):
            return (-(sum(float(U[i]) for i in ids)-len(ids)*tau),len(ids),
                    sum(float(pred_fp[i]) for i in ids),tuple(sorted(self.atoms[i].uid for i in ids)))
        return min((x for x in best[:max_k+1] if x is not None),key=order)

    def choose_and_render(self,U,pred_fp,tau,max_k=3,eta=.40):
        ids=self.choose(self.best_by_k(U,pred_fp),U,pred_fp,tau,max_k)
        return self.render(ids,eta),[self.atoms[i].uid for i in ids]


def build_actions(context):
    """Batch a sequence of already-built legal query contexts, including empty atom sets."""
    n=len(context)
    max_a=max((len(c.atoms) for c in context),default=0)
    x=np.zeros((n,max_a,64),np.float32)
    valid=np.zeros((n,max_a),bool)
    for k,c in enumerate(context):
        x[k,:len(c.atoms)]=c.features
        valid[k,:len(c.atoms)]=True
    return x,valid,[c.atoms for c in context]

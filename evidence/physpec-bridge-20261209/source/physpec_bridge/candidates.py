"""Candidate source registration, non-transitive merging and budgeted admission."""
from dataclasses import dataclass, field
import numpy as np
from .actions import Atom, ActionSet
from .features import foundation_local
from .geometry import RAMAN, band, peak_records, profile


@dataclass
class Center:
    index: int
    kind: str
    sources: set
    strength: float
    width: float
    support_species: int
    prior: float
    token: str
    part: object = None
    evidence: set = field(default_factory=set)

    def priority(self):
        return (self.kind!="Adjust",-self.support_species,-self.prior,-self.strength,self.index,self.token)


def select_centers(raw,reserve=1,uncapped=False):
    ordered=sorted(raw,key=lambda x:x.priority())
    merged=[]
    for candidate in ordered:
        ix=[j for j,p in enumerate(merged) if abs(p.index-candidate.index)<=4]
        if ix:
            j=min(ix,key=lambda j:(abs(merged[j].index-candidate.index),j))
            merged[j].sources.update(candidate.sources)
            merged[j].evidence.update(candidate.evidence)
        else:
            merged.append(candidate)
    adjust=sorted([x for x in merged if x.kind=="Adjust"],key=lambda x:(-x.strength,x.index,x.token))
    other=[x for x in merged if x.kind!="Adjust"]
    if uncapped:
        selected=adjust+other
    else:
        selected=adjust[:5]
        picked=set()
        for source,slots in (("weak",1),("dictionary",1),("other",reserve)):
            seen=0
            for x in other:
                if source not in x.sources:
                    continue
                if x.token not in picked:
                    selected.append(x)
                    picked.add(x.token)
                seen+=1
                if seen>=slots:
                    break
        selected+=( [x for x in other if x.token not in picked][:20-len(selected)] )
    return selected, merged


def action_set(fi,g,c,query_features,query,reserve,uncapped=False):
    base=fi.base(g,c)
    scale=.9*g*c*fi.amplitude
    stats=fi.assets.stats
    raw=[]
    published=peak_records(base,fi.support,.10)
    pub_idx=np.array([p.index for p in published],dtype=int)
    for k,p in enumerate(fi.primary_peaks):
        i=p.index
        dist=np.abs(pub_idx-i)
        has=bool(len(dist) and dist.min()<=4)
        # Separate the registered observed donor component only.
        part=scale*fi.parts[k]
        if not part[i]>0:
            continue
        if has:
            kind="Adjust"
            pub=published[int(dist.argmin())]
            strength=pub.prominence
        elif p.prominence<.10 and RAMAN[i]>=374:
            kind="Revive"
            strength=p.prominence
        else:
            continue
        src="weak" if p.prominence<.1 else "primary"
        raw.append(Center(i,kind,{src},strength,p.width,int(stats.support[i]),float(stats.prior[i]),
                          f"p{fi.donor_index}.{i}",part,{str(fi.donor_index)}))
    for src,i,strength,tok,record in fi.extra:
        if RAMAN[i]<374 or not fi.support[i] or (len(pub_idx) and np.min(abs(pub_idx-i))<=4):
            continue
        raw.append(Center(i,"Insert",{src},strength,stats.widths[i],int(stats.support[i]),
                          float(stats.prior[i]),tok,None,{record}))
    selected,merged=select_centers(raw,reserve,uncapped)
    feat,atoms=[],[]
    weak_heights={q.index:q.prominence for q in peak_records(base,fi.support,0.)} if any(p.kind=="Revive" for p in selected) else {}
    for p in selected:
        idx=p.index
        local=foundation_local(base,fi.support,idx)
        irfeat=query_features.local(RAMAN[idx])
        b=band(RAMAN[idx])
        if p.kind=="Adjust":
            triples=[(level,(a-1)*p.part[idx],(a-1)*p.part) for level,a in enumerate((0.,.35,.70,1.35))]
        elif p.kind=="Revive":
            # Local height already present above the same donor component's baseline.
            height=p.part[idx]
            actual=weak_heights.get(idx,0.)
            triples=[(level,h-actual,((h-actual)/height)*p.part) for level,h in enumerate(stats.heights[b]) if h>actual]
        else:
            triples=[(level,h,profile(idx,h,p.width,fi.support)) for level,h in enumerate(stats.heights[b]) if h>0]
        for lvl,h,delta in triples:
            source=tuple(sorted(p.sources))
            a=Atom(p.kind,lvl,idx,f"{p.kind}.{p.token}.{lvl}",source,p.width,float(h),p.support_species,
                   p.prior,delta,p.token)
            f=np.zeros(64)
            f[("Adjust","Revive","Insert").index(p.kind)]=1
            f[3:6]=[bool({"primary","weak"}&p.sources),"dictionary" in p.sources,"other" in p.sources]
            f[6:12]=[lvl,a.center,a.width,a.height,a.support_species,a.prior]
            f[12:20]=local
            f[20:]=irfeat
            feat.append(f)
            atoms.append(a)
    if not uncapped and (len(selected)>20 or len(atoms)>65):
        raise AssertionError("Candidate or action budget exceeded")
    info=dict(before=[(p.index,p.kind,tuple(sorted(p.sources))) for p in merged],
              after=[(p.index,p.kind,tuple(sorted(p.sources))) for p in selected],
              published=[int(x) for x in pub_idx],
              primary=fi.donor_index,other_rows=fi.other_rows)
    return ActionSet(base,fi.support,atoms,feat,query,fi.donor_ir,info)

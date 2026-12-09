"""Lossless, scope-specific interchange of CPU-built query inputs and signed supervision."""
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from filelock import FileLock
from specbridge_v2.train import put_npz
from .training import Example,KINDS


class CachedAtom(NamedTuple):
    kind: str
    level: int
    center: float


@dataclass
class CachedItem:
    features: np.ndarray
    query: np.ndarray
    donor: np.ndarray
    atoms: list


def cached_examples(run,seed,fold,foundation,reserve,data,rows,builder):
    mask=np.zeros(len(data.ids),bool)
    mask[rows]=True
    name=f"fold{fold}-"+np.packbits(mask).tobytes().hex()+".npz"
    directory=Path(run)/"training_inputs_v1"/f"seed-{seed}"/foundation/f"reserve{reserve}"
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/name
    with FileLock(str(path)+".lock"):
        if not path.exists():
            examples=builder(rows,fold)
            items=[e.item for e in examples]
            arrays=dict(fit_rows=rows,fit_ids=data.ids[rows],index=np.asarray([e.index for e in examples]),
                       species=np.asarray([e.species for e in examples]),weight=np.asarray([e.weight for e in examples]),
                       q=np.stack([i.query for i in items]),d=np.stack([i.donor for i in items]),
                       count=np.array([len(i.atoms) for i in items]),f=np.concatenate([i.features for i in items]),
                       y=np.concatenate([e.labels for e in examples]),
                       atom=np.array([(KINDS[a.kind],a.level,a.center) for item in items for a in item.atoms]).reshape(-1,3))
            put_npz(path,arrays)
            return examples
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    if not np.array_equal(a["fit_ids"],data.ids[rows]) or not np.array_equal(a["fit_rows"],rows):
        raise ValueError("Action-supervision cache fitting population differs")
    if not np.array_equal(data.species[a["index"]],a["species"]):
        raise ValueError("Action-supervision identity mismatch")
    kinds={i:k for k,i in KINDS.items()}
    start=0
    examples=[]
    for j, n in enumerate(a["count"]):
        block=slice(start,start+n)
        atoms=[CachedAtom(kinds[int(kind)],int(level),float(cm)) for kind,level,cm in a["atom"][block]]
        example=Example(int(a["index"][j]),str(a["species"][j]),
                        CachedItem(a["f"][block],a["q"][j],a["d"][j],atoms),
                        a["y"][block],float(a["weight"][j]))
        examples.append(example)
        start+=n
    return examples

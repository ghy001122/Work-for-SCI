"""NumPy donor-bank adapter for the 16-field SpectroFlow bc5a4c9 family.

Call adapt_bank once per raw input block before any fitted transforms. This
changes the model input schema, not the panel, graph support or legal actions.
"""
import numpy as np

SCHEMA = "bank_rates_v1"


def scope_mask(fit_species_columns, width, *, excluded=()):
    """Distinct eligible species columns from the actual fit pool.

    IDs are GLOBAL panel column indices, not specimen IDs. Optional excluded
    indices are a split check, never used to silently trim existing candidates.
    """
    if not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError("invalid panel width")
    mask = np.zeros(width, bool)
    for seq, is_fit in [(fit_species_columns, True), (excluded, False)]:
        a = np.asarray(seq)
        if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
            raise ValueError("expected 1-D integer panel column IDs")
        if not a.size:
            continue
        if a.min() < 0 or a.max() >= width:
            raise ValueError("species column outside the panel")
        if is_fit:
            mask[a] = True
        elif mask[a].any():
            raise ValueError("fit and excluded species overlap; rebuild upstream")
    if not mask.any():
        raise ValueError("empty fitted donor scope")
    return mask


def adapt_bank(raw, eligible):
    """Return a shallow copy with a NEW family array. Other fields are shared.

    eligible: bool [S] for one scope or [N,S] for already-mixed scopes.
    panel: {-1,0,1} [N,K,S], where zero denotes unknown or out of scope.
    family: float [N,H,K,16]; valid: bool [N,H,K].
    No observation labels, specimen ID, condition or query identity needed.
    """
    f, v = np.asarray(raw["family"]), np.asarray(raw["valid"])
    p, m = np.asarray(raw["panel"]), np.asarray(eligible)
    if f.ndim != 4 or f.shape[-1] != 16 or f.dtype.kind != "f":
        raise ValueError("expected raw float family width 16; do not adapt twice")
    n, h, k = f.shape[:3]
    if v.shape != (n,h,k) or v.dtype.kind != "b":
        raise ValueError("valid mask mismatch")
    if p.ndim != 3 or p.shape[:2] != (n,k) or not np.isin(p, (-1,0,1)).all():
        raise ValueError("invalid signed incidence panel")
    if m.dtype.kind != "b" or m.shape not in [(p.shape[-1],), (n,p.shape[-1])]:
        raise ValueError("explicit eligible species mask required")
    m = np.broadcast_to(m, (n,p.shape[-1]))
    total = m.sum(-1, keepdims=True)
    if (total == 0).any():
        raise ValueError("one or more rows have no fitted donor species")
    if ((p != 0) & ~m[:,None,:]).any():
        raise ValueError("panel evidence outside fitted donor scope")
    hits, seen = (p > 0).sum(-1), (p != 0).sum(-1)
    for c, source in [(7,hits), (8,seen)]:
        if np.any(v & (f[...,c] != source[:,None,:])):
            raise ValueError("raw counts mismatch; check schema and row alignment")
    result = np.empty((*v.shape,17), dtype=f.dtype)
    result[...,:16] = f
    for channel, field in [(7, hits / np.maximum(seen,1)),
                           (8, seen / total), (16, seen == 0)]:
        result[...,channel] = np.where(v,field[:,None,:],0.)
    return {**raw, "family":result}


def stage_a_summary(family, summary):
    """Use after stagea._graph. Works on torch tensors without importing torch."""
    if family.shape[-1] != 17 or summary.shape[-1] != 4:
        raise ValueError("expected bank_rates_v1 and the original graph summary")
    # Original fields 0,1,3 duplicate coverage or inject unscaled counts.
    return summary[...,2:3]

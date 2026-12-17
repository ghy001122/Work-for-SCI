"""Continuous-segment geometry and the frozen evaluation assignment."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, peak_widths

RAMAN = np.arange(180., 1430., 2.)
IR = np.arange(374., 4002., 2.)
RAMAN_EDGES = np.array([180, 374, 550, 800, 1000, 1200, 1428])


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def band(nu):
    return int(np.clip(np.searchsorted(RAMAN_EDGES[1:], nu, side="right"), 0, 5))


@dataclass(frozen=True)
class Peak:
    index: int
    prominence: float
    width: float
    left: int
    right: int


def segment_indices(signal, threshold, gap=4):
    """Exact separation of reference_metrics._peak_centres; stable height tie."""
    ix, props = find_peaks(signal, prominence=threshold)
    if len(ix) < 2 or np.min(np.diff(ix)) >= gap:
        return ix, props
    blocked = np.zeros(len(signal), bool)
    keep = np.zeros(len(ix), bool)
    for pos in np.argsort(-signal[ix], kind="stable"):
        j = ix[pos]
        if not blocked[j]:
            keep[pos] = True
            blocked[max(0, j-gap+1):j+gap] = True
    return ix[keep], {k: v[keep] for k, v in props.items()}


def peak_records(y, mask, threshold):
    records = []
    for left, right in spans(mask):
        z = y[left:right]
        ix, props = segment_indices(z, threshold)
        if len(ix):
            widths = 2*peak_widths(z, ix, rel_height=.5)[0]
            for j, w, h, l, r in zip(ix, widths, props["prominences"], props["left_bases"], props["right_bases"]):
                records.append(Peak(int(left+j), float(h), float(w), int(left+l), int(left+r)))
    return records


def component_parts(y, observed, peaks):
    """Separate nonnegative observed peaks without assigning the underlying baseline.

    Responsibilities are confined to prominence bases and split overlapping
    positive signal proportionally. The complement is the unchanged background.
    """
    parts = np.zeros((len(peaks), len(y)), dtype=float)
    for k, peak in enumerate(peaks):
        lo, hi = peak.left, peak.right+1
        ids = np.arange(lo, hi)
        baseline = y[peak.index] - peak.prominence
        shape = np.exp(-.5*((ids-peak.index)/max(1., peak.width/2.35482/2))**2)
        parts[k,lo:hi] = np.minimum(np.maximum(y[lo:hi]-baseline, 0), peak.prominence*shape)
    if len(peaks):
        total = parts.sum(0)
        available = np.maximum(y,0)
        scale = np.divide(available, total, out=np.ones(len(y)), where=total>available)
        parts *= np.minimum(scale, 1)*observed
    return parts


def profile(index, height, width, mask, eta=.40):
    if not mask[index] or not np.isfinite(width) or width<=0:
        raise ValueError("Insert requires a supported centre and positive FWHM")
    segment = next((l,r) for l,r in spans(mask) if l<=index<r)
    l,r = segment
    t = np.abs((RAMAN[l:r]-RAMAN[index])/width)
    shape = (1-eta)*np.exp(-4*np.log(2)*t*t)+eta/(1+4*t*t)
    shape *= np.where(t<=2,1.,np.where(t<3,.5*(1+np.cos(np.pi*(t-2))),0.))
    out = np.zeros(len(mask))
    out[l:r] = height*shape
    return out


class Truth:
    """Supervision/score only. Never stored in a query-side action set."""
    def __init__(self, y, mask):
        self.y, self.mask = np.asarray(y, float), np.asarray(mask, bool)
        self.sections = [(l,r,segment_indices(self.y[l:r],.10)[0]+l) for l,r in spans(self.mask)]
        if not self.mask.any():
            raise ValueError("Cannot score without target support")

    def evaluate(self, pred, details=False):
        hits, unmatched = [], []
        for l,r,truth in self.sections:
            peaks = segment_indices(np.asarray(pred[l:r],float), .10)[0]+l
            used = np.zeros(len(peaks), bool)
            if len(truth) and len(peaks):
                distances = np.abs(truth[:,None]-peaks[None,:])
                rr,cc = linear_sum_assignment(np.where(distances<=4,distances/4.,min(distances.shape)+1.))
                ok = distances[rr,cc]<=4
                used[cc[ok]] = True
                hits.extend((int(RAMAN[t]), int(RAMAN[p])) for t,p in zip(truth[rr[ok]],peaks[cc[ok]]))
            unmatched.extend(RAMAN[peaks[~used]].astype(int))
        rmse2 = np.square(np.asarray(pred[self.mask], float)-self.y[self.mask]).mean()
        counts = np.array([len(hits),len(unmatched),rmse2], dtype=float)
        return (counts, hits, unmatched) if details else counts

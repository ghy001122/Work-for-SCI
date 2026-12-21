"""SpectroFlow-ID+ physical action bank. One input view, six exclusive slots.

All coordinates are cm^-1 except anchor *indices*, i.e. keys in keep_prob.
No target, target mask, class name, held-out gallery or stress tag is accepted.
Geometry follows abdaf14's omega_kit/physics.py and frozen_geometry.py. SUP
uses the original single-component probe. One full-axis edit cannot guarantee
a score-domain FP reduction; the evaluator must re-detect and re-match.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from scipy.signal import find_peaks, peak_widths

if __package__:
    from .dfine_shift import Shift, STEPS, choose_shift
else:
    from dfine_shift import Shift, STEPS, choose_shift

AXIS = np.arange(180., 1430., 2.)
AXIS.setflags(write=False)
NAMES = ("K", "T_safe", "SUP_1", "ADD_1", "ADD_2", "ADD_3")


def _spectrum(y):
    y = np.asarray(y, dtype=np.float32)
    if y.shape != AXIS.shape or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("require one nonnegative finite 625-point spectrum")
    return y


def _peaks(y):
    # Applying scipy distance directly changes the height-tie policy.
    ix, prop = find_peaks(y, prominence=.10)
    if ix.size > 1 and np.min(np.diff(ix)) < 4:
        blocked = np.zeros(len(y), bool)
        keep = np.zeros(len(ix), bool)
        for j in np.argsort(-y[ix], kind="stable"):
            i = ix[j]
            if not blocked[i]:
                keep[j] = True
                blocked[max(0, i-3):i+4] = True
        ix = ix[keep]
        prop = {k: v[keep] for k, v in prop.items()}
    return ix, prop


def peak_indices(y):
    return _peaks(_spectrum(y))[0]


def component_parts(s):
    """Return (indices,prominences,parts). Parts are positive, column sums ≤ S."""
    s = _spectrum(s)
    ix, p = _peaks(s)
    prom = p["prominences"]
    parts = np.zeros((len(ix), len(s)))
    if not len(ix):
        return ix, prom, parts
    widths = peak_widths(s, ix, rel_height=.5)[0]
    for j, i in enumerate(ix):
        lo, hi = p["left_bases"][j], p["right_bases"][j]+1
        background = s[i] - float(prom[j])
        shape = np.exp(-.5*((np.arange(lo, hi)-i)/max(1., widths[j]/2.35482))**2)
        parts[j, lo:hi] = np.minimum(np.maximum(s[lo:hi]-background, 0), prom[j]*shape)
    total = parts.sum(0)
    scale = np.divide(s, total, out=np.ones(len(s)), where=total>s)
    return ix, prom, parts * np.minimum(scale, 1.)


@dataclass(frozen=True, eq=False)
class Suppression:
    index: int
    prominence: float
    spectrum: np.ndarray


def sup_pool(s, *, isolation_cm=0.):
    """All admissible one-peak suppressions, before using learned keep scores.

    Isolation defaults to unchanged full-axis detections except the target.
    Positive isolation_cm adds an optional strict spacing criterion.
    """
    if not np.isfinite(isolation_cm) or isolation_cm < 0:
        raise ValueError("invalid isolation distance")
    s = _spectrum(s)
    ix, prom, parts = component_parts(s)
    old = set(ix)
    if len(ix) < 2:
        return ()
    candidates = []
    for j, i in enumerate(ix):
        if prom[j] >= .18 or np.min(np.abs(AXIS[ix[ix != i]] - AXIS[i])) <= isolation_cm:
            continue
        y = (s - .75*parts[j]).astype(np.float32)
        if set(peak_indices(y)) == old - {i}:
            candidates.append(Suppression(int(i), float(prom[j]), y))
    return tuple(candidates)


@dataclass(frozen=True, eq=False)
class Line:
    family: int
    center: float
    width: float
    height: float
    score: float                 # within-ADD score before displacement
    probs: Optional[Sequence[float]] = None   # 17 residual bins + null


@dataclass(frozen=True, eq=False)
class Render:
    spectrum: np.ndarray
    detected: float


def _render(s, old, center, width, height, cap):
    if not (180. <= center <= 1428. and width > 0 and 0 < height <= cap):
        return None
    t = np.abs((AXIS-float(center))/float(width))
    k = (.4/(1+4*t*t)+.6*np.exp(-4*np.log(2.)*t*t)) * (
        .5+.5*np.cos(np.pi*np.clip(t-2., 0., 1.)))
    if k.max() <= 0:
        return None
    k /= max(1.e-20, k.sum())
    line = float(height)*k/k.max()
    y = (s+line).astype(np.float32)
    new = set(peak_indices(y))
    if len(new) != len(old)+1 or not old < new:
        return None
    detected = float(AXIS[next(iter(new-old))])
    return Render(y, detected) if abs(detected-center) <= 8. else None


def render_line(s, center, width, height, cap):
    """Re-render one candidate. Reject instead of clipping out-of-cap lines."""
    s = _spectrum(s)
    if not np.isfinite([center, width, height, cap]).all() or cap <= 0:
        raise ValueError("nonfinite parameters or invalid fold-only amplitude cap")
    return _render(s, set(peak_indices(s)), center, width, height, cap)


@dataclass(frozen=True, eq=False)
class Addition:
    line: Line
    template: Render
    shifted: Render
    shift: Shift

    @property
    def center(self):
        return self.line.center + self.shift.step


def add_pool(s, lines, *, cap, shift_options=None):
    """One unshifted preselection per family. Retain all families before top-3.

    Gap competition is downstream of the full preselection. The first entry,
    independent of routing, can be logged for the fixed-family shift test.
    """
    s = _spectrum(s)
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("supply the allowed training-role cap")
    old = set(peak_indices(s))
    opts = {} if shift_options is None else dict(shift_options)
    result = []
    families = set()
    for x in sorted(lines, key=lambda item: -float(item.score)):
        if (not isinstance(x.family, (int, np.integer)) or x.family < 0
                or not np.isfinite([x.score, x.center, x.height, x.width]).all()):
            raise ValueError("invalid ADD proposal")
        if x.family in families:
            continue
        base = _render(s, old, x.center, x.width, x.height, cap)
        if base is None:
            continue
        families.add(x.family)
        renders = {0: base}
        # The zero-only pass skips eight full re-renders when the gate is closed.
        shift = choose_shift(x.center, {0: base.detected}, x.probs, **opts)
        if shift.reason == "geometry_or_risk":
            for step in STEPS:
                if step:
                    r = _render(s, old, x.center+step, x.width, x.height, cap)
                    if r is not None:
                        renders[step] = r
            shift = choose_shift(x.center, {d: r.detected for d, r in renders.items()},
                                 x.probs, **opts)
        result.append(Addition(x, base, renders[shift.step], shift))
    return tuple(result)


@dataclass(frozen=True, eq=False)
class Action:
    name: str
    source: str
    removed: tuple = ()
    added: tuple = ()
    addition: Optional[Addition] = None
    aliases: tuple = ()


@dataclass(frozen=True, eq=False)
class Menu:
    spectra: np.ndarray         # [6,625] invalid slots zero-filled, apply allowed
    templates: np.ndarray       # same actions, ADD displacement reset
    allowed: np.ndarray         # bool [6]
    actions: tuple
    preselected: Optional[Addition]  # pre-motion rank #1 even when not released
    n_families: int
    n_sup: int
    noise_eligible: bool
    third_choices: tuple = ()
    third_objects: tuple = ()

    @property
    def valid(self):
        return self.allowed


def build_menu(s, *, cap, t0=None, r2=None, allow_noise=False, t_scores=None,
               keep_prob=None, lines=(), shift_options=None, isolation_cm=0., reserve=None, trace_third=False):
    """Construct K / T_safe / SUP_1 / ADD_1..3, always rendered from S.

    t0 maps other expert names to spectra; r2 is passed separately. Only an
    explicit bool from the observable OptiQual gate can exempt R2 from original
    coordinate retention. The gate grants eligibility, never automatic release.
    t_scores maps expert names (including 'R2') to T-internal utilities, default
    zero. R2 has tie priority when the gate is on. keep_prob maps every legal
    SUP anchor index to its predicted retention probability, None disables SUP.
    """
    s = _spectrum(s)
    if not isinstance(allow_noise, (bool, np.bool_)):
        raise TypeError("expected an explicit boolean OptiQual decision")
    if allow_noise and r2 is None:
        raise ValueError("R2 required when OptiQual grants an exception")
    old = set(map(int, peak_indices(s)))
    spectra = np.zeros((6, len(AXIS)), np.float32)
    templates = np.zeros_like(spectra)
    actions = [None]*6

    def duplicate(y):
        return any(a is not None and np.array_equal(spectra[j], y)
                   for j, a in enumerate(actions))

    def put(j, y, source, addition=None, aliases=()):
        new = set(map(int, peak_indices(y)))
        actions[j] = Action(NAMES[j], source, tuple(sorted(old-new)),
                            tuple(sorted(new-old)), addition, aliases)
        spectra[j] = y
        templates[j] = addition.template.spectrum if addition is not None else y

    put(0, s, "S")
    sup = sup_pool(s, isolation_cm=isolation_cm)
    if keep_prob is not None and sup:
        try:
            probs = {p.index: float(keep_prob[p.index]) for p in sup}
        except (KeyError, IndexError) as exc:
            raise ValueError("missing keep probability on a legal SUP anchor") from exc
        if not all(0 <= q <= 1 for q in probs.values()):
            raise ValueError("invalid SUP probability")
        choice = min(sup, key=lambda p: (probs[p.index], p.prominence, p.index))
        put(2, choice.spectrum, "SUP_1")

    alternatives = []
    experts = {} if t0 is None else dict(t0)
    if "R2" in experts:
        raise ValueError("pass R2 via the dedicated r2 argument")
    if r2 is not None:
        experts["R2"] = r2
    scores = {} if t_scores is None else t_scores
    noise_eligible = False
    for name, y in experts.items():
        y = _spectrum(y)
        new = set(map(int, peak_indices(y)))
        noise = bool(allow_noise and name == "R2")
        if not new or (not noise and not old <= new) or duplicate(y):
            continue
        noise_eligible |= noise
        score = float(scores.get(name, 0.))
        if not np.isfinite(score):
            raise ValueError("nonfinite T score")
        alternatives.append((score, noise, str(name), y))
    if alternatives:
        score, noise, name, y = max(alternatives, key=lambda row: row[:2])
        aliases = tuple(n for _, _, n, z in alternatives if np.array_equal(y, z))
        put(1, y, "T_noise" if noise else "T0:"+name, aliases=aliases)

    pool = add_pool(s, lines, cap=cap, shift_options=shift_options)
    chosen = []
    choices = objects = ()
    # First two positions by recovery rank. Optional final position by the
    # predicted retrieval margin among remaining physically distinct families.
    remaining = list(pool)
    for slot in (3,4,5):
        remaining = [q for q in remaining if not duplicate(q.shifted.spectrum)
                     and all(abs(q.center-z)>16. for z in chosen)]
        if not remaining:break
        if slot==5 and trace_third:
            choices=tuple(q.shifted.spectrum for q in remaining)
            objects=tuple(remaining)
        if slot==5 and reserve is not None:
            def key(q):
                a=q.line
                v=float(reserve[(a.family,a.center,a.width,a.height)])
                if not np.isfinite(v):raise ValueError('invalid retrieval reserve')
                return v
            candidate=max(remaining,key=key)

        else:
            candidate=remaining[0]
        put(slot, candidate.shifted.spectrum, "ADD", candidate)
        chosen.append(candidate.center)
    allowed = np.array([a is not None for a in actions], bool)
    return Menu(spectra, templates, allowed, tuple(actions), pool[0] if pool else None,
                len(pool), len(sup), noise_eligible, choices, objects)


def select(menu, logits):
    """Choose a unique positive maximum over legal actions. K wins ties."""
    z = np.asarray(logits, dtype=float)
    if z.shape != (6,) or z[0] != 0. or not np.isfinite(z[menu.allowed]).all():
        raise ValueError("expected six finite legal utilities with K=0")
    winners = np.flatnonzero(menu.allowed & (z == z[menu.allowed].max()))
    return int(winners[0]) if len(winners) == 1 else 0

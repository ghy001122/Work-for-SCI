"""Queue inclusion function from the study; inputs come from the current seals."""
import numpy as np
SLOTS = 10

def ensure(ok, problem):
    if not ok:
        raise ValueError(problem)


def inclusion(risk, eligible):
    """Expected top-10 inclusion. Equal scores at the cutoff share remaining slots."""
    slots = min(SLOTS, int(eligible.sum()))
    w = np.zeros(len(risk), float)
    if slots:
        edge = np.sort(risk[eligible])[-slots]
        w[eligible & (risk > edge)] = 1.
        tied = eligible & (risk == edge)
        w[tied] = (slots - w.sum()) / tied.sum()
    ensure(np.isclose(w.sum(), slots) and (w >= 0).all() and (w <= 1).all(), 'Invalid queue')
    return w

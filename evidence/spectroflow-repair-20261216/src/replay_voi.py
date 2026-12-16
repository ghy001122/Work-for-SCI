"""Check four frozen heads, then rebuild G5 including intervals and deletion diagnostics."""
import csv
from itertools import zip_longest

import voi_core as v
import numpy as np
import voi_score


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = v.read(v.V / "evaluation.npz")
    for f in range(4):
        z = v.read(v.S / f"predictions/voi/priority{f}.npz")
        for name, a in z.items():
            np.testing.assert_array_equal(a, data[name][data["fold"] == f])
        outputs = v.numpy_head(v.read(v.V / f"head{f}.npz"), z["X"])
        for name, a in outputs.items():
            np.testing.assert_allclose(a, z[name], atol=2e-6, rtol=2e-6)
    print("Matched stored priorities for all four heads.")
    result = voi_score.all_rows(data)
    assert len(result["voi"]) == 480
    for name, rows in result.items():
        worst = 0
        with (v.T / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fp:
            for idx, (ref, actual) in enumerate(zip_longest(csv.DictReader(fp), rows)):
                assert ref is not None and actual is not None
                assert ref.keys() == actual.keys(), (name, idx)
                for k, a in actual.items():
                    b = ref[k]
                    if ("" if a is None else str(a)) == b:
                        continue
                    delta = abs(float(a) - float(b))
                    assert delta < 1e-8, (name, idx, k, a, b)
                    worst = max(delta, worst)
        print(name, len(rows), "rows. Maximum absolute error", worst)


if __name__ == "__main__":
    main()

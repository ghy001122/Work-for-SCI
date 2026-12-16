"""Read compressed public predictions. Repeated spectra are stored once per row."""
import io
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEALED = json.loads((ROOT / "SEALED.json").read_text(encoding="utf-8-sig"))["archives"]


def load_prediction(name):
    if name not in SEALED:
        raise KeyError(name)
    folder = ROOT / "predictions"
    original = folder / (name + ".npz")
    if original.is_file():
        with np.load(original, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    with np.load(folder / (name + ".compact.npz"), allow_pickle=False) as z:
        anchor = z["S"]
        output = {}
        for field in z["order"].tolist():
            if field in z:
                output[field] = z[field]
            else:
                a = anchor.copy()
                a[z["idx_" + field]] = z["rows_" + field]
                output[field] = a
    return output


def verify():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    n = exact = 0
    index = json.loads((ROOT / "archive_index.json").read_text(encoding="utf-8"))
    assert index.keys() == SEALED.keys()
    for name, meta in SEALED.items():
        data = load_prediction(name)
        assert data["Repair"].shape == (meta["count"], 625)
        assert int((data["pick_Repair"] >= 0).sum()) == meta["changed"]
        n += len(data["i"])
        check = hashlib.sha256()
        for k, a in data.items():
            for buf in (k.encode(), a.dtype.str.encode(), str(a.shape).encode(), a.tobytes(order="C")):
                check.update(len(buf).to_bytes(8, "big"))
                check.update(buf)
        assert check.hexdigest() == index[name]["array_sha256"], name
        tmp = io.BytesIO()
        np.savez_compressed(tmp, **data)
        exact += hashlib.sha256(tmp.getvalue()).hexdigest() == meta["sha256"]
    print("All arrays verified for", len(SEALED), "archives and", n, "rows including repeated inner views.")
    print("Byte-identical NPZ re-encodings:", exact, "/", len(SEALED))
    if exact != len(SEALED):
        print("Container encoding differs. Array hashes passed. Compare NumPy and zlib versions.")
    return exact


if __name__ == "__main__":
    verify()

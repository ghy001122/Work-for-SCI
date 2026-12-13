"""CPU inference from the archived operator bank. Does not load query Raman targets."""
import json
from pathlib import Path
import numpy as np
import torch
from core import Router, hard, transform, ruleidx
from engine import predict

ROOT = Path(__file__).resolve().parents[1]


def config(stem):
    return json.loads((ROOT / 'configs' / (stem + '.json')).read_bytes())


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    results = []
    for f in range(5):
        lock = config(f'lock{f}')
        for role in ('neural', 'mlp'):
            ck = torch.load(ROOT / 'checkpoints' / f'f{f}_{role}_final.pt',
                            map_location='cpu', weights_only=True)
            if (ck['rule'] != lock['rule'] or ck['recipe'] != lock[role]['recipe']
                    or ck['epoch'] != lock[role]['epoch']):
                raise ValueError(f'checkpoint/lock mismatch: {f}/{role}')
            model = Router(**ck['recipe'])
            model.load_state_dict(ck['weights'], strict=True)
            model.eval()
            for p, point in enumerate(('fp130', 'fp100')):
                name = f'pub{f}_{p}' if f < 4 else f'pubext{p}'
                with np.load(ROOT / 'cache' / (name + '.npz'), allow_pickle=False) as src:
                    # Do not pass archived scores, selected experts or targets to the router.
                    keys = ('x', 'ys', 'sig', 'support', 'legal', 'op', 'donor', 'glob')
                    z = {k: src[k] for k in keys}
                    z['r'] = ruleidx(z, ck['rule'])
                    np.testing.assert_array_equal(z['r'], src['r'])
                    batch, _ = transform(z, ck['rule'], 'cpu', ck['stats'])
                    scores, local, context = predict(model, batch)
                    for suffix, v in (('_s', scores), ('_local', local), ('_ctx', context)):
                        np.testing.assert_allclose(v, src[role + suffix], rtol=1e-5, atol=1e-5)
                    cal = config(f'cal{f}_{p}')
                    if f < 4:
                        with np.load(ROOT.parent / 'rpa-former-20261212/cache/inputs2026.npz',
                                     allow_pickle=False) as registry:
                            ii = src['i']
                            np.testing.assert_array_equal(registry['fold'][ii], f)
                            halves = registry['half'][ii].astype(int)
                    else:
                        halves = np.zeros(len(src['ids']), dtype=int)
                        cal = [cal['cal']]
                    tau = np.array([float(cal[h][role]['tau']) for h in halves])
                    np.testing.assert_array_equal(tau, src[role + '_tau'])
                    preferred, chosen = hard(z, scores, tau)
                    np.testing.assert_array_equal(preferred, src[role + '_j'])
                    np.testing.assert_array_equal(chosen, src[role])
                    row = np.arange(len(chosen))
                    spectra = z['ys'][row, chosen]
                    if f == 4:
                        np.testing.assert_array_equal(spectra, src['spectrum_' + role])
                    results.append(dict(fold=f, role=role, point=point, decisions=len(row),
                                        switches=int((chosen != z['r']).sum()),
                                        changed_spectra=int(np.any(spectra != z['ys'][row,z['r']], axis=1).sum()),
                                        max_score_error=float(np.abs(scores - src[role + '_s']).max())))
    n = sum(r['decisions'] for r in results)
    if n != (800 + 394) * 2 * 2:
        raise ValueError(f'Unexpected decision count: {n}')
    print(json.dumps(dict(decisions=n, mismatch=0, torch=torch.__version__, panels=results), indent=2))


if __name__ == '__main__':
    main()

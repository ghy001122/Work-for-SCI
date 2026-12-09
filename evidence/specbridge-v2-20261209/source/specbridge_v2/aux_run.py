"""Run one registered V2 side experiment. Call from the V2 checkout."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['cohort','cohort-evidence','theory','theory-check','risk-old','observations','risk-refresh','cost-final','surgery','surgery-points','teachers','teacher-smoke','summary'])
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--fold', type=int, choices=range(4))
    p.add_argument('--arm')
    p.add_argument('--sprint1', type=Path, default=Path(os.getenv('SBV2_SPRINT1','runs/autodl/sbx-sprint1-v2-20261208-evidence/sprint1')))
    p.add_argument('--m2', type=Path, help='Same M2 parent for all nine instances of this fold')
    p.add_argument('--registry', type=Path, help='Optional curator-provided contact/structure evidence')
    a = p.parse_args()
    if a.action in ('surgery','teachers') and (a.fold is None or not a.arm):
        p.error('surgery/teachers need --arm and --fold')
    base = a.out / 'aux' / f'seed-{a.seed}' / a.action
    if a.arm:
        base /= a.arm
    if a.fold is not None:
        base /= f'fold{a.fold}'
    base.mkdir(parents=True, exist_ok=True)
    a.dest = base
    if (base/'DONE.json').is_file():
        print('reusing completed',base,flush=True)
        return
    modules = {'surgery':'surgery','teachers':'teachers','teacher-smoke':'teachers','theory':'theory','theory-check':'theory',
               'observations':'windows','risk-refresh':'windows','cost-final':'windows','summary':'summary','surgery-points':'summary'}
    run = getattr(importlib.import_module('specbridge_v2.aux_'+modules.get(a.action,'cpu')),a.action.replace('-','_'))
    try:
        result = run(a)
    except FileNotFoundError as e:
        (base/'DEPENDENCY.json').write_text(json.dumps(dict(reason=str(e),action=a.action),ensure_ascii=False),encoding='utf8')
        print('DEPENDENCY',e,file=sys.stderr,flush=True)
        raise
    pending = base/'DONE.pending'
    pending.write_text(json.dumps(dict(argv=sys.argv[1:],result=result),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    pending.replace(base/'DONE.json')
    print('COMPLETED',base,flush=True)


if __name__ == '__main__':
    main()

"""Rebuild the public PhySpec-Bridge endpoints and paired confirmation from frozen spectra."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def replay(root, output):
    import numpy as np
    import pandas as pd

    public = root / 'evidence/physpec-bridge-20261209'
    previous = root / 'evidence/specbridge-v2-20261209'
    sys.path.insert(0, str(public / 'source'))
    os.environ.pop('SPB_V2_BASELINES', None)
    from physpec_bridge.offline import (
        archive_manifest, classify, expected_manifest, score_spectra, side_tables,
        verify_direction_rows, verify_registration, verify_rows,
    )
    from physpec_bridge.offline_calibration import directions, read
    from physpec_bridge.offline_confirmation import verify_confirmation
    from physpec_bridge.report import BUDGETS, Roster, write_json, write_table
    from physpec_bridge.report_arm import read_folds
    from physpec_bridge.report_replay import archive_order

    run = public / 'result'
    archive = previous / 'execution'
    bundle = previous / 'kit/inputs/anchor_only'
    roster = Roster(bundle)
    lock = json.loads((run / 'lock_physpec.json').read_text(encoding='utf8'))
    verify_registration(run, archive)
    historical = archive_manifest(archive)
    for key, paths in historical.items():
        historical[key] = tuple(
            path if path is None or path.is_file() else public/'archive'/path.relative_to(archive)
            for path in paths
        )
    expected = expected_manifest(lock, historical)
    names = ['race_live', 'baseline_physics', 'baseline_physics_si']
    groups = {name: read(run / (name + '.csv')).groupby(['seed', 'arm', 'point']) for name in names}
    if set(groups['race_live'].groups) != expected:
        raise ValueError('Published method, seed and workpoint roster differs from the registered study')
    froc = read(run / 'froc.csv')
    groups['froc'] = froc[froc.path == 'fixed_spectrum'].groupby(['seed', 'arm', 'point'])
    calibration = []
    endpoints = []
    data = {}
    for seed, arm in sorted({(seed, arm) for seed, arm, _ in expected}):
        points = sorted(point for s, name, point in expected if (s, name) == (seed, arm))
        archived = arm.startswith('archive_')
        arrays = {}
        if archived:
            for point in points:
                original, swap = historical[seed, arm, point]
                arrays[point] = {'pred': archive_order(roster, original)}
                if swap is not None:
                    arrays[point]['swap'] = archive_order(roster, swap)
        else:
            for point in points:
                arrays[point] = read_folds(run, seed, arm, point, roster)
                required = {'pred', 'swap'}
                if classify(arm) != 'classic':
                    required.update({'no_action_same_cg', 'no_action_c1_same_g'})
                if required - arrays[point].keys():
                    raise ValueError(f'Missing paired spectra for {seed}/{arm}/{point}')
                if arm.startswith('prior_') or '_none' in arm or classify(arm) == 'simple':
                    np.testing.assert_array_equal(arrays[point]['pred'], arrays[point]['swap'])
            folder = run / 'releases' / f'seed-{seed}' / arm
            receipts = directions(folder, roster, classify(arm), arrays)
            calibration.extend(receipts)
            receipt_map = {(v['point'], v['fold'], v['score_half']): v for v in receipts}
        for point, values in arrays.items():
            key = seed, arm, point
            spectra = score_spectra(roster, values)
            data[key] = spectra
            recorded = groups['race_live'].get_group(key)
            verify_rows(spectra, recorded, point)
            if not archived and classify(arm) != 'classic':
                verify_direction_rows(roster, point, values, spectra['pred'][0], recorded, receipt_map)
            # The public snapshot keeps each frozen main/paired spectrum. Diagnostic re-render
            # arrays remain in the full review archive, with their registered curves published.
            side_tables(roster, values, groups, key, point, archived)
            endpoints.append(dict(seed=seed, arm=arm, point=point, **spectra['pred'][1]))
        print(f'Replayed {seed}/{arm}', flush=True)
    checks = verify_confirmation(read(run / 'confirmation.csv'), data, lock, verify_rows)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / 'workpoints.csv', endpoints)
    write_table(output / 'calibration.csv', calibration)
    write_table(output / 'confirmation.csv', checks)
    write_json(output / 'VERIFIED.json', dict(
        verified=True, run='physpec-final-11', method_seed_workpoints=len(endpoints),
        calibration_directions=len(calibration), confirmation_contrasts=len(checks),
        primary_intervals=sum(c['family'] == 'primary' for c in checks),
        mechanism_holm=sum(c['family'] == 'mechanism' for c in checks),
        absolute_tolerance=1e-10, target_species=88, specimens=160,
        replayed=['625-bin main and paired spectra', 'species and macro endpoints',
                  'unrounded budget decisions', '11/11 calibration', 'Q selection',
                  'shape and SI tables', 'fixed-spectrum FROC', 'paired bootstrap and Holm'],
        archived_diagnostics=['event-re-render FROC', 'K1/K2', 'Gaussian replay', 'rawU0'],
    ))
    print(f'Verified {len(endpoints)} workpoints, {len(calibration)} calibration directions and {len(checks)} paired contrasts.', flush=True)
    print(output / 'VERIFIED.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('replayed_physpec'))
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve()
    if args.worker:
        replay(root, output)
    else:
        subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve()),
                        '--worker', '--out', str(output)], cwd=root, check=True)


if __name__ == '__main__':
    main()

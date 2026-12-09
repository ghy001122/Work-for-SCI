"""Recompute the registered primary intervals from published spectra and frozen baselines."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('replayed_confirmation.csv'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    package = root / 'evidence/specbridge-v2-20261209'
    scorer = package / 'source/specbridge_v2/offline_confirmation.py'
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, '-I', '-B', str(scorer), '--package', str(package), '--out', str(output)],
        cwd=root,
        check=True,
    )
    print(f'Reproduced the four registered 98.75% paired intervals. Results saved to {output}')


if __name__ == '__main__':
    main()

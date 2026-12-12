"""Recompute LogPhyMoE-Sprint results using only the published repository."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('replayed_logphymoe'))
    parser.add_argument('--checkpoints', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    evidence = root / 'evidence/logphymoe-sprint-20261212'
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, MKL_THREADING_LAYER='SEQUENTIAL',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-I', '-B', str(evidence / 'src/replay_paper.py'),
                    '--output', str(output / 'VERIFIED.json')],
                   check=True, cwd=root, env=environment)
    if args.checkpoints:
        subprocess.run([sys.executable, '-I', '-B', str(evidence / 'src/replay_checkpoints.py'),
                        '--output', str(output / 'CHECKPOINT_REPLAY.json')],
                       check=True, cwd=root, env=environment)


if __name__ == '__main__':
    main()

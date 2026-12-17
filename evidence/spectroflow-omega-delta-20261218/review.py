"""Offline review driver. All inputs are relative to this directory."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

E = Path(__file__).resolve().parent
O = E/'work/spectroflow_omega'
D = E/'work/spectroflow_delta'
R = O/'continuation_delta'


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument('--models', action='store_true', help='also replay CPU neural inference with PyTorch')
    args.add_argument('--figures', action='store_true', help='also render Delta figures 1-4 and check figure 5')
    args.add_argument('--all', action='store_true', help='include both optional sections')
    a = args.parse_args()
    tasks = [E/'check.py', E/'verify.py', D/'src/check_selection.py', D/'src/eval_replay.py', R/'readout.py']
    if a.models or a.all:
        tasks += [O/'src/replay_selection.py', E/'replay_delta.py', R/'ranks.py',
                  R/'gallery_check/verify.py', R/'review_tools/seed_check.py']
    if a.figures or a.all:
        tasks.append(R/'review_tools/print_figures.py')
    for path in tasks:
        print('>>>', path.relative_to(E), flush=True)
        subprocess.run([sys.executable, '-B', '-I', '-X', 'utf8', str(path)], cwd=E, check=True)
    print(f'PASS | {len(tasks)} review steps. Both archived methods remain below the acceptance criteria.')


if __name__ == '__main__':
    main()

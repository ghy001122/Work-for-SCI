"""Check the recorded baseline inference assets on the already confirmed instance."""
from pathlib import Path
import sys,json
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[1];sys.path.insert(0,str(ROOT))
from scripts.autodl_v2 import remote
query="""for d in /root/autodl-tmp/Work_for_SCI/runs /root/autodl-tmp/Work_for_SCI/contexts /root/autodl-tmp /root/s0*; do if test -d "$d"; then find "$d" -type f \\( -path '*/seed-2026/B/fold_*/epoch_200/model.pth' -o -path '*/seed-2026/B/fold_*/run.json' -o -name 'gpu_upstream_74869bf.py' \\) -print; fi; done | sort -u"""
out=remote(query,capture=True).stdout
(RUN/'logs/stress_B_inventory.txt').write_text(out,encoding='utf8')
print(out[:3500])

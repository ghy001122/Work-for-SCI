"""CPU forward check of the fitted outer models, including all three fixed IR permutations."""
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import Lite,Ranker
from fit import infer,arrays

ROOT=Path(__file__).resolve().parents[1]

class CPUQueries:
    def __init__(self,pack,lib):
        self.p=pack;self.lib=lib
        self.channels=torch.as_tensor(lib['channels'])
        self.ram=torch.as_tensor(lib['donor_raman'],dtype=torch.float32)
        self.mask=torch.as_tensor(lib['donor_mask'],dtype=torch.float32)
    def query(self,ix,p=0):
        j=self.p['indices'][ix] if p==0 else self.p['perm'][ix,p-1]
        return self.channels[j]
    def inputs(self,ix,p=0):
        a=self.p;js=torch.as_tensor(a['donors'][ix],dtype=torch.long)
        return (self.query(ix,p),self.channels[js],self.ram[js],self.mask[js],torch.as_tensor(a['dmask'][ix],dtype=torch.bool),
                torch.as_tensor(a['meta'][ix],dtype=torch.long),torch.as_tensor(a['features'][ix,:,p]))

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=None);args=parser.parse_args()
    torch.set_num_threads(2)
    lib=arrays(ROOT/'cache/internal_corpus.npz');rows=[]
    cuts=pd.read_csv(ROOT/'tables/calibration_s2026.csv')
    releases={}
    for point in ['fp130','fp100']:
        for arm in ['Transformer','MLP']:
            for variant in [arm]+[f'{arm}_perm{k}' for k in (1,2,3)]:
                with np.load(ROOT/'cache/releases/seed2026'/point/(variant+'.npz')) as z:
                    releases[point,variant]=z['candidate']
    for f in range(4):
        p=arrays(ROOT/'cache'/f'predict_s2026_f{f}.npz');gpu=arrays(ROOT/'cache'/f'predict_s2026_f{f}_output.npz')
        assert np.array_equal(p['names'],gpu['names'])
        _,ix=np.unique(p['indices'],return_index=True)
        d=CPUQueries(p,lib)
        for arm in ['Transformer','MLP','Lite']:
            path=ROOT/'checkpoints'/f'fit_s2026_f{f}_{arm}.pt'
            state=torch.load(path,map_location='cpu',weights_only=False)
            net=Lite() if arm=='Lite' else Ranker(state['config']['D'],arm=='Transformer')
            net.load_state_dict(state['state'])
            y=infer(net,d,arm,ix,state['center'],state['scale'],4);ref=gpu[arm][ix]
            legal=p['allowed'][ix];absolute=np.abs(y-ref) if arm=='Lite' else np.abs(y-ref)[legal]
            err=float(absolute.max())
            if not np.isfinite(err) or err>5e-4:raise ValueError(f'CPU/CUDA forward deviation {arm}/{f}: {err}')
            check=0
            if arm!='Lite':
                for point in ['fp130','fp100']:
                    for l,k in enumerate(ix):
                        i=p['indices'][k];half=int(lib['halves'][i]);valid=legal[l]
                        cut=cuts[(cuts.fold==f)&(cuts.point==point)&(cuts.score_half==half)&(cuts.method==arm)].iloc[0].cut
                        for v in range(4):
                            ident=arm if v==0 else f'{arm}_perm{v}'
                            j=int(np.argmax(np.where(valid,y[l,:,v],-np.inf)));choice=j if y[l,j,v]>cut else 0
                            expected=int(releases[point,ident][i])
                            if choice!=expected:raise ValueError(f'CPU release differs {arm}/{f}/{point}/{i}/{v}')
                            check+=1
            rows.append(dict(method=arm,fold=f,n_unique_queries=len(ix),max_raw_cpu_gpu_difference=err,decisions_checked=check))
    receipt=dict(passed=True,device='CPU',torch=torch.__version__,forward_panels=rows,verified_release_decisions=sum(r['decisions_checked'] for r in rows))
    if args.output:args.output.write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()

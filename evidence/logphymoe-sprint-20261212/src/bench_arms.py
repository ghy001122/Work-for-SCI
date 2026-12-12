"""Measure each deployed arm in a fresh CUDA process using the same held native queries."""
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

RUN=Path(__file__).resolve().parents[1]

def measure(fold,arm):
    import torch
    from apply_locked import (Application, Lite, load, make_models, get_upstream,
                              prep_native, cuda, log_channels, frozen_path)
    name=f'stress_s2026_f{fold}'
    inp=load(RUN/'cache'/f'{name}.npz')
    lib=load(RUN/'cache'/f'{name}_library.npz') if arm!='B' else {}
    weight=frozen_path(inp['weight'])
    extras=0
    if arm=='Transformer':
        app=Application('bench',fold,inp,lib)
        extras=app.neural_bytes
    else:
        app=Application.__new__(Application)
        app.lib=lib
        app.scale={k[6:]:v for k,v in lib.items() if k.startswith('scale_')}
        app.ranker={k[5:]:v for k,v in lib.items() if k.startswith('rank_')}
        if arm=='S4-Lite10':
            fn=RUN/'checkpoints'/f'fit_s2026_f{fold}_Lite.pt'
            app.lite=Lite().cuda().eval()
            app.lite.load_state_dict(torch.load(fn,map_location='cpu')['state'])
            extras=fn.stat().st_size
        else:
            classes,_=make_models(torch,get_upstream(None))
            app.b=classes['B']().cuda().eval()
            app.b.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    def compute(n):
        if arm=='Transformer':
            return app.one(n,'clean',False)[2][0]
        sid=inp['ids'][n]
        lo,hi=inp['offset'][n:n+2]
        native=inp['native'][lo:hi]
        if arm=='S4-Lite10':
            from src.preprocess import grid_and_mask
            from physpec_bridge.geometry import IR
            x,m=grid_and_mask(native[:,0],native[:,1],IR,5)
            bg=app.lite(cuda(log_channels(x,m)[None]))[0].cpu().numpy()
        else:
            x,m,params=prep_native(native,'clean',sid)
            bg=app.baseline(x,m,params,sid)
        if arm=='B':return bg
        j,am=app.retrieval(x,m)[0]
        donor=am*np.where(lib['mask'][j],lib['raman'][j],lib['mean']).astype(float)
        gain,base,_=inp['controller'][n,0]
        return .9*gain*base*donor+.1*bg
    with torch.inference_mode():
        compute(0)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sample_ms=[];pred=[]
        for n in range(len(inp['ids'])):
            t=time.perf_counter()
            y=compute(n)
            torch.cuda.synchronize()
            sample_ms.append(1000*(time.perf_counter()-t))
            pred.append(y)
        peak=torch.cuda.max_memory_allocated()
    if arm!='S4-Lite10':
        released=load(RUN/'cache'/f'{name}_output.npz')
        valid=released['condition']=='clean'
        original=released[arm][valid] if arm=='B' else released[arm][valid,0]
        if np.max(np.abs(original-np.asarray(pred)))>1.e-6:raise RuntimeError('Deployment path parity failed')
    rec=dict(method=arm,fold=fold,ids=inp['ids'].tolist(),sample_ms=sample_ms,
             peak_allocated_gpu_bytes=peak,weights_bytes=extras+(0 if arm=='S4-Lite10' else weight.stat().st_size),
             library_bytes=(RUN/'cache'/f'{name}_library.npz').stat().st_size if lib else 0,
             query_cache_bytes=0,gpu=torch.cuda.get_device_name(),batch=1)
    return rec

def run(fold,name):
    results=[]
    for arm in ['B','S4_B10','Transformer','S4-Lite10']:
        p=subprocess.run([sys.executable,'-B',__file__,str(fold),arm],stdout=subprocess.PIPE,check=True)
        info=json.loads(p.stdout.decode().splitlines()[-1])
        results.append(info)
        print(arm,len(info['ids']),info['peak_allocated_gpu_bytes'],flush=True)
    (RUN/'tables'/f'{name}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    print(json.dumps(measure(int(sys.argv[1]),sys.argv[2])))

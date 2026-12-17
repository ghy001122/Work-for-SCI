"""One native fold-0 clean batch. Requires fitted checkpoints and a release seal."""
import time
START=time.perf_counter()
import csv,os,platform,sys
from unittest.mock import patch
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from omega_upstream import load_backend,a0_inputs
# Preserve the native donor renderer's menu/bridge module order.
up,can=load_backend()
from om import read,load,L,P,W,T,SEEDS,np
import omega_menu as menu
import physical
import decision

def main():
    tick=time.perf_counter
    assert (L/'SEALED.json').is_file()
    decision.torch.set_num_interop_threads(1)
    loaded=tick()
    name='t123_q0_strict'
    t='123';q=0
    lock=load(L/'f0.json')
    g=lock['main']['group'];bias=lock['main']['bias']
    assert lock['scope']==t
    d=up.m1.obs()
    i=np.flatnonzero(d['fold']==q)[:8]
    c=np.zeros(len(i),int)
    x,m=d['x'][3,c,i].copy(),d['mask'][c,i].copy()
    assert x.shape==m.shape==(8,1814)
    lk=np.packbits(d['fold']!=q).tobytes().hex()
    # Fail closed rather than invoke a historical fitting branch.
    for v in (1,2):
        assert any((p/f'head_{lk}_{v}.npz').is_file() for p in (up.RP/'checkpoints',up.A/'checkpoints',up.HEADS))
    lib=up.library((1,2,3))
    ref=up.reference(lib)
    assert not np.isin(i,lib.fit).any() and len(lib.fit)==120
    bank_ready=tick()
    # Only the library-specific percentile reference is precomputed. Both
    # query retrieval and candidate rendering start from the eight IR inputs.
    with patch.object(up,'reference',lambda _:ref):
        upstream=up.custom(lib,q,x,m,i,c,proxy=True)
    shared,a0=a0_inputs(can,upstream)
    with patch.object(menu,'diskdata',lambda _:dict(**shared,**a0)), \
         patch.object(physical,'read',lambda _,fields:{'fit':lib.fit} if fields=='fit' else None):
        donors_ready=tick()
        bundle=menu.ingredients(name)
        z,_=menu.proposal(name,bundle,int(g),extra=True)
        proposed=tick()
        logits=decision.logits(t,g,z)
        out=decision.hard(name,logits,z,bias)
        end=tick()
    # The recorded outputs are read only for validation, after timing.
    published=read(P/'core/f0.npz','i c y action name S')
    idx=np.flatnonzero(published['c']==0)[:8]
    assert str(published['name'])==name and np.array_equal(i,published['i'][idx])
    y=out['y'];prior=published['y'][idx]
    same=int(np.sum(np.all(y==prior,axis=1)))
    identical=int(np.sum(out['action']==published['action'][idx]))
    err=float(np.max(np.abs(y.astype(float)-prior)))
    sdiff=float(np.max(np.abs(shared['smooth'].astype(float)-published['S'][idx])))
    params=lambda stem:sum(int(load(W/(stem+str(seed)+'.json'))['parameters']) for seed in SEEDS)
    nf=params('F123/r'+g+'_');nh=params('H123/H'+g+'_');nq=params('F123/quality_')
    batch=end-bank_ready
    result=dict(fold=q,condition='clean',scope=name,n=8,seed_count=3,recipe=g,bias=bias,
        query_ids='|'.join(d['ids'][i]),cpu=platform.processor(),torch=decision.torch.__version__,
        workers=1,torch_threads=decision.torch.get_num_threads(),interop=decision.torch.get_num_interop_threads(),
        python_import_s=loaded-START,setup_s=bank_ready-loaded,upstream_s=donors_ready-bank_ready,
        features_F_s=proposed-donors_ready,H_s=end-proposed,batch_s=batch,ms_per_input=1000*batch/8,
        first_call_including_setup_s=end-START,parameters_F=nf,parameters_H=nh,parameters_quality=nq,
        neural_parameters_loaded=nf+nh+nq,quality_in_release=int(g=='3'),
        identical_actions=identical,identical_spectra=same,max_abs_error=err,max_abs_S_error=sdiff)
    with (T/'native.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result.keys());w.writeheader();w.writerow(result)
    text=f"""# Native CPU timing

The first eight clean inputs of fold 0 took {batch:.6f} s in one batch ({1000*batch/8:.3f} ms per input). The measured pass included IR retrieval against the fitted 66-species library, background, experts, family construction and unshifted trials ({donors_ready-bank_ready:.6f} s), physical features and three-seed proposal including quality modulation and rendering ({proposed-donors_ready:.6f} s), and three-seed arbitration through hard release ({end-proposed:.6f} s). Neural checkpoint I/O and initialization are included. The elapsed time includes incidental computation of W in the shared parent builder. No rendered lookup table, saved query candidate or precomputed query prediction supplied an input.

One CPU process ran one batch without a warm-up. BLAS, OpenMP, and PyTorch intra-op and inter-op thread counts were set to one. The host was shared. The result is an amortized first-batch time, not an isolated single-query latency. Python imports and legacy module startup ({loaded-START:.6f} s) and initial IR loading, fitted library setup and donor-only risk reference ({bank_ready-loaded:.6f} s) were measured separately. Time from script entry to release was {end-START:.6f} s. Interpreter startup, instrument acquisition, preprocessing before the archived normalized IR grid, scoring and the parity check are excluded.

Fold 0 used recipe {g} and bias {bias}. The three seeds loaded {nf:,} proposal, {nh:,} arbitration and {nq:,} quality parameters in total. Quality residuals were {'eligible' if g=='3' else 'computed but ineligible'} for this recipe. These counts exclude the fitted donor library. The run matched {identical}/8 stored actions and {same}/8 complete spectra exactly. Maximum absolute deviations were {err:.9g} for the release and {sdiff:.9g} for S. Model and output files were unchanged.

Run `python -B src/omega_native.py` from the Omega directory to obtain a new timing on the current host. Durations depend on hardware and contention.
"""
    (T/'native.md').write_text(text,encoding='utf8')
    print(result)
if __name__=='__main__':main()

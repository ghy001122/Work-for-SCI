"""Reconstruct frozen fold 0. No scoring, model fitting or cached query features."""
import os,time,sys,csv,platform,json
from pathlib import Path
from unittest.mock import patch
from datetime import datetime,timezone
from contextlib import contextmanager
T=time.perf_counter
START=T()
for v in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
R=Path(__file__).resolve().parent
O=R.parents[1]
D=O.parent/'spectroflow_delta'
sys.path.insert(0,str(O/'src'))
from omega_upstream import load_backend,a0_inputs
up,can=load_backend()
from om import read,load,SEEDS,np
import omega_menu as om
import physical,decision
sys.path.insert(0,str(D/'src'))
import delta_inputs as di
import delta_menu as dm
import torch
torch.set_num_interop_threads(1)
torch.set_num_threads(1)
assert torch.get_num_interop_threads()==torch.get_num_threads()==1
IMPORTED=T()
NAME='t123_q0_strict'
def library(obs):
    # Same donor objects and lines as upstream.library(), load-only heads.
    idx=np.flatnonzero(obs['fold']!=0)
    lk=np.packbits(obs['fold']!=0).tobytes().hex()
    d=up.scoped_data(idx)
    assert len(idx)==120 and len(np.unique(d['species'][idx]))==66
    assert not d['ym'][obs['fold']==0].any()
    with patch.object(up.front,'corpus',lambda:d):
        lib=up.front.Library(dict(library=lk,fit=idx))
    assert 'r_coef' in lib.old
    for v in (1,2):
        suffix=f'head_{lk}_{v}.npz'
        p=next(p/suffix for p in (up.RP/'checkpoints',up.A/'checkpoints',up.HEADS) if (p/suffix).is_file())
        lib.heads[v]=lib.ranks[v]=up.front.read(p)
    lib.lines={j:up.m1.records(d['y'][j],d['ym'][j]) for j in idx}
    good=[p for vals in lib.lines.values() for p in vals if p[5]]
    lib.height=up.build_pool._ledger(d['y'][idx],d['ym'][idx])[1]
    lib.width=[float(np.median([p[1] for p in good if up.m1.band(p[0])==b] or [p[1] for p in good])) for b in range(3)]
    return lib
def pack_parent(lib,z,ids,c,st,risk,G):
    # Prefix of upstream.pack, without the independent M1 donor families that S never uses.
    assert st==-1
    idx=z['idx']
    first=np.stack([up.physical_route.repair(z['ys'][r],j,risk[r],z['sig'][r,j],z['fill'][r,j],z['support'][r,j])[0] for r,j in enumerate(idx)])
    return dict(i=ids,c=c,idx=idx,ys=z['ys'],risk=risk,first=first,input_anchor=z['ys'][np.arange(len(ids)),idx],
                input_x=lib.external_data['x'],input_mask=lib.external_data['mask'],G=G,expert_ids=z['donor'])
def build_delta(shared,a0,upstream,archive_shape=False):
    # Use original data() and make() with typed in-memory I/O. No precomputed query candidates.
    original=di.read
    buffers={'shared':shared,'a0':a0,'upstream':upstream}
    def fetch(p,fields):
        if p==di.SRC:
            assert fields=='ir im'
            return original(p,fields)
        assert p in buffers
        return {k:buffers[p][k] for k in fields.split()}
    def check(n):
        assert n==NAME and len(upstream['fit'])==120
        assert not np.isin(shared['i'],upstream['fit']).any()
        for key in ['expert_ids','donor']:
            v=upstream[key]
            assert np.isin(v[v>=0],upstream['fit']).all()
    out={}
    raw_sim=di.sim
    def exact_sim(x,m,b,bm):
        # Reproduce 200-row BLAS shape with no access to the other 192 rows.
        # Correlations use only one query and one donor per entry.
        assert len(x)==8 and len(b)==120
        return raw_sim(np.tile(x,(25,1)),np.tile(m,(25,1)),b,bm)[:8]
    with patch.object(di,'files',lambda n:{k:k for k in buffers}),patch.object(di,'read',fetch), \
         patch.object(di,'sim',exact_sim if archive_shape else raw_sim), \
         patch.object(di,'check',check),patch.object(di,'save',lambda p,**v:out.update(v)),patch.object(di,'C',R/'memory_only'):
        di.make(NAME)
    assert len(out['i'])==8
    return out
def measure(arm,rep,lib,ref,x,m,i,c,lock,config):
    archive_shape=arm.endswith('_archive')
    arm=arm.split('_')[0]
    stages={}
    @contextmanager
    def stage(name):
        start=T()
        yield
        stages[name]=T()-start
    t0=T()
    with stage('upstream'):
        with patch.object(up,'reference',lambda _:ref),patch.object(up,'pack',pack_parent if arm=='S' else up.pack):
            u=up.custom(lib,0,x,m,i,c,proxy=True)
    with stage('base'):
        if arm=='S':
            s=np.stack([can.makebase(u,j)[2] for j in range(len(i))])
        else:
            sh,a0=a0_inputs(can,u)
            s=sh['smooth']
    a=None
    if arm=='S':
        y=s
    elif arm=='Omega':
        with stage('candidates'):
            with patch.object(om,'diskdata',lambda _:dict(**sh,**a0)),patch.object(physical,'read',lambda _,k:{'fit':lib.fit} if k=='fit' else None):
                bundle=om.ingredients(NAME)
        with stage('menu'):
            z,_=om.proposal(NAME,bundle,int(lock['group']),extra=True)
        with stage('decision'):
            scores=decision.logits('123',lock['group'],z)
            out=decision.hard(NAME,scores,z,lock['bias'])
            y=out['y'];a=out['action']
    else:
        with stage('candidates'):
            obs=build_delta(sh,a0,u,archive_shape)
        with stage('menu'):
            z=dm.menu(NAME,config[arm]['recipe'],obs)
        with stage('decision'):
            a,_=dm.hard(z,[config[arm][k] for k in ('add','drop','swap')])
            y=z['specs'][np.arange(len(i)),a]
    elapsed=T()-t0
    row=dict(arm=arm,sim_rows=(200 if archive_shape else 8) if arm in ('Delta','Rule') else 0,
             rep=rep,fold=0,scope=NAME,condition='clean',n=len(i),
             **{k+'_s':stages.get(k,0) for k in ('upstream','base','candidates','menu','decision')},
             elapsed_s=elapsed,ms_per_input=1000*elapsed/len(i))
    print(arm,rep,row['ms_per_input'],flush=True)
    return row,(s,y,a)
def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def main(reps):
    assert 1<=reps<=20
    assert all((p/'locks/SEALED.json').is_file() for p in [O,D])
    lock=load(O/'locks/f0.json')['main']
    conf=load(D/'locks/GENERATOR.json')['choices'][0]
    d=up.m1.obs()
    i=np.flatnonzero(d['fold']==0)[:8]
    c=np.zeros(len(i),int)
    x,m=d['x'][3,c,i].copy(),d['mask'][c,i].copy()
    assert x.shape==m.shape==(8,1814)
    lib=library(d)
    ref=up.reference(lib)
    assert not np.isin(i,lib.fit).any() and not set(d['species'][i])&set(d['species'][lib.fit])
    setup=T()-IMPORTED
    # Rotate six arms to balance their positions within successive cycles.
    arms=['S','Rule','Delta','Omega','Rule_archive','Delta_archive']
    runs=[]
    for rep in range(reps):
        for a in arms[rep%4:]+arms[:rep%4]:
            runs.append(measure(a,rep,lib,ref,x,m,i,c,lock,conf))
    # Sealed core predictions are only read after every forward pass is complete.
    o=read(O/'predictions/core/f0.npz','i c y action S name')
    h=read(D/'predictions/core/f0.npz','i c y action Rule rule_action name')
    idx=np.flatnonzero(o['c']==0)[:8]
    for p in [o,h]:
        assert str(p['name'])==NAME
        np.testing.assert_array_equal(p['i'][idx],i)
        np.testing.assert_array_equal(p['c'][idx],c)
    params={arm:0 for arm in arms}
    for seed in SEEDS:
        for key in ['F123/r'+lock['group']+'_','F123/quality_','H123/H'+lock['group']+'_']:
            params['Omega']+=load(O/'fits'/(key+str(seed)+'.json'))['parameters']
        params['Delta']+=load(D/'fits/123'/f"{conf['Delta']['recipe']}_{seed}.json")['parameters']
    table=[]
    for row,(s,y,a) in runs:
        arm=row['arm']
        truth=dict(S=o['S'],Rule=h['Rule'],Delta=h['y'],Omega=o['y'])[arm][idx]
        for u in (s,y,truth):assert u.shape==(8,625) and np.isfinite(u).all()
        n=int((y==truth).all(axis=1).sum())
        correct='' if a is None else int((a==dict(Rule=h['rule_action'],Delta=h['action'],Omega=o['action'])[arm][idx]).sum())
        row.update(identical_spectra=n,identical_actions=correct,different_points=int(np.sum(y!=truth)),
                   matching_peak_sets=sum(np.array_equal(di.ph.peak_indices(v),di.ph.peak_indices(w)) for v,w in zip(y,truth)),
                   max_abs_error=float(abs(y.astype(float)-truth).max()),
                   identical_S=int((s==o['S'][idx]).all(axis=1).sum()),editor_parameters=params[arm])
        print(arm,'equal',row['identical_S'],n,correct,row['max_abs_error'])
        table.append(row)
    assert all(t['identical_S']==8 and t['matching_peak_sets']==8 and t['identical_actions'] in ('',8) for t in table)
    assert all(t['identical_spectra']==8 for t in table if t['sim_rows']!=8)
    assert all(t['max_abs_error']<1e-6 for t in table)
    summary=[]
    for key in arms:
        arm=key.split('_')[0]
        z=[v for v in table if v['arm']==arm and (v['sim_rows']==200)==key.endswith('_archive')]
        item=dict(arm=arm,sim_rows=z[0]['sim_rows'],n=8,batches=reps,identical_spectra_per_batch=min(t['identical_spectra'] for t in z),
                  max_different_points=max(t['different_points'] for t in z),matching_peak_sets_per_batch=min(t['matching_peak_sets'] for t in z),
                  max_abs_error=max(t['max_abs_error'] for t in z),
                  neural_editor_parameters=params[arm],first_ms_per_input=z[0]['ms_per_input'])
        for k in ['ms_per_input','upstream_s','base_s','candidates_s','menu_s','decision_s','elapsed_s']:
            item['median_'+k]=float(np.median([v[k] for v in z]))
        item.update(min_ms_per_input=min(v['ms_per_input'] for v in z),max_ms_per_input=max(v['ms_per_input'] for v in z))
        summary.append(item)
    env=dict(utc=datetime.now(timezone.utc).isoformat(),cpu=platform.processor(),python=sys.version,torch=torch.__version__,
             numpy=np.__version__,torch_threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),workers=1,
             imports_s=IMPORTED-START,library_and_setup_s=setup,ids=d['ids'][i].tolist(),scope=NAME,stream=3,
             seeds=list(SEEDS),delta_recipe=conf['Delta']['recipe'],omega_recipe=lock['group'],cycles=reps,
             donor_species=66,donor_specimens=120,output_points=625,source_points=1814)
    if reps==1:
        print('Parity pass. No benchmark records written.');return
    path=R/('rerun_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')) if (R/'summary.csv').exists() else R
    path.mkdir(exist_ok=True)
    save(path/'timings.csv',table);save(path/'summary.csv',summary)
    (path/'host.json').write_text(json.dumps(env,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(path)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 6)

"""Only new RAW IR and development-set spectra enter this frozen forward pass."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from inventory import P,ROOT,Z,digest,get
from datetime import datetime,timezone
import numpy as np
import sys,json,torch
from zipfile import ZipFile
from physpec_bridge.table4_ir import ir_record,GRID,incompatible,units,regrid
sys.path.insert(0,str(ROOT/'work/spectroflow_omega/src'))
from omega_upstream import load_backend,paths
torch.set_num_threads(2)
def read(p,fields):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in fields.split()}
def save(stem,obj):
    dest=P/(stem+'.npz')
    if dest.exists():
        with np.load(dest) as a:
            assert set(a.files)==set(obj)
            for k,v in obj.items():np.testing.assert_array_equal(a[k],v)
    else:
        with dest.open('xb') as f:np.savez_compressed(f,**obj)
def load_ir(roster,up):
    values=[];audit=[]
    with ZipFile(Z/'RAW.zip') as z:
        for row in roster:
            sid=row['specimen_id']
            assert row['ir_zip']=='RAW.zip' and '__Infrared__Infrared_Data_RAW__' in row['ir_member']
            raw=z.read(row['ir_member'])
            alt=any(b';' in line for line in raw.splitlines() if line and not line.startswith(b'#'))
            if alt:
                raw=b'\n'.join(line if line.startswith(b'#') else line.replace(b';',b',') for line in raw.splitlines())
            header,native=ir_record(raw,sid)
            assert header['NAMES']==row['species'] and header['FILETYPE']=='Infrared RAW'
            assert not incompatible(units(header)) and np.isfinite(native).all()
            order=np.diff(native[:,0]);desc=bool((order<0).all())
            if desc:native=native[::-1].copy()
            # The stripe codec uses all original native samples. Repeated
            # coordinates are pooled only for gridding by table4_ir.regrid.
            assert (np.diff(native[:,0])>=0).all()
            x,m=regrid(native)
            par=up.calc(up.project_column(native,True)[0])
            values.append((sid,x,m,par,desc))
            audit.append(dict(id=sid,semicolon=alt,native_points=len(native),duplicates=int((order==0).sum()),descending=desc,valid=int(m.sum())))
    obj=dict(zip(['ids','x','mask','params','repaired'],[np.array(q) for q in zip(*values)]))
    assert obj['params'].shape==(len(roster),2) and np.isfinite(obj['params']).all()
    assert obj['x'].shape==obj['mask'].shape==(len(roster),1814)
    assert np.isfinite(obj['x']).all() and obj['mask'].any(1).all()
    np.testing.assert_array_equal(GRID,up.IR)
    if not (P/'ir_adapters.json').exists():
        with (P/'ir_adapters.json').open('x') as f:json.dump(audit,f,indent=2)
    return obj
@torch.inference_mode()
def frozen_B(up,inp,draws):
    from stage0_gpu import make_models,get_upstream,modality_images,raw_features
    weight=up.asset('full')
    receipt=json.loads((weight.parent.parent/'frozen.json').read_text())
    assert receipt['variant']=='B' and receipt['seed']==2026 and len(set(receipt['train_species']))==88
    assert receipt['codec']=='stripe' and weight.parent.parent/receipt['checkpoint']==weight
    models,_=make_models(torch,get_upstream(None))
    with torch.device('meta'):net=models['B']()
    net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True,mmap=True),assign=True)
    net.eval()
    out=[]
    for i,sid in enumerate(inp['ids']):
        assert sid==draws['ids'][i]
        data=dict(ir=inp['x'][i:i+1],ir_mask=inp['mask'][i:i+1],ir_axis=GRID,sample_id=inp['ids'][i:i+1],src_params_raw=inp['params'][i:i+1])
        pixels=torch.as_tensor(modality_images(data,'ir',[0],None,'stripe'),dtype=torch.float32)
        params=torch.as_tensor(raw_features(data,'ir',[0],None),dtype=torch.float32)
        mu,lv,_=net.encode(pixels/255.,params)
        eps=torch.as_tensor(draws['eps'][i:i+1])
        assert eps.shape==mu.shape
        y=net.decode(mu+torch.exp(lv*.5)*eps)[0][0,0].numpy()
        out.append(up.read_codec('stripe',up.base.RAMAN,y)[0])
    a=np.stack(out)
    assert a.shape==(len(out),625) and np.isfinite(a).all() and a.min()>=0
    return a
@torch.inference_mode()
def route(up,can,inp,B):
    import core
    # Only the retrieval distance risk enters the candidate builder (column 0).
    lib=up.library(tuple(range(4)))
    assert len(set(lib.d['species'][lib.fit]))==88
    assert not set(inp['ids']) & set(lib.d['ids'][lib.fit])
    up.set_geometry(lib,inp['x'],inp['mask'])
    spec=up.experts.cfg(up.RP/'configs/deployment.json')['point']['fp130']
    locks=[up.experts.cfg(up.D/f'configs/lock{q}.json') for q in range(4)]
    cfg=up.experts.cfg(up.A/'configs/cal4_0.json')
    ck=torch.load(up.A/'checkpoints/f4_neural_final.pt',map_location='cpu',weights_only=False)
    net=core.Router(**ck['recipe']);net.load_state_dict(ck['weights']);net.eval()
    queries=[up.experts.build(lib,'outer',-1,0,i,spec['gain'],spec['align'],b) for i,b in enumerate(B)]
    z={k:np.stack([r[k] for r in queries]) for k in queries[0]}
    X,_=core.transform(z,ck['rule'],'cpu',ck['stats'])
    score=net(X)[0].numpy()
    tau=float(cfg['cal']['neural']['tau'])
    z['idx']=core.hard(dict(z,r=X['r'].numpy()),score,tau)[1]
    z['risk']=up.bridge.distance_percentile(z['dist'],cfg['sc']['d'])[:,None]
    mode=lambda x:max(x,key=x.count)
    p,sg=(mode([r[k] for r in locks]) for k in ('p','sign'))
    gcut=np.percentile(lib.q['donorrough'][lib.fit],p) if p else np.inf
    v=up.pack(lib,z,z['i'],z['c'],-1,z['risk'][:,0],up.g7(z,gcut,sg))
    v.update(ids=inp['ids'],repaired=inp['repaired'])
    raw,models=can.prepare(v)
    return dict(upstream=v,shared=raw,a0=models[0])
def main():
    lock=json.loads((P/'ROSTER_LOCK.json').read_text())
    assert lock['roster_sha256']==digest(P/'roster.csv')
    roster=get(P/'roster.csv')
    up,can=load_backend()
    hist=read(up.L/'cache/external_s2026_f4.npz','ids x mask params repaired')
    old=read(up.L/'cache/external_s2026_f4_output.npz','ids B')
    draws=read(P/'draws.npz','ids eps')
    assert hist['ids'][0]==old['ids'][0]==draws['ids'][0]=='R040006'
    assert not set(hist['ids'])&set(draws['ids'][1:])
    data=load_ir(roster,up)
    assert not {s['species'] for s in roster}&set(up.m1.obs()['species'])
    save('ir_only',data)
    print('IR inputs prepared',len(roster),flush=True)
    inp={k:np.concatenate((hist[k][:1],data[k]),axis=0) for k in data}
    B=frozen_B(up,inp,draws)
    gap=float(np.max(abs(old['B'][0]-B[0])))
    print('Check B',gap,flush=True); assert gap<=1e-6
    save('B',dict(ids=data['ids'],B=B[1:],axis=up.base.RAMAN))
    chk=route(up,can,{k:v[:1] for k,v in inp.items()},old['B'][:1])
    ref=paths('t0123_q4')
    errs={}
    for kind,d in chk.items():
        with np.load(ref[kind]) as z:
            assert set(z.files)==set(d),(kind,set(z.files)^set(d))
            for k,v in d.items():
                expected=z[k] if k in ('fit','cap','amp') and (kind=='upstream' or kind=='shared') else z[k][:1]
                if v.dtype.kind=='f':
                    errs[kind+'/'+k]=float(np.max(abs(v-expected)))
                    assert errs[kind+'/'+k]<=1.e-6,(kind,k,errs[kind+'/'+k])
                else:np.testing.assert_array_equal(v,expected,err_msg=kind+'/'+k)
    print('Reference parity',max(errs.values()),flush=True)
    outputs=route(up,can,data,B[1:])
    for kind,d in outputs.items():
        assert set(d)==set(chk[kind])
        save(kind,d)
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),roster=lock['roster_sha256'],rows=len(roster),species=lock['n_species'],
                 old_ir_only_example='R040006',B_cpu_vs_archived_gpu=gap,reference_upstream_errors_given_archived_B=errs,
                 physical_background='0.1 * B using original per-ID CUDA draw, frozen full-library B 2026, CPU encoder and decoder',
                 models='fp130, frozen full PhysRoute neural router and calibration; G7 proxy as in SpectroFlow. No external fitting.',
                 new_raman_read=False)
    if not (P/'INPUT_READY.json').exists():
        with (P/'INPUT_READY.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print('Ready',len(roster),flush=True)
if __name__=='__main__':main()

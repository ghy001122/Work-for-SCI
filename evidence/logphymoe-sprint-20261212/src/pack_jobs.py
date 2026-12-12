"""Compact, target-free scoring inputs and split-audited training supervision."""
import argparse,json
import numpy as np
from common import RUN,DESIGN,load_npz,save_npz
from analysis_tools import eligible
from prepare import cpath

def make(job,seed,f,tag=''):
    branch=json.loads((RUN/'configs'/f'branch_s{2026}_f{f}.json').read_text())
    if job in ('fit','confirm','lite'):
        specs=[(f'nested{k}',0) for k in (1,2)]+[('inner0',1)]+[(f'inner{k}',2) for k in range(3)]
    elif job=='full':specs=[('deployment_oof',2)]
    elif job=='predict':specs=[('outer',3)]
    elif job in ('stress','external','bench'):specs=[(tag,3)]
    else:raise ValueError(job)
    rows=[];labels=[];names=[];gl=[]; bg=[]; donor0=[]; info=[]; allmeta=[];valid=[]; fsets=[]; dsets=[];perms=[]
    for scope,group in specs:
        root=cpath(seed,f,scope)
        if not (root/'complete.json').exists(): raise FileNotFoundError(root)
        for file in sorted((root/'source').glob('*.npz')):
            a=load_npz(file);fit=group!=3
            lab=load_npz(root/'labels'/file.name)['metrics'] if fit else None
            m=a['meta']; mask=eligible(m,int(branch['pool']),branch['kind'],'all')
            rows.append(int(a['index']));names.append(scope+'/'+file.name);gl.append(group)
            dsets.append(a['donors']);perms.append(a['perm']);allmeta.append(m);fsets.append(a['features']);valid.append(mask)
            info.append([a['gain'],a['half']]);bg.append(a['background']);donor0.append(a['anchor_donor'])
            if fit:labels.append(lab)
    n=len(rows);J=max(map(len,allmeta)); K=5
    feats=np.zeros((n,J,4,14),'f'); meta=np.zeros((n,J,4),'i2');ma=np.zeros((n,J),bool)
    metrics=np.zeros((n,J,4),'f'); donors=np.zeros((n,K),'i4');donor_valid=np.zeros((n,K),bool)
    for i,(m,ft,vm,ds) in enumerate(zip(allmeta,fsets,valid,dsets)):
        j=len(m);meta[i,:j]=m;feats[i,:j]=ft;ma[i,:j]=vm
        donors[i,:len(ds)]=ds;donor_valid[i,:min(len(ds),int(branch['pool']))]=True
        if labels:metrics[i,:j]=labels[i]
    kws=dict(names=names,indices=rows,split=gl,donors=donors,dmask=donor_valid,perm=perms,meta=meta,
             features=feats,allowed=ma,info=info,bg=bg,donor0=donor0)
    if labels:kws['metrics']=metrics
    name=f'{job}_s{seed}_f{f}'+('_'+tag if tag else '')
    save_npz(RUN/'cache'/f'{name}.npz',**kws)
    print(name,n,J,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--fold',type=int,nargs='+',default=list(range(4)));p.add_argument('--tag',default='');a=p.parse_args()
    for f in a.fold:make(a.job,a.seed,f,a.tag)

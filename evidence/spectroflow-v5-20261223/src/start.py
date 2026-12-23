"""V5 training and blind prediction driver for the original scoped local caches.
Use a NEW --out per change to a recipe, data or code. Does not open any external target.
"""
import argparse, json, os, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from project_io import train_roles,load_role,paths
from field_data import fit_anchor
from route_supervision import base_triplet,route_targets
from engine import combine,normalized,fit_field,fit_arbiter,propose,choose,Generator,SpecArbiter
from study_v5 import CFG,next_round,recipe,lock,deployment,summarize,validate_labels
from inner_controls import controls_for_fold
def write(file,data):
    file.parent.mkdir(exist_ok=True,parents=True)
    s=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)
    if file.exists():
        if file.read_text(encoding='utf-8')!=s:raise FileExistsError('Use a new output directory: '+str(file))
        return
    file.write_text(s,encoding='utf-8')
def read(file):
    return json.loads(file.read_text(encoding='utf-8'))
def model_file(path,constructor,fit,info):
    log=path.with_suffix('.json')
    if path.exists() and log.exists():
        if read(log)['scope']!=info:raise ValueError('incompatible checkpoint '+str(path))
        m=constructor();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return m.eval()
    print('fitting',path,flush=True);clock=time.monotonic()
    m,trace=fit()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    torch.save(m.state_dict(),temp);os.replace(temp,path)
    elapsed=time.monotonic()-clock
    write(log,dict(scope=info,curve=trace,wall_seconds=elapsed))
    print('fitted',path,'seconds',round(elapsed,2),flush=True)
    return m
def pool(parts,keys):
    return combine([{k:z[k] for k in keys} for z in parts])
@lru_cache(maxsize=20)
def scoped_row(project,t,role,locked,k,augment):
    return load_role(project,role,allowed=t,labels=True,locked=locked,k=k,augment_seed=augment)

class Fit:
    def __init__(self,project,out,device,code,mode='full',locked=False):
        self.project=project;self.root=out/'models'/mode/code
        self.mode=mode;self.cfg=recipe(code);self.locked=locked;self.device=device
        self.anchors={};self.gens={};self.ranks={};self.oof={}
    def row(self,t,role,augment=None):
        # Dictionaries are private. The cached raw arrays are never edited.
        d=dict(scoped_row(self.project,t,role,self.locked,self.cfg['k'],augment))
        d['feed']=dict(d['feed'])
        d['block']=np.repeat(role,len(d['i']))
        return d
    def anchor(self,t):
        if t not in self.anchors:
            path=self.root/t/'anchor.npz'
            if path.exists():
                from field_data import LinearAnchor, StandardScaler, LogisticRegression
                scaler=StandardScaler();linear=LogisticRegression(C=.03,max_iter=300,tol=1.e-5)
                with np.load(path,allow_pickle=False) as z:
                    scaler.mean_=z['mean'];scaler.scale_=z['scale'];scaler.n_features_in_=42
                    linear.coef_=z['coef'];linear.intercept_=z['bias'];linear.classes_=np.array([0,1])
                    linear.n_features_in_=42
                self.anchors[t]=LinearAnchor(scaler,linear)
                return self.anchors[t]
            a=[self.row(t,r) for r in train_roles(t)]
            z=pool(a,['species','y','ym'])
            self.anchors[t]=fit_anchor(np.concatenate([d['feed']['features'] for d in a]),z['y'],z['ym'],z['species'])
            # Store fitted coefficients and scaler for independent deployment rebuilds.
            m=self.anchors[t];p=self.root/t;p.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(p/'anchor.tmp.npz',coef=m.model.coef_,bias=m.model.intercept_,mean=m.scaler.mean_,scale=m.scaler.scale_)
            os.replace(p/'anchor.tmp.npz',path)
        return self.anchors[t]
    def cross_panel(self,sub,r,row):
        # Same held-out query block, fitted scope, recipe, and mode. No query labels.
        if r not in self.oof:
            self.oof[r]=self.proposals(sub,dict(feed=row['feed'],s=row['s']))
        return self.oof[r]
    def dataset(self,t):
        parts=[]
        for r in train_roles(t):
            sub=r.split('_')[0][1:]
            # At the recursion floor the feature scaler sees no target. No anchor is
            # fitted using this half's query labels, nor any higher-level held-out fold.
            a=self.anchor(sub) if len(t)>1 else None
            d=self.row(t,r);x=d['feed']['ir'];m=d['feed']['mask']
            if len(t)==1:
                triplet=base_triplet(d,self.cfg,self.mode)
            else:
                if not set(sub)<set(t):raise ValueError('invalid training recursion')
                triplet=self.cross_panel(sub,r,d)['paths'][:,[0,1,3]]
            labels=route_targets(triplet,d['y'],d['ym'],self.cfg,self.mode)
            d['route_target']=labels
            clean={i:j for j,(i,c) in enumerate(zip(d['i'],d['c'])) if c==0}
            ix=[clean[i] for i in d['i']]
            d.update(ir_clean=x[ix],clean_mask=m[ix]&m,aug=np.zeros(len(m),bool))
            for row in [d]+[self.row(t,r,j) for j in self.cfg['augment_seeds']]:
                if row is not d:
                    sel=row['c']==0
                    row={k:v[sel] if k!='feed' else {a:b[sel] for a,b in v.items()} for k,v in row.items()}
                    row['aug']=np.ones(len(row['s']),bool)
                    # This augmentation does not have a recomputed S. No edit target.
                    row['route_target']=np.full(row['s'].shape,-1,np.int8)
                # Training-only target: reliability of observed evidence relative to the
                # same specimen's original input. Never read companion views at inference.
                xx=row['feed']['ir'];mm=row['feed']['mask'];valid=row['clean_mask']
                scale=np.sqrt(((row['ir_clean']**2)*valid).sum(1)/valid.sum(1).clip(min=1)).clip(min=1e-4)
                n=np.sqrt((((xx-row['ir_clean'])**2)*valid).sum(1)/valid.sum(1).clip(min=1))
                w=np.exp(-4*n/scale)[:,None]*mm.mean(1)[:,None]
                ii=(np.arange(625)*2+180-374)//2
                local=np.where(ii[None,:]>=0,mm[:,ii.clip(min=0)].astype(float),.5)
                row['reliability_target']=(w*(.35+.65*local)).astype('float32')
                row['feed']=normalized(row['feed'],a)
                parts.append(row)
        z=pool(parts,['y','ym','species','ir_clean','clean_mask','aug','s','reliability_target','route_target'])
        z['feed']=combine([d['feed'] for d in parts])
        write(self.root/t/'route_labels.json',dict(
            source='OOF_field' if len(t)>1 else 'opposite_half_donor',
            roles=train_roles(t),cells={str(j):int((z['route_target']==j).sum()) for j in [-1,0,1,2]}))
        return z
    def fields(self,t):
        if t not in self.gens:
            data=None
            def get(seed):
                nonlocal data
                if data is None:data=self.dataset(t)
                return fit_field(data,self.cfg,seed,self.device,self.mode)
            models=[]
            for seed in CFG['seeds']:
                p=self.root/t/f'gen_{seed}.pt'
                info=dict(cfg=self.cfg,t=t,seed=seed,mode=self.mode,roles=train_roles(t))
                models.append(model_file(p,lambda:Generator(self.cfg,self.mode),lambda:get(seed),info))
            self.gens[t]=models
        return self.gens[t]
    def proposals(self,t,d,per_seed=False):
        f=normalized(d['feed'],self.anchor(t) if len(t)>1 else None)
        return propose(self.fields(t),f,d['s'],self.cfg,self.device,self.mode,per_seed=per_seed)
    def arbiters(self,t):
        if len(t)<2:raise ValueError('never fit an arbiter on in-sample generator data')
        if t not in self.ranks:
            panel=truth=None
            if not all((self.root/t/f'arbiter_{s}.{ext}').is_file() for s in CFG['seeds'] for ext in ('pt','json')):
                rows=[];pred=[]
                for r in train_roles(t):
                    row=self.row(t,r);sub=r.split('_')[0][1:]
                    rows.append(row);pred.append(self.cross_panel(sub,r,row))
                panel=combine(pred);truth=pool(rows,['species','ids','c','block','gallery_query','y','ym'])
            ranks=[]
            for seed in CFG['seeds']:
                info=dict(cfg=self.cfg,t=t,seed=seed,mode=self.mode,roles=train_roles(t))
                p=self.root/t/f'arbiter_{seed}.pt'
                ranks.append(model_file(p,lambda:SpecArbiter(self.cfg['width'],self.cfg['dropout']),
                      lambda:fit_arbiter(panel,truth,self.cfg,seed,self.device),info))
            self.ranks[t]=ranks
        return self.ranks[t]
    def predict(self,t,d):
        # No label/role/condition/identifier reaches model forward.
        r=self.arbiters(t)
        u=self.proposals(t,dict(feed=d['feed'],s=d['s']),per_seed=True)
        singles=u.pop('_individual')
        official=choose(r,u,self.device)
        sampled=[choose([model],dict(panel,fixed=panel['paths']),self.device) for model,panel in zip(r,singles)]
        return {**u,**official,'single_seed':np.stack([z['published'] for z in sampled],axis=1),
                'seed_actions':np.stack([z['action'] for z in sampled],axis=1)}

def inner(project,out,q,device):
    t='0123'.replace(str(q),'');results={}
    reader=Fit(project,out,device,'A')
    panels={r:reader.row(t,r) for r in train_roles(t)}
    controls=controls_for_fold(out,q,panels)
    write(out/'inner'/str(q)/'comparators.json',controls)
    del panels,reader
    while (code:=next_round(results,controls)) is not None:
        print('inner_begin',q,code,time.strftime('%FT%T'),flush=True)
        job=Fit(project,out,device,code);rows=[]
        for r in train_roles(t):
            u=r.split('_')[0][1:];d=job.row(t,r)
            f=out/'inner'/str(q)/code;f.mkdir(parents=True,exist_ok=True)
            dest=f/(r+'.npz')
            if dest.is_file():
                with np.load(dest) as z:
                    if not all(np.array_equal(z[k],d[k]) for k in ['i','c']):raise ValueError('inner resume order')
                    released=z['published']
            else:
                pred=job.predict(u,d)
                tmp=f/(r+'.pending.npz')
                np.savez_compressed(tmp,i=d['i'],c=d['c'],**pred)
                os.replace(tmp,dest)
                released=pred['published']
            rows.extend(validate_labels(d,released))
        results[code]=summarize(rows)
        print('inner',q,code,results[code],flush=True)
        write(out/'inner'/str(q)/code/'metrics.json',results[code])
    write(out/'locks'/f'fold{q}.json',lock(q,results,controls))

def run(project,out,device,stage,folds=(0,1,2,3)):
    if stage=='inner':
        for q in folds:inner(project,out,q,device)
        return
    decisions=[read(out/'locks'/f'fold{q}.json') for q in range(4)]
    dep=deployment(decisions)
    write(out/'locks'/'deployment.json',dict(recipe=dep,source='four training-only fold votes'))
    if stage=='lock':return
    for q in ([4] if stage=='deploy' else folds):
        t='0123'.replace(str(q),'')
        modes=CFG['modes'] if stage=='ablations' else ['full']
        for mode in modes:
            if stage=='ablations' and mode=='full':continue
            job=Fit(project,out,device,dep if q==4 else decisions[q]['recipe'],mode,True)
            # Final fit before opening evaluation inputs.
            job.fields(t);job.arbiters(t);job.anchor(t)
            tasks=['t0123_q4'] if q==4 else [f't{t}_q{q}_{s}' for s in ('strict','stress')]
            for r in tasks:
                d=load_role(project,r,allowed=t,locked=True,k=job.cfg['k'])
                f=out/'predictions'/mode;f.mkdir(exist_ok=True,parents=True)
                dest=f/(r+'.npz')
                if dest.is_file():
                    with np.load(dest) as z:
                        assert all(np.array_equal(z[k],d[k]) for k in ['i','c'])
                    continue
                pr=job.predict(t,d)
                tmp=f/(r+'.pending.npz')
                np.savez_compressed(tmp,i=d['i'],c=d['c'],**pr)
                os.replace(tmp,dest)
                print('predictions',mode,r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--fold',type=int,choices=range(4))
    p.add_argument('--stage',choices=['inner','lock','predict','ablations','deploy'],required=True)
    a=p.parse_args();new=(a.project/'work/spectroflow_v5').resolve()
    if not a.out.resolve().is_relative_to(new):p.error('use work/spectroflow_v5/<run>')
    run(a.project,a.out,a.device,a.stage,range(4) if a.fold is None else [a.fold])


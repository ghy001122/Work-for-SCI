"""CUDA-only fit and input-only forward passes for the registered sprint."""
import argparse,json,math,os,random,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from network import Ranker,Lite
RUN=Path(__file__).resolve().parents[1]
DESIGN=json.loads((RUN/'configs/design.json').read_text())
CUT=DESIGN['thresholds']
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def jsonput(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item()),encoding='utf8');os.replace(tmp,path)
def checkpoint(path,value):
    tmp=path.with_suffix('.writing');torch.save(value,tmp);os.replace(tmp,path)
def seedall(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
def tensor(a,dtype=None):
    return torch.as_tensor(a,device='cuda',dtype=dtype)
class Data:
    def __init__(self,pack,corpus):
        self.a=pack;self.c=corpus
        self.channels=tensor(corpus['channels']);self.ram=tensor(corpus['donor_raman'],torch.float32)
        self.mask=tensor(corpus['donor_mask'],torch.float32)
        self.species=corpus['species'];self.split=pack['split']
    def query(self,idx,p=0):
        i=self.a['indices'][idx] if p==0 else self.a['perm'][idx,p-1]
        return self.channels[tensor(i,torch.long)]
    def inputs(self,idx,p=0):
        ii=tensor(self.a['donors'][idx],torch.long);q=self.query(idx,p)
        return (q,self.channels[ii],self.ram[ii],self.mask[ii],tensor(self.a['dmask'][idx],torch.bool),
                tensor(self.a['meta'][idx],torch.long),tensor(self.a['features'][idx,:,p]))
    def output_target(self,idx,beta):
        x=tensor(self.a['metrics'][idx]);tp,fp,fn,rmse=x.unbind(-1)
        denom=2*tp+fp+fn; f=torch.where(denom>0,2*tp/denom,1.)
        val=(f-f[:,:1])/.02-(rmse-rmse[:,:1])/.002-beta*(fp-fp[:,:1])
        return val
    def normalize(self,rows):
        features=self.a['features'][rows,:,0][self.a['allowed'][rows]]
        return tensor(features.mean(0)),tensor(features.std(0).clip(.025))
    def balanced(self,rows,seed):
        names=self.species[self.a['indices'][rows]]
        rng=np.random.default_rng(seed);sp=np.unique(names)
        # Equal expected weight per species and per specimen within species.
        chosen=np.concatenate([rng.permutation(sp) for _ in range(math.ceil(len(rows)/len(sp)))])[:len(rows)]
        return np.array([rng.choice(rows[names==s]) for s in chosen])
    def loss(self,net,arm,idx,mu,sd,cfg,aux):
        if arm=='Lite':
            i=tensor(self.a['indices'][idx],torch.long)
            raw=net(self.query(idx))
            anchor=tensor(self.a['donor0'][idx]*self.a['info'][idx,:1],torch.float32)
            pred=anchor+.10*raw; mask=self.mask[i];truth=self.ram[i]
            mse=((pred-truth).square()*mask).sum(1)/mask.sum(1).clamp_min(1)
            pyramid=(F.max_pool1d((pred*mask)[:,None],8,8)-F.max_pool1d((truth*mask)[:,None],8,8)).square().mean((1,2))
            cosine=1-F.cosine_similarity(pred*mask,truth*mask)
            return (mse+.2*pyramid+.1*cosine).mean()
        inputs=self.inputs(idx); scores=net(*inputs,mu,sd)
        y=self.output_target(idx,cfg['beta']);valid=tensor(self.a['allowed'][idx])
        hub=(F.smooth_l1_loss(scores,y,reduction='none')*valid).sum(1)/valid.sum(1).clamp_min(1)
        a,b=torch.multinomial(valid.float(),48,replacement=True),torch.multinomial(valid.float(),48,replacement=True)
        diff=y.gather(1,a)-y.gather(1,b);active=diff.abs()>1.e-5
        ranking=F.softplus(-diff.sign()*(scores.gather(1,a)-scores.gather(1,b)))
        rank=(ranking*active).sum(1)/active.sum(1).clamp_min(1)
        loss=hub.mean()+.25*rank.mean()
        if aux and cfg['shift']>0:loss=loss+cfg['shift']*net.shift_loss(inputs[0])
        return loss

def aggregate(m,sp):
    values=[]
    for s in np.unique(sp):
        z=m[sp==s];tp,fp,fn=z[:,:3].sum(0);den=2*tp+fp+fn
        values.append([2*tp/den if den else 1.,z[:,3].mean(),fp/len(z),tp/(tp+fn) if tp+fn else np.nan])
    f,r,fp,rec=np.nanmean(values,axis=0)
    return dict(macro_f1=float(f),rmse=float(r),actual_fp=float(fp),recall=float(rec),Q=float((f-.18)/.02+(.122-r)/.002))
def order(z):
    if 'loss' in z:return (z['loss'],)
    return (0 if z['actual_fp']<=1.30 else 1,0 if z['actual_fp']<=1.30 else z['actual_fp'],-z['Q'],-z['recall'],z['actual_fp'],-z['cut'])
def infer(net,ds,arm,rows,mu,sd,nperm=1):
    with torch.no_grad():
        net.eval();out=[]
        for ids in np.array_split(rows,max(1,math.ceil(len(rows)/8))):
            if arm=='Lite':y=net(ds.query(ids)).cpu().numpy()
            else:y=np.stack([net(*ds.inputs(ids,p),mu,sd).cpu().numpy() for p in range(nperm)],-1)
            out.append(y)
        return np.concatenate(out)
def assess(net,ds,arm,rows,mu,sd):
    a=ds.a
    result=infer(net,ds,arm,rows,mu,sd)
    if arm=='Lite':
        ii=a['indices'][rows]; real=ds.c['donor_raman'][ii];mask=ds.c['donor_mask'][ii]
        pred=a['donor0'][rows]*a['info'][rows,:1]+.1*result
        err=np.sqrt((((pred-real)**2)*mask).sum(1)/mask.sum(1))
        sp=ds.species[ii]
        return dict(loss=float(np.mean([err[sp==s].mean() for s in np.unique(sp)])))
    scores=np.where(a['allowed'][rows],result[:,:,0],-np.inf)
    best=scores.argmax(1); j=np.arange(len(rows)); options=[]
    for cut in CUT:
        chosen=np.where(scores[j,best]>cut,best,0)
        options.append(dict(cut=cut,**aggregate(a['metrics'][rows,chosen],ds.species[a['indices'][rows]])))
    return min(options,key=order)
def train(ds,arm,cfg,seed,fold,rows,val,epochs,name,base_seed):
    seedall(base_seed);net=(Lite() if arm=='Lite' else Ranker(cfg['D'],arm=='Transformer')).cuda()
    nparams=sum(p.numel() for p in net.parameters());assert nparams<=(300000 if arm=='Lite' else 500000)
    optim=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=DESIGN['budget']['max_epochs'])
    mu,sd=ds.normalize(rows);trace=[];best=None;chosen=0
    path=RUN/'checkpoints'/f'{name}_{arm}.pt'; resume=RUN/'checkpoints'/f'{name}_{arm}_resume.pt'
    if path.is_file():return torch.load(path,map_location='cpu')
    if resume.is_file():
        rec=torch.load(resume,map_location='cuda');net.load_state_dict(rec['state']);optim.load_state_dict(rec['optim']);scheduler.load_state_dict(rec['scheduler'])
        trace=rec['trace'];best=rec['best'];chosen=rec['chosen'];torch.set_rng_state(rec['cpu'].cpu());torch.cuda.set_rng_state(rec['gpu'].cpu())
    if arm!='Lite' and not trace:
        v=rows[:min(8,len(rows))]; ss=infer(net,ds,arm,v,mu,sd)[:,:,0];det=ds.a['features'][v,:,0,:2].mean(-1)
        if np.abs(ss-det).max()>1e-6:raise ValueError('Residual initialization failed')
    for epoch in range(len(trace)+1,epochs+1):
        net.train();total=[];orderidx=ds.balanced(rows,base_seed+epoch)
        for j,ids in enumerate(np.array_split(orderidx,max(1,math.ceil(len(orderidx)/8)))):
            optim.zero_grad(set_to_none=True)
            loss=ds.loss(net,arm,ids,mu,sd,cfg,aux=(j%5==0 and epoch<=max(1,epochs*0.75)))
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step();total.append(loss.item())
        scheduler.step();v=assess(net,ds,arm,val,mu,sd) if val is not None else None
        trace.append(dict(epoch=epoch,mean_train_loss=float(np.mean(total)),validation=v))
        if v is None or best is None or order(v)<order(best):
            chosen=epoch;best=v
            checkpoint(path.with_suffix('.best'),dict(state={k:t.detach().cpu() for k,t in net.state_dict().items()},center=mu.cpu(),scale=sd.cpu(),config=cfg,chosen=chosen,parameters=nparams,arm=arm))
        checkpoint(resume,dict(state=net.state_dict(),optim=optim.state_dict(),scheduler=scheduler.state_dict(),trace=trace,best=best,chosen=chosen,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        if val is not None and epoch-chosen>=DESIGN['budget']['patience']:break
    final=torch.load(path.with_suffix('.best'),map_location='cpu');final.update(trace=trace,best_validation=best)
    checkpoint(path,final)
    print(name,arm,'chosen',chosen,'epochs',len(trace),'objective',best,flush=True)
    return final

def main():
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('seed',type=int);p.add_argument('fold',type=int);p.add_argument('--tag',default='');a=p.parse_args()
    job=f'{a.job}_s{a.seed}_f{a.fold}'+('_'+a.tag if a.tag else '')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for registered new networks')
    if a.job=='bench':
        from bench_arms import run
        run(a.fold,job)
        return
    if a.job in ('external','stress'):
        from apply_locked import run
        run(a.job,a.fold,job)
        return
    if a.job in ('stress','external','bench'):
        c=arrays(RUN/'cache'/f'{job}_corpus.npz') if (RUN/'cache'/f'{job}_corpus.npz').exists() else arrays(RUN/'cache/internal_corpus.npz')
    else:c=arrays(RUN/'cache/internal_corpus.npz')
    ds=Data(arrays(RUN/'cache'/f'{job}.npz'),c);summary={};outputs={}
    if a.job in ('fit','full','confirm','lite'):
        trainids=np.where(ds.split==0)[0];val=np.where(ds.split==1)[0];full=np.where(ds.split==2)[0]
        if len(trainids) and len(val):
            assert not set(c['species'][ds.a['indices'][trainids]])&set(c['species'][ds.a['indices'][val]])
            allowed=set(c['species'][ds.a['indices'][val]])
            for row in trainids:
                if set(c['species'][ds.a['donors'][row][ds.a['dmask'][row]]])&allowed:raise ValueError('Inner-validation donor leakage')
        for k,arm in enumerate(('Transformer',) if a.job=='full' else ('Transformer','MLP','Lite')):
            base=a.seed+100*a.fold+k*10
            cfg=DESIGN['modelA']
            if a.job=='fit':
                try:
                    selected=train(ds,arm,cfg,a.seed,a.fold,trainids,val,30,job+'_selectA',base)
                except FloatingPointError:
                    cfg=DESIGN['modelB'];selected=train(ds,arm,cfg,a.seed,a.fold,trainids,val,30,job+'_selectB',base)
                epochs=selected['chosen']
            else:
                locked=json.loads((RUN/'cache'/f'{job}_schedule.json').read_text())[arm];epochs=locked['epochs'];cfg=locked['config']
            deployed=train(ds,arm,cfg,a.seed,a.fold,full,None,epochs,job,base+3)
            summary[arm]=dict(epochs=epochs,parameters=deployed['parameters'],config=cfg,
                              selection=selected['best_validation'] if a.job=='fit' else 'locked',n_full=len(full))
    else:
        for arm in (('Transformer',) if a.job in ('external','stress','bench') else ('Transformer','MLP','Lite')):
            modeljob='fit' if a.seed==2026 else 'confirm'
            if a.job=='external':modeljob='full'
            file=RUN/'checkpoints'/f'{modeljob}_s{a.seed}_f{a.fold}_{arm}.pt'
            state=torch.load(file,map_location='cpu'); net=(Lite() if arm=='Lite' else Ranker(state['config']['D'],arm=='Transformer')).cuda()
            net.load_state_dict(state['state'])
            timing=time.perf_counter()
            outputs[arm]=infer(net,ds,arm,np.arange(len(ds.split)),state['center'].cuda(),state['scale'].cuda(),4)
            summary[arm]=dict(samples=len(ds.split),seconds=time.perf_counter()-timing)
        target=RUN/'cache'/f'{job}_output.npz';tmp=target.with_suffix('.writing')
        with tmp.open('wb') as fo:np.savez_compressed(fo,names=ds.a['names'],**outputs)
        os.replace(tmp,target)
    jsonput(RUN/'tables'/f'{job}.json',summary)
if __name__=='__main__':main()

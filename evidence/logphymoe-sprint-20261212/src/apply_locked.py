"""One query per call: frozen B, fresh S4 retrieval, physical transport and locked CUDA scorer."""
import hashlib,json,time,sys,os
from pathlib import Path
import numpy as np
import torch
from network import Ranker,Lite
RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN/'src/original'))
from physpec_bridge.geometry import IR,RAMAN
from src.preprocess import grid_and_mask
from specbridge_v2.data import distance,feature,amplitude
from build_source_params import project_column,calc
from stage0_gpu import make_models,get_upstream,modality_images,raw_features,seed_for_query
from gpu_codec import read_codec
from physics import build,log_channels

def load(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def frozen_path(location):
    native=Path(str(location))
    override=os.environ.get('LOGPHY_PROJECT_ROOT')
    if not override:return native
    relative=native.as_posix().split('/Work_for_SCI/',1)[-1]
    if not relative.startswith('runs/autodl/') or '..' in Path(relative).parts:raise ValueError(native)
    return Path(override)/relative
def cuda(a,dtype=torch.float32):return torch.as_tensor(a,dtype=dtype,device='cuda')
def pick(scores,mask,cut):
    j=int(np.argmax(np.where(mask,scores,-np.inf)))
    return j if scores[j]>cut else 0
def prep_native(xy,condition,sid):
    x,y=xy.T; raw=xy
    hide=()
    if condition.startswith('mask'):
        fraction=int(condition[4:])/100;end=IR[0]+fraction*(IR[-1]-IR[0])
        hide=((IR[0],end),);raw=xy[(x<IR[0])|(x>end)]
    elif condition.startswith('snr'):
        db=int(condition[3:]);rng=np.random.default_rng(20261211^int.from_bytes(hashlib.blake2b(str(sid).encode(),digest_size=8).digest(),'little'))
        observed=(x>=IR[0])&(x<=IR[-1]); centered=y-y[observed].min()
        eps=rng.standard_normal(len(y));eps*=np.sqrt(np.mean(centered[observed]**2)/np.mean(eps[observed]**2))*10**(-db/20)
        y=y+eps
    xv,m=grid_and_mask(x,y,IR,5,hidden_intervals=hide)
    return xv,m,calc(project_column(raw,True)[0])

class Application:
    def __init__(self,job,f,inp,lib):
        self.lib=lib;self.input=inp;self.name=job
        if job=='external':
            contract=frozen_path(inp['frozen_contract']);rec=json.loads(contract.read_text())
            weight=contract.parent/rec['checkpoint']
            assert rec['variant']=='B' and int(rec['seed'])==2026 and len(set(rec['train_species']))==88
        else:weight=frozen_path(inp['weight'])
        classes,_=make_models(torch,get_upstream(None)); self.b=classes['B']().cuda()
        self.b.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);self.b.eval()
        tag='full' if job=='external' else 'fit'; sw=RUN/'checkpoints'/f'{tag}_s2026_f{f}_Transformer.pt'
        state=torch.load(sw,map_location='cpu');self.net=Ranker(state['config']['D'],True).cuda()
        self.net.load_state_dict(state['state']);self.net.eval();self.mu=state['center'].cuda();self.sd=state['scale'].cuda()
        self.params_b=sum(p.numel() for p in self.b.parameters());self.params_net=sum(p.numel() for p in self.net.parameters())
        self.scale={k[6:]:v for k,v in lib.items() if k.startswith('scale_')};self.ranker={k[5:]:v for k,v in lib.items() if k.startswith('rank_')}
        self.weight_bytes=weight.stat().st_size;self.neural_bytes=sw.stat().st_size;self.lite=None
        if job=='stress':
            self.lite=Lite().cuda(); lstate=torch.load(RUN/'checkpoints'/f'fit_s2026_f{f}_Lite.pt',map_location='cpu')
            self.lite.load_state_dict(lstate['state']);self.lite.eval()
    def retrieval(self,x,m):
        l=self.lib;dd=distance(x,m,l['ir'],l['ir_mask']);order=np.lexsort((l['ids'],dd))
        short=order[np.isfinite(dd[order])][:10]
        if not len(short):raise ValueError('No legal overlapping donor')
        features=np.stack([feature(x,m,l['ir'][j],l['ir_mask'][j],np.where(l['mask'][j],l['raman'][j],l['mean']),l['mask'][j]) for j in short])
        rank=self.ranker
        score=-2*dd[short]+l['density'][short]+.25*np.ptp(dd[short])*np.tanh(((features-rank['mu'])/rank['sd'])@rank['coef']+rank['intercept'])
        out=[];seen=set()
        for t in np.lexsort((l['ids'][short],-score)):
            j=short[t]
            if l['species'][j] not in seen:
                seen.add(l['species'][j]);out.append((j,float(amplitude(self.scale,features[t]))))
            if len(out)==5:break
        return out
    def baseline(self,x,m,par,sid):
        q=dict(sample_id=np.asarray([sid]),ir=x[None],ir_mask=m[None],ir_axis=IR,src_params_raw=par[None])
        pix=modality_images(q,'ir',[0],None,'stripe');param=raw_features(q,'ir',[0],None)
        seed_for_query(torch,sid,2026)
        pred=self.b(cuda(pix)/255,cuda(param))[0][0,0].cpu().numpy()
        return read_codec('stripe',RAMAN,pred)[0]
    def one(self,n,condition,measure):
        inp=self.input;sid=inp['ids'][n];l=self.lib
        def query():
            if self.name=='external':return inp['x'][n],inp['mask'][n],inp['params'][n]
            lo,hi=inp['offset'][n:n+2];return prep_native(inp['native'][lo:hi],condition,sid)
        torch.cuda.synchronize();tic=time.perf_counter()
        x,m,par=query();b=self.baseline(x,m,par,sid)
        t_b=time.perf_counter()-tic;pool=self.retrieval(x,m)
        ds=[(l['ir'][j],l['ir_mask'][j],l['raman'][j],l['mask'][j],l['mean'],amp) for j,amp in pool]
        donor=pool[0][1]*np.where(ds[0][3],ds[0][2],l['mean']).astype(float)
        coeff=inp['controller'][n];s4=np.stack([.9*g*c*donor+.1*b for g,c,cut in coeff])
        t_s4=time.perf_counter()-tic
        spec,meta,feat=build(x,m,[],ds,1.,np.zeros(625));assert np.allclose(spec[0],donor,rtol=0,atol=1e-12)
        ids=np.asarray([j for j,_ in pool]); q=cuda(log_channels(x,m)[None]); don=cuda(np.stack([log_channels(l['ir'][j],l['ir_mask'][j]) for j in ids])[None])
        slots=np.arange(len(ids))<int(inp['pool'])
        scores=self.net(q,don,cuda(l['raman'][ids][None]),cuda(l['mask'][ids][None]),cuda(slots[None],torch.bool),
               cuda(meta[None],torch.long),cuda(feat[:,0][None]),self.mu,self.sd)[0].cpu().numpy()
        allowed=(meta[:,0]<int(inp['pool']))&((meta[:,2]!=2) if str(inp['kind'])=='linear' else True)
        choices=[pick(scores,allowed,row[2]) for row in coeff]
        pred=np.stack([.9*g*c*spec[j]+.1*b for (g,c,_),j in zip(coeff,choices)])
        torch.cuda.synchronize();total=time.perf_counter()-tic
        lite_time=np.nan
        if self.lite is not None and measure:
            start=time.perf_counter()
            lx,lm,_=query();pool2=self.retrieval(lx,lm);jj,am=pool2[0];ld=am*np.where(l['mask'][jj],l['raman'][jj],l['mean']).astype(float)
            ly=self.lite(cuda(log_channels(lx,lm)[None]))[0].cpu().numpy()
            _=.9*coeff[0,0]*coeff[0,1]*ld+.1*ly;torch.cuda.synchronize();lite_time=time.perf_counter()-start
        return b,s4,pred,meta[choices],l['ids'][ids[meta[choices,0]]],(t_b,t_s4,total,lite_time)
def run(job,fold,name):
    inp=load(RUN/'cache'/f'{name}.npz');lib=load(RUN/'cache'/f'{name}_library.npz')
    app=Application(job,fold,inp,lib); conditions=inp['conditions'];ids=inp['ids']
    baseline=[];anchors=[];pred=[];actions=[];donors=[];timings=[]
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        app.one(0,conditions[0],False)   # kernel warm-up; no per-query values retained
        for cond in conditions:
            for n in range(len(ids)):
                b,a,y,c,ds,t=app.one(n,cond,cond=='clean')
                baseline.append(b);anchors.append(a);pred.append(y);actions.append(c);donors.append(ds);timings.append(t)
            print(job,fold,str(cond),len(ids),'finished',flush=True)
    target=RUN/'cache'/f'{name}_output.npz';temp=target.with_suffix('.writing')
    with temp.open('wb') as f:np.savez_compressed(f,ids=np.tile(ids,len(conditions)),condition=np.repeat(conditions,len(ids)),B=baseline,S4_B10=anchors,Transformer=pred,actions=actions,donors=donors,timing=timings,raman_axis=RAMAN)
    os.replace(temp,target)
    rec=dict(batch=1,cached_query_inputs=False,conditions=conditions.tolist(),n_queries=len(ids),B_parameters=app.params_b,added_parameters=app.params_net,
             weight_bytes_B=app.weight_bytes,weight_bytes_ranker_checkpt=app.neural_bytes,library_bytes=(RUN/'cache'/f'{name}_library.npz').stat().st_size,
             peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),timing_columns=['B','S4_B10','Transformer','S4-Lite10'])
    (RUN/'tables'/f'{name}.json').write_text(json.dumps(rec,indent=2))

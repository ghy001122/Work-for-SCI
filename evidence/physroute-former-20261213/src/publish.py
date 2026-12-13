from engine import *
from selection import choose_cut
NMS=('neural','mlp')
def load(name):
    ck=torch.load(K/(name+'.pt'),map_location='cpu');net=Router(**ck['recipe']).cuda();net.load_state_dict(ck['weights']);net.eval();return net,ck

def score(z,name):
    net,ck=load(name);X,_=transform(z,ck['rule'],'cuda',ck['stats']);return predict(net,X)
def gap(z,s):
    a=np.sort(np.where(z['legal'],s,-np.inf),axis=1);return np.where(z['legal'].sum(1)>1,a[:,-1]-a[:,-2],np.nan)
def scale(z,s):
    g=gap(z,s);ok=g[np.isfinite(g)&(g>0)];v=float(np.median(ok)) if len(ok) else 1.;ds=z['dist'][:,0];u=z['dis'].mean(1);return dict(s=v,d=np.sort(ds[np.isfinite(ds)]).tolist(),u=np.sort(u).tolist(),m=np.sort(1/(1+g[np.isfinite(g)]/v)).tolist())
def risks(z,s,sc):
    def rank(key,x,bad=1.):
        a=sc[key];return np.where(np.isfinite(x),(np.searchsorted(a,x)+np.searchsorted(a,x,side='right'))/max(2*len(a),1),bad)
    d=rank('d',z['dist'][:,0]);u=rank('u',z['dis'].mean(1));m=rank('m',1/(1+gap(z,s)/sc['s']),.5);return np.stack([d,u,(d+u)/2,(d+u+m)/3],1)
def infer(z,f,lock):
    z['r']=ruleidx(z,lock['rule']);z['fixed']=fixed(z,lock['fixed'])
    for nm in NMS:z[nm+'_s'],z[nm+'_local'],z[nm+'_ctx']=score(z,'f%d_%s_final'%(f,nm))
def calib(z,lock,p,sc):
    labelled(z);ref=groups(z,z['r']);cal={'ref':ref}
    for nm in NMS:
        direct=lock[nm]['tau'] is None;grid=[0.] if direct else [0.,.25,.5];gg=[groups(z,hard(z,z[nm+'_s'],t)[1]) for t in grid];tau,_,ok=choose_cut(grid,gg,ref,[1.3,1.][p]);cal[nm]=dict(grid=grid,g=gg,tau=0 if direct else (tau if ok else 'inf'),ok=bool(ok),direct=direct)
    cal['risk_cut']=np.median(risks(z,z['neural_s'],sc)[z['c']==0],axis=0).tolist();return cal

def apply(z,cal,half,sc):
    for nm in NMS:
        tau=np.array([float(cal[t][nm]['tau']) for t in half]);z[nm+'_tau']=tau;z[nm+'_j'],z[nm]=hard(z,z[nm+'_s'],tau)
    z['risk']=risks(z,z['neural_s'],sc);z['risk_cut']=np.array([cal[h]['risk_cut'] for h in half]);assert np.isfinite(z['ys']).all() and z['ys'].min()>=-1e-7

def store(path,z):
    write(path,**{k:v for k,v in z.items() if k not in ('edge','can','comp','aux')})
def permute(z,f):
    from scipy.optimize import linear_sum_assignment
    net,ck=load('f%d_neural_final'%f);X,_=transform(z,ck['rule'],'cuda',ck['stats']);sp=corpus()['species'][z['i']];rng=np.random.default_rng(2026+f)
    for j in range(3):
        ix=np.arange(len(sp))
        for c in range(5):
            idx=np.where(z['c']==c)[0];ss=sp[idx];a,b=linear_sum_assignment(rng.random((len(idx),len(idx)))+100*(ss[:,None]==ss[None]));ix[idx[a]]=idx[b]
        assert (sp[ix]!=sp).all();xx=dict(X,x=X['x'][ix],glob=X['glob'][ix]);s=predict(net,xx)[0];z['perm%d'%j]=hard(z,s,z['neural_tau'])[1];z['perm%d_index'%j]=ix;z['perm%d_score'%j]=s

def run(f):
    d=corpus();lock=cfg(G/('lock%d.json'%f));v=read(A/('val%d.npz'%f));s=score(v,'f%d_t%d'%(f,lock['neural']['trial']))[0];sc=scale(v,s);js(G/('scale%d.json'%f),sc);del v
    lib=scope(f,'outer');ids=np.array(lib.scope['query']);half=d['half'];assert len(set(d['species'][ids]))==22
    for p in range(2):
        cal=[]
        for h in (0,1):
            use=ids[half[ids]!=h];assert len(set(d['species'][use]))==11
            z=make(f,'outer',2,p,h,ids=use,lib=lib);infer(z,f,lock);cal.append(calib(z,lock,p,sc));store(A/('pubcal%d_%d_%d.npz'%(f,p,h)),z)
        js(G/('cal%d_%d.json'%(f,p)),cal);z=make(f,'outer',3,p,-1,lib=lib,diag=p==0);infer(z,f,lock);apply(z,cal,half[z['i']].astype(int),sc)
        if p==0:
            permute(z,f);write(A/('diag%d.npz'%f),**{k:z.pop(k) for k in list(z) if k.startswith('cross_')})
        store(A/('pub%d_%d.npz'%(f,p)),z);print('published',f,p,len(z['i']),flush=True)

"""Fold-local retrieval, foreign-species witnesses, augmented robust amplitude fitting."""
import numpy as np
from functools import lru_cache
from scipy.optimize import minimize
from scipy.special import expit
from base import C,CK,read,write,corpus,scopes,CW,measure
def hub(table,rows,species):
    names=np.unique(species[rows])
    h=np.column_stack([table[:,species[rows]==n].min(axis=1) for n in names])
    h[species[rows,None]==names[None,:]]=np.inf
    return np.sort(h,axis=1)[:,:5].mean(1) if len(names)>=6 else np.full(len(rows),np.inf)
def dist(g,v,rough_q,rough_d,cut):
    rms=g[...,0]
    if v==0:return rms
    if v==2:
        use=(rough_q<=cut)&(rough_d<=cut)&(g[...,5]==0)
        rms=np.where(use,.8*rms+.2*g[...,1],rms)
    return rms+.05*(1-g[...,4])
@lru_cache(None)
def geometry(v):
    return np.load(C/f"geom{v}.npy",mmap_mode="r"),np.load(C/f"witness{v}.npy",mmap_mode="r")
@lru_cache(None)
def quality():return read(C/"quality.npz")
@lru_cache(None)
def oldlib(key):
    with np.load(C/"libraries.npz") as a:return {k[len(key)+1:]:a[k] for k in a.files if k.startswith(key+"_")}
class Library:
    def __init__(self,scope):
        d=self.d=corpus();self.scope=scope;self.fit=np.array(scope["fit"]);self.old=oldlib(scope["library"])
        self.q=quality();self.rough_cut=np.quantile(self.q["donorrough"][self.fit],.95)
        self.heads={};self.ranks={};self.external_data=None
    @lru_cache(180)
    def assets(self,exclude):
        d=self.d;r=self.fit if exclude=="" else self.fit[d["species"][self.fit]!=exclude]
        m=d["ym"][r];mean=(np.where(m,d["y"][r],0).astype(float).sum(0)/np.maximum(m.sum(0),1)).astype("f")
        fill=np.where(d["ym"][r],d["y"][r],mean);lr=np.log(np.sqrt(np.mean(np.square(fill,dtype=float),1))+1e-5)
        return r,mean,lr
    @lru_cache(1900)
    def density(self,exclude,v,maskid):
        r,_,_=self.assets(exclude);q=self.q
        if v==0:z=np.asarray(geometry(0)[0][3,0])[np.ix_(r,r)][:,:,0]
        else:
            g=np.asarray(geometry(v)[1][maskid])[np.ix_(r,r)] if maskid>=0 else self.external_data["witness"][v][-1-maskid][np.ix_(r,r)]
            z=dist(g,v,q["donorrough"][r,None],q["donorrough"][r],self.rough_cut)
        return hub(z,r,self.d["species"])
    def shortlist(self,stream,c,i,v,exclude=""):
        d=self.d;r,mean,lr=self.assets(exclude);q=self.q
        if stream>=0:
            g=geometry(v)[0][stream,c,i,r];rough=q["rough"][stream,c,i];mid=int(q["maskid"][c,i]);m=d["mask"][c,i]
        else:
            ex=self.external_data;g=ex["geo"][v][i,r];rough=ex["rough"][i];mid=ex["mid"][i];m=ex["mask"][i]
        dd=dist(g,v,rough,q["donorrough"][r],self.rough_cut)
        idx=np.lexsort((d["ids"][r],dd));idx=idx[np.isfinite(dd[idx])][:10];j=r[idx];z=g[idx]
        feat=np.column_stack((z[:,2],z[:,3],z[:,0],lr[idx],d["ym"][j].mean(1),np.full(len(j),1-m.mean()),1-z[:,4]))
        original=feat.copy();original[:,5]=m.mean();original[:,6]=z[:,4]*m.mean()
        density=self.density(exclude,v,mid)[idx];sparse=not np.isfinite(density).all()
        if sparse:density=np.zeros(len(idx))
        return j,feat,original,dd[idx],density,mean,sparse
    def order(self,short,v):
        j,ft,old,distances,den,_,_=short
        if len(j)==0:return []
        features,rank=(old,self.old) if v==0 else (ft,self.ranks[v])
        z=(features-rank["r_mu"])/rank["r_sd"]
        score=-2*distances+den+.25*np.ptp(distances)*np.tanh(z@rank["r_coef"]+rank["r_intercept"])
        order=[];seen=set()
        for t in np.lexsort((self.d["ids"][j],-score)):
            s=self.d["species"][j[t]]
            if s not in seen:seen.add(s);order.append(t)
            if len(order)==5:break
        return order
    def fit_model(self,v):
        name=self.scope["library"][:40];path=CK/f"head_{name}_{v}.npz"
        if path.is_file():
            a=read(path);self.heads[v]=a
            if v:self.ranks[v]=a
            return
        d=self.d;sp=d["species"];sizes={s:sum(sp[self.fit]==s) for s in set(sp[self.fit])}
        entries=[];rx=[];dif=[];dw=[]
        for i in self.fit:
            ex=sp[i]
            for c,w in enumerate(CW):
                item=self.shortlist(0,c,i,v,ex)
                j,ft,orig,dd,de,mu,sparse=item
                if not len(j):continue
                mass=w/sizes[ex];entries.append((i,mass,item))
                if not v:continue
                # The original ranker compares the unscaled filled donors, independent of the amplitude target.
                u=[]
                for n in j:
                    key=(i,n)
                    if key not in self._util:
                        a,b,fn,e=measure(i,np.where(d["ym"][n],d["y"][n],mu));self._util[key]=2*a/max(1,2*a+b+fn)-e
                    u.append(self._util[key])
                aa,bb=np.triu_indices(len(j),1);sg=np.sign(np.asarray(u)[aa]-np.asarray(u)[bb])
                if np.any(sg):
                    dif.append(((ft[aa]-ft[bb])*sg[:,None])[sg!=0]);dw.extend([mass]*(sg!=0).sum())
                rx.append((ft,mass))
        if v:
            X=np.concatenate([t[0] for t in rx]);W=np.concatenate([np.full(len(z),w) for z,w in rx])
            mu=np.average(X,axis=0,weights=W);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=W)).clip(1e-6)
            beta=np.zeros(7)
            if dif:
                dx=np.concatenate(dif)/sd;pw=np.asarray(dw);pw/=pw.sum()
                def loss(b):
                    z=dx@b;return np.dot(pw,np.logaddexp(0,-z))+.01*b@b,-(dx.T@(pw*expit(-z)))+.02*b
                res=minimize(loss,beta,jac=True,method="L-BFGS-B");beta=res.x
            self.ranks[v]=dict(r_mu=mu,r_sd=sd,r_coef=beta,r_intercept=0.)
        X=[];Y=[];W=[]
        for i,mass,short in entries:
            j,ft,orig,dd,de,mu,spare=short;t=self.order(short,v)[0];k=j[t]
            z=np.where(d["ym"][k],d["y"][k],mu)[d["ym"][i]].astype(float);y=d["y"][i,d["ym"][i]]
            X.append(ft[t]);Y.append(np.log(np.clip(z@y/(z@z+1e-12),.025,2)));W.append(mass)
        X=np.stack(X);Y=np.asarray(Y);W=np.asarray(W);W/=W.mean()
        mu=np.average(X,weights=W,axis=0);sd=np.sqrt(np.average((X-mu)**2,weights=W,axis=0));active=sd>1e-6
        Z=np.column_stack((np.ones(len(X)),np.clip((X-mu)/np.where(active,sd,1),-4,4)*active))
        b=np.zeros(8)
        for step in range(35):
            w=W*np.minimum(1,.35/np.maximum(abs(Y-Z@b),1e-10))
            bn=np.linalg.solve(Z.T@(w[:,None]*Z)+np.diag([0]+[10]*7),Z.T@(w*Y))
            diff=np.max(abs(b-bn));b=bn
            if diff<1e-9:break
        self.heads[v]=dict(mu=mu,sd=sd,active=active,b=b)
        write(path,**self.heads[v],**self.ranks.get(v,{}))
    def fit_all(self,versions=(0,1,2)):
        self._util={}
        for v in versions:self.fit_model(v)
    def query(self,stream,c,i,arm):
        v={"R0":0,"neutral":0,"R0a":0,"R1":1,"R2":2}[arm]
        sh=self.shortlist(stream,c,i,v);j,ft,old,dd,_,mu,sparse=sh
        if not len(j):
            if v:
                back=self.query(stream,c,i,"R0a");back["fallback"]=True;return back
            return dict(j=[],amp=[],mean=mu,fallback=True,dist=np.inf,raw=[],z=[],terms=[],sparse=True)
        ix=self.order(sh,v)
        if arm in ("R0","neutral"):
            p=self.old;z=(old[ix]-p["s_mu"])/p["s_sd"];coef=p["s_b"]
            if arm=="neutral":z[:,5:]=0
        else:
            p=self.heads[v];z=np.clip((ft[ix]-p["mu"])/np.where(p["active"],p["sd"],1),-4,4)*p["active"];coef=p["b"]
        terms=z*coef[1:];raw=coef[0]+terms.sum(1)
        return dict(j=j[ix],amp=np.exp(np.clip(raw,np.log(.025),np.log(2))),mean=mu,raw=raw,z=z,terms=terms,dist=float(dd[ix[0]]),fallback=False,sparse=sparse)
def getlib(f,scope):
    return Library(scopes()[str(f)+"/"+scope])

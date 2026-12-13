from experts import *
import torch
from torch import nn
from torch.nn import functional as F
from physics import LOG
from physpec_bridge.geometry import segment_indices
BANDS=[(RAMAN>374)&(RAMAN<=850),RAMAN>850]
def peaks(y):return np.asarray(segment_indices(np.asarray(y,float),.1)[0],int)
def matches(a,b):
    i=j=n=0
    while i<len(a) and j<len(b):
        if abs(a[i]-b[j])<=4:n+=1;i+=1;j+=1
        elif a[i]<b[j]:i+=1
        else:j+=1
    return n
def decorate(z):
    if 'edge' in z:return z
    y=z['ys'];s=z['sig'];N=len(s);sup=z['support'];ref=z['legal'].argmax(1);rr=np.arange(N)
    n=np.linalg.norm(s,axis=2);nz=n>1e-7;shape=s/np.maximum(1e-7,n[:,:,None])*nz[:,:,None];l=np.log(n+1e-7);b=y[:,:,RAMAN<=374]
    z['aux']=np.stack([l-l[rr,ref,None],~nz,~nz[rr,ref,None]+np.zeros_like(l),b.mean(-1),b.max(-1),np.linalg.norm(b,axis=2),n],-1)
    z['can']=np.stack([y,s,s-s[rr,ref,None,:],shape-shape[rr,ref,None,:],np.gradient(s,2.,axis=-1),np.broadcast_to(RAMAN/1428,y.shape),sup],2).astype('f')
    pc=[[peaks(yy) for yy in row] for row in y];edge=np.zeros((N,6,6,12),'f');u=np.zeros((N,3),'f');miss=u.copy()
    for t,(i,j) in enumerate([(0,1),(0,2),(1,2)]):
        for r,a in enumerate(pc):
            den=len(a[i])+len(a[j]);miss[r,t]=not den;u[r,t]=1-2*matches(a[i],a[j])/max(den,1)
    for i in range(6):
        for j in range(6):
            a,b=i//2,j//2;v,w=i%2,j%2;e=edge[:,i,j];e[:,0:4]=[a==b,v==w,v,w];e[:,4]=z['op'][:,a,v,0];e[:,5]=z['op'][:,b,w,0];e[:,6]=z['donor'][:,a]==z['donor'][:,b]
            if v==w:
                m=BANDS[v];h=s[:,a][:,m];k=s[:,b][:,m];p,q=np.linalg.norm(h,axis=1),np.linalg.norm(k,axis=1);e[:,7]=(sup[:,a][:,m]&sup[:,b][:,m]).mean(1);e[:,8]=(h*k).sum(1)/np.maximum(1e-9,p*q);e[:,9]=np.clip(np.log((p+1e-7)/(q+1e-7)),-4,4)
                for r,x in enumerate(pc):
                    f,g=x[a][m[x[a]]],x[b][m[x[b]]];den=len(f)+len(g);e[r,10]=2*matches(f,g)/max(den,1);e[r,11]=not den or e[r,7]==0
    z.update(edge=edge,dis=u,empty=miss);return z

def ruleidx(z,rule):
    cut,rough,default=rule;r=np.where(z['glob'][:,1]<cut,1,np.where(z['glob'][:,3]>rough,2,default));leg=z['legal'];return np.where(leg[np.arange(len(r)),r],r,leg.argmax(1))
def transform(z,rule,device,stats=None):
    decorate(z);out={};fit=stats is None;stats={} if fit else stats
    for key in ['op','glob','aux']:
        a=np.nan_to_num(z[key].astype('f'),posinf=0,neginf=0)
        if fit:stats[key]=[a.mean(0).tolist(),a.std(0).tolist()]
        mu,sd=map(np.array,stats[key]);out[key]=np.clip((a-mu)/np.where(sd<1e-6,1,sd),-4,4)
    out.update({k:z[k] for k in ('x','can','edge','legal','comp') if k in z});out['r']=ruleidx(z,rule);out['ref']=z['legal'].argmax(1)
    if 'comp' in z:
        sp=corpus()['species'][z['i']];out['weight']=np.array([len(sp)/len(set(sp))/sum(sp==s)*5 for s in sp])*np.where(z['c']==0,.6,.1)
    return {k:torch.as_tensor(x,dtype=torch.bool if k=='legal' else torch.long if k in ('ref','r') else torch.float32,device=device) for k,x in out.items()},stats

def dense(i,h,o,drop=0.,zero=False):
    a=nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,o))
    if zero:nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias)
    return a
class Router(nn.Module):
    def __init__(self,graph='att',prior=True,drop=.1,**kw):
        super().__init__();self.graph=graph;self.prior=prior;self.check=None;self.do=nn.Dropout(drop)
        self.register_buffer('pos',torch.linspace(-1,1,1024));self.register_buffer('win',torch.tensor(np.stack([np.ones_like(LOG),((LOG>=374)&(LOG<=850)),((LOG>850)&(LOG<=1428))]),dtype=torch.float).reshape(3,128,8))
        self.ms=nn.ModuleList([nn.Conv1d(5,16,k,8,k//2) for k in (3,7,15)]);self.norm=nn.ModuleList([nn.LayerNorm(48) for _ in range(8)])
        self.null=nn.Parameter(torch.zeros(3,48));self.ff=dense(48,96,48,drop);self.cv=nn.Sequential(nn.Conv1d(48,96,1),nn.GLU(1),nn.Conv1d(48,48,7,padding=3,groups=48),nn.GroupNorm(6,48),nn.SiLU(),nn.Conv1d(48,48,1))
        self.osa=dense(48,96,48,drop) if graph=='mlp' else nn.Linear(48,144);self.qout=nn.Linear(48,48)
        self.cnn=nn.Sequential(nn.Conv1d(7,24,7,padding=3),nn.SiLU(),nn.Conv1d(24,48,5,padding=2),nn.SiLU());self.register_buffer('bands',torch.tensor(np.stack(BANDS),dtype=torch.float))
        self.ex=nn.Embedding(3,8);self.bnd=nn.Embedding(2,8);self.op=dense(40,64,48);self.film=dense(40,64,96,zero=True);self.emb=nn.Linear(48*4+7+3,48)
        if graph=='mlp':self.ctx=dense(48*2+12,128,48,drop)
        else:self.qkv=nn.Linear(48,96 if graph=='prox' else 144);self.bias=dense(12,24,4,zero=True);self.proj=nn.Linear(48,48)
        self.ff2=dense(48,96,48,drop);self.local=dense(96+48+7+8+7,64,1,drop,prior);self.res=dense(96+48+7+8+7,64,1,drop,True)
    def forward(self,z,inspect=False):
        x=z['x'];n=len(x);mask=x[:,2].reshape(n,128,8);vis=mask.mean(2);x=torch.cat((x,self.pos.expand(n,1,-1)),dim=1);a=torch.cat([layer(x) for layer in self.ms],1).transpose(1,2);a=a+.5*self.do(self.ff(self.norm[0](a)))
        def heads(u):return u.reshape(n,u.size(1),4,12).transpose(1,2)
        q=self.osa(self.norm[1](a))
        if self.graph!='mlp':
            q,k,v=map(heads,q.chunk(3,-1));logit=(q@k.transpose(-1,-2))/math.sqrt(12)+.25*(vis[:,None,None,:]+1e-6).log();att=logit.masked_fill(vis[:,None,None,:]<=0,-1e6).softmax(-1)*(vis[:,None,None,:]>0);q=(att@v).transpose(1,2).reshape(n,128,48)
        a=a+self.do(self.qout(q));a=a+self.do(self.cv(self.norm[2](a).transpose(1,2)).transpose(1,2));a=self.norm[3](a)
        w=(mask[:,None]*self.win[None]).sum(-1);den=w.sum(-1,keepdim=True);qt=torch.where(den>0,w@a/den.clamp_min(1),self.null[None]);q=qt[:,0,None].expand(-1,3,-1);gl=z['glob'][:,None].expand(-1,3,-1)
        sh=self.cnn(z['can'].flatten(0,1));cand=((sh@self.bands.T)/self.bands.sum(1)).transpose(1,2).reshape(n,3,2,48)
        ex=self.ex.weight[None].expand(n,-1,-1);op=torch.cat((z['op'],gl[:,:,None].expand(-1,-1,2,-1),ex[:,:,None].expand(-1,-1,2,-1),self.bnd.weight[None,None].expand(n,3,-1,-1)),3)
        gm,bt=(.5*self.film(op).tanh()).chunk(2,-1);cs=self.norm[4](cand)*(1+gm)+bt
        H=self.emb(torch.cat((cs,self.op(op),q[:,:,None].expand(-1,-1,2,-1),qt[:,None,1:].expand(-1,3,-1,-1),z['aux'][:,:,None].expand(-1,-1,2,-1),(den.squeeze(-1)<=0).float()[:,None,None].expand(-1,3,2,-1)),3)).reshape(n,6,48)
        valid=z['legal'].repeat_interleave(2,1);pairs=valid[:,None,:]&valid[:,:,None];h=self.norm[5](H)
        if self.graph=='mlp':
            m=(h*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None].clamp_min(1);e=(z['edge']*pairs[:,:,:,None]).sum(2)/pairs.sum(2,keepdim=True).clamp_min(1);Z=H+self.do(self.ctx(torch.cat((h,m.expand_as(h),e),-1)))
        else:
            parts=self.qkv(h).split(48,-1);qq,kk=map(heads,parts[:2]);logit=(qq@kk.transpose(-1,-2))/math.sqrt(12)+self.bias(z['edge']).tanh().permute(0,3,1,2);att=logit.masked_fill(~pairs[:,None],-1e6).softmax(-1)*pairs[:,None]
            if self.graph=='att':Z=H+self.do(self.proj((att@heads(parts[2])).transpose(1,2).reshape_as(H)))
            else:
                W=att.float().mean(1);W=.5*(W+W.transpose(1,2));W=W*(1-torch.eye(6,device=W.device));W=W/W.sum(2).amax(1)[:,None,None].clamp_min(1);L=torch.diag_embed(W.sum(2))-W
                Z=H.float();eta=1/1.2
                def energy(v):return (.5*(v-H).square()+.05*v*(L@v)+.01*(v-H).abs()).sum((1,2)).detach()
                if inspect:en=[energy(Z)]
                for _ in range(2):
                    u=Z-eta*(Z-H+.1*(L@Z))-H;Z=H+u.sign()*(u.abs()-.01*eta).relu()
                    if inspect:en.append(energy(Z))
                if inspect:
                    self.check=dict(asym=float((W-W.transpose(1,2)).abs().max()),degree=float(W.sum(2).max()),min=float(W.min()),increase=float(torch.diff(torch.stack(en),dim=0).max()),energy=[float(v.mean()) for v in en]);assert self.check['asym']<1e-6 and self.check['degree']<1.00001 and self.check['min']>=0 and self.check['increase']<=1e-5
                Z=Z+self.do(self.proj(self.norm[6](Z)))
        Z=Z+self.do(self.ff2(self.norm[7](Z)));other=torch.cat((q,z['aux'],ex,gl),2)
        loc=self.local(torch.cat((H.reshape(n,3,96),other),2)).squeeze(2);ctx=self.res(torch.cat((Z.reshape(n,3,96),other),2)).squeeze(2)
        s=loc+ctx+(.25*F.one_hot(z['r'],3).float() if self.prior else 0.);s=s-s.gather(1,z['ref'][:,None]);return s.masked_fill(~z['legal'],-1e6),a,vis,loc,ctx

def losses(net,z,U,scale,temp,inspect=False):
    valid=z['legal']&((torch.rand_like(U)>.10)|F.one_hot(z['ref'],3).bool());r=torch.where(valid.gather(1,z['r'][:,None])[:,0],z['r'],z['ref']);s,a,v,_,_=net(dict(z,legal=valid,r=r),inspect)
    L=(F.smooth_l1_loss(s,U,reduction='none')*valid).sum(1)/valid.sum(1).clamp_min(1);u=U.masked_fill(~valid,-1e6);t=(u/temp).softmax(1);lp=(s/temp).log_softmax(1);ce=-(t*lp).sum(1);reg=(lp.exp()*(u.amax(1,keepdim=True)-u)).sum(1)/scale
    q=F.normalize(a,dim=-1).reshape(-1,5,128,48);vis=v.reshape(-1,5,128);w=torch.minimum(vis,vis[:,:1]);vl=((q-q[:,:1].detach()).square().sum(3)*w).sum(2)/w.sum(2).clamp_min(1);loss=(z['weight']*(L+.25*ce+.10*reg+.05*vl.flatten())).mean();return loss,s

def hard(z,s,tau=None):
    r=z['r'];ix=np.arange(len(r));l=np.where(z['legal'],s,-np.inf);j=l.argmax(1);gap=l[ix,j]-l[ix,r];j=np.where(gap>0,j,r);k=j if tau is None else np.where(gap>tau,j,r);return j,k

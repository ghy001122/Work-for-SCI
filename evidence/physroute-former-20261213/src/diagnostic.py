from experts import *
def cross(lib,x,m,stream,c,i,row):
    import front
    a=np.full((2,2),np.nan);raw=a.copy();terms=np.full((2,2,7),np.nan);spec=np.zeros((2,2,625),'f')
    if c in (1,2):
        r,mean,lr=lib.assets('')
        for u,j in enumerate(row['donor'][:2]):
            for v in range(2):
                spec[u,v]=row['ys'][u]
                if j<0:continue
                g=front.geometry(v)[0][stream,c,i,j];p=lib.heads[v]
                ft=np.array([g[2],g[3],g[0],lr[np.flatnonzero(r==j)[0]],lib.d['ym'][j].mean(),1-m.mean(),1-g[4]])
                if not np.isfinite(ft).all():continue
                z=np.clip((ft-p['mu'])/np.where(p['active'],p['sd'],1),-4,4)*p['active'];terms[u,v]=z*p['b'][1:];raw[u,v]=p['b'][0]+terms[u,v].sum();a[u,v]=np.exp(np.clip(raw[u,v],np.log(.025),np.log(2)))
                spec[u,v]=row['sig'][u].astype(float)*(a[u,v]/row['amp'][u])+row['bg']
    return dict(cross_amp=a,cross_raw=raw,cross_terms=terms,cross_y=spec)

def run(f):
    from physics import WINDOW,raman_ir
    d=corpus();z=read(A/('train%d.npz'%f));sp=d['species'][z['i']];ms=z['met'];allm=[];valid=[];boundary=0
    for t,(i,c) in enumerate(zip(z['i'],z['c'])):
        _,qm=raman_ir(d['x'][0,c,i],d['mask'][c,i]);vals=[];ok=[]
        for j in [1,2]:
            for b in [1,2]:
                w=WINDOW[b]*qm*z['support'][t,0]*z['support'][t,j]*(RAMAN>374)
                y=(z['bg'][t]+(1-w)*z['sig'][t,0]+w*z['sig'][t,j]).astype('f');good=z['legal'][t,[0,j]].all() and np.max(abs(y-z['ys'][t,0]))>1e-7 and np.sum(w>.1)>=32
                vals.append(measure(int(i),y) if good else ms[t,0]);ok.append(good)
        allm.append(vals);valid.append(ok)
    m=np.concatenate([ms,np.array(allm)],1);leg=np.concatenate([z['legal'],valid],1);U=np.zeros(m.shape[:2]);ix=np.arange(len(m));rec=[]
    for c in range(5):
        for s in np.unique(sp):
            a=ix[(sp==s)&(z['c']==c)];base=m[a,0].sum(0);dif=m[a]-m[a,0,None];new=base+dif;n=len(a)
            def ff(b):return 2*b[...,0]/np.maximum(1,2*b[...,0]+b[...,1]+b[...,2])
            U[a]=(ff(new)-ff(base))/.02-dif[:,:,3]/(.002*n)-1.5*dif[:,:,1]/n+.25*dif[:,:,0]/(.02*max(1,base[0]+base[2]))-.5*(m[a,:,:2].sum(2)==0)/n
    U[~leg]=-np.inf
    for l in (3,7):
        sel=m[ix,U[:,:l].argmax(1)];rec.append([stat(sel[z['c']==c],sp[z['c']==c]) for c in range(5)])
    delta={k:sum(w*(b[k]-a[k]) for w,a,b in zip(JW,*rec)) for k in rec[0][0]};js(T/('L3_%d.json'%f),dict(menu_counts=np.sum(valid,0),scores=rec,delta=delta));print(delta)

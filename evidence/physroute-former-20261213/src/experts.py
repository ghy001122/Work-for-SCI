from pathlib import Path
import sys,os,json,time,math
import numpy as np
P=Path(__file__).resolve().parents[1];OLD=P.parent/'rpa-former-20261212'
sys.path.append(str(OLD/'src'))
from base import corpus,read,write,js,measure,stat,top,mixed,truth,IR,RAMAN,log_channels,COND,JW
G=P/'configs';K=P/'checkpoints';A=P/'cache';T=P/'tables';R=P/'reports'
def cfg(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def cat(*rows):return {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
def take(z,ix):return {k:v[ix] for k,v in z.items()}
def scope(f,s):
    import front
    lib=front.getlib(f,s)
    for v in range(3):
        name='head_'+lib.scope['library'][:40]+'_'+str(v)+'.npz'
        front.CK=OLD/'checkpoints' if (OLD/'checkpoints'/name).is_file() else K
        lib.fit_all((v,))
    return lib

def margin(lib,stream,c,i,v):
    sh=lib.shortlist(stream,c,i,v);j,ft,old,dd,den,_,_=sh;ix=lib.order(sh,v)
    if len(ix)<2:return 0.,1.
    x,p=(old,lib.old) if not v else (ft,lib.ranks[v]);z=(x-p['r_mu'])/p['r_sd']
    sc=-2*dd+den+.25*np.ptp(dd)*np.tanh(z@p['r_coef']+p['r_intercept'])
    return float(sc[ix[0]]-sc[ix[1]]),0.

def build(lib,s,stream,c,i,gain,cut,bg,diag=False):
    import front
    from menu import primary,aligned,donors
    from physics import correlation,raman_ir,push,ZERO,WINDOW
    d=lib.d
    if stream<0:
        ext=lib.external_data;x,m,rough=[ext[k][i] for k in ['x','mask','rough']]
    else:x,m,rough=d['x'][stream,c,i],d['mask'][c,i],front.quality()['rough'][stream,c,i]
    obs=(IR>=374)&(IR<=1428);q,qm=raman_ir(x,m)
    vis=m[obs];lengths=np.diff(np.flatnonzero(np.diff(np.r_[0,vis,0]))).tolist()[::2]
    glob=[m.mean(),vis.mean(),max(lengths+[0])/len(vis),float(rough),len(lengths),float(not vis.any()),float(not np.isfinite(rough))]
    row=dict(i=i,c=c,x=log_channels(x,m),glob=np.nan_to_num(glob,posinf=0,neginf=0),bg=.1*np.asarray(bg,float),gain=gain,cut=cut)
    by=[]
    for v,arm in enumerate(('R0','R1','R2')):
        pool=lib.query(stream,c,i,arm);ds=donors(d,pool);best=primary(x,m,ds);a,act=aligned(ds,best,2,cut)
        sp=gain*a;pred=sp+row['bg'];j=-1;ym=np.zeros(625,bool);fill=ZERO;delta=ZERO;band=0;op=np.zeros((2,17));amp=raw=mass=0.;slope=1.;terms=np.zeros(7);dist=np.nan
        if ds:
            j=int(pool['j'][0]);(di,dm),ym,filled,real=ds[0];fill=gain*(filled-real);amp=pool['amp'][0];raw=pool['raw'][0];terms=pool['terms'][0];dist=pool['dist']
            if act is not None:
                band=act[4];delta=act[6];mass=abs(push(real,ym,delta).sum()-real.sum());slope=np.min(1+np.diff(delta)/2)
                assert slope>0 and mass<1e-8
            gap,miss=margin(lib,stream,c,i,0 if pool['fallback'] else v)
            for b in (1,2):
                r=correlation(q,qm,di,dm,ZERO,b,dm&ym);t=correlation(q,qm,di,dm,delta,b,dm&ym);w=WINDOW[b]>.02
                op[b-1]=[r[2],dist,r[0],r[1],t[0]-r[0],t[1]-r[1],np.max(abs(delta[w])),np.mean(delta[w]),raw,amp,float(raw<=np.log(.025)),float(raw>=np.log(2)),gap,miss,1-ym[w].mean(),float(r[2]==0),float(pool['fallback'])]
        assert np.isfinite(pred).all() and pred.min()>=-1e-8
        by.append(dict(ys=pred.astype('f'),sig=sp.astype('f'),fill=fill.astype('f'),support=ym,donor=j,legal=bool(ds),op=op.astype('f'),dist=dist,amp=amp,raw=raw,terms=terms,band=band,shift=np.asarray(delta,'f'),mass=mass,slope=slope,effective=(3 if pool['fallback'] else v) if ds else -1))
    row.update({k:np.stack([z[k] for z in by]) for k in by[0]})
    if diag:
        from diagnostic import cross
        row.update(cross(lib,x,m,stream,c,i,row))
    return row

def make(f,s,stream,p=0,h=0,ids=None,lib=None,diag=False):
    from examples import cal_background
    lib=lib or scope(f,s);d=lib.d;old=cfg(OLD/'configs'/('front%d.json'%f));rows=[]
    ids=lib.scope['query'] if ids is None else ids
    assert not set(d['species'][list(ids)])&set(d['species'][lib.fit])
    for c in range(5):
        for i in ids:
            half=int(d['half'][i]) if h<0 else h
            if s!='outer':gain,cut,bg=old['gain'],old['align_cut'],lib.old['lp']
            else:
                gain,cut=d['gain'][f,p,half],d['cuts'][f,p,half,0]
                bg=cal_background(f,stream)[i][c-3] if stream in (0,2) and c>=3 else d['B'][c,i]
            rows.append(build(lib,s,stream,c,i,gain,cut,bg,diag))
    return {k:np.stack([z[k] for z in rows]) for k in rows[0]}

def labelled(z):
    met=np.stack([[measure(int(i),y) for y in ys] for i,ys in zip(z['i'],z['ys'])]);z['met']=met
    sp=corpus()['species'][z['i']];ref=z['legal'].argmax(1);base=met[np.arange(len(sp)),ref];comp=np.zeros((*met.shape[:2],5))
    for s in np.unique(sp):
        for c in range(5):
            ix=np.flatnonzero((sp==s)&(z['c']==c));n=len(ix)
            if not n:continue
            a=base[ix].sum(0);diff=met[ix]-base[ix,None];b=a+diff
            def f1(v):
                den=2*v[...,0]+v[...,1]+v[...,2];return np.where(den>0,2*v[...,0]/np.maximum(den,1),1.)
            comp[ix]=np.stack([(f1(b)-f1(a))/.02,-diff[...,3]/(.002*n),-diff[...,1]/n,diff[...,0]/max(1,a[0]+a[2])/.02,-((met[ix,:,:2].sum(-1)==0)*1.-(base[ix,None,:2].sum(-1)==0))/n],-1)
    z['comp']=comp;return z

def prep(f):
    for name,sc,st in [('train',['nested1','nested2'],0),('val',['inner0'],1),('refit',['inner0','inner1','inner2'],0)]:
        path=A/('%s%d.npz'%(name,f))
        if path.is_file():continue
        z=labelled(cat(*[make(f,s,st) for s in sc]));n=len(set(corpus()['species'][z['i']]))
        assert n=={'train':44,'val':22,'refit':66}[name]
        print(f,name,n,len(z['i']),z['x'].shape,z['legal'].sum(0),flush=True);write(path,**z)
if __name__=='__main__':prep(int(sys.argv[1]))

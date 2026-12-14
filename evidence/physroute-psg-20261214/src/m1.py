"""Prediction-only donor ledger. No measurement/score fields from the query."""
from pathlib import Path
import sys, time, re, os, json, itertools
from functools import lru_cache
import numpy as np
R=Path(__file__).resolve().parents[1]
C=R/'cache'; K=R/'configs'
OLD=R.parent/'physroute-former-20261213'
RPA=R.parent/'rpa-former-20261212'
DAP=R.parent/'physroute-dapom-20261214'
sys.path.append(str(OLD/'src'))
import experts
import base,front
from physpec_bridge.geometry import peak_records,component_parts,spans,IR,RAMAN
FAMILY='mu w n MAD prom height area r l g blind dispersion'.split()
MEMBER='mu w prom height area global_dist band_dist r_local rho_local global_rank_inv band_rank_percentile local_ok width_ok global_ok'.split()
def fold(key): return int(re.search(r'\d',key)[0])
@lru_cache(None)
def obs():
    with np.load(RPA/'cache/inputs2026.npz') as z:
        return {k:z[k] for k in ('x','mask','ids','species','ir','im','half','fold')}

def selected_rows(path,key,idx):
    # Materialize only the requested, strictly legal rows from the native library.
    import zipfile
    with zipfile.ZipFile(path) as archive,archive.open(key+'.npy') as fo:
        ver=np.lib.format.read_magic(fo)
        shape,order,ty=np.lib.format.read_array_header_1_0(fo)
        assert ver==(1,0) and not order and ty.kind in 'bf' and shape[1]==625
        out=np.empty((len(idx),shape[1]),ty);offset=fo.tell();count=shape[1]*ty.itemsize
        for j in np.argsort(idx):
            fo.seek(offset+int(idx[j])*count)
            out[j]=np.frombuffer(fo.read(count),ty)
        return out

@lru_cache(None)
def library(f,scope):
    sc=base.scopes()[f'{f}/{scope}']; d=obs().copy()
    ix=np.array(sc['fit']); sp=d['species']
    assert set(sp[ix]).isdisjoint(sp[sc['query']]) and np.all(d['fold'][ix]!=f)
    path=RPA/'cache'/f'native_library_f{f}.npz'
    with np.load(path) as lib:
        idx={k:j for j,k in enumerate(lib['ids'])}
        order=np.asarray([idx[k] for k in d['ids'][ix]])
        assert np.array_equal(lib['species'][order],sp[ix])
    d.update(y=np.zeros((len(sp),625),'f'),ym=np.zeros((len(sp),625),bool))
    for key,field in [('y','raman'),('ym','mask')]:
        d[key][ix]=selected_rows(path,field,order)
    d['y'][~d['ym']]=0.
    # Original R1/R2 ranker on its unmodified shortlist, no fit or target replay.
    oldc=front.C;oldcorpus=front.corpus
    try:
        front.C=DAP/'cache'
        front.quality()
        for v in (1,2):front.geometry(v)
        front.C=oldc
        front.corpus=lambda:d
        lib=front.getlib(f,scope)
    finally:
        front.C=oldc;front.corpus=oldcorpus
    for v in (1,2):
        file='head_'+sc['library'][:40]+f'_{v}.npz'
        lib.ranks[v]=base.read(next(p/'checkpoints'/file for p in (RPA,OLD) if (p/'checkpoints'/file).exists()))
    start=time.perf_counter()
    lib.lines={j:records(d['y'][j],d['ym'][j]) for j in ix}
    good=[p for vals in lib.lines.values() for p in vals if p[5]]
    lib.height=float(np.quantile([p[3] for p in good],.95))
    assert lib.height>.1
    lib.width=[]
    for b in range(3):
        local=[p[1] for p in good if band(p[0])==b] or [p[1] for p in good]
        lib.width.append(float(np.median(local)))
    lib.line_prep_ms=(time.perf_counter()-start)*1000
    return lib

def band(mu):return 0 if mu<=374 else 1 if mu<=850 else 2
def records(y,ym,th=.04):
    pk=peak_records(y,ym,th);res=[]
    if not pk:return res
    areas=component_parts(y,ym,pk).sum(1)
    seg=spans(ym)
    for i,p in enumerate(pk):
        k=p.index;mu=RAMAN[k];wi=p.width
        l,h=next((int(l),int(h)) for l,h in seg if l<=k<h)
        good=np.isfinite(wi) and wi>0 and min(k-l,h-1-k)*2>wi/2
        if good:
            good=all(abs(k-j.index)*2 >= .5*(wi+j.width) for j in pk if j.index!=k and l<=j.index<h)
        res.append((float(mu),float(wi if wi>0 else 0),p.prominence,float(y[k]),float(areas[i]),int(good),l,h,
                    int(np.searchsorted(IR,mu-24)),int(np.searchsorted(IR,mu+24,'right'))))
    return res

@lru_cache(None)
def partitions(bits):
    return [(l,h) for l,h in spans(np.frombuffer(bits,dtype=bool)) if h-l>=8]
@lru_cache(None)
def ir_groups(lib,b):
    mask=(IR>374)&(IR<=850) if b==1 else (IR>850)&(IR<=1428)
    groups={}
    for j in lib.fit:
        groups.setdefault((lib.d['im'][j]&mask).tobytes(),[]).append(int(j))
    return [(np.frombuffer(m,dtype=bool),np.array(j)) for m,j in groups.items()]

def banddist(lib,x,m,b):
    # Segmentwise min-max RMS and difference RMS, weighted by valid overlap.
    dist=np.full(len(lib.d['ids']),np.inf)
    for mask,idx in ir_groups(lib,b):
        dd=np.zeros(len(idx));n=np.zeros(len(idx))
        for l,h in partitions((m&mask).tobytes()):
            q=x[l:h].astype(float);y=lib.d['ir'][idx,l:h].astype(float)
            if np.ptp(q)<1e-8:continue
            span=np.ptp(y,axis=1);w=(span>1e-8)*(h-l)
            e=(y-y.min(axis=1,keepdims=True))/np.maximum(span[:,None],1e-8)-(q-q.min())/np.ptp(q)
            dd+=(.8*np.sqrt((e*e).mean(1))+.2*np.sqrt((np.diff(e,axis=1)**2).mean(1)))*w;n+=w
        dist[idx]=np.divide(dd,n,out=np.full(len(idx),np.inf),where=n>0)
    return dist

def distinct(lib,seq,limit):
    out=[];seen=set();s=lib.d['species']
    for j in seq:
        if j is not None and s[j] not in seen:
            seen.add(s[j]);out.append(j)
            if len(out)>=limit:break
    return out

def interleave(a,b):return itertools.chain.from_iterable(itertools.zip_longest(a,b))
def ids_by(lib,dd):
    ix=lib.fit[np.isfinite(dd[lib.fit])]
    return ix[np.lexsort((lib.d['ids'][ix],dd[ix]))]

def query(lib,st,c,i):
    if st==-1:return lib.external_data['x'][0],lib.external_data['mask'][0]
    return lib.d['x'][st,c,i],lib.d['mask'][c,i]

def ranks(lib,st,c,i):
    d=lib.d;q=lib.q;sp=d['species'];r=lib.fit
    x,m=query(lib,st,c,i)
    ranks=[];raw=[]
    for v in (1,2):
        sh=lib.shortlist(st,c,0 if st==-1 else i,v);prefix=sh[0][lib.order(sh,v)]
        g=lib.external_data['geo'][v][0,r] if st==-1 else front.geometry(v)[0][st,c,i,r]
        rough=lib.external_data['rough'][0] if st==-1 else q['rough'][st,c,i]
        dd=np.full(len(sp),np.inf)
        dd[r]=front.dist(g,v,rough,q['donorrough'][r],lib.rough_cut)
        raw.append(dd)
        ranks.append(list(dict.fromkeys([*prefix,*ids_by(lib,dd)])))
    order=list(dict.fromkeys(k for k in interleave(*ranks) if k is not None))
    species=distinct(lib,order,999);gr={sp[j]:t+1 for t,j in enumerate(species)}
    chosen=species[:8];glen=len(chosen)
    local=[];rank=[];bds=[]
    for b in (1,2):
        dd=banddist(lib,x,m,b);bds.append(dd)
        seq=distinct(lib,ids_by(lib,dd),999)
        pc={sp[j]:1-t/max(1,len(seq)-1) for t,j in enumerate(seq)}
        rank.append(pc)
        local.append(seq[:4])
    chosen=distinct(lib,itertools.chain(chosen,interleave(*local)),12)
    assert len(set(sp[chosen]))==len(chosen) and sp[i] not in sp[chosen] and set(chosen)<=set(r)
    return chosen,glen,gr,rank,np.stack(raw),np.stack(bds)

def visible(mask,mu):
    if mu<=374:return None
    center=int((mu-374)//2)
    if not mask[center] or not mask[int(np.ceil((mu-374)/2))]:return None
    start=max(0,int(np.ceil((mu-374-24)/2)));end=int((mu-374+24)//2)+1
    left=center;right=center+1
    while left>start and mask[left-1]:left-=1
    while right<end and mask[right]:right+=1
    return (left,right) if right-left>=8 else None

def correlation(q,x,mask,mu):
    v=visible(mask,mu)
    if v is None:return 0.,0.,0
    sl=slice(*v);a=q[sl].astype(float);b=x[sl].astype(float)
    a-=a.mean();b-=b.mean();norm=np.sqrt((a@a)*(b@b))
    if norm<1e-10:return 0.,0.,0
    return float(np.clip(a@b/norm,-1,1)),len(a)/25,1

def med(v):
    ar=sorted(v);n=len(ar)
    return (ar[n//2]+ar[(n-1)//2])*.5
def cluster(entries,lib):
    # Seed neighborhoods, one measured vote per species. Never chain through neighbors.
    used=set();out=[]
    for pos,(score,j,t,m) in enumerate(entries):
        if pos in used:continue
        mu=m[0];found={};ix=[]
        for k,(_,u,_,p) in enumerate(entries):
            if k in used or abs(p[0]-mu)>8 or u in found:continue
            found[u]=k;ix.append(k)
        for _ in range(len(ix)):
            mu=med(entries[k][3][0] for k in ix)
            new=[k for k in ix if abs(entries[k][3][0]-mu)<=8]
            if ix==new:break
            ix=new
        used.update(ix);a=[entries[k] for k in ix];n=len(ix)
        widths=[e[3][1] for e in a if e[3][12]]
        w=med(widths) if widths else lib.width[band(mu)]
        mad=med(abs(e[3][0]-mu) for e in a)
        quality=sum(e[0] for e in a)/n
        out.append(((-n,-quality,-med(e[3][2] for e in a),mad,mu),mu,w,mad,a))
    return sorted(out,key=lambda row:row[0])[:24]

def compute(lib,st,c,i):
    d=lib.d;x,mask=query(lib,st,c,i);sp=d['species']
    js,n0,gr,br,gd,bd=ranks(lib,st,c,i)
    a=dict(hmax=np.float32(lib.height),donor=np.full(12,-1,'i'),g_count=np.int32(n0),
           valid=np.zeros(24,bool),g_valid=np.zeros(24,bool),
           member_ok=np.zeros((24,12),bool),members=np.zeros((24,12,len(MEMBER)),'f'),
           member_src=np.full((24,12),-1,'i'),g_member_src=np.full((24,12),-1,'i'),
           families=np.zeros((24,len(FAMILY)),'f'),dist_raw=np.full((12,4),np.nan,'f'))
    for k in ['mu','w','g_mu','g_w','det_score','det_height']:a[k]=np.zeros(24,'f')
    entries=[]
    for j,u in enumerate(js):
        a['donor'][j]=u;a['dist_raw'][j]=[*gd[:,u],*bd[:,u]]
        gi=1/gr.get(sp[u],len(gr)+1);dist=min(gd[:,u])
        for t,line in enumerate(lib.lines[u]):
            mu=line[0];b=band(mu)
            corr,rho,ok=correlation(x,d['ir'][u],mask&d['im'][u],mu)
            dd=bd[b-1,u] if b else np.inf
            l=br[b-1].get(sp[u],0.) if b and np.isfinite(dd) else 0.
            ok=int(ok and np.isfinite(dd));okg=int(np.isfinite(dist))
            m=(*line[:5],float(dist) if okg else 0.,float(dd) if np.isfinite(dd) else 0.,corr,rho,gi,l,ok,line[5],okg)
            evidence=0.5*gi+0.5*(l*(1+corr)*.5 if ok else .5*gi)
            score=evidence*np.sqrt(line[2])*(.75+.25*line[5])
            entries.append((score,j,t,m))
    entries.sort(key=lambda e:(-e[0],e[1],e[2]))
    small=cluster([e for e in entries if e[1]<n0],lib)
    for k,(_,mu,w,mad,fam) in enumerate(small):
        a['g_mu'][k]=mu;a['g_w'][k]=w;a['g_valid'][k]=True
        for _,j,t,p in fam:a['g_member_src'][k,j]=t
    for k,(_,mu,w,mad,fam) in enumerate(cluster(entries,lib) if len(js)>n0 else small):
        n=len(fam);v=visible(mask,mu)
        vis=(v[1]-v[0])/25 if v is not None else 0.
        p=[e[3] for e in fam];r=sum(z[9] for z in p)/n
        local=[z[10] for z in p if z[11]];l=sum(local)/len(local) if local else r
        height=med(z[3] for z in p);avg=sum(z[0] for z in p)/n
        disp=np.sqrt(sum((z[0]-avg)**2 for z in p)/n)
        a['mu'][k]=mu;a['w'][k]=w;a['valid'][k]=True
        a['families'][k]=[mu,w,n,mad,med(z[2] for z in p),height,med(z[4] for z in p),r,l,vis,int(vis==0),disp]
        a['det_score'][k]=min(n,3)/3*.5*(r+l)*np.exp(-mad/8)
        a['det_height'][k]=min(height,lib.height)
        for _,j,t,p in fam:
            a['member_ok'][k,j]=True;a['members'][k,j]=p;a['member_src'][k,j]=t
    return a

def ledger(lib,f,scope):
    path=K/f'ledger{f}_{scope}.json'
    if not path.exists():
        d=lib.d
        base.js(path,dict(fold=f,scope=scope,source=f'native_library_f{f}.npz',library=lib.scope['library'],
             candidates=.04,formal=.10,grid_cm=2.,fallback_w=lib.width,hmax=lib.height,
             members=MEMBER,families=FAMILY,dist_raw=['D_R1','D_R2','D_low','D_high'],
             fields=['mu','w','prom','height','area','width_ok','segment_lo','segment_hi_exclusive','IR_lo','IR_hi_exclusive'],
             donors={int(j):dict(id=d['ids'][j],species=d['species'][j],lines=lib.lines[j]) for j in lib.fit}))

def get(key,z):
    f=fold(key);path=C/f'{key}_m1.npz'
    if path.is_file():
        a=base.read(path)
        for name in ('i','c','scope','stream'):
            assert np.array_equal(a.pop('_'+name),z[name])
        return a
    start=time.perf_counter()
    rows=[];olds=[];oks=[];seen=set()
    for n,(s,st,c,i) in enumerate(zip(z['scope'],z['stream'],z['c'],z['i'])):
        s=str(s);st,c,i=map(int,(st,c,i))
        lib=library(f,s)
        if s not in seen:
            ledger(lib,f,s);seen.add(s)
        assert i in lib.scope['query']
        row=shared(f,s,st,c,i)
        rows.append(row)
        old=np.zeros((32,4),'f');ok=np.zeros(32,bool)
        lines=records(z['anchor'][n],np.ones(625,bool),.10)
        for t,p in enumerate(sorted(lines,key=lambda p:(-p[2],p[0]))[:32]):
            old[t]=[p[0],p[4],p[1],p[2]];ok[t]=True
        olds.append(old);oks.append(ok)
        if n==0:print(key,'example',i,c,row['donor'],row['mu'][:3],row['hmax'],flush=True)
    a={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    m=a['valid'];a.update(old=np.stack(olds),old_ok=np.stack(oks))
    a['donor_y']=np.zeros((len(rows),12,625),'f');a['donor_ym']=np.zeros_like(a['donor_y'],bool)
    for s in seen:
        lib=library(f,s);idx=np.flatnonzero(z['scope']==s)
        ii,jj=np.nonzero(a['donor'][idx]>=0);ii=idx[ii];js=a['donor'][ii,jj]
        assert np.isin(js,lib.fit).all()
        a['donor_y'][ii,jj]=lib.d['y'][js];a['donor_ym'][ii,jj]=lib.d['ym'][js]
    assert np.array_equal(a['member_ok'].any(2),m)
    assert np.all(a['w'][m]>0) and np.isfinite(a['members']).all()
    assert np.all(np.abs(a['mu'][...,None]-a['members'][...,0])[a['member_ok']]<=8)
    base.write(path,**{'_'+k:z[k] for k in ('i','c','stream','scope')},**a)
    print(key,len(rows),int(m.sum()),int(a['old_ok'].sum()),round(time.perf_counter()-start,2),'s',flush=True)
    return a

# This subroutine is independent of gain, detector budget, cut and old
# network: it only extracts donor evidence from the query IR. Each role,
# destination and point builds its own old context in get() above.
@lru_cache(1200)
def shared(f,s,st,c,i):return compute(library(f,s),st,c,i)
if __name__=='__main__':
    from roles import load
    for key in sys.argv[1:]:get(key,load(key))

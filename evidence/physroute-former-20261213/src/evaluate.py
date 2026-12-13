from experts import *
import pandas as pd
from score_internal import assemble,add_top,group,summary,POINTS
from retroscore import aggregate
def hard(z,s,tau):
    r=z['r'];ii=np.arange(len(r));s=np.where(z['legal'],s,-np.inf);best=np.argmax(s,1);g=s[ii,best]-s[ii,r];return np.where(g>0,best,r),np.where(g>tau,best,r)
NAMES=['D','R1','R2']
EXTRA={'fixed':'Fixed','r':'Rule','mlp':'MatchedMLP','neural':'PhysRoute'}
def loadpub(p):
    a=cat(*[read(A/('pub%d_%d.npz'%(f,p))) for f in range(4)]);ix=np.lexsort((a['i'],a['c']));z=take(a,ix);assert np.array_equal(z['c']*160+z['i'],np.arange(800));return z
def release(z):
    o={n:z['ys'][:,i] for i,n in enumerate(NAMES)};ii=np.arange(len(z['i']))
    for x,n in EXTRA.items():o[n]=z['ys'][ii,z[x]]
    for n in ('neural','mlp'):
        j,k=hard(z,z[n+'_s'],z[n+'_tau']);assert np.array_equal(k,z[n]) and np.array_equal(j,z[n+'_j'])
    for i in range(3):
        if 'perm%d'%i in z:o['Perm%d'%i]=z['ys'][ii,z['perm%d'%i]]
    return o
def save(items,name):
    df=pd.concat(items,ignore_index=True) if isinstance(items[0],pd.DataFrame) else pd.DataFrame(items);df.to_csv(T/(name+'.csv'),index=False);return df
def internal():
    d=corpus();ss=[];spec=[];rows=[];audit={}
    for p,pt in enumerate(POINTS):
        z=loadpub(p);ys,_,_=assemble(p);o=release(z);a={n:v.reshape(5,160,625) for n,v in o.items()};err=np.abs(a['D']-ys['D']).max();print('D parity',err,flush=True);assert err<=1e-7
        audit[pt]=float(err);a.update({('old_'+n if n in ['F','A'] else n):v for n,v in ys.items() if n in ['B','B_G','PLS2','1D-CNN-Bridge','1D-VAE','1D-ResUNet','S4_B10','C','F','A','old_Transformer','historical27','single_linear','D_LP']})
        for n,var in a.items():
            for c,y in enumerate(var):
                t=dict(point=pt,model=n,condition=COND[c]);sm=pd.DataFrame([measure(i,u) for i,u in enumerate(y)],columns=['tp','fp','fn','rmse']);sm['sample_id']=d['ids'];sm['species']=d['species'];sm['fold']=d['fold'];sm['half']=d['half'];sm['zero']=sm.tp+sm.fp==0;sm['edited']=np.any(y!=a['D'][c],axis=1);add_top(sm,y,d);sp=group(sm);rows.append(dict(**t,**summary(sm,sp)));ss.append(sm.assign(**t));spec.append(sp.reset_index().assign(**t))
    save(ss,'internal_samples');save(spec,'internal_species');js(R/'parity.json',audit);t=save(rows,'internal_scores');t[t.condition==COND[0]].to_csv(T/'Table1_clean.csv',index=False);de=t[t.condition!=COND[0]];m=de.groupby(['point','model'],as_index=False).mean(numeric_only=True).assign(condition='degraded_mean');pd.concat([de,m])[t.columns].to_csv(T/'Table2_robustness.csv',index=False);print(pd.concat([t[t.condition==COND[0]],m]).query('point=="fp130" and model in ["D","R1","R2","Rule","MatchedMLP","PhysRoute","old_F"]')[['model','condition','macro_f1','rmse','actual_fp','top1','zero_rate']].round(5).to_string(index=False))
if __name__=='__main__':internal()

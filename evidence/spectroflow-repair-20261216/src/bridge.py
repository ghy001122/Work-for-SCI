"""Thin adapter for one consistent a0 scope. Patterned on the bc5a4c9 schema."""
import numpy as np
from bank.bank_features import adapt_bank
from anchor.anchor import smooth_base
from menu import make_menu,numeric_features


def build(d,eligible,amp):
    """d is raw a0 plus matching shared predictive fields. No targets required."""
    data=adapt_bank(d,eligible)
    x,m,b,c=[data[k] for k in ['x','m','bases','context']]
    s=smooth_base(x,m,b,c[:,0])
    if 'smooth' in d:
        np.testing.assert_allclose(s,d['smooth'],atol=2.e-6,rtol=2.e-6)
        s=d['smooth'].astype('f')
    caps=np.broadcast_to(np.asarray(amp,float).reshape(-1),(len(x),))
    n=len(x);K=80
    block=dict(features=np.zeros((n,K,49),'f'),ir=x,mask=m,
               legal=np.zeros((n,K),bool),is_alt=np.zeros((n,K),bool))
    menus=[]
    for j in range(n):
        # Slot zero is the first de-duplicated parent in a0. Only family-side
        # attributes are reused. Its old legal edits never determine S legality.
        mu=data['nu'][j,0];w=data['width'][j]
        val=data['valid'][j,0]
        q=make_menu(s[j],b[j],mu,w,val,caps[j])
        r=len(q)
        if r>K: raise ValueError('candidate limit')
        block['features'][j,:r]=numeric_features(s[j],b[j],c[j],q,mu,w,data['family'][j,0],x[j],m[j])
        block['legal'][j,:r]=True
        block['is_alt'][j,:r]=[a['kind']=='alt' for a in q]
        menus.append(q)
    return block,s,menus


def output(s,menus,picks):
    if len(picks)!=len(s) or len(menus)!=len(s):raise ValueError('row alignment')
    a=s.copy()
    for j,k in enumerate(picks):
        if k==-1: continue
        if not (0<=k<len(menus[j])):raise ValueError('illegal action')
        a[j]=menus[j][k]['y']
    return a

from policy import *
def lock(f):
 path=K/f'lock{f}.json'
 if path.exists():return
 a=experts.cfg(K/f'inner{f}.json');s=a['PSG']
 allow=s['enabled'] and s['d_tp']>0 and s['outside']>0 and s['lost']<=.05*s['old'] and s['better_beyond']
 if allow:
  key=f'val{f}';z=load(key);m=base.read(C/f'{key}_m1.npz')
  b=pd.concat([evaluate(z,m,base.read(C/f'{key}B_{method}_e{epoch}.npz'),method,epoch)
        for method in ('PSG','MLP') for epoch in (2,4,6,8)])
  b.to_csv(T/f'epochs{f}B.csv',index=False)
 for method,v in a.items():
  v['stage']='A'
  if allow and method!='Det':
   g=b[b.method==method];c=choice(g,'near',True)
   rank=lambda o:(o['d_f1'],o['d_tp'],-o['d_macro_fp'],-o['epoch'],-o['edits'])
   if rank(c)>rank(v):
    v=dict(c,stage='B',strict_same_epoch=choice(g[g.epoch==c['epoch']],'strict'));a[method]=v
  print(f,method,v['stage'],v['epoch'],v['enabled'],v['d_f1'],v['d_tp'],v['d_fp'],flush=True)
 a['conditional_B']=allow;base.js(path,a)
if __name__=='__main__':
 for f in map(int,sys.argv[1:]):lock(f)

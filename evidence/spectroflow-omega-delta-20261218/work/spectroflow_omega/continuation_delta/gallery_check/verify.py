"""Independent fixed-gallery retrieval proof. Only aggregate scores are saved."""
import os,sys,csv,json
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product

for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
D = OUT.parents[2]/'spectroflow_delta'
ROOT = D.parents[1]
sys.path.insert(0,str(D/'src'))
import numpy as np
from delta_menu import menu,ph
sys.path.insert(0,str(OUT.parent/'review_tools'))
from frozen_geometry import Truth

def clean_fields(path,keys):
    with np.load(path,allow_pickle=False) as z:
        keep=z['c']==0
        return {k:x[keep] if x.ndim else x for k in keys.split() for x in [z[k]]}

def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def proposed(f,lock):
    p=clean_fields(D/f'predictions/core/f{f}.npz',
        'name c i y action allowed candidate_indices fixed0 fixed1 score cand_valid')
    name=str(p['name'])
    assert name=='t'+('0123'.replace(str(f),''))+f'_q{f}_strict'
    a=clean_fields(D/f'cache/obs/{name}.npz',
        'i c features local edge valid keep grid mu width height simple S cap')
    assert len(a['i'])==40 and np.array_equal(a['i'],p['i'])
    m=menu(name,lock['recipe'],a)
    for left,right in [('allowed','allowed'),('ids','candidate_indices')]:
        assert np.array_equal(m[left],p[right])
    np.testing.assert_array_equal(m['specs'][np.arange(40),p['action']],p['y'])
    np.testing.assert_array_equal(m['specs'][:,2],p['fixed1'])
    rows=[]
    for j,i in enumerate(p['i']):
        first,second=map(int,p['candidate_indices'][j,:2])
        assert first>=0 and second>=0 and first!=second and p['allowed'][j,4]
        raw=np.flatnonzero(p['cand_valid'][j])
        order=raw[np.argsort(-p['score'][j,raw],kind='stable')].tolist()
        assert order[0]==first and second in order[1:]
        rank=1+order.index(second)
        s=a['S'][j]
        def template(idx):
            return ph.render_line(s,*(float(a[k][j,idx]) for k in ('mu','width','height')),float(a['cap']))[0]
        np.testing.assert_array_equal(template(first),p['fixed0'][j])
        five=m['specs'][j,m['allowed'][j]]
        np.testing.assert_array_equal(s,five[0])
        # The second accepted line appears ALONE on S, at the original template position.
        choices=[*five,p['fixed0'][j],template(second)]
        rows.append((int(i),np.stack(choices),len(five),rank))
    return rows

def main():
    assert (D/'locks/SEALED.json').is_file()
    locks=json.loads((D/'locks/GENERATOR.json').read_text(encoding='utf8'))['choices']
    bank=[proposed(f,locks[f]['Delta']) for f in range(4)]
    with np.load(D.parent/'spectroflow_omega/continuation_delta/score_inputs/development.npz',allow_pickle=False) as z:
        sp,fold,query,y,ym=[z[k] for k in ('species','fold','gallery_query','y','ym')]
    freq=Counter(sp[query])
    assert len(freq)==38 and sum(freq.values())==72 and len(set(sp))==88
    methods=('five','five_first','five_second','five_both')
    success={k:Counter() for k in methods}
    joint={k:defaultdict(list) for k in methods}
    queried=Counter()
    ranks=Counter()
    added=Counter()
    masks=[]
    for f,block in enumerate(bank):
        g=sorted(np.flatnonzero((fold==f)&~query),key=lambda i:sp[i])
        assert len(g)==len(set(sp[g]))==22 and (query&(fold==f)).sum()==18
        assert sorted(i for i,*_ in block)==list(np.flatnonzero(fold==f))
        mask=ym[g].all(0)
        masks.append(int(mask.sum()))
        gallery=y[g][:,mask].astype(float)
        gallery/=np.linalg.norm(gallery,axis=1,keepdims=True)
        for i,options,k,rank in block:
            ranks[rank]+=1
            correct=np.zeros(len(options),bool)
            if query[i]:
                assert i not in g and sp[i] in sp[g]
                queried[rank]+=1
                for j,q in enumerate(options[:,mask].astype(float)):
                    norm=np.linalg.norm(q)
                    if norm:
                        # Euclidean nearest neighbour of two normalized vectors.
                        dist=np.linalg.norm(gallery-q/norm,axis=1)
                        best=np.argmin(dist)
                        assert best==np.argmax(gallery@q)
                        correct[j]=sp[g[best]]==sp[i]
                if not correct[:k].any() and (correct[k] or correct[k+1]):
                    added[(freq[sp[i]],rank,bool(correct[k]),bool(correct[k+1]))]+=1
            tr=Truth(y[i],ym[i])
            counts=[tuple(map(int,tr.evaluate(s)[:2])) for s in options]
            nr=sum(len(pk) for _,_,pk in tr.sections)
            base=list(range(k))
            for lab,extra in zip(methods,[[],[k],[k+1],[k,k+1]]):
                ids=base+extra
                if query[i]:
                    win=any(correct[j] for j in ids)
                    success[lab][sp[i]]+=int(win)
                    if win:ids=[j for j in ids if correct[j]]
                joint[lab][sp[i]].append((nr,{counts[j] for j in ids}))
    results=[]
    for lab in methods:
        totals=success[lab]
        assert set(totals)==set(freq)
        macro=sum(Q(totals[s],freq[s]) for s in freq)/len(freq)
        # Fix every attainable gallery success first, then independently maximize pooled F1
        # inside each species. This certificate needs no global dynamic programming.
        joint_f=joint_fp=Q(0)
        for cells in joint[lab].values():
            nr=sum(a for a,b in cells)
            def pair(chosen):
                tp,fp=map(sum,zip(*chosen))
                return Q(2*tp,nr+tp+fp),-Q(fp,len(cells))
            f1,neg=max(map(pair,product(*(b for a,b in cells))))
            joint_f+=f1
            joint_fp-=neg
        jf=joint_f/88
        jm=joint_fp/88
        assert len(joint[lab])==88 and jf>=Q(232,1000) and jm<=Q(1171,1000)
        results.append(dict(pool=lab,query_species=len(freq),queries=sum(freq.values()),hits=sum(totals.values()),
                            weighted_hits_456=int(macro*456),macro_exact=str(macro),macro_top1=float(macro),
                            f1_given_max_top1=float(jf),mfp_given_max_top1=float(jm),
                            all_three_pass=macro>=Q(515,1000)))
    assert [r['hits'] for r in results]==[35,35,36,36]
    assert [r['weighted_hits_456'] for r in results]==[232,232,238,238]
    assert sum(added.values())==1
    save('check.csv',results)
    save('weights.csv',[dict(queries_per_species=q,n_species=n,total_queries=q*n,
                query_weight=str(Q(1,len(freq)*q)),
                base_hits=sum(success['five'][s] for s in freq if freq[s]==q),
                first_increment=sum(a for (u,r,b,c),a in added.items() if u==q and b),
                second_increment=sum(a for (u,r,b,c),a in added.items() if u==q and c))
                for q,n in sorted(Counter(freq.values()).items())])
    save('accepted_rank.csv',[dict(second_template_score_rank=r,clean_rows=ranks[r],
        query_rows=queried[r],added_correct=sum(n for (u,v,b,c),n in added.items() if v==r and c))
        for r in sorted(ranks)])
    print('common support per fold',masks)
    print('added (species query count, rank of accepted second, first hit, second hit)',dict(added))
    print(results)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run without -O')
 import tempfile
 import pandas as pd
 original_dir=OUT
 with tempfile.TemporaryDirectory() as folder:
  OUT=Path(folder)
  main()
  outputs=list(OUT.glob('*.csv'))
  assert len(outputs)==3
  for target in outputs:
   old,new=[pd.read_csv(path,float_precision='round_trip') for path in (original_dir/target.name,target)]
   pd.testing.assert_frame_equal(old,new,atol=1e-10,rtol=0,check_exact=False)
  print('PASS',len(outputs),'tables')

"""Read one sealed fp130/near full precision summary. No data loading or model selection."""
import json,math,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def grade(q):
    spec=json.loads((ROOT/'run_spec.json').read_text(encoding='utf-8'))
    spec_checks=spec['acceptance']
    cfg=spec['data']
    if q.get('point')!='fp130' or q.get('budget')!='near':
        raise ValueError('only fp130 / near can be graded')
    counts={'n_species':cfg['species'],'n_specimens':cfg['specimens'],
            'observations':cfg['specimens']*4,'n_top1':cfg['retrieval_clean_queries'],
            'n_top1_species':cfg['retrieval_clean_species']}
    if any(q['counts'][k]!=v for k,v in counts.items()):
        raise ValueError('incomplete primary evaluation or mismatched top1 denominator')
    def number(obj,key,integer=False):
        val=obj[key]
        if isinstance(val,bool) or not isinstance(val,(int,float)) or not math.isfinite(val):
            raise ValueError('invalid '+key)
        if integer and (val<0 or int(val)!=val):raise ValueError('invalid count '+key)
        if key in ('macro_f1','top1','recall','zero_rate') and not 0<=val<=1:
            raise ValueError('expected a fraction: '+key)
        if key in ('rmse','actual_fp') and val<0:raise ValueError('invalid '+key)
        return val
    clean,d=q['clean'],q['degraded']
    f,r=d['F'],d['R']
    def diff(a,b,key):return number(a,key)-number(b,key)
    tp,rawfp=number(f,'tp',True),number(f,'fp',True)
    ref_tp=number(r,'tp',True)
    keep,lost,gained,outside=[number(f,k,True) for k in ('keep','lost','gained','outside')]
    pos=number(q,'positive_species',True)
    if not (ref_tp>0 and keep+lost==ref_tp and keep+gained==tp and outside<=gained and pos<=counts['n_species']):
        raise ValueError('peak identity or species-count mismatch')
    common={'clean_F1_vs_D':diff(clean['F'],clean['D'],'macro_f1'),
            'top1_vs_anchor':diff(clean['F'],clean['R'],'top1'),
            'clean_RMSE_delta':diff(clean['F'],clean['R'],'rmse'),
            'degraded_RMSE_delta':diff(f,r,'rmse')}
    a,b,c=[spec_checks[x] for x in ('A','B','common')]
    protect=dict(clean_F1=common['clean_F1_vs_D']>=c['clean_f1_vs_D_min'],
        top1=common['top1_vs_anchor']>=c['clean_top1_vs_route_min'],
        clean_RMSE=common['clean_RMSE_delta']<=c['rmse_delta_max_each'],
        degraded_RMSE=common['degraded_RMSE_delta']<=c['rmse_delta_max_each'])
    diffs={name:diff(f,d[name],'macro_f1') for name in ('R','R1','R2')}
    dfp=diff(f,r,'actual_fp')
    rec=diff(f,r,'recall')
    zero=diff(f,r,'zero_rate')
    retention=keep/ref_tp
    A=dict(**protect,degraded_F1=diffs['R']>=a['f1_delta_min'],actual_fp=dfp<=a['macro_fp_delta_max'],
        outside=outside>=a['outside_min'],net_tp=tp-ref_tp>=a['net_tp_min'],
        positive_species=pos>=a['positive_species_min'],retention=retention>=a['retention_min'])
    B=dict(**protect,vs_strongest=min(diffs.values())>=b['min_f1_delta_vs_route_R1_R2'],
        actual_fp=dfp<=b['macro_fp_delta_max'],retention=retention>=b['retention_min'],
        recall=rec>=b['recall_delta_min'],zero_rate=zero<=b['zero_rate_delta_max'])
    effects={}
    for left,right in [('P','R'),('L','P'),('F','L'),('F','P'),('F','R')]:
        effects[left+'-'+right]={k:diff(d[left],d[right],k) for k in ['macro_f1','actual_fp','tp','fp']}
    return dict(primary='fp130_near',A=all(A.values()),B=all(B.values()),checks_A=A,checks_B=B,
        common=common,deltas=effects,retention=retention,positive_species=pos,outside=outside,
        delta_recall=rec,delta_zero=zero,F1_differences=diffs)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('summary',type=Path)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    result=grade(json.loads(args.summary.read_text(encoding='utf-8-sig')))
    txt=json.dumps(result,indent=2,allow_nan=False)
    if args.out:args.out.write_text(txt+'\n',encoding='utf-8')
    print(txt)

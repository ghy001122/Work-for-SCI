"""Crosswalk of the 29 previous tests. Read only the reference CSV and Omega tables.

Use the historical targets and operators verbatim, including repeated endpoints
at different levels. No Omega claim is assessed by this supplementary table.
"""
import csv
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from operator import ge,gt,le
from pathlib import Path

O=Path(__file__).resolve().parents[1]
T=O/'tables'
REF=O.parents[1]/'review of GPT/SF-Omega-Final/reference/old_targets.csv'
OPS={'>=':ge,'>':gt,'<=':le}

@lru_cache(maxsize=None)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def one(table,**where):
    matches=[r for r in read(T/(table+'.csv')) if all(r[k]==str(v) for k,v in where.items())]
    if len(matches)!=1:
        raise ValueError((table,where,len(matches)))
    return matches[0]

def evidence(table,row,key,col,denominator,comparison,scope,note):
    if not Decimal(row[col]).is_finite():
        raise ValueError((table,key,col))
    return dict(omega_value=row[col],omega_comparison=comparison,omega_denominator=denominator,
                omega_source='tables/'+table+'.csv',row_key=key,column=col,comparability=scope,scope_note=note)

def unavailable(reason):
    return dict(omega_value='NA',omega_comparison='NA',omega_denominator='NA',omega_source='NA',
                row_key='NA',column='NA',comparability='NOT_COMPARABLE',scope_note=reason)

def map_row(old):
    g=old['goal'];m=old['metric']
    if g=='G1':
        cond,col=m.split('_',1)
        r=one('core',method='Omega',condition=cond)
        assert int(r['species'])==88 and int(r['views'])==(640 if cond=='degraded' else 160)
        den=f"{r['species']} species / {r['views']} views"
        if col=='top1':
            den=f"{r['gallery_species']} species / {r['queries']} queries"
        assert den==old['denominator']
        return evidence('core',r,r['row_key'],col,den,'Omega','SAME_ENDPOINT_DIFFERENT_TRACK',
            'Same evaluation panel and statistic. Omega uses scoped LP and species-held-out upstream fitting. '
            'The difference from the old development track includes these protocol changes.')
    if g=='G2':
        comp=m.split('_vs_')[1]
        if comp=='Wplus':
            assert not any(r['unit']=='four_category' and r['model'] in {'Wplus','W+'} for r in read(T/'stress.csv'))
            return unavailable('No Wplus arm in the scoped stress results. W, S, R2 and a historical Wplus score cannot replace this comparator.')
        assert comp=='W'
        r=one('stress_paired',unit='four_category',model='Omega',comparator='W',metric='f1')
        z=one('stress',model='Omega',unit='four_category')
        w=one('stress',model='W',unit='four_category')
        assert (z['n_obs'],w['n_obs'],r['n_species'])==('1760','1760','88')
        assert abs(Decimal(z['f1'])-Decimal(w['f1'])-Decimal(r['delta']))<Decimal('1e-12')
        return evidence('stress_paired',r,'four_category|Omega|W|f1','delta','88 species / 1760 views',
            'Omega minus scoped W','SAME_ENDPOINT_DIFFERENT_TRACK',
            'Four equally weighted stress categories. W is regenerated on the current training scope. '
            'The difference between historical and current contrasts also reflects changed upstream predictions.')
    if g=='G3':
        if m in ('fixed_gross_cfm','fixed_gross_ot'):
            arm=m.rsplit('_',1)[-1]
            h=one('g3_historical_208',track='Repair d814c5b',arm=arm)
            assert Decimal(h['gained'])==Decimal(old['value']) and h['n']=='208'
            return unavailable('Only historical fixed Loose results exist for this arm in tables/g3_historical_208.csv. '
                'Omega used fixed-family displacement on 640 views without a new 208-proposal flow experiment. '
                'Neither the archived counts nor regression gains are an Omega value for this test.')
        assert m=='released_distinct'
        r=one('g3_identity_summary',denominator='historical',fold='all')
        assert r['n']=='537'
        return evidence('g3_identity_summary',r,r['row_key'],'omega','537 identities',
            'Omega hits on historical D/R1/R2 common misses','SAME_FIXED_IDENTITY_SET',
            'Released matches deduplicated over four degraded views by specimen and reference center. '
            'Includes matches shared with S. The regenerated expert miss set has a different membership.')
    if g=='G4':
        n=int(m.rsplit('_',1)[-1]);r=one('external',cohort=n,wave=0,model='Omega')
        den=f"{r['n_species']} species / {r['n_obs']} observations"
        assert den==old['denominator']
        comp='Omega absolute F1'
        note='Same previously evaluated, overlapping external cohorts. Each species weights its available wavelengths equally.'
        if m.startswith('exceed_'):
            comp='Omega F1 against the fixed historical '+m.split('_')[1]+' threshold'
            note+=' The old target is an absolute cutoff. This row does not establish a new paired difference against that historical model.'
        return evidence('external',r,f'{n}|0|Omega','f1',den,comp,'SAME_RETROSPECTIVE_COHORT',note)
    assert g=='G5'
    slots=40 if m.startswith('25pct_') else int(m.split('_')[0])
    pct={16:10,40:25,80:50}[slots]
    col='delta_f1' if m.endswith('F1_vs_random') else m.split('25pct_')[1]
    r=one('voi_paired',row_key=f'global_vs_random_{pct}')
    z=one('voi',row_key=f'global_triage_four_{pct}')
    assert (r['method'],r['comparator'],r['mode'],r['condition'],r['views'])==('triage','random','global','four','640')
    assert int(z['slots'])==slots and int(z['queue_size'])==160 and Decimal(z[col])==Decimal(r[col])
    den=f'{slots}/160 in each of four conditions'
    assert den==old['denominator']
    return evidence('voi_paired',r,r['row_key'],col,den,'Omega triage minus own random',
        'SAME_ENDPOINT_DIFFERENT_POLICY',
        'Global quota for simulated complete IR reacquisition. Each system uses its own generator and same-budget random policy. '
        'The old point threshold does not include the current upper confidence limit criterion.')

def main():
    out=[]
    for j,r in enumerate(read(REF),1):
        data=map_row(r)
        old=dict(legacy_row=j,goal=r['goal'],metric=r['metric'],level=r['level'],operator=r['operator'],
                 target=r['target'],spectroflow_value=r['history_value'],spectroflow_status=r['history_status'],
                 spectroflow_source=r['history_source'],repair_value=r['value'],repair_status=r['status'],
                 repair_comparison=r['comparison'],repair_denominator=r['denominator'],repair_source=r['source'])
        check=OPS[r['operator']];target=Decimal(r['target'])
        for field,result in [('value','status'),('history_value','history_status')]:
            assert check(Decimal(r[field]),target)==(r[result]=='PASS')
        verdict=dict(omega_old_cutoff_status='NOT_COMPARABLE',omega_minus_target='NA',omega_minus_repair='NA')
        if data['omega_value']!='NA':
            v=Decimal(data['omega_value'])
            verdict=dict(omega_old_cutoff_status='PASS' if check(v,target) else 'FAIL',
                         omega_minus_target=v-target,omega_minus_repair=v-Decimal(r['value']))
        out.append({**old,**verdict,**data})
    assert len(out)==len({(r['goal'],r['metric'],r['level']) for r in out})==29
    with (T/'legacy29.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0].keys())
        writer.writeheader();writer.writerows(out)
    for level in ['primary','stretch','all']:
        print(level,dict(Counter(r['omega_old_cutoff_status'] for r in out if level in ('all',r['level']))))
    print('Passed old numeric cutoffs:',[(r['metric'],r['level']) for r in out if r['omega_old_cutoff_status']=='PASS'])

if __name__=='__main__':main()

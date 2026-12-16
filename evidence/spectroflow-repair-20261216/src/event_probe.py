"""Post hoc mechanism checks for the five reference-identity changes vs S.

The inputs are the published decision, fixed candidate menu, and five-event
ledger. Only these five specimen/view pairs are rescored. No parameters are
chosen here. Action removal restores S directly for both ALT and ADD.
"""
from pathlib import Path
from archives import ROOT as N, load_prediction
from menu import make_menu
from frozen_geometry import Truth
T=N/'tables'
S=N.parent/'spectroflow-20261216'
from anchor.anchor import AXIS,peak_indices,render_line,weak_shift
from frozen_geometry import segment_indices
from scipy.signal import peak_prominences
import pandas as pd
import numpy as np

def regular(y,tr,nu,marker):
    (tp,fp,_),pairs,extra=tr.evaluate(y,True)
    full=peak_indices(y)
    prom=peak_prominences(y,full)[0]
    p={int(AXIS[k]):float(v) for k,v in zip(full,prom)}
    seg={}
    for l,r,_ in tr.sections:
        ks,props=segment_indices(y[l:r],.10)
        seg.update({int(AXIS[l+k]):float(v) for k,v in zip(ks,props['prominences'])})
    match=dict(pairs)
    assert set(match.values())|set(extra)==set(seg)
    near=[k for k in seg if abs(k-nu)<=8]
    key=lambda a:'|'.join(map(str,sorted(a)))
    return dict(tp=int(tp),fp=int(fp),reference_match=match.get(nu,0),
        hit=int(nu in match),error_if_hit=abs(nu-match[nu]) if nu in match else np.nan,
        full_at_event_coord=int(marker in p),prom_full=p.get(marker,np.nan),
        segmented_at_event_coord=int(marker in seg),prom_segment=seg.get(marker,np.nan),
        protected_strong=key(k for k,v in p.items() if v>=.18),full_peaks=key(p),
        segmented_peaks=key(seg),eligible_near_ref=key(near),
        assignments='|'.join('%d>%d'%(a,b) for a,b in pairs),unmatched=key(extra))

def events():
    assert (N/'SEALED.json').exists()
    rows=[]
    ev=pd.read_csv(T/'five_events.csv')
    assert len(ev)==5
    with np.load(N.parent/'rpa-former-20261212/cache/inputs2026.npz',allow_pickle=False) as meta:
        META={k:meta[k] for k in ('ids','y','ym')}
    for f,g in ev.groupby('fold'):
        name='t'+'0123'.replace(str(f),'')+'_q'+str(f)
        z=load_prediction(name)
        with np.load(N/'inputs'/(name+'.npz'),allow_pickle=False) as extra:
            raw={k:extra[k] for k in ('amp','original')}
        for part,keys in [('shared',['bases','i','width']),('a0',['valid','nu'])]:
            with np.load(S/'inputs'/name/(part+'.npz'),allow_pickle=False) as panel:
                raw.update({k:panel[k] for k in keys})
        np.testing.assert_array_equal(raw['i'],z['i'])
        for e in g.itertuples():
            j=e.row
            i=z['i'][j]
            tr=Truth(META['y'][i],META['ym'][i])
            menu=make_menu(z['S'][j],raw['bases'][j],raw['nu'][j,0],raw['width'][j],
                           raw['valid'][j,0],float(raw['amp']))
            m={k:[t[k] for t in menu] for k in ('src','y','k','detected','height')}
            m['amp']=raw['amp']
            assert len(menu)==z['legal'][j].sum()
            assert META['ids'][i]==e.specimen
            assert e.condition==['clean','mask10','mask25','snr20','snr10'][z['c'][j]]
            start=0
            end=start+int(z['legal'][j].sum())
            selected=int(z['pick_Repair'][j])
            q=start+selected
            assert 0<=selected<end-start and m['src'][q]==e.arm
            y=z['Repair'][j];s=z['S'][j];nu=e.nu;marker=max(e.before,e.after)
            assert np.array_equal(y,m['y'][q])
            common=dict(specimen=e.specimen,species=e.species,condition=e.condition,fold=f,row=j,
                nu=nu,event=e.event,all_miss=e.all_miss,action=e.action,arm=e.arm,coord=marker)
            # All other rows and all other features stay fixed. No rank or
            # gate is re-evaluated when undoing this single decision.
            before=regular(s,tr,nu,marker)
            after=regular(y,tr,nu,marker)
            assert (before['reference_match'],after['reference_match'])==(e.before,e.after)
            assert after['fp']-before['fp']==e.delta_fp
            assert after['tp']-before['tp']==(1 if e.event=='gained' else -1)
            rows.append(dict(common,probe='withdraw_to_S',released=0,menu_index=-1,detected=np.nan,
                             center=np.nan,offset=np.nan,**before))
            if e.action=='ALT':
                assert np.array_equal(y,raw['bases'][j,{'G7':5,'R1':7}[e.arm]])
                strong=set(filter(None,before['protected_strong'].split('|')))
                assert strong.issubset(after['full_peaks'].split('|'))
                rows.append(dict(common,probe=e.arm,released=1,menu_index=selected,detected=np.nan,
                    center=np.nan,offset=np.nan,**after))
            else:
                family=int(m['k'][q])
                slots={m['src'][k]:k for k in range(start,end) if m['k'][k]==family}
                assert set(slots)=={'template','half','full'}
                original=raw['original'][j,family];width=raw['width'][j,family]
                shift=weak_shift(raw['bases'][j],m['detected'][slots['template']])
                for arm,factor in [('template',0.),('half',.5),('full',1.)]:
                    k=slots[arm]
                    pos=original+factor*shift
                    line,det=render_line(s,pos,width,m['height'][q],float(m['amp']))
                    assert np.array_equal(line,m['y'][k]) and det==m['detected'][k]
                    rows.append(dict(common,probe=arm,released=int(k==q),menu_index=k-start,detected=det,
                        center=pos,offset=factor*shift,separation=abs(nu-det),**regular(line,tr,nu,marker)))
    out=pd.DataFrame(rows)
    assert out.released.sum()==5
    expected=pd.read_csv(T/'event_probe.csv',dtype=str,keep_default_na=False)
    assert len(out)==len(expected)==14 and list(out.columns)==list(expected.columns)
    for j,row in enumerate(out.to_dict('records')):
        for key,a in row.items():
            stored=expected.iloc[j][key]
            if pd.isna(a):
                assert stored==''
            elif str(a)!=stored:
                assert abs(float(a)-float(stored))<1.e-10,(j,key,a,stored)
    print('PASS. Five withdrawals, five issued decisions and four alternative shifts.')
    print(out[['species','nu','probe','reference_match','tp','fp']].to_string(index=False))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    events()

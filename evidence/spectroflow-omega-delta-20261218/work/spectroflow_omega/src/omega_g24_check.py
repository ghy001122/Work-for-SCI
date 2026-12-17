"""Independent G2/G4 replay of the screened endpoints and table count identities.

Uses the NumPy/SciPy paired-wave detector and assignment on each view's OWN
continuous support. Does not import the study scorer, its Truth class or the
model. The independent G2 calculation applies the seven weights explicitly.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,csv
import numpy as np
from omega_kit.paired_wave import _centres,_match
O=Path(__file__).resolve().parents[1]
P=O/'predictions';T=O/'tables';SC=O/'scores'
REF=O.parents[1]/'runs/RPA-Former-Final/cache'
S0=O.parent/'spectroflow_final'
WEIGHTS=[1/12]*3+[1/8]*2+[1/4]*2
REPAIRED={'R250003','R250132'}
SEVEN=['Low05','Low15','Low20','Mid10','High10','SNR15','Mask10+20']
ARMS=['Omega','S','W','R2','Simple','Repair','D','R1']

def csvrows(name):
    with (T/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def calc(pred,ref,mask):
    segments=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])).reshape(-1,2)
    refs=[];hits=set();detections=set()
    for l,r in segments:
        p=_centres(np.asarray(pred[l:r],float))+l
        t=_centres(np.asarray(ref[l:r],float))+l
        refs.extend(t);hits.update(_match(t,p));detections.update(p)
    return hits,len(detections)-len(hits),len(refs),detections

def replay(ext):
    by=defaultdict(lambda:np.zeros(6))
    totals=Counter();edits=defaultdict(set);changed=defaultdict(set)
    if ext:
        data=np.load(REF/'external_truth.npz')
        ids=np.load(S0/'upstream/t0123_q4.npz')['ids']
    else:data=np.load(REF/'inputs2026.npz')
    for f in ([4] if ext else range(4)):
        z=np.load(P/('external' if ext else 'stress')/f'f{f}.npz')
        ys={k:z['y' if k=='Omega' else k] for k in ARMS}
        if ext:
            idx={ids[i]:j for j,i in enumerate(z['i'])}
            cases=[(idx[sid],sid,str(sp),int(w),ref,m,[305] if sid in REPAIRED else [303,305])
                for sid,sp,w,ref,m in zip(data['ids'],data['species'],data['wave'],data['raman'],data['mask'])]
        else:
            repeat=Counter();cases=[]
            ref,mask,species=data['y'],data['ym'],data['species']
            for j,(i,c) in enumerate(zip(z['i'],z['c'])):
                if c>6:continue
                cases.append((j,int(i),str(species[i]),(int(c),repeat[i,c]),ref[i],mask[i],[88]))
                repeat[i,c]+=1
        for j,sid,sp,section,y,m,cohorts in cases:
            start=calc(ys['S'][j],y,m)
            for k in ARMS:
                h,fp,n,p=calc(ys[k][j],y,m) if k!='S' else start
                tp=len(h)
                for nsp in cohorts:
                    by[k,nsp,sp,section]+=np.array([tp,fp,n,1,len(p)==0,len(p)>0 and tp==0])
                    for field,val in [('tp',tp),('fp',fp),('gain',len(h-start[0])),('loss',len(start[0]-h))]:
                        totals[k,nsp,field]+=val
                    if not np.array_equal(ys[k][j],ys['S'][j]):edits[k,nsp].add(sid)
                    if p!=start[3]:changed[k,nsp].add(sid)
        z.close()
    data.close()
    grouped=defaultdict(list)
    for (k,nsp,sp,section),(tp,fp,n,r,empty,mislead) in by.items():
        f1=2*tp/(tp+fp+n) if tp+fp+n else 1.
        val=np.array([f1,fp/r,empty/r,mislead/r])
        if not ext:val*=WEIGHTS[section[0]]/(3 if section[0] in (5,6) else 1)
        grouped[k,nsp,sp].append(val)
    results=defaultdict(list)
    for (k,nsp,sp),v in grouped.items():
        if not ext:assert len(v)==11
        results[k,nsp].append(np.mean(v,axis=0) if ext else np.sum(v,axis=0))
    summary={}
    for (k,nsp),v in results.items():
        assert len(v)==nsp
        summary[k,nsp]=dict(zip(['f1','mfp','empty','misleading'],np.mean(v,axis=0)))
        summary[k,nsp].update({v:totals[k,nsp,v] for v in ['tp','fp','gain','loss']})
        summary[k,nsp].update(edited_specimens=len(edits[k,nsp]),detected_change_specimens=len(changed[k,nsp]))
    err=[]
    for row in csvrows('external' if ext else 'stress'):
        if row['model'] not in ARMS:continue
        if ext and row['wave']!='0' or not ext and row['unit']!='four_category':continue
        k=row['model'];n=int(row['cohort']) if ext else 88
        for field,expected in summary[k,n].items():
            err.append(abs(expected-float(row[field])))
    assert len(err)==len(summary)*10 and max(err)<1e-12,(len(err),max(err))
    return summary,dict(cells_checked=len(err),max_abs_error=max(err))

def replay_wave():
    """Check common-support paired ratios and shift/share summaries from the released ledgers."""
    rows=defaultdict(list)
    with (SC/'paired_wave_peaks.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):rows[r['cohort'],r['wave'],r['specimen_id']].append(r)
    data=defaultdict(list)
    with (SC/'paired_wave_pairs.csv').open(encoding='utf8',newline='') as f:
        for a in csv.DictReader(f):
            peaks=rows[a['cohort'],a['wave'],a['specimen_id']]
            k=len(peaks)
            assert k==int(a['n_common'])
            stable=sum(p['pred_cm_532']!='NA' and p['pred_cm_532']==p['pred_cm_other'] for p in peaks)
            assert stable==int(a['same_pred'])
            shift=np.mean([abs(int(p['cm_532'])-int(p['cm_other'])) for p in peaks]) if k else np.nan
            share=fourth=np.nan
            if k>=2:
                x=np.array([float(p['height_532']) for p in peaks])
                y=np.array([float(p['height_other']) for p in peaks])
                if x.min()>0 and y.min()>0:
                    nu=np.array([int(p['cm_532']) for p in peaks])
                    z=x*((1e7/int(a['wave'])-nu)/(1e7/532-nu))**4
                    share=np.mean(abs(x/x.sum()-y/y.sum()))
                    fourth=np.mean(abs(z/z.sum()-y/y.sum()))
            data[a['cohort'],a['wave'],a['species']].append(
                [k,int(a['n_532'])+int(a['n_other']),stable,shift,share,fourth])
    values=defaultdict(list)
    for (cohort,wave,_),items in data.items():
        v=np.array(items);n,d,same=v[:,:3].sum(0)
        for metric,val in [('common_dice',2*n/d if d else np.nan),('same_pred_recall',same/n if n else np.nan)]:
            if np.isfinite(val):values[cohort,wave,metric].append(val)
        for j,metric in enumerate(('abs_shift_cm','share_mae','share_mae_fourth'),3):
            use=v[np.isfinite(v[:,j]),j]
            if len(use):values[cohort,wave,metric].append(np.mean(use))
    errors=[]
    for row in csvrows('paired_wave'):
        key=row['cohort'],row['wave'],row['metric']
        if key in values:
            assert len(values[key])==int(row['n_species'])
            errors.append(abs(float(row['estimate'])-np.mean(values[key])))
    assert len(errors)==20 and max(errors)<1.e-12
    return dict(cells_checked=len(errors),max_abs_error=max(errors))

def main():
    assert (O/'locks/SEALED.json').is_file()
    a,ca=replay(False);b,cb=replay(True)
    x=a['Omega',88]
    metrics=dict(stress_f1=x['f1'],stress_fp=x['fp'],stress_empty=x['empty'],
                 stress_mislead_vs_R2=x['misleading']-a['R2',88]['misleading'])
    metrics.update({'stress_vs_'+k:x['f1']-a[k,88]['f1'] for k in ['S','W','R2']})
    for n in (303,305):
        y=b['Omega',n];s=b['S',n]
        metrics.update({'ext'+str(n)+'_'+k:v for k,v in dict(f1=y['f1'],vs_S=y['f1']-s['f1'],
                net_tp=y['tp']-s['tp'],edits=y['edited_specimens']).items()})
    values={r['metric']:float(r['value']) for r in csvrows('g24_endpoints')}
    assert len(values)==15 and set(values)==set(metrics)
    delta=max(abs(values[k]-metrics[k]) for k in metrics)
    assert delta<1e-12
    message=dict(stress=ca,external=cb,paired_wave=replay_wave(),endpoints_checked=15,max_endpoint_error=delta,
                 method='Separate segmented detection and matching on released spectra. Explicit unit weights and direct species counting.')
    (SC/'g24_check.json').write_text(json.dumps(message,indent=2),encoding='utf-8')
    print(message)
if __name__=='__main__':main()

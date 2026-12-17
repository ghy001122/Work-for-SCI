"""Metadata-only registration of an additional paired RRUFF cohort. Never read signals."""
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile
P=Path(__file__).resolve().parent
ROOT=P.parents[2]
sys.path.insert(0,str(ROOT))
from physpec_bridge import external_preblind as ep
Z=ROOT/'work/rruff_external_preflight'
H=ROOT/'runs/physpec-final-11-external-preblind-20261210'
T=ROOT/'runs/physpec-final-11-table4'
PRE=ROOT/'work/spectroflow_final/pretrain'
def get(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return sha256(p.read_bytes()).hexdigest()
def k(x):
    y=ep.name_key(x)
    # Burke, Mineralogical Record 39, 131 (2008). Preserve distinct Fe and Mn suffixes.
    return {'manganocolumbite':'columbitemn','ferrocolumbite':'columbitefe'}.get(y,y)
def main():
    tax,h=ep.historical_contacts(ROOT,ROOT/'work/specbridgex_s1_inputs')
    old=get(H/'external_registry.csv')
    prior=get(T/'external_ir_roster.csv')
    ironly=get(PRE/'ir_roster.csv')
    mae=get(PRE/'raman_roster.csv')
    prev=get(ROOT/'runs/v32_independent_preflight/full_archive_metadata/remaining_metadata.csv')
    ir_mae=json.loads((PRE/'ir_mae.json').read_text())
    assert (ir_mae['fit_n'],ir_mae['fit_species'])==(80,44)
    assert "else 'ir_fit.npz'" in (PRE/'mae.py').read_text(encoding='utf-8')
    assert "z['fold'],[2,3]" in (PRE/'prepare_ir.py').read_text(encoding='utf-8')
    assert len({q['species'] for q in prior})==305 and len(prior)==394
    raw={m.specimen_id:m for m in (ep.Member(**json.loads(line)) for line in (H/'external/zip_member_facts.jsonl').read_text(encoding='utf-8').splitlines()) if m.modality=='ir'}
    assert len(old)==len(raw)==830
    byid={r['specimen_id']:r for r in old}
    if len(byid)!=len(old):raise RuntimeError('Nonunique IR roster')
    names=lambda rows,col:{k(tax.resolve(r[col])[0]) for r in rows}
    prior_names=names(prior,'species');mae_names=names(mae,'species')
    preflight_names=names(prev,'mineral_species')
    quarantine=set(json.loads((PRE/'excluded_names.json').read_text(encoding='utf-8')))
    sourcefiles=[ROOT/f'data/source/{mod}_list.csv' for mod in ('ir','raman')]
    original={entry['File Name'].split('__')[1].split('-')[0] for f in sourcefiles for entry in get(f) if '__' in entry['File Name']}
    excluded=set(q['specimen_id'] for q in prior)|set(r['specimen'] for r in mae)|set(r['specimen_id'] for r in prev)|original
    matched=[];audit=[];extra={}
    for fn in ep.ARCHIVES:
        if fn=='RAW.zip':continue
        with ZipFile(Z/fn) as archive:
            for info in archive.infolist():
                m=ep.named_member(Z/fn,info.filename)
                if not m or m.parent not in raw:continue
                sid=m.parent
                ir=raw[sid]; r=byid[sid]
                if r['admission_review']!='no_registered_raman_member':continue
                extra.setdefault(sid,set()).add(m.wave_token)
                if m.processing_token!='processed' or not fn.endswith('_unoriented.zip'):continue
                if m.wave_token not in {'514','515','632','633'}:continue
                m.header,m.header_boundary,_,_=ep.member_header(archive,info)
                c=ep.raman_conditions(m)
                issues=[]
                for item in (ir,m):
                    species,_,why=ep.canonical_member(item,tax)
                    issues.extend(why)
                    seen,possible=ep.contact_disposition(item,species,h)
                    if seen or possible:issues.append('history_or_crd')
                    if not item.identity_consistent or sid!=item.header_id:issues.append('mismatched_identity')
                    if k(species)!=k(r['species']):issues.append('species_name_conflict')
                    if not item.one('IDEAL CHEMISTRY'):issues.append('formula_missing')
                    if item.header.get('SYNONYMS') or item.header.get('ALIASES'):issues.append('review_synonym')
                if k(species) in prior_names:issues.append('past_external_species')
                if k(species) in mae_names:issues.append('past_raman_pretraining_species')
                if k(species) in preflight_names or k(species) in quarantine:issues.append('past_preflight_species')
                if sid in excluded:issues.append('old_accession')
                if ir.one('IDEAL CHEMISTRY')!=m.one('IDEAL CHEMISTRY'):issues.append('formula_mismatch')
                if not ir.filetype=='Infrared RAW' or not m.filetype=='Raman Processed':issues.append('filetype')
                if m.wave_token!=c['wavelength_header'] or c['orientation']!='unoriented':issues.append('acquisition')
                if r['historical_contact_evidence']:issues.append('prior_contact')
                row=dict(specimen_id=sid,species=species,ir_zip='RAW.zip',ir_member=ir.path,ir_raw_id=ir.raw_id,
                         ir_header_id=ir.header_id,raman_zip=fn,raman_member=m.path,raman_raw_id=m.raw_id,
                         raman_header_id=m.header_id,quality=c['quality_level'],orientation=c['orientation'],
                         wavelength_nm=m.wave_token,wavelength_header=c['wavelength_header'],processing=m.processing,
                         formula=m.one('IDEAL CHEMISTRY'),identification=m.one('STATUS'),
                         ir_inventory_only=int(sid in {x['specimen'] for x in ironly}),
                         raman_boundary=m.header_boundary,issues='|'.join(sorted(set(issues))))
                audit.append(row)
                if not issues:matched.append(row)
    matched.sort(key=lambda r:r['specimen_id'])
    print('admissions',[(q['specimen_id'],q['species']) for q in matched])
    print('exclusions',[(q['specimen_id'],q['species'],q['issues']) for q in audit if q['issues']])
    assert len(matched)==len({q['specimen_id'] for q in matched})==9 and len({k(q['species']) for q in matched})==8
    assert all(q['ir_inventory_only'] for q in matched)
    for f,data in [('roster.csv',matched),('screening.csv',sorted(audit,key=lambda r:r['specimen_id']))]:
        path=P/f
        if path.is_file():assert get(path)==[{key:str(v) for key,v in r.items()} for r in data]
        else:put(path,data)
    status=dict(utc=datetime.now(timezone.utc).isoformat(),status='metadata_locked_before_new_inference',
        n_specimens=len(matched),n_species=len({k(q['species']) for q in matched}),n_obs=len(matched),
        roster_sha256=digest(P/'roster.csv'),screening_sha256=digest(P/'screening.csv'),
        scope='Additional same-archive species-disjoint Raman holdout. IR inventoried previously, not used to train. No independent instrument or site.',
        excluded_prior_514_633='Previously scored species, unresolved CRD or archive contact, same-species Raman pretraining excluded.',
        registered_waves=[514,515,632,633],primary='All eligible species, directly transferred spectra, macro paired F1 Delta minus S; equal species after pooling peak counts within species and nominal wavelength. Report TP, FP, RMSE. No threshold or model selection. No replacement.',
        secondary='All individual observations, wave-specific and predeclared descriptive 514-515, 632-633 strata, controls W plus B when available. Exact enumeration paired sign flips and descriptive species bootstrap with fixed 10000 replicates.',
        ir_metadata_only_this_pass=True,raman_values_read=False,unblind_events=0,primary_prediction_seals=0,
        n_unmatched_ir=sum(r['admission_review']=='no_registered_raman_member' for r in old),
        n_accessions_other_waves=len(extra),sources=h['sources'])
    lock=P/'ROSTER_LOCK.json'
    if lock.is_file():
        saved=json.loads(lock.read_text(encoding='utf-8'))
        status['utc']=saved['utc']; assert saved==status
    else:
        with lock.open('x',encoding='utf-8') as f:json.dump(status,f,indent=2,ensure_ascii=False)
if __name__=='__main__':main()

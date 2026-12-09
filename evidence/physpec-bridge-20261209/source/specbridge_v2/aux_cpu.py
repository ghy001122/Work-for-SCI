"""Metadata-only admission and exact historical risk replay."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def cohort(a):
    source = a.bundle/'dec07audit/runs/v32_independent_preflight'
    tab = pd.read_csv(source/'metadata_disposition.csv', dtype=str).fillna('')
    with np.load(a.bundle/'dec07audit/work/s0-v32-20261202/SpectroGen_S0/train_with_source_params.npz') as rows:
        known = set(rows['species'].astype(str))
        ids = {i[5:] if i.startswith('pair-') else i for i in rows['sample_id'].astype(str)}
    tab['exact_name_overlap'] = tab.archived_species.str.casefold().isin({v.casefold() for v in known})
    tab['specimen_overlap'] = tab.specimen_id.isin(ids)
    tab['in_directional_prescreen'] = tab.release_state.eq('directional_candidate_pending_alias_and_contact_history')
    tab['alias_structure_review'] = 'unresolved'
    tab['donor_teacher_tuning_contact'] = 'unresolved'
    tab['orientation_confirmed'] = tab.valid_target_metadata_rows.astype(int).ge(2) & ~tab.release_state.eq('two_distinct_orientations_not_documented')
    if a.registry is not None:
        verdict = pd.read_csv(a.registry,dtype=str).set_index('specimen_id',verify_integrity=True)
        for col in ('alias_structure_review','donor_teacher_tuning_contact'):
            tab[col] = tab.specimen_id.map(verdict[col]).fillna('unresolved')
    tab['qualified'] = (tab.in_directional_prescreen & ~tab.exact_name_overlap & ~tab.specimen_overlap & tab.orientation_confirmed
                        & tab.alias_structure_review.eq('cleared') & tab.donor_teacher_tuning_contact.eq('cleared'))
    tab.to_csv(a.dest/'cohort_registration.csv',index=False)
    count = tab[tab.qualified].archived_species.nunique()
    return dict(metadata_only=True, target_access=False, prescreen_specimens=int(tab.in_directional_prescreen.sum()),
                prescreen_species=int(tab[tab.in_directional_prescreen].archived_species.nunique()), eligible_species=int(count),
                required_species=10, prediction_freeze_required=True, blind_state='sealed')


def cohort_evidence(a):
    """Read the existing specimen/direction ledgers and only identity fields of the local archive."""
    root=Path(__file__).resolve().parents[1]
    import re
    tab=pd.read_csv(a.bundle/'dec07audit/runs/v32_independent_preflight/metadata_disposition.csv')
    pair=pd.read_csv(a.bundle/'dec07audit/data/pairs.csv',usecols=['mineral_species','specimen_id','split'])
    identity=pd.read_parquet(root/'data/manifest.parquet',columns=['specimen_id','mineral_species','filename_species','structure_id'])
    orientation=pd.read_csv(root/'runs/v3_holdout/candidate_targets.csv',
        usecols=['specimen_id','raman','orientation','laser_nm','processing','rotation_deg','matches_laser_angle_processing'])
    canonical=lambda name:re.sub(r'[\W_]+','',str(name).casefold())
    old_ids=set(pair.specimen_id)
    known=set(pair.mineral_species.map(canonical))
    contact_rows=identity[identity.specimen_id.isin(old_ids)]
    known.update(contact_rows.filename_species.dropna().map(canonical)); known.discard('')
    old_struct=set(contact_rows.structure_id.dropna().astype(str))-{''}
    evidence=[]
    for row in tab.itertuples():
        ident=identity[identity.specimen_id==row.specimen_id]
        names=set(ident.filename_species.dropna().map(canonical))|set(ident.mineral_species.dropna().map(canonical))
        structures=set(ident.structure_id.dropna().astype(str))-{''}
        directions=orientation[(orientation.specimen_id==row.specimen_id)&orientation.matches_laser_angle_processing.astype(bool)].drop_duplicates('raman')
        distinct={str(x).strip().casefold() for x in directions.orientation.dropna() if str(x).strip()}
        evidence.append(dict(specimen_id=row.specimen_id,species=row.archived_species,candidate_stage=row.release_state,
            same_archived_specimen=row.specimen_id in old_ids,name_or_filename_contact='|'.join(sorted(known&names)),
            structure_ids='|'.join(sorted(structures)),known_structure_contact='|'.join(sorted(old_struct&structures)),
            full_alias_authority='unresolved',model_donor_tuning_history='exact archived names and IDs checked; external aliases unresolved',
            external_teacher_contact='crd_groups.csv',laser_angle_processing_ok_observations=len(directions),orientation_descriptions=len(distinct),
            disposition='sealed: '+row.release_state,qualified=False))
    pd.DataFrame(evidence).to_csv(a.dest/'identity_and_direction_review.csv',index=False)
    return dict(metadata_only=True,targets_accessed=False,eligible_species=0,reviewed_specimens=len(evidence),
        historic_specimens=len(old_ids),historic_archived_species=pair.mineral_species.nunique(),historic_partitions=sorted(pair.split.unique().tolist()),
        pending='authoritative synonym, near-isostructural and donor/teacher/tuning contact adjudication',
        external_threshold=10,all_methods_predictions_sealed=False)


LEVELS = np.arange(1,11)/10


def coverage(score, weight, loss):
    order=np.argsort(score,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
    mass=np.cumsum(np.add.reduceat(weight[order],starts))
    risk=np.cumsum(np.add.reduceat((weight*loss)[order],starts))
    return np.interp(LEVELS,np.r_[0,mass/mass[-1]],np.r_[0,risk/mass[-1]])/LEVELS


def auc(curve):
    return float(np.trapz(curve,LEVELS)/.9)


def risk_old(a):
    source = a.sprint1/'observation/measured_window'
    left=pd.read_csv(source/'cost_scores.csv').query("policy == 'fixed'").drop_duplicates(['sample_id','fraction'])
    right=pd.read_csv(source/'specimen_scores.csv').query("policy == 'fixed'")
    table=left.merge(right[['sample_id','fraction','before_loss']],on=['sample_id','fraction'],validate='1:1')
    summary=[]
    rows=[]
    for i,(f,df) in enumerate(table.groupby('fraction',sort=True)):
        df=df.sort_values('sample_id').reset_index(drop=True)
        weight=1/df.groupby('species').sample_id.transform('size').to_numpy()
        score,loss=df.predicted_before_risk.to_numpy(),df.before_loss.to_numpy()
        folds=[x.index.to_numpy() for _,x in df.groupby('fold')]
        rng=np.random.default_rng(2026)
        curve=coverage(score,weight,loss)
        null=[]
        for t in range(2000):
            s=score.copy()
            for ix in folds:
                s[ix]=rng.permutation(s[ix])
            null.append(auc(coverage(s,weight,loss)))
        expected=(.44521,.44429,.45272,.45961)[i]
        if df.species.nunique()!=88 or len(df)!=160 or abs(auc(curve)-expected)>.000006:
            raise ValueError(f'Historical risk replay diverges at missing fraction {f}: {auc(curve)}')
        summary.append(dict(fraction=f,auc=auc(curve),historical=expected,random_mean=np.mean(null)))
        rows.extend(dict(fraction=f,coverage=c,risk=r) for c,r in zip(LEVELS,curve))
    pd.DataFrame(summary).to_csv(a.dest/'historical_risk_replay.csv',index=False)
    pd.DataFrame(rows).to_csv(a.dest/'historical_risk_curve.csv',index=False)
    return dict(missing_fractions=4,fits=0,permutations=2000)

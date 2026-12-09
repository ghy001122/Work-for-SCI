"""Metadata-only prospective RRUFF registry. This process never opens Raman arrays."""
import argparse
import csv
import json
import os
import re
import struct
from pathlib import Path
from urllib.parse import urljoin, urlparse
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import requests

from specbridge_v2.scoring import write_json, write_table


def eligibility(strict_species, stress_species):
    strict = set(strict_species)
    stress = set(stress_species) - strict
    if len(strict) >= 10:
        return "strict_eligible_pending_prediction_seals"
    if stress:
        return "descriptive_eligible_pending_prediction_seals"
    return "remain_sealed"


def corrected(spectrum, wavelength):
    if wavelength not in (514, 780, 785):
        raise ValueError("Registered correction wavelengths are 780 and 785, with 514 for identity.")
    spectrum = np.asarray(spectrum, dtype=float)
    if spectrum.shape[-1] != 625 or np.any(spectrum < 0) or not np.isfinite(spectrum).all():
        raise ValueError("Expected finite nonnegative spectra on the registered grid")
    axis = np.arange(180., 1430., 2.)
    factor = ((1e7 / wavelength - axis) / (1e7 / 514 - axis)) ** 4
    out = factor * spectrum
    total = out.sum(axis=-1, keepdims=True)
    return out * np.divide(spectrum.sum(axis=-1, keepdims=True), total,
                           out=np.zeros_like(total), where=total > 0)


def smoke():
    assert eligibility(range(10), []) == "strict_eligible_pending_prediction_seals"
    assert eligibility(range(9), [9]) == "descriptive_eligible_pending_prediction_seals"
    assert eligibility(range(9), [8]) == "remain_sealed"
    x = np.arange(625, dtype=float) / 624
    assert np.array_equal(corrected(x, 514), x)
    assert np.count_nonzero(corrected(np.zeros(625), 785)) == 0
    for wavelength in (780, 785):
        assert np.isclose(corrected(x, wavelength).sum(), x.sum())
    factors = ((1e7 / 780 - np.array([180, 1428])) / (1e7 / 514 - np.array([180, 1428]))) ** 4
    np.testing.assert_allclose(factors, [.18495, .15950], atol=.00001)
    return dict(seal_paths=3, wavelengths=[514, 780, 785], target_values_read=False)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href", "")
        if tag == "a" and href:
            self.urls.append(href)


class Fetch:
    def __init__(self):
        self.records = []
        self.denied = set()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "PhySpec-Bridge/1.1 (RRUFF public metadata only)"

    def get(self, url, limit, byte_range=None, html=False):
        host = urlparse(url).netloc
        if host in self.denied:
            return None
        headers = {"Accept-Encoding": "identity"}
        if byte_range is not None:
            headers["Range"] = "bytes=" + byte_range
        for attempt in range(2):
            try:
                with self.session.get(url, headers=headers, timeout=(5, 15), stream=True) as response:
                    self.records.append(dict(url=url, attempt=attempt+1, status=response.status_code))
                    if response.status_code == 403:
                        self.denied.add(host)
                        return None
                    if byte_range is not None and response.status_code != 206:
                        return None
                    response.raise_for_status()
                    if html and "html" not in response.headers.get("Content-Type", "").lower():
                        return None
                    data = response.raw.read(limit + 1, decode_content=True)
                    if len(data) > limit:
                        raise ValueError("Response exceeded the registered metadata range")
                    return data
            except Exception as exc:
                self.records.append(dict(url=url, attempt=attempt+1, error=type(exc).__name__, detail=str(exc)[:280]))
                # urllib3 surfaces read-idle timeouts directly when streaming raw bytes.
                if attempt or "timeout" not in (type(exc).__name__+str(exc)).lower():
                    return None
        return None

    def names(self, url):
        end = self.get(url, 22, "-22")
        if not end or len(end) != 22 or end[:4] != b"PK\x05\x06":
            return []
        size, start = struct.unpack_from("<II", end, 12)
        if not 0 < size < 24 * 1024**2 or start == 0xffffffff:
            return []
        buf = self.get(url, size, f"{start}-{start+size-1}")
        if buf is None or len(buf) != size:
            return []
        items, i = [], 0
        while i < size:
            if buf[i:i+4] != b"PK\x01\x02":
                raise ValueError("Invalid central-directory record")
            n, extra, comment = struct.unpack_from("<HHH", buf, i+28)
            items.append(buf[i+46:i+46+n].decode("utf-8", "replace"))
            i += 46+n+extra+comment
        return items


WHITE = ["specimen_id", "mineral_species", "filename_species", "structure_id", "modality",
         "source_member", "source_url", "signal_type", "processing", "laser_nm", "orientation"]


def assign_tiers(rows, facts):
    """Apply identity, contact and acquisition facts recorded without reading intensities."""
    lookup={r["specimen_id"]:r for r in facts}
    if len(lookup)!=len(facts):raise ValueError("Duplicated metadata review for an RRUFFID")
    def checked(value):return str(value).strip().lower() in ("true","1","yes")
    for row in rows:
        if row["admission_review"]!="requires_verified_species_alias_contact_and_ir_mode":continue
        f=lookup.get(row["specimen_id"],{})
        if not all(checked(f.get(k)) for k in ("same_specimen_verified","species_alias_verified","contact_history_clear")):
            continue
        if not f.get("evidence_source"):continue
        comparable=checked(f.get("comparable_ir_mode_and_conversion"))
        crossmode=checked(f.get("documented_cross_mode_with_fixed_preprocessing"))
        unoriented=checked(f.get("documented_unoriented_raman"))
        multi=checked(f.get("documented_multiple_directions"))
        if comparable and unoriented:row["tier"]="Tier-1"
        elif (comparable or crossmode) and (unoriented or multi):row["tier"]="Tier-2"
        else:continue
        row["admission_review"]="qualified_by_preblind_metadata"
        row["species"]=f.get("canonical_species") or row["species"]
        row["evidence_source"]=f["evidence_source"]
    strict={r["species"] for r in rows if r["tier"]=="Tier-1"}
    for row in rows:
        if row["species"] in strict and row["tier"]=="Tier-2":
            row.update(tier="",admission_review="tier1_species_already_counted")
    stress={r["species"] for r in rows if r["tier"]=="Tier-2"}
    return strict,stress


def registry(run, bundle, manifest, network):
    if (run/"external/sealed/SEALS.json").is_file() or (run/"external/UNBLIND_EVENT.json").is_file():
        return
    pairs = pd.read_csv(bundle/"dec07audit/data/pairs.csv", usecols=["specimen_id", "mineral_species"])
    old_ids = set(pairs.specimen_id)
    canonical = lambda s: re.sub(r"[\W_]", "", str(s).casefold())
    old_species = {canonical(s) for s in pairs.mineral_species}
    all_meta = []
    if manifest and manifest.is_file():
        frame = (pd.read_csv(manifest, usecols=WHITE) if manifest.suffix == ".csv"
                 else pd.read_parquet(manifest, columns=WHITE)).fillna("")
        old_species.update(canonical(s) for s in frame.loc[frame.specimen_id.isin(old_ids), "filename_species"])
        all_meta.extend(frame.to_dict("records"))
    fetch = Fetch()
    if network:
        # Known public alternate host first, then the official downloads index.
        archives = ["https://rruff.info/zipped_data_files/infrared/RAW.zip",
                    "https://rruff.info/zipped_data_files/raman/excellent_unoriented.zip"]
        def read_archive(url):
            for member in fetch.names(url):
                parts = member.split("/")[-1].split("__")
                if len(parts) < 4 or not member.lower().endswith(".txt"):
                    continue
                ident = re.fullmatch(r"(R\d+)(?:-\d+)?", parts[1], re.I)
                if not ident:
                    continue
                modality = parts[2].lower()
                wave = re.match(r"^(532|780|785)(?:\D|$)", parts[3]) if modality == "raman" else None
                all_meta.append(dict(specimen_id=ident[1].upper(), mineral_species=parts[0], modality=modality,
                                source_url=url, source_member=member, laser_nm=wave[1] if wave else "",
                                orientation="unoriented" if "unoriented" in url.lower() else ""))
        for url in archives:
            read_archive(url)
        index = "https://www.rruff.net/about/download-data/"
        page = fetch.get(index, 2*1024**2, html=True)
        if page:
            links = Links()
            links.feed(page.decode("utf8", "replace"))
            for url in dict.fromkeys(urljoin(index, h) for h in links.urls):
                host = (urlparse(url).hostname or "").lower()
                if host not in ("rruff.net","www.rruff.net","rruff.info","www.rruff.info"):
                    continue
                if url.lower().endswith(".zip") and any(k in url.lower() for k in ("infrared","unoriented","oriented")):
                    read_archive(url)
    write_json(run/"external/acquisition.json", dict(cache_manifest=bool(manifest and manifest.is_file()),
               network_attempted=network, requests=fetch.records, blind_state="sealed", raman_values_read=False))
    table = pd.DataFrame(all_meta)
    rows = []
    if not table.empty:
        write_table(run/"external/metadata_inventory.csv", table)
        for sid, group in table.groupby("specimen_id", sort=True):
            names = {canonical(n) for n in group.mineral_species}
            have_ir = group.modality.str.lower().isin(["infrared","ir"]).any()
            waves = set(pd.to_numeric(group.laser_nm,errors="coerce").dropna()).intersection({532,780,785})
            reason = ("historical_contact" if sid in old_ids or names & old_species else
                      "no_registered_wavelength_or_ir" if not (have_ir and waves) else
                      "requires_verified_species_alias_contact_and_ir_mode")
            rows.append(dict(specimen_id=sid, species=group.mineral_species.iloc[0], wavelengths="|".join(str(int(x)) for x in sorted(waves)),
                             has_IR=have_ir, source="|".join(sorted(set(group.source_url.astype(str)))), admission_review=reason,
                             tier="", blind_state="sealed"))
    review=run/"external/preblind_metadata_facts.csv"
    facts=pd.read_csv(review,dtype=str).fillna("").to_dict("records") if review.is_file() else []
    strict,stress=assign_tiers(rows,facts)
    write_table(run/"external_registry.csv", rows, columns=["specimen_id","species","wavelengths","has_IR","source","evidence_source","admission_review","tier","blind_state"])
    pending = sum(row["admission_review"].startswith("requires_") for row in rows)
    write_json(run/"external/registration_status.json", dict(eligibility=eligibility(strict,stress),
               metadata_specimens=len(rows), pending_evidence=pending, strict_verified_species=len(strict),
               tier2_verified_unique_species=len(stress), primary_prediction_seals=0, unblind_events=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    registry(args.run,args.bundle,args.manifest,args.network)

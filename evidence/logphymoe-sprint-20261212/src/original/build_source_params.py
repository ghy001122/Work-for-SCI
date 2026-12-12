"""Rebuild the two PUBLIC-CODE first-column parameters against ID-matched native observations.
Modes: historical (require actual matching pinned prepared ZIP members); project (documented
extension from native records); native (diagnose as-received coordinate column without padding).
Only complete, preflight-validated cohorts are published. Numeric output stays unscaled.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile
from contextlib import ExitStack

import numpy as np
from scipy.signal import find_peaks, peak_widths

HIST = {"ir":"938fcd99ef3b171242776700ff3e457d6c64e640",
        "raman":"96960afa45015c889264c72ec0697426c32892fe"}
MODES = ("ir","raman")
def bare(name):
    return PurePosixPath(name).name

def alias(name):
    return re.sub(r" \(\d+\)(?=\.txt$)", "", bare(name))

def zip_index(z, key):
    table={}
    for name in z.namelist():
        if name.startswith("__MACOSX/") or not name.endswith(".txt") or bare(name).startswith("._"):
            continue
        k=key(name)
        if k in table:
            raise ValueError(f"Ambiguous archive observation: {k}")
        table[k]=name
    return table

def hist_input(path,mod,stack):
    if not path: return None
    raw=path.read_bytes()
    blob_id=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob_id!=HIST[mod]:
        raise ValueError(f"{path}: bytes differ from the {mod} ZIP in a818c67574")
    z=stack.enter_context(ZipFile(io.BytesIO(raw)))
    return z,zip_index(z,alias)

def publisher_inputs(path,stack):
    if not path: return {}
    outer=stack.enter_context(ZipFile(path))
    files={}
    for mod,k in (("ir",2),("raman",1)):
        prefix=f"Supplemental Data_SpectroGen/IR-Raman_Gaussian/Data S{k} "
        members=[s for s in outer.namelist() if s.startswith(prefix) and s.endswith(".zip")]
        if len(members)!=1: raise ValueError(f"Expected one {prefix} archive")
        sub=stack.enter_context(ZipFile(io.BytesIO(outer.read(members[0]))))
        files[mod]=(sub,zip_index(sub,bare),members[0])
    return files

def calc(col):
    """Mirrors train_paras.py 74869bf8 lines 21–31; returned raw features precede n_seq."""
    peaks,_=find_peaks(col,prominence=0.02)
    if len(peaks)!=1:
        raise ValueError(f"First-column peak count {len(peaks)}, upstream width {2*len(peaks)} instead of 2")
    width=peak_widths(col,peaks,rel_height=0.5)[0][0]
    out=np.array([col[peaks[0]],width],dtype=float)
    if not np.isfinite(out).all(): raise ValueError("Nonfinite source params")
    return out

def parse_native(contents,specimen):
    txt=contents.decode("utf-8-sig",errors="replace")
    marker=[s.partition("=")[2].strip() for s in txt.splitlines() if s.startswith("##RRUFFID=")]
    if marker != [specimen]: raise ValueError(f"Native specimen header {marker} != {specimen}")
    x=np.loadtxt(io.StringIO(txt),delimiter=",",ndmin=2)
    if x.shape[1]!=2 or len(x)<3 or not np.isfinite(x).all() or not np.all(np.diff(x[:,0])>0):
        raise ValueError("Expected finite, native increasing two-column observation")
    return x

def numeric_identity(data,i,mod,native):
    # Repeat the frozen study preprocessing to verify the link to the NPZ, including spectrum intensity.
    axis,signal=native.T
    grid=data[mod+"_axis"]
    right=np.searchsorted(axis,grid).clip(0,len(axis)-1)
    left=(right-1).clip(0)
    ok=((grid>=axis[0])&(grid<=axis[-1])&
        ((axis[right]-axis[left]<=5*np.median(np.diff(axis)))|(axis[right]==grid)))
    if not ok.any() or not np.array_equal(ok,data[mod+"_mask"][i]):
        raise ValueError("Native spectrum does not recreate the project's support mask")
    y=np.interp(grid[ok],axis,signal)
    y=(y-y.min())/np.ptp(y) if np.ptp(y)>0 else np.zeros_like(y)
    err=float(np.max(np.abs(y.astype(np.float32)-data[mod][i,ok])))
    if not np.isfinite(err) or err>1e-6:
        raise ValueError(f"Native spectrum does not recreate the stored intensity (max error {err:g})")
    return err

def project_column(native, allow_long):
    col=native[:,0]
    if len(col)<2048:
        return np.pad(col,(0,2048-len(col))),"project_native_tailpad_2048"
    if allow_long:
        return np.r_[col,0.],"project_long_keep_all_plus_one_zero"
    raise ValueError(f"{len(col)} rows leaves no verified tail padding; explicit --long-policy preserve is required for the adapted cohort")

def measure(data,i,row,mod,pub,history,mode,allow_long,raw_root,rec):
    name=row[mod+"_name"]
    id_match=re.search(r"__(\d+)(?: \(\d+\))?\.txt$",name)
    if not id_match or row[mod+"_record_id"]!=f"{mod}-{id_match[1]}" or name.split("__")[1].split("-")[0]!=row["specimen_id"]:
        raise ValueError(f"Record ID or specimen disagrees with native filename: {name}")
    if raw_root is None:
        z,index,inner=pub[mod]
        path=index[name]
        rec["source"]=inner+"!"+path
        contents=z.read(path)
    else:
        path=raw_root/row[mod+"_path"]
        rec["source"]=str(path)
        contents=path.read_bytes()
    native=parse_native(contents,row["specimen_id"])
    rec["native_rows"]=len(native)
    rec["raw_max_regrid_error"]=numeric_identity(data,i,mod,native)
    native_peaks=find_peaks(native[:,0],prominence=0.02)[0]
    rec["unmodified_peak_count"]=len(native_peaks)
    hist_entry=history[1].get(alias(name)) if history else None
    if hist_entry:
        z,_=history
        hist=np.loadtxt(io.BytesIO(z.read(hist_entry)),delimiter=",",ndmin=2)
        rec["historical_member"]=hist_entry
        if hist.shape!=(2048,2) or len(native)>len(hist) or not np.array_equal(hist[:len(native)],native) or np.any(hist[len(native):]!=0):
            raise ValueError("Matching historical name but different native measurements or suffix")
        rec["historical_match"]="exact_basename" if bare(hist_entry)==name else "copy_suffix_alias"
    if mode=="native":
        col=native[:,0]; source_class="native_unmodified"
    elif hist_entry:
        col=hist[:,0]; source_class="historical_verified"
    elif mode=="historical":
        raise ValueError("No source-verified historical prepared record for this measurement")
    else:
        col,source_class=project_column(native,allow_long)
    rec.update(source_class=source_class,prepared_rows=len(col),tail_padding=len(col)-len(native))
    values=calc(col)
    if len(native)>=2048 and source_class.startswith("project_long"):
        rec["naive_first2048_peaks"]=len(find_peaks(native[:2048,0],prominence=.02)[0])
        # Explicit sensitivity only; this truncation discards native rows and changes physical support.
        alt=calc(np.r_[native[:2047,0],0.])
        rec["truncate2047_plus_zero_height"]=float(alt[0]); rec["truncate2047_plus_zero_width"]=float(alt[1])
    rec["height"]=float(values[0]); rec["width_samples"]=float(values[1]); rec["status"]="ok"
    return values

def write_audits(report,rows,summary):
    report.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ["sample_id","status","reason"]
    for name,subset in (("records.csv",rows),("failures.csv",[r for r in rows if r.get("status")!="ok"])):
        with (report/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(subset)
    (report/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")

def build(args):
    records=[]; mapping_errors=[]
    summary={"mode":args.mode,"long_policy":args.long_policy,"source_commit":"74869bf8c0db0a0178c769650efff4640b17b198",
             "archive_commit":"a818c6757417da7fb2b3c35f9864e6f32bb1d35f","output_written":False}
    for name in ("data","manifest","publisher","historical_ir","historical_raman","raw_root"):
        path=getattr(args,name,None)
        if path:summary[name]={"name":path.name,"mtime_ns":path.stat().st_mtime_ns if path.exists() else None}
    try:
        if args.output.resolve()==args.data.resolve():raise ValueError("Use a new output; preserve the numeric source NPZ")
        if args.output.exists() and not args.replace:raise ValueError("Output exists; choose a new path or pass --replace")
        with np.load(args.data,allow_pickle=False) as f:data={k:f[k] for k in f.files}
        ids=data["sample_id"].astype(str)
        if len(set(ids))!=len(ids) or "split" not in data or not np.all(data["split"]=="train"):
            raise ValueError("Expected unique training-only NPZ rows with split=train")
        with args.manifest.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
        table={}
        for row in rows:
            key=row["sample_id"]
            if key in table: mapping_errors.append((key,"Duplicate ID in manifest"))
            table[key]=row
        mapping_errors.extend((k,"Missing from manifest") for k in sorted(set(ids)-set(table)))
        mapping_errors.extend((k,"Not part of training NPZ") for k in sorted(set(table)-set(ids)))
        for m in MODES:
            seen=set()
            for r in rows:
                v=r[m+"_record_id"]
                if v in seen: mapping_errors.append((r["sample_id"],f"Repeated {m} acquisition {v}"))
                seen.add(v)
        if mapping_errors:
            records.extend({"sample_id":k,"status":"fail","reason":v} for k,v in mapping_errors)
            raise ValueError("Training ID/measurement mapping failed")
        summary["input_rows"]=len(ids)
        excluded=set(args.exclude_id or ())
        if excluded-set(ids) or len(excluded)==len(ids):
            raise ValueError("Invalid ID exclusion for declared sensitivity cohort")
        if excluded:
            keep=np.array([k not in excluded for k in ids])
            # Only observation-indexed fields are filtered. Axes and scalar metadata stay intact.
            for key,v in data.items():
                if key not in ("ir_axis","raman_axis") and v.ndim>=1 and v.shape[0]==len(ids):
                    data[key]=v[keep]
            ids=data["sample_id"].astype(str)
        summary["excluded_ids"]=sorted(map(str,excluded))
        with ExitStack() as stack:
            pub=publisher_inputs(args.publisher,stack)
            hist={m:hist_input(getattr(args,"historical_"+m),m,stack) for m in MODES}
            if args.raw_root is None and not pub:raise ValueError("Supply --publisher or --raw-root for specimen/signal verification")
            if args.mode=="historical" and not all(hist.values()):raise ValueError("Historical mode requires both pinned historical ZIPs")
            for m,outkey in (("ir","src_params_raw"),("raman","tgt_params_raw")):
                values=[];labels=[]
                for i,sid in enumerate(ids):
                    row=table[sid]
                    rec={"sample_id":sid,"modality":m,"record_id":row[m+"_record_id"],"native_filename":row[m+"_name"],"status":"fail"}
                    try:
                        if row["species"]!=data["species"][i] or sid!="pair-"+row["specimen_id"]:
                            raise ValueError("Specimen/species mismatch")
                        pair=measure(data,i,row,m,pub,hist[m],args.mode,args.long_policy=="preserve",args.raw_root,rec)
                        values.append(pair);labels.append(rec["source_class"])
                    except (KeyError,ValueError,OSError,IndexError) as err:
                        rec["reason"]=str(err)
                    records.append(rec)
                data[outkey]=np.array(values,dtype=np.float64)
                data[outkey+"_source"]=np.array(labels)
        errors=[r for r in records if r["status"]!="ok"]
        summary.update(training_rows=len(ids),successful_modal_records=len(records)-len(errors),failed_modal_records=len(errors),
                       source_classes={m:{label:sum(r.get("source_class")==label and r["status"]=="ok" for r in records if r["modality"]==m)
                                         for label in sorted(set(r["source_class"] for r in records if r["modality"]==m and r["status"]=="ok"))}
                                       for m in MODES})
        if errors: raise ValueError(f"{len(errors)} failed measurements; see failures.csv")
        summary["fully_historical_pairs"]=int(np.sum((data["src_params_raw_source"]=="historical_verified")&(data["tgt_params_raw_source"]=="historical_verified")))
        data["params_representation"]=np.array("pinned_historical_only" if summary["fully_historical_pairs"]==len(ids) else "project_adapted_with_per_modality_provenance")
        data["params_long_policy"]=np.array(args.long_policy)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent,delete=False) as f:
            temp=Path(f.name)
            try: np.savez_compressed(f,**data)
            except BaseException: temp.unlink(missing_ok=True);raise
        os.replace(temp,args.output)
        summary["output_written"]=True
        summary["output"]=args.output.name
    except (ValueError,OSError,KeyError) as exc:
        summary["error"]=str(exc)
        if not any(r["status"]=="fail" for r in records):
            records.append({"status":"fail","reason":str(exc)})
    write_audits(args.report,records,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0 if summary["output_written"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","manifest","output","report"):
        p.add_argument("--"+name,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--publisher",type=Path,help="Official mmc2.zip containing S1 and S2")
    g.add_argument("--raw-root",type=Path,help="Root for IR/Raman native paths listed in mapping CSV")
    for mod in MODES:p.add_argument("--historical-"+mod,type=Path)
    p.add_argument("--mode",choices=("historical","project","native"),required=True)
    p.add_argument("--long-policy",choices=("reject","preserve"),default="reject")
    p.add_argument("--exclude-id",action="append",help="Explicit sensitivity cohort exclusion after full mapping; all per-row fields retain original folds")
    p.add_argument("--replace",action="store_true",help="Atomically replace an existing complete output on success")
    raise SystemExit(build(p.parse_args()))
if __name__=="__main__":main()

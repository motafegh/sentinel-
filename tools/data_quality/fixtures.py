"""Deterministic invented metadata; no Solidity or actual source records."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from sentinel_data.preprocessing.r4_raw_verifier import verify_manifest_source
from sentinel_data.preprocessing.r4_versions import PREPROCESSING_ARTIFACT_VERSION

# Three distinct strong groups per enabled class, without changing coverage rules.
CATEGORIES = (
    ("solidifi", "Unchecked-Send"), ("smartbugs_curated", "denial_of_service"),
    ("solidifi", "tx.origin"), ("solidifi", "Overflow-Underflow"),
    ("solidifi", "Unhandled-Exceptions"), ("solidifi", "Re-entrancy"),
    ("smartbugs_curated", "time_manipulation"), ("solidifi", "TOD"),
)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def ident(text):
    return sha(text.encode())

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n", encoding="utf-8")

def make_fixture(root: Path):
    sources = {}
    raw_entries = {}
    metas = {}
    names = {}
    dive = {}
    expected_groups = []
    def add(name, source, category=None, *, identity=None, normalized=None, family=None, address=False, positives=()):
        artifact = ident("fabricated-artifact:"+ (identity or name))
        names[name] = artifact
        norm = ident("fabricated-normalized:"+ (normalized or identity or name))
        raw = ("fabricated record payload: "+name+"\n").encode()
        # Paths intentionally look like source taxonomy paths; contents are plain
        # metadata text and never parsed, compiled, or treated as Solidity.
        native = str(len(dive)+1) if source == "dive" else name
        relative = f"{category or 'uncategorized'}/{native}.sol"
        if source == "dive":
            dive[native] = set(positives)
        rawdir = root/"raw"/source
        rawpath = rawdir/relative
        rawpath.parent.mkdir(parents=True,exist_ok=True)
        rawpath.write_bytes(raw)
        raw_entries.setdefault(source,[]).append({"path":relative,"size_bytes":len(raw),"sha256":sha(raw)})
        record = {"source_record_id":"fabricated:"+name,"original_path":relative,"raw_sha256":sha(raw),
                  "flattened_sha256":artifact,"ingestion_entry":{"project_id":family} if family else {}}
        key = (source,artifact)
        meta = metas.setdefault(key,{"sha256":artifact,"normalized_code_sha256":norm,"source_records":[],"address_literals":[]})
        if meta["normalized_code_sha256"] != norm:
            raise ValueError("fixture normalized identity mismatch")
        meta["source_records"].append(record)
        if address:
            meta["address_literals"]=["0x"+"1"*40]
        return artifact
    for i,(source,category) in enumerate(CATEGORIES):
        for j in range(3):
            n=f"strong-{i}-{j}"
            add(n,source,category,normalized="near-normalized" if n=="strong-0-0" else None,
                family="family-alpha" if n=="strong-0-0" else None,address=n in {"strong-0-0","strong-0-1"})
            expected_groups.append([n])
    # Different artifact identities connected by normalized and declared-family
    # authority; names are identifiers, not measured code similarity.
    add("normalized-twin","smartbugs_curated",normalized="near-normalized",family="foreign")
    add("family-variant","solidifi",family="family-alpha")
    add("cross-source-exact","dive",identity="strong-5-0")
    expected_groups[0] += ["normalized-twin","family-variant"]
    expected_groups[15] += ["cross-source-exact"]
    add("namespace-reuse","smartbugs_curated",family="family-alpha")
    add("weak-only","dive",positives=["Front Running"])
    add("masked-native","dive",positives=["Unchecked Return Values"])
    add("unknown","dive")
    add("ambiguous","smartbugs_curated","bad_randomness")
    add("unrelated-address","solidifi",address=True)
    for n in ("namespace-reuse","weak-only","masked-native","unknown","ambiguous","unrelated-address"):
        expected_groups.append([n])
    raw_reports={}
    for source, entries in sorted(raw_entries.items()):
        rawdir=root/"raw"/source
        manifest=rawdir/"ingestion.json"
        dump(manifest,{"connector":"fabricated-only","pin":"synthetic-v1","contract_count":len(entries),"files":entries})
        report=verify_manifest_source(source,rawdir,manifest,allowed_resolved_roots=[rawdir])
        if report["passed"] is not True:
            raise ValueError("fabricated raw manifest verification failed")
        raw_reports[source]=report
        dest=root/"preprocessed"/source
        sources[source]=dest
        population=[(aid,m) for (s,aid),m in metas.items() if s==source]
        for aid,meta in population:
            dump(dest/(aid+".meta.json"),meta)
        dump(dest/"repaired_preprocessing_manifest.json",{
            "source":source,"preprocessing_artifact_version":PREPROCESSING_ARTIFACT_VERSION,
            "manifest_records_total":len(entries),"records_requested":len(entries),"records_prepared":len(entries),
            "records_dropped":0,"artifacts_written":len(population),
            "raw_manifest_verification_passed":report["passed"],"complete_source_build":True})
    groups=sorted(sorted(set(names[n] for n in g)) for g in expected_groups)
    return {"sources":sources,"names":names,"dive":dive,"expected_groups":groups,
            "raw_reports":raw_reports,"metas":metas}

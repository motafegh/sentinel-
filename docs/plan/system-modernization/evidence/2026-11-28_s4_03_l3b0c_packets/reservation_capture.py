"""Read-only replay against hash-bound V3 targets and frozen reservations."""
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq
from sentinel_data.vnext.review_reservations import preflight_review_reservations

EV = Path(__file__).resolve().parent
BASE = Path("data_module/data")
SNAP = Path("docs/plan/ml-R4/evidence/2026-08-15_phase8_logical_v3")
LEDGER = BASE / "s4-dive-observations-v1"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def main():
    if not __debug__:
        raise RuntimeError("capture requires assertions enabled")
    summary = read(EV.parent / "2026-11-27_s4_03_l3b0b/ledger_summary.json")
    assert sha(LEDGER/"manifest.json") == summary["artifact_manifest_sha256"]
    manifest = read(LEDGER/"manifest.json")
    assert sha(LEDGER/"review_queue.json") == summary["artifacts"]["review_queue.json"]["sha256"] == manifest["artifacts"]["review_queue.json"]["sha256"]
    assert sha(SNAP/"logical_v3_manifest.json") == manifest["v3_manifest_sha256"]
    targets = BASE/"exports/sentinel-r4-vnext-v3/ml_targets.parquet"
    claims = BASE/"r4-v2-build/source_claims.jsonl"
    assert sha(targets) == manifest["input_targets_sha256"] == read(SNAP/"logical_v3_manifest.json")["artifacts"]["ml_targets"]["sha256"]
    assert sha(claims) == manifest["input_claims_sha256"]
    q = read(LEDGER/"review_queue.json")
    old = set(read(SNAP/"confirmed_negative_review_queue_v1.json")["reserved_group_ids"])
    prior = {r["group_id"] for r in read(EV.parent/"2026-11-26_s4_03_l1a/pilot_manifest.json")["cases"]}
    new = {r["group_id"] for r in q["cases"]}
    assert (len(old), len(prior), len(new)) == (200,16,21)
    assert not (old & prior or old & new or prior & new)
    reserved = old | prior | new
    assert reserved == set(q["reserved_group_ids"])
    masks = [f"effective_loss_mask_{i}" for i in range(10)]
    rows = pq.read_table(targets, columns=["contract_id","group_id","role",*masks]).to_pylist()
    assert len(rows) == 22540
    assert all(type(r[k]) is bool for r in rows for k in masks)
    optimizer = {r["contract_id"] for r in rows if any(r[k] for k in masks)}
    result = preflight_review_reservations(rows,reserved,rows,optimizer_contract_ids=optimizer)
    # Negative control: simulate merger with an actual optimizer group, no writes.
    protected = next(r for r in rows if r["group_id"] in reserved)
    train = next(r for r in rows if r["contract_id"] in optimizer)
    proposal = [{**r,"group_id":train["group_id"],"role":train["role"]} if r["group_id"] == protected["group_id"] else r for r in rows]
    try:
        preflight_review_reservations(rows,reserved,proposal,optimizer_contract_ids=optimizer)
    except ValueError as exc:
        assert "optimizer reservation overlap" in str(exc)
    else:
        raise AssertionError("simulated overlap accepted")
    assert sha(targets) == manifest["input_targets_sha256"] and sha(claims) == manifest["input_claims_sha256"]
    result.update({"accepted_targets_sha256":sha(targets),"queue_sha256":sha(LEDGER/"review_queue.json"),"accepted_contracts":len(rows),"simulated_training_merge_rejected":True,"accepted_artifacts_unchanged":True,"successor_built":False,"training_authorized":False})
    with (EV/"reservation_preflight.json").open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()

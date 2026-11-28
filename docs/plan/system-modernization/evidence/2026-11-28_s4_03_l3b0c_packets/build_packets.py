"""Local-only neutral packet preparation for the frozen 21-case cohort."""
import hashlib, importlib.util, io, json, secrets, subprocess, zipfile
from pathlib import Path

EV = Path(__file__).resolve().parent
BASE = Path("data_module/data")
OUT = BASE / "s4-dive-primary-review-packets-v1"
LEDGER = BASE / "s4-dive-observations-v1"
REVIEWS = BASE / "s4-dive-primary-review-v1/primary_reviews.json"
SUMMARY = EV.parent / "2026-11-28_s4_03_l3b0c/summary.json"
LEDGER_SUMMARY = EV.parent / "2026-11-27_s4_03_l3b0b/ledger_summary.json"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, data):
    with p.open("xb") as f:
        f.write((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())
    p.chmod(0o600)

def rewrite(blob, member, edit):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    value = json.loads(files[member])
    edit(value)
    files[member] = json.dumps(value).encode()
    if member != "bundle_manifest.json":
        manifest = json.loads(files["bundle_manifest.json"])
        manifest["files"][member] = hashlib.sha256(files[member]).hexdigest()
        files["bundle_manifest.json"] = json.dumps(manifest).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, value in files.items():
            z.writestr(name, value)
    return buf.getvalue()

def main():
    if not __debug__:
        raise RuntimeError("packet verifier requires assertions enabled")
    spec = importlib.util.spec_from_file_location("neutral", EV.parent / "2026-11-27_s4_03_l1b/build_local_review_packets.py")
    neutral = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(neutral)
    s = json.loads(SUMMARY.read_text())
    l = json.loads(LEDGER_SUMMARY.read_text())
    assert sha(LEDGER / "manifest.json") == l["artifact_manifest_sha256"]
    assert sha(LEDGER / "review_queue.json") == s["queue_sha256"] == l["artifacts"]["review_queue.json"]["sha256"]
    assert sha(REVIEWS) == s["private_review_sha256"]
    q = json.loads((LEDGER / "review_queue.json").read_text())["cases"]
    assert len(q) == len({x["group_id"] for x in q}) == 21
    assert all(x["prior_target"] is None and not x["prior_effective_loss_mask"] for x in q)
    assert all(subprocess.run(["git","check-ignore","-q",str(OUT / name)]).returncode == 0 for name in ("private_index.json","packets/example.zip"))
    OUT.mkdir(mode=0o700, exist_ok=False)
    (OUT / "packets").mkdir(mode=0o700)
    secrets.SystemRandom().shuffle(q)
    index = []
    for row in q:
        expected = {**row, "class": row["class_name"], "source_sha256": row["contract_id"]}
        pid, blob = neutral.make(expected)
        path = OUT / "packets" / (pid + ".zip")
        with path.open("xb") as f:
            f.write(blob)
        path.chmod(0o600)
        neutral.verify(path.read_bytes(), expected)
        index.append({"packet_id":pid,"case_id":row["case_id"],"class":row["class_name"],"source_sha256":row["contract_id"],"group_id":row["group_id"],"packet_sha256":sha(path)})
    checks = {
        "modified_source_rejected": neutral.must_reject(neutral.mutate(blob)),
        "extra_prior_review_rejected": neutral.must_reject(neutral.mutate(blob, True)),
        "changed_class_description_rejected": neutral.must_reject(rewrite(blob,"review_task.json",lambda x:x.update(class_description="different"))),
        "mismatched_identity_rejected": neutral.must_reject(rewrite(blob,"review_task.json",lambda x:x.update(packet_id="other"))),
    }
    private = OUT / "private_index.json"
    write(private, {"packets":index,"access":"Coordinator only; never provide to reviewer"})
    result = {"packet_count":len(index),"validated":len(index),"distinct_groups":len({x["group_id"] for x in index}),"checks":checks,"queue_sha256":s["queue_sha256"],"private_index_sha256":sha(private),"independent_reviews_completed":0,"local_only":True,"labels_admitted":0,"training_authorized":False}
    write(EV / "packet_verification.json", result)
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()

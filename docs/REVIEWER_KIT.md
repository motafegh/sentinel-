# Start here — offline reviewer kit v1

**Choose this path for a first review of Sentinel without datasets or installed project dependencies.** The kit is a fixed public-safe snapshot, not an audit service or blind review. It contains selected source/configuration, authored benign fixtures, retained proof records and an inventory-checked runner.

## 1. Download, verify, extract

[Download reviewer-kit-v1.zip](https://github.com/motafegh/sentinel-/raw/main/docs/plan/portfolio-professionalization/evidence/2026-12-03_reviewer_delivery/reviewer-kit-v1.zip) (910,563 bytes). Obtain these digests from this trusted published guide, separately from the archive:

- ZIP SHA-256: `930593d66bae55291b3fb1ebf3f9126ff42431904369b259a4750023f8acbdb5`
- Manifest SHA-256: `12e5606cb0b76552249579d8b96e68e7ff0cc5b48d43d7c86bf94e86bdd5d2e3`

On Linux/WSL2, with Python 3.12 standard library (tested on 3.12.3):

```bash
printf '%s  %s\n' \
  930593d66bae55291b3fb1ebf3f9126ff42431904369b259a4750023f8acbdb5 \
  reviewer-kit-v1.zip | sha256sum -c -
python3 -m zipfile -e reviewer-kit-v1.zip sentinel-reviewer-kit
cd sentinel-reviewer-kit
```

Extract into a new empty directory after the hash check succeeds. Open START_HERE.md. Copy the manifest digest from above:

```bash
digest=12e5606cb0b76552249579d8b96e68e7ff0cc5b48d43d7c86bf94e86bdd5d2e3
python3 -I -B -S kit.py verify --root . --manifest-sha256 "$digest"
python3 -I -B -S kit.py replay --root . --manifest-sha256 "$digest"
```

Use a trusted copy of the runner and digest. On Linux, optionally prefix commands with `unshare -Urn --` for network isolation; this is not filesystem containment. No Git is needed for either portable command. Expected: VERIFIED_INVENTORY then VERIFIED_REPLAY; three byte-identical replay outputs. Missing, extra or altered required files cause WITHHELD (exit 2), not a partial success.

## 2. What the kit proves

| Entry point | Exact expected proof |
|---|---|
| Static showcase | Four selected source/config checks; five explicit NOT_RUN boundaries, including ZKML limitation |
| Reviewer walkthrough | Seven fabricated policy controls; accepted retained evidence, inconclusive JSON, copied-artifact rejection |
| DATA provenance verifier | Fixed historical report and inventory reproduced; no physical DATA or label truth established |
| Closed contradictory-observation study | Retained report/clean-checkout receipt for inspection only; not executed |

The [manifest](plan/portfolio-professionalization/evidence/2026-12-03_reviewer_delivery/manifest.json) names every payload file, SHA-256, byte count and source commit/path. There are 72 payload files plus the manifest, not a full repository. The archive is intentionally uncompressed with fixed metadata for deterministic rebuilding. See [replay receipt](plan/portfolio-professionalization/evidence/2026-12-03_reviewer_delivery/replay.json) for exact expected hashes and [working record](plan/portfolio-professionalization/evidence/2026-12-03_reviewer_delivery/WORKING_RECORD.md) for limitations.

## 3. Rebuild from a trusted checkout (optional, Git-dependent)

No install needed. Build reads exact locally available tracked blobs at d5551f133e7b88a6f023712439ac7e695176a10d and 11f371e354d44e92d55cd7df7783521304d58381, plus the two published delivery wrapper files; no lazy fetch or arbitrary repository traversal. A shallow checkout or source ZIP may lack those objects: use the published portable kit instead, or explicitly fetch the project commits yourself before rebuilding. No automatic network acquisition by the tool.

```bash
digest=12e5606cb0b76552249579d8b96e68e7ff0cc5b48d43d7c86bf94e86bdd5d2e3
python3 -B -S tools/reviewer_delivery/kit.py build \
  --output-dir /tmp/sentinel-reviewer-kit --manifest-sha256 "$digest"
python3 -B -S tools/reviewer_delivery/kit.py pack \
  --root /tmp/sentinel-reviewer-kit --output /tmp/reviewer-kit-v1.zip \
  --manifest-sha256 "$digest"
```

Compare the ZIP hash above. Use new destinations. Separate historical reference reconstruction requires additional exact Git history and is not included in portable replay. The full-checkout [reviewer walkthrough](REVIEWER_WALKTHROUGH.md), [showcase](../SHOWCASE.md), and [DATA provenance guide](../tools/data_quality/README.md) remain available for deeper context; live paths are not part of this package.

**Limits:** verified local reproducibility and byte integrity, not execution authentication, blind independence, real vulnerability or label truth, model quality, complete DATA validation, production readiness, proof generation or training authority. Only the tested Linux/WSL2 environment is qualified. The closed T3 and contradiction research tracks are not reopened.

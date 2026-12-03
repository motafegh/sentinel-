# Synthetic DATA evidence verification

Research-only. This directory qualifies invented metadata and harmless text, never an actual dataset, label release or contract. The original qualification is fixed at commit `11f371e354d44e92d55cd7df7783521304d58381` and report schema `sentinel-synthetic-data-quality-v1`. Its clean-checkout implementation candidate is `4f7d3439b7ccb124431582f447717d127939f763`. The [provenance milestone](../../docs/plan/system-modernization/evidence/2026-12-03_s4_data_provenance/WORKING_RECORD.md) records the audit, scope, calibration and receipts.

## Verify from a trusted checkout

Python 3.12 standard library only; tested on 3.12.3/Linux WSL2. For the default Git mode, the two historical commits must be present in the local object store. The verifier reads only fixed historical blob paths, not the current DATA corpus, and will not select a different revision or silently regenerate the reference. Use a full/local object store rather than a partial clone that may require lazy fetching. No installed DATA environment is needed.

```bash
python3 -B -S tools/data_quality/provenance.py
python3 -B -S tools/data_quality/provenance.py --retained-only
python3 -B -S tools/data_quality/calibrate_provenance.py
python3 -B -S -m unittest discover -s tools/tests -p 'test_data_provenance.py'
```

On Linux, prefix commands with `unshare -Urn --` for user/network namespace isolation, as used in the validation. This is not a filesystem sandbox. Default verification executes the known historical evaluator and capture helper **only after** exact file, version and reference checks, using a fresh scratch copy and isolated Python imports. The input directory is read-only to this workflow; only scratch files are created. Use `--retained-only` if you want to inspect and verify bytes without executing the evaluator.

## Portable review package (no Git history needed by recipient)

Export from a trusted checkout with the historical Git objects available. The destination must not exist.

```bash
python3 -B -S tools/data_quality/export_provenance_bundle.py --output-dir /tmp/sentinel-data-review
cd /tmp/sentinel-data-review
python3 -I -B -S reviewer/tools/data_quality/provenance.py --bundle historical
```

The exported directory contains 31 exact historical files, verifier, capture helper, fixed manifest, replay inventory and START_HERE.txt. No actual dataset, external contract or model weights. A reviewer can copy this directory to a separate environment and run the same command with only Python. Trust the published verifier and pinned reference digest independently; a bundle with a replaced verifier and manifest is not self-authenticating. The export has no .git directory. Use Linux with LF bytes for exact replay; other operating systems/Python versions are unqualified, and newline or serialization differences may yield WITHHELD. Symlinks and extra/missing files inside the historical directory are refused. No Git is invoked in bundle mode.

## Read the result

- **VERIFIED_REPLAY**: all retained bytes, version/receipt checks and new replay inventory/report match the pinned reference.
- **VERIFIED_RETAINED_ONLY**: retained bytes and contract checks match; no new execution was performed.
- **WITHHELD** (exit 2): missing/extra file, digest mismatch, malformed manifest/report, stale version/receipt, unavailable reference or replay mismatch. The reason is explicit; no qualification or training authority granted.

The [reference manifest](../../docs/plan/system-modernization/evidence/2026-12-03_s4_data_provenance/reference_manifest.json) records the 31 reference paths, 30 historical candidate paths, policy/report version and capture/inventory digests. The [replay inventory](../../docs/plan/system-modernization/evidence/2026-12-03_s4_data_provenance/replay_inventory.json) records all 72 initial fixture files and 75 final scratch files, plus 392 selected top-level seam argument fingerprints. These are **new replay** observations; the historical v1 evaluator did not retain a full transient trace. Generated text/metadata is reproducible from the exact code; transient file mutations and uninstrumented/internal calls remain code-bound, not independently captured. No general trace completeness, external provenance or historical execution attestation.

The original report's physical-eligibility refusal, hypothetical role scenario, unsupported contradictory claim and fabricated assessment limitations stay visible. A passing verifier does not establish real labels, genuine independent review, dataset completeness, physical representations or training authority. No promotion or T3 reopening.

## Reconstruct the reference (audit, not replacement)

```bash
python3 -B -S tools/data_quality/build_provenance_reference.py --output-dir /tmp/sentinel-data-reference-rebuild
```

Compare both output files to the committed reference using byte comparison. The builder reads both fixed Git commits and compares the candidate/reference file inventories; it never changes the verifier's pinned digest. A new report or policy needs a separately governed version, not resealing under this verifier.

# Offline reviewer walkthrough

**Start here for a reproducible engineering review, not a live contract audit.** SENTINEL is research software. This walkthrough uses fabricated label metadata and the already closed [T3-D retained evidence](plan/system-modernization/evidence/2026-12-03_t3_retained_integrity/HANDOFF.md). It neither compiles Solidity nor runs Echidna, external analyzers, live services, proof generation or training. No supplied contract, URL or arbitrary receipt is accepted.

For the portable, inventory-checked delivery of this walkthrough and the DATA provenance verifier, see [the first-read reviewer kit](REVIEWER_KIT.md).

## Reproduce

From the repository root in a trusted checkout, Python 3.11+ (validated on 3.12.3), standard library only:

```bash
python3 tools/showcase_sentinel.py
python3 tools/reviewer_walkthrough.py
python3 tools/reviewer_walkthrough.py --json
python3 -m unittest discover -s tools/tests -p 'test_reviewer.py'
```

On Linux with user/network namespace support, prefix each Python command with `unshare -Urn --` for network isolation; this is not filesystem containment. No environment install, GPU, datasets, model weights, compiler, RPC, API keys or tool upgrades. Use trusted repository Python files only. The walkthrough itself does not require Git history; reconstructing the separate T3-D reference does require the historical Git object as documented in its handoff. No new campaign is needed. A sparse checkout can materialize only the selected source/config/authority and retained evidence files; see the [milestone record](plan/portfolio-professionalization/evidence/2026-12-03_offline_reviewer/WORKING_RECORD.md).

## 1. Architecture and provenance

The original showcase inspects static graph declarations, MCP allowlist/listing/rejection syntax, recorded proxy dimensions/settings and recorded R4 authority. It does not import or execute the runtime modules. Check the evidence paths in its JSON output. The new walkthrough includes SHA-256 of the policy code, policy JSON, authored metadata fixtures, historical verifier and reference manifest. Inspect the retained campaign-specific receipt binding in [manifest.json](plan/system-modernization/evidence/2026-12-03_t3_retained_integrity/manifest.json) and the [text receipt](plan/system-modernization/evidence/2026-12-03_t3_retained_integrity/receipt_text.json). The committed reference and code are the trust anchor, not authenticated execution or a signed attestation.

## 2. Label-quality checks

Open [the authored metadata controls](../tools/reviewer_label_controls.json) and [the actual pure semantic policy implementation](../data_module/sentinel_data/vnext/policy.py). The runner invokes that module against the committed [Phase-5 policy](plan/ml-R4/specs/data_vnext_policy_v1.json), not a duplicate implementation. These seven records are invented metadata, with fictional contract IDs and source-type names used only to exercise policy branches. They are **not actual source records, vulnerability labels, independent reviews or admitted training examples**.

| Control | Expected state / target | What to inspect |
|---|---|---|
| Historical explicit zero | UNKNOWN / null | Source zero does not establish negative truth; no loss or metric |
| Missing assertion | UNKNOWN / null | Missing claim remains unknown |
| Unsupported class | NOT_REVIEWED / null | Disabled supervision does not produce target 0 |
| Ambiguous mapping | NOT_REVIEWED / null | Native positive is not necessarily a canonical positive |
| Weak positive | NOT_REVIEWED / 1 | WEAK; simulated train-weak loss mask true, outcome metric false |
| Strong positive, train role | CONFIRMED_POSITIVE / 1 | Simulated train-strong loss mask true, outcome metric false |
| Strong positive, selection role | CONFIRMED_POSITIVE / 1 | Loss false, outcome metric true for that simulated role |

Compare expected and observed fields in JSON. A simulated true loss/metric mask describes an isolated policy decision under that fabricated input, **not** permission to train or an established real positive. The full V3 population, source adjudication, group leakage, physical representation and trainer are not exercised. The source policy is a historical pure Phase-5 seam retained by the DATA pipeline, not the complete current V3 admission validator. Recorded zero confirmed negatives, M5 hold and unsupported calibration/threshold roles remain in force.

## 3. Evidence acceptance, uncertainty and rejection

The existing T3-D verifier replays the original T3-C qualification using exact retained bytes. The runner then changes one byte of a copy in memory, leaving the historical evidence untouched.

| Case | Expected disposition | Meaning |
|---|---|---|
| Positive integrity control | ACCEPTED_RETAINED_EVIDENCE | Original mixed named text result retained: true PASS_BOUNDED, false FALSE_PROPERTY_OBSERVED; not a clean campaign |
| Inconclusive identity | INCONCLUSIVE | Both JSON placeholders withheld; integrity does not confer named property identity |
| Tampered artifact | REJECTED_INTEGRITY | Copied source digest mismatch; no qualification granted |

`Overall: PASS` means all expected control outcomes occurred, **including** expected uncertainty and rejection. A mismatch exits 1; input/verification errors exit 2. No inference of contract safety, model performance, full parser acceptance, general campaign accounting, runtime adoption or production readiness. Historical raw output is the retained normalized representation. The fixed reference/verifier can be replaced together by someone with control of the trust anchor; this is not execution authentication.

## 4. Review questions

Can you identify the source digest and named ABI selectors in the text receipt? Why does the unchanged JSON receipt still lack property identity? Why does historical zero remain null while weak positive has target 1 but no outcome-metric eligibility? Why does passing this demonstration not authorize training or production adoption?

This is a guided demonstration with visible expected answers, **not a blind independent adjudication**. The offline T3 evidence track remains closed, research-only. For broader project state see the [handbook](handbook/16_current_status.md) and [S4 status](plan/system-modernization/CURRENT_STATUS.md).

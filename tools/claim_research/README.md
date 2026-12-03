# Fabricated observation conflict research

Research only, not a DATA admission policy. No actual contracts, vulnerability cases, datasets, training or external inputs. The CLI runs only the authored fixed controls.

## Policy v1

The unit of comparison is the same subject, question, scope and revision. Every input row is preserved, including exact repetitions and invalid/out-of-context rows. A record identity is globally unique within this invented input set; different contents under the same ID are a collision. Harmless text and its exact UTF-8 SHA-256 must agree. Qualification is a declared fixture field, not evidence that an observer or assessment was independently verified.

| Observation | Meaning |
|---|---|
| SUPPORTS / OPPOSES | Explicit directional observation about the same proposition, not truth |
| UNKNOWN | Explicit assessment could not determine direction |
| ABSTAIN | Explicitly declines to assert direction |
| NO_ASSESSMENT | Metadata indicates no assessment; absence of all rows is also insufficient, separately reported |
| UNQUALIFIED | The declared observation may be preserved but cannot establish a qualified directional conflict |

Precedence: input integrity failure (including context/identity/relation collision) withholds first; both qualified directions withhold as contradictory; opposition with one or both directions unqualified withholds as insufficient; otherwise qualified one-sided observations withhold as one-sided; no qualified direction withholds as insufficient. None of these dispositions establishes truth or emits an accepted target. No majority vote, confidence score or implicit negative from silence.

Exact repetitions are preserved but do not add unique observation counts. Shared source, origin, text digest or declared family creates a conservative transitive provenance component. These are dependency descriptors, not actual leakage groups or verified independence. Pairwise distinct-origin declarations distinguish explicitly declared separation from unresolved relationships; absence of a link is not independence. A declared distinct pair within a dependency component is an integrity conflict. Even two declared distinct origins are not independent reviewers. Related opposing observations still contradict; dependency does not erase the opposition. This deliberately conservative grouping may collapse legitimately separate observations and is not proposed as production semantics.

## Run

From trusted repository root, Python 3.12 standard library only:

```bash
python3 -B -S tools/claim_research/evaluate.py
python3 -B -S tools/claim_research/evaluate.py --json
python3 -B -S -m unittest discover -s tools/tests -p 'test_claim_research.py'
```

Prefix with `unshare -Urn --` on supported Linux to isolate network namespaces; no filesystem sandbox claim. The actual pure builder comparison uses one enabled existing class identifier solely as interface metadata, with a scratch empty representation root; no physical files, class-specific source claims or accepted rows. It intentionally tests out-of-domain null/zero inputs and preserves the observed results without treating them as approved behavior. Report SHA-256 binds 15 code/policy files. See [evidence and limitations](../../docs/plan/system-modernization/evidence/2026-12-03_s4_data_claim_conflicts/WORKING_RECORD.md).

All four research dispositions begin WITHHELD. A passing test run means the expected observation behavior occurred, not that any observation is true or any actual label is qualified. Distinct from the finished historical provenance verifier; no change to that reference. Keep research only, no integration into the DATA path.

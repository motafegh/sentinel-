# Static class-support v2 — bounded semantic review

Authority: canonical taxonomy.yaml and R4-D-016. Input: legacy mapping, exact installed Slither 0.11.6 detector metadata and implementation file hashes, prior 0.11.5 runtime, authored source controls. This is a conservative AGENTS observation-support policy, not taxonomy change or independent label admission. Detector output itself is not truth; eligibility, source identity and human review remain distinct.

| Detector | Class-specific support under v2 | Disposition/rationale |
|---|---|---|
| reentrancy-eth | Reentrancy | Detector specifically identifies Ether-related reentrancy. |
| reentrancy-no-eth | Reentrancy | Detector specifically identifies non-Ether reentrancy. |
| reentrancy-events | none | Event ordering/value concern; not sufficient alone for state manipulation in class definition. |
| reentrancy-benign | none | Double-call/benign pattern; requires substantive impact analysis. |
| timestamp | Timestamp | Dangerous timestamp dependence; actual exploitability still conditional. |
| controlled-delegatecall | CallToUnknown, ExternalBug | User-controlled delegatecall/callcode destination is within R4-D-016; access-control/injection risk. |
| arbitrary-send-eth | ExternalBug | Unprotected Ether send to arbitrary destination, access-control signal. |
| tx-origin | ExternalBug | Authorization via tx.origin, not transaction ordering. Add to ExternalBug investigation scope; retain existing broad routing hints for compatibility. |
| unchecked-send | MishandledException | Ignored send return, not external exploit or unknown-target authority by itself. |
| unchecked-lowlevel | MishandledException | Discarded success flag; not arithmetic or destination-identity proof. |
| unchecked-transfer | MishandledException | Ignored external token transfer/transferFrom return. |
| unused-return | UnusedReturn | External return not stored, narrower than canonical class. |
| return-bomb | none | Unexpected gas consumption, not swallowed exception by itself. Context for gas/availability analysis. |
| calls-loop | none | Potential DoS, not permanent non-functionality or established OOG. |
| costly-loop | none | Gas-efficiency concern, not established gas failure. |
| delegatecall-loop | none | Payable loop behavior, not target uncertainty. |
| msg-value-loop | none | msg.value reuse, not transaction ordering or established permanent DoS. |
| low-level-calls | none | Generic low-level call presence; verified fixed destination is a counterexample to class-defining inference. |
| incorrect-exp | none | XOR instead of exponentiation, not overflow/underflow or gas failure. |

All 19 detector identifiers present in prior class routing table reviewed. New direct support map has 11 associations across 10 detector identifiers; coverage of all 10 taxonomy classes is not claimed. Aderyn's substring mapping removed from class-specific evidence and consensus; no exact approved ID list available. Wake not admitted as active class signal. Keep raw findings and severity-based escalation. This can reduce formerly emitted verdicts and apparent corroboration; it is intentional. Contextual observations may warrant further investigation. Potential overlap with UnusedReturn and gas/availability support requiring richer predicates remains open. Do not equate no class support with no vulnerability.

One historical consensus test relied on generic low-level-call presence as CallToUnknown corroboration; changed its test input to the reviewed controlled-delegatecall detector while preserving its original below-threshold vote requirement. Added explicit controls rejecting generic names, unreviewed tools and wrong semantic associations. Cross-validator, reflection, legacy compute_verdict helper, evidence emitters and graph-inspector detector-based context share exact map. Broader structural hotspots remain contextual, not class proof. Existing fast-screen contract and all scientific labels unchanged.

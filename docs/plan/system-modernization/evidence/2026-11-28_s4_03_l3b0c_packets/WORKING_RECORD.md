# L3B0C — neutral packet preparation and prospective reservation preflight

Baseline f5a1999161ebd8e61e3d9955f1c223d4df3df705. Prepare one neutral source-only packet for every frozen case (not just primary-supported cases), with opaque randomized IDs and order, exact taxonomy, source identity and hash-bound manifest. Use existing L1B packet implementation; verify the published queue and private primary review digests before preparing packets. Keep sources, index, and review mapping local and ignored; never distribute DIVE sources externally without resolved rights. Test rejection of modified source, extra prior-review member, changed class description and mismatched task/manifest identity. No independent review is performed here.

Reservation follow-up: do not change the accepted V3 builder or artifacts. Design a separate prospective preflight that projects every member of the accepted reserved groups into proposed successor groups, rejects missing or ambiguous membership and optimizer overlap including group merges/renames. Exercise on synthetic fixtures and read-only accepted roles. This is a preflight, not a versioned successor or authority to allocate new roles.

## Results

21/21 neutral packets validated in an ignored private root; randomized IDs/order; all four integrity negative controls rejected. Private index hash published without mapping or source. No independent reviews or redistribution.

Added prospective reservation preflight: exact member projection from accepted groups across successor group renames, splits and merges; fail closed on unresolved reservations, absent reserved identity, duplicate membership, role mismatch and optimizer overlap. Actual hash-bound V3 population 22,540 contracts/22,394 groups; union 200+16+21 = 237 reserved groups/239 member contracts, 932 contracts with effective loss; existing population passes, simulated merge with optimizer group rejected. No V3 builder mutation, new partition or policy authority. A future versioned successor must require this preflight at its publication boundary, including governed identity crosswalk for transformed sources and complete manifest-bound inputs.

26 focused tests passed (12 new, 14 DIVE). Added explicit compile and test entries to Phase-8 repository CI; remote results pending. No training or admission.

Expanded local validation: 46 tests passed; pytest cache-write warning under /dev from -c /dev/null (not a test failure); handbook static 145/145, handbook unit tests 13/13, inventory and compilation passed, git diff --check passed.

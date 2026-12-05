# Offline restricted coverage aggregate — v1

External consumers can pin [coverage_aggregate_v1.schema.json](coverage_aggregate_v1.schema.json)
from this checkout. It describes the existing aggregate JSON, not a new format.
The [canonical implementation](../src/orchestration/coverage_comparison.py)
(`comparison_aggregate`, `_summary_values`) remains authoritative.
The schema is JSON Schema Draft 2020-12, contains only local fragment references,
and is tested against the canonical validator. Use the local schema file, not a
remote schema or a schema selected by received data. Do not fetch the draft URI;
a conforming offline validator can use its bundled draft definition.

## Contract boundary

Exactly four root properties are required: `schema_version` (string `"1"`),
`comparison_state`, `scope_limitation` (the exact fixed text in the schema),
and `counts`. Counts has exactly five required keys, with no extension fields.
Established counts are integers from 0 through 1024 inclusive; null means
not established, never zero. The state determines which counts may be null:

| State | changed / unchanged | old_only / new_only / withheld |
|---|---|---|
| COMPARABLE | Established integers | Established integers |
| NOT_COMPARABLE | null | Established integers |
| UNAVAILABLE | null | null |

COMPARABLE means at least one recorded-state pair was comparable, not that all
pairs were comparable or execution was authenticated. NOT_COMPARABLE means both
maps were available but no pair was comparable; presence and withheld counts
can still be established. UNAVAILABLE means one or both maps were unavailable.
Old only and new only describe absence from one selected snapshot, not an
execution result. None of these states establishes findings, authenticity,
assurance or permission to share; even aggregate counts can be sensitive.

### Structural acceptance is not canonical acceptance

The schema enforces shape, exact vocabulary, supported version, individual
bounds, and nullability. It deliberately does not express these additional
canonical invariants:

- The sum of all established counts is at most 1024.
- COMPARABLE requires changed + unchanged to be greater than zero.
- A count must decode to an exact Python integer (not a floating-point number
  such as `1.0` or `1e0`, even though some conforming JSON Schema validators
  treat mathematically integral numbers as integers). Booleans are not counts.

A JSON Schema operates on parsed values; it cannot enforce transport properties
such as duplicate object-member rejection or byte size. The canonical recipient
also enforces bounded regular-file input (4 KiB), UTF-8, JSON parsing, and its
presentation validation. Do not substitute the structural example for that
validator or attempt to infer missing report evidence. Unknown versions and
extra fields are refused, not silently ignored or coerced. Consumers should pin
v1 and explicitly review any future contract before accepting a new version.

## Independent example (fabricated input only)

Use the [existing developer starter](../scripts/README.md#offline-restricted-reporting-developer-starter)
to prepare a disposable workspace on Linux/WSL. With `scratch` already set from
the starter instructions, run from the checkout root:

```sh
mkdir "$scratch/external"
cp agents/schemas/coverage_aggregate_v1.schema.json agents/schemas/check_coverage_aggregate.py "$scratch/external/"
cp "$scratch/starter/aggregate.json" "$scratch/external/"
cd "$scratch/external"
python -I -B check_coverage_aggregate.py aggregate.json
```

Expected stdout:

```text
Structure accepted (v1 only); canonical semantic validation still required.
```

The example needs only a previously provisioned Python environment with
`jsonschema` (tested with 4.26.0, already in the existing AGENTS CPU lock).
It imports no Sentinel runtime, requires no original report pair, and uses an
empty reference registry to prevent remote retrieval. No install is performed
and no project dependency is added. Use a trusted local directory and intact
local schema. The example reads exactly one selected regular JSON file,
with a 4 KiB limit, rejects duplicate keys, and writes no files. It only prints
fixed messages, not input values or schema validation diagnostics. Exit 0 is
structural acceptance only; exit 2 is refusal or unavailable prerequisites.

To exercise the original canonical validator (from the intact checkout root),
use the existing dependency-free receipt command:

```sh
python -I -S -B agents/scripts/render_report.py --receive-aggregate "$scratch/starter/aggregate.json"
```

The canonical command and its output have not changed.

## Maintainer parity check

Run in the existing provisioned reporting/CPU test environment with
`jsonschema` present:

```sh
python -I -B agents/tests/test_coverage_aggregate_schema.py -v
```

The existing hosted CPU workflow runs this in its network-isolated step.
The test generates the already shipped fabricated starter aggregate and uses
canonical empty/missing-map aggregates to exercise all three states, checks
closed properties and vocabulary, bounds and nullability, documents intentional
structural-only acceptance cases, and invokes the example from a separate
disposable directory containing only the schema, consumer and aggregate.

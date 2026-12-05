"""Independent structural schema example; no Sentinel runtime or output files."""

import json
import os
import stat
import sys
from pathlib import Path

LIMIT = 4096
SCHEMA = Path(__file__).with_name("coverage_aggregate_v1.schema.json")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def reject_constant(_):
    raise ValueError("non-JSON constant")


def main():
    if len(sys.argv) != 2:
        print("Select exactly one local aggregate JSON file.", file=sys.stderr)
        return 2
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
        from referencing import Registry
        from referencing.exceptions import Unresolvable
    except ImportError:
        print("Example requires an already provisioned jsonschema installation.", file=sys.stderr)
        return 2

    # The schema is trusted, local and version-pinned. No remote references.
    # The explicitly selected input is a regular file in a trusted local folder.
    try:
        schema = json.loads(SCHEMA.read_bytes())
        Draft202012Validator.check_schema(schema)
        path = Path(sys.argv[1])
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("not a regular file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("not a regular file")
            raw = source.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("input too large")
        aggregate = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                               parse_constant=reject_constant)
        if not Draft202012Validator(schema, registry=Registry()).is_valid(aggregate):
            raise ValueError("structural mismatch")
    except (OSError, ValueError, RecursionError, SchemaError, Unresolvable):
        print("Aggregate refused: invalid or unsupported structure.", file=sys.stderr)
        return 2
    # No input data is printed, even on success.
    print("Structure accepted (v1 only); canonical semantic validation still required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

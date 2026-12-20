"""Optional EVM spot check of a batch created by explore_guesses.py --emit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from explore_guesses import replay, digest, read_bounds, validate


def verify(out, limit):
    import boa
    from boa.contracts.base_evm_contract import BoaError

    doc = json.loads((out / "manifest.json").read_text())
    rows = list(replay(out / "probes.csv"))
    bounds = read_bounds(out / "constants.vy")
    validate(rows, bounds)
    if (
        bounds != doc["bounds"]
        or digest(v for row in rows for v in row) != doc["probe_hash"]
    ):
        raise ValueError("Inputs or bounds changed")
    entries = [e for e in doc["methods"] if e["file"]][:limit]
    if not entries:
        raise ValueError("No sources to verify. Generate with --emit")
    for entry in entries:
        src = out / entry["file"]
        if (
            src.resolve().parent != out.resolve()
            or sha256(src.read_bytes()).hexdigest() != entry["source_hash"]
        ):
            raise ValueError(f"Unexpected source {src}")
        contract = boa.load(str(src))
        for i, ((a, g, x, y, k), expected) in enumerate(
            zip(rows, entry["outputs"], strict=True), 1
        ):
            try:
                actual = int(contract.newton_D(a, g, [x, y], k, False).D0)
            except BoaError:
                actual = None
            if actual != expected:
                raise AssertionError((entry["name"], i, expected, actual))
        print(f"{entry['name']} matched on {len(rows)} probes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Choose a positive limit")
    verify(args.out, args.limit)

"""Optional EVM spot check of a batch created by explore_guesses.py --emit."""

import argparse
from hashlib import sha256
import csv
from deployment import OversizedRuntime, deploy_checked
from pathlib import Path

from explore_guesses import replay, digest, read_bounds, validate


def verify(out, limit):
    import boa
    from boa.contracts.base_evm_contract import BoaError

    from search5 import prior_entries

    rows = list(replay(out / "probes.csv"))
    bounds = read_bounds(out / "constants.vy")
    validate(rows, bounds)
    suite = digest(v for row in rows for v in row)
    methods = prior_entries(out / "manifest.json", suite, bounds)
    matched = skipped = 0
    with (out / "verification.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "status", "runtime_bytes", "matched_probes"])
        for entry in methods:
            if not entry["file"]:
                continue
            src = out / entry["file"]
            if (
                src.resolve().parent != out.resolve()
                or sha256(src.read_bytes()).hexdigest() != entry["source_hash"]
            ):
                raise ValueError(f"Unexpected source {src}")
            deployer = boa.load_partial(str(src))
            try:
                contract = deploy_checked(deployer)
            except OversizedRuntime as exc:
                skipped += 1
                writer.writerow([entry["name"], "undeployable", exc.size, 0])
                print(f"{entry['name']} skipped: {exc}", flush=True)
                continue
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
            matched += 1
            writer.writerow(
                [
                    entry["name"],
                    "matched",
                    len(deployer.compiler_data.bytecode_runtime),
                    len(rows),
                ]
            )
            if matched >= limit:
                break
    if not matched and not skipped:
        raise ValueError("No sources to verify. Generate with --emit")
    print(f"{matched} verified, {skipped} undeployable", flush=True)
    return matched, skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Choose a positive limit")
    verify(args.out, args.limit)

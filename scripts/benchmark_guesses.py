"""Guess-only paired EVM benchmark; run from the original research repo with uv."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean
from benchmark_bounds import read_bounds, grid

from generate_manual_collection import render
from generate_newton_collection import generate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [
    "PADE_TWO_POINT_CORRECTED",
    "PADE_TWO_POINT_HALLEY",
    "MATCHED_CORRECTED",
    "FULL_CUBIC_CORRECTED",
    "ORIGINAL",
    "QUADRATIC",
]


def cases(replay=None, bounds=None, matched18=False):
    if replay:
        with replay.open(newline="") as f:
            for r in csv.DictReader(f):
                x, y = int(r["x"]), int(r["y"])
                yield (
                    int(r["A"]),
                    int(r["gamma"]),
                    [x, y],
                    int(r["K0_prev"]) if r.get("K0_prev") else None,
                )
    else:
        a_values, g_values = (
            ((126491, 40000000), (10**10, 22360679774998, 5 * 10**16))
            if matched18
            else grid(bounds)
        )
        for a, g, r in itertools.product(a_values, g_values, (1001, 10000, 99900)):
            yield a, g, [10**21, 10**21 * r // 1000], None


def paired_inputs(method, rows):
    for a, g, x, prev in rows:
        if method == "K0" and prev is None:
            # Zero exercises EVM DIV-by-zero. Other cases include the
            # normalized product at D_prev = S and a balanced previous pool.
            for k in (0, 4 * x[0] * x[1] * 10**18 // sum(x) ** 2, 10**18):
                yield a, g, x, k
        else:
            yield a, g, x, prev if prev is not None else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contracts", type=Path, default=ROOT / "contracts/main")
    p.add_argument(
        "--constants",
        type=Path,
        help="Path to constants.vy; defaults to the contract directory/constants.vy",
    )
    p.add_argument("--methods", nargs="+", default=DEFAULT)
    p.add_argument(
        "--all", action="store_true", help="All 47 guesses plus zero control"
    )
    p.add_argument(
        "--check-gas",
        action="store_true",
        help="Fail if any successful generated call costs more gas",
    )
    p.add_argument("--replay", type=Path)
    p.add_argument("--output", type=Path, default=Path("guess-microbenchmark.csv"))
    p.add_argument(
        "--matched18", action="store_true", help="Original grid without ANN=400"
    )
    args = p.parse_args()
    if args.replay and (
        args.matched18 or args.replay.resolve() == args.output.resolve()
    ):
        p.error("Use a separate output for replay and omit --matched18")
    constants = args.contracts / "constants.vy"
    if args.constants is not None and args.constants.resolve() != constants.resolve():
        p.error(
            "--constants must identify the constants.vy imported by the contracts (in --contracts)"
        )
    try:
        bounds = read_bounds(constants)
    except (OSError, ValueError, SyntaxError, ArithmeticError) as exc:
        p.error(f"Cannot read {constants}: {exc}")
    print(f"Parameter bounds from {constants}: {bounds}")
    inputs = list(cases(args.replay, bounds, args.matched18))
    invalid = [
        row
        for row in inputs
        if not (
            bounds["MIN_A"] <= row[0] <= bounds["MAX_A"]
            and bounds["MIN_GAMMA"] <= row[1] <= bounds["MAX_GAMMA"]
        )
    ]
    if invalid:
        p.error(
            f"{len(invalid)} input rows violate contract A/gamma bounds; first: {invalid[0]}"
        )
    if any(k is not None and not 0 <= k < 2**256 for _, _, _, k in inputs):
        p.error("K0_prev outside uint256 range")
    if not inputs:
        p.error("empty input set")
    print(f"Benchmark inputs: {len(inputs)}")
    import boa
    from boa.contracts.base_evm_contract import BoaError

    methods = json.loads((ROOT / "scripts/collection_methods.json").read_text())
    methods += ["K0", "BASELINE"]
    selected = methods if args.all else args.methods
    if set(selected) - set(methods):
        p.error("unknown method")
    template = (ROOT / "scripts/newton_manual_template.vy.in").read_text()
    manual = render(template)
    names = [
        line[2:]
        for line in template.split("# === METHODS_START ===")[1]
        .split("# === METHODS_END ===")[0]
        .strip()
        .splitlines()
    ]
    args.contracts.mkdir(parents=True, exist_ok=True)
    manifest = generate(ROOT / "scripts/newton_collection_base.vy", args.contracts)
    inventory = json.loads(manifest.read_text())
    generated = {
        e["method"]: e["file"] for e in inventory["methods"] + inventory["extras"]
    }
    if set(names) != set(generated) or len(generated) != len(names):
        p.error("Manual and generated inventories disagree")

    def measure(c, a, g, x, k):
        try:
            obj = c.newton_D(a, g, x, k, False)
        except BoaError as e:
            return None, None, str(e)
        return int(obj.D0), int(c._computation.get_gas_used()), ""

    slower = 0
    mismatch = 0
    unmeasured = 0
    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "A",
                "gamma",
                "x",
                "y",
                "old_guess",
                "new_guess",
                "old_gas",
                "new_gas",
                "delta",
                "old_error",
                "new_error",
                "K0_prev",
            ]
        )
        for m in selected:
            path = args.contracts / f"TwocryptoMath_micro_manual_{m}.vy"
            path.write_text(manual[names.index(m) + 1])
            old = boa.load(str(path))
            new = boa.load(str(args.contracts / generated[m]))
            pairs = []
            bad = 0
            both_failed = 0
            for a, g, x, k in paired_inputs(m, inputs):
                og, oc, oe = measure(old, a, g, x, k)
                ng, nc, ne = measure(new, a, g, x, k)
                bad += og != ng
                both_failed += og is None and ng is None
                delta = nc - oc if oc is not None and nc is not None else None
                if delta is not None:
                    pairs.append((oc, nc))
                w.writerow([m, a, g, *x, og, ng, oc, nc, delta, oe, ne, k])
            mismatch += bad
            if pairs:
                o, n = map(mean, zip(*pairs))
                print(
                    f"{m}: {len(pairs)} paired, {bad} mismatches, {both_failed} both failed; {o:.1f} -> {n:.1f} gas ({(n / o - 1) * 100:+.2f}%)"
                )
                deltas = [b - a for a, b in pairs]
                slower += sum(d > 0 for d in deltas)
                print(
                    f"  min/max gas change: {min(deltas):+d}/{max(deltas):+d}, slower rows: {sum(d > 0 for d in deltas)}"
                )
            else:
                unmeasured += 1
                print(
                    f"{m}: no paired successes, {bad} mismatches, {both_failed} both failed"
                )
            f.flush()
    if mismatch or unmeasured or (args.check_gas and slower):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Select mathematical paths before lowering. Fingerprint integrated D0 without compilation."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from benchmark_bounds import read_bounds
from generate_newton_collection import ROOT
from guess_search.space import paths, residual
from guess_search.integrated import render_integrated
from guess_search.fingerprint import block, evaluate, digest, U_MAX


def probes(bounds, seed, count):
    rng = Random(seed)
    lo, hi = bounds["MIN_A"], bounds["MAX_A"]
    g, h = bounds["MIN_GAMMA"], bounds["MAX_GAMMA"]
    fixed = [
        (lo, g, 10**21, 10**21, 0),
        (hi, h, 10**33, 10**29, 10**18),
        (lo, h, 10**9 - 1, 10**9, 1),
        (hi, g, 10**21, 10**22, 10**17),
        (lo, g, 10**20, 10**23, 10**16),
        (hi, h, 10**21, 10**21 + 1, 10**18),
    ]

    def spread(a, b):
        power = rng.randint(len(str(a)) - 1, len(str(b)) - 1)
        return rng.randint(max(a, 10**power), min(b, 10 ** (power + 1) - 1))

    for i in range(count):
        if i < len(fixed):
            yield fixed[i]
        else:
            x = spread(10**9, 10**33)
            y = spread((x + 9999) // 10000, x)
            if i % 2:
                x, y = y, x
            yield spread(lo, hi), spread(g, h), x, y, spread(10**14, 10**18)


def replay(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            yield tuple(int(row[k]) for k in ("A", "gamma", "x", "y")) + (
                int(row.get("K0_prev") or 0),
            )


def validate(rows, b):
    if not rows:
        raise ValueError("Empty probe set")
    for i, (a, g, x, y, k) in enumerate(rows):
        if not (
            b["MIN_A"] <= a <= b["MAX_A"]
            and b["MIN_GAMMA"] <= g <= b["MAX_GAMMA"]
            and 10**9 <= max(x, y) <= 10**33
            and min(x, y) * 10000 >= max(x, y)
            and 0 <= k <= U_MAX
        ):
            raise ValueError(f"Probe {i + 1} outside contract bounds")


def select(args):
    filters = ("equation", "seed", "auxiliary", "reconstruction", "refinement")
    pool = [
        s
        for s in paths()
        if all(
            not getattr(args, k) or getattr(s, k) in getattr(args, k) for k in filters
        )
        and (not args.residual or residual(s) in args.residual)
        and (not args.new_only or not s.legacy)
        and (not args.legacy_only or s.legacy)
    ]
    if args.method:
        missing = set(args.method) - {v for s in pool for v in (s.name, s.legacy)}
        if missing:
            raise ValueError(f"Unknown or filtered names: {sorted(missing)}")
        pool = [s for s in pool if s.name in args.method or s.legacy in args.method]
    if not pool:
        raise ValueError("No matching paths")
    if args.count:
        return len(pool), []
    if args.list_paths:
        return len(pool), pool
    # Stable order permits repeated slices with the same seed, without replacement.
    pool.sort(key=lambda s: sha256(f"{args.order}:{s.name}".encode()).digest())
    size = args.limit or (len(pool) if args.all or args.method else 12)
    batch = pool[args.offset : args.offset + size]
    if not batch:
        raise ValueError("Offset beyond matching paths")
    return len(pool), batch


def explore(batch, rows, base, emit=None, collapse=False, workers=1):
    suite = digest(v for row in rows for v in row)
    exact, seen = {}, {}
    if workers > 1:
        from workers import generated

        prepared = generated(batch, workers, rows, base, False)
    else:
        prepared = ((s, render_integrated(s, base), None) for s in batch)
    for s, src, values in prepared:
        code = sha256(src.encode()).hexdigest()
        # Always compare bytes within a hash bucket. A sampled collision can
        # still be two distinct functions, even if the vectors are identical.
        cached = exact.get(code)
        if cached and cached[0] != src:
            raise ValueError("Source hash collision")
        if cached:
            _, original, outputs = cached
        else:
            if values is None:
                nodes = block(src)
                outputs = tuple(evaluate(nodes, row) for row in rows)
            else:
                outputs = tuple(values)
            exact[code] = (src, s.name, outputs)
            original = None
        key = sha256(bytes.fromhex(suite) + bytes.fromhex(digest(outputs))).hexdigest()
        success = sum(v is not None for v in outputs)
        previous = None
        if success:
            group = seen.setdefault(key, {})
            previous = group.setdefault(outputs, s.name)
            if previous == s.name:
                previous = None
        filename = None
        if emit and original is None and not (collapse and previous):
            filename = s.name + ".vy"
            (emit / filename).write_text(src, encoding="utf-8")
        yield {
            **asdict(s),
            "residual": residual(s),
            "source_hash": code,
            "probe_hash": key,
            "identical_source_to": original,
            "same_outputs_as": previous,
            "successes": success,
            "reverts": len(outputs) - success,
            "file": filename,
            "outputs": outputs,
        }


def compare_prior(entries, files, suite, bounds):
    """Compare with earlier batches without re-evaluating or trusting hash equality alone."""
    prior = {}
    for path in files:
        doc = json.loads(path.read_text())
        if doc["schema"] != 1 or doc["probe_hash"] != suite or doc["bounds"] != bounds:
            raise ValueError(
                f"Incompatible {path}. Use the same constants and --replay probes.csv"
            )
        for item in doc["methods"]:
            vals = tuple(item["outputs"])
            if any(x is not None for x in vals):
                prior.setdefault((item["probe_hash"], vals), item["name"])
    for item in entries:
        item["prior_same_outputs_as"] = prior.get(
            (item["probe_hash"], tuple(item["outputs"]))
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "equation",
        "seed",
        "auxiliary",
        "reconstruction",
        "refinement",
        "residual",
        "method",
    ):
        p.add_argument("--" + key, nargs="+")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--new-only", action="store_true")
    kind.add_argument("--legacy-only", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true")
    mode.add_argument(
        "--list", dest="list_paths", action="store_true", help="List path names only"
    )
    mode.add_argument(
        "--count", action="store_true", help="Inventory only, no evaluation"
    )
    mode.add_argument(
        "--limit", type=int, help="Default 12 or all explicitly named methods"
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--original-order",
        action="store_true",
        help="Retain Opt6.2 shuffled traversal even for complete dynamic searches",
    )
    p.add_argument(
        "--no-graph-cache",
        action="store_true",
        help="Use independent Opt6.2 graph construction and original order",
    )
    p.add_argument("--order", type=int, default=0, help="Candidate shuffle seed")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--probes", type=int)
    data.add_argument("--replay", type=Path)
    p.add_argument("--probe-seed", type=int, default=42)
    p.add_argument("--contracts", type=Path, default=ROOT / "contracts/main")
    p.add_argument("--out", type=Path, default=Path("guess-search"))
    p.add_argument(
        "--against",
        nargs="+",
        type=Path,
        default=[],
        help="Compare with previous manifest.json files on identical probes",
    )
    p.add_argument(
        "--emit",
        action="store_true",
        help="Write integrated sources under --out with their constants",
    )
    p.add_argument(
        "--collapse-sampled",
        action="store_true",
        help="Emit one representative per nonempty matching output vector, potentially lossy",
    )
    p.add_argument(
        "--breakdown", action="store_true", help="Print metadata counts per equation"
    )
    catalogue = p.add_mutually_exclusive_group()
    catalogue.add_argument(
        "--opt4", action="store_true", help="Original 1,024-path generator"
    )
    catalogue.add_argument(
        "--catalogue-only", action="store_true", help="Only E1–E8 and A1–A13"
    )
    p.add_argument("--taylor-max", type=int, default=4, choices=range(5))
    p.add_argument("--pade-max", type=int, default=3, choices=range(4))
    p.add_argument("--aux-steps", type=int, default=2, choices=range(3))
    p.add_argument("--exact-steps", type=int, default=2, choices=range(3))
    p.add_argument(
        "--gas-filter",
        action="store_true",
        help="Calibrate and filter by estimated mean total gas",
    )
    p.add_argument(
        "--gas-budget", type=float, help="Default is the geometric seed reference"
    )
    scale = p.add_mutually_exclusive_group()
    scale.add_argument(
        "--gas-k", type=float, help="Multiplier on reference mean gas (default 1.05)"
    )
    scale.add_argument(
        "--gas-margin", type=float, help="Compatibility spelling for k minus 1"
    )
    p.add_argument(
        "--gas-weight",
        "--gas-w",
        "--gas-r",
        type=float,
        help="Best candidate weight from 0 to 1 (default 0.8)",
    )
    p.add_argument("--gas-checks", type=int, default=3)
    p.add_argument("--gas-seed", type=int, default=42)
    p.add_argument(
        "--gas-tolerance",
        type=float,
        default=0.05,
        help="Max relative error per validation mean",
    )
    p.add_argument(
        "--gas-audit",
        action="store_true",
        help="Record rejected paths as well as survivors",
    )
    p.add_argument(
        "-n",
        "--workers",
        type=int,
        default=1,
        help="Number of search processes (default 1)",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("-n must be a positive integer")
    import sys

    if sys.platform == "win32" and args.workers > 61:
        p.error("Windows process pools support up to 61 workers")
    import math

    if not args.gas_filter and any(
        v is not None for v in (args.gas_k, args.gas_margin, args.gas_weight)
    ):
        p.error("Add --gas-filter to enable gas screening")
    if args.gas_k is None:
        args.gas_k = 1.05 if args.gas_margin is None else 1 + args.gas_margin
    if args.gas_weight is None:
        args.gas_weight = 0.8
    if args.gas_filter and args.opt4:
        p.error("Use --gas-filter with the indexed CLI. It includes the Opt4 recipes.")
    if (
        args.gas_checks < 1
        or not (
            0 <= args.gas_tolerance < 1
            and 0 < args.gas_k < math.inf
            and 0 <= args.gas_weight <= 1
        )
        or (args.gas_budget is not None and not 0 < args.gas_budget < math.inf)
    ):
        p.error("Invalid gas settings")
    if (args.gas_budget is not None or args.gas_audit) and not args.gas_filter:
        p.error("Add --gas-filter to enable gas screening")
    if args.breakdown and (args.method or args.opt4):
        p.error("--breakdown uses the indexed catalogue without --method or --opt4")
    if args.breakdown and not (args.list_paths or args.limit or args.all):
        args.count = True
    if args.offset < 0 or any(
        n is not None and n <= 0 for n in (args.limit, args.probes)
    ):
        p.error("Offset must be nonnegative and counts positive")
    if args.collapse_sampled and not args.emit:
        p.error("--collapse-sampled requires --emit")
    try:
        import search5

        total, batch = select(args) if args.opt4 else search5.choose(args)
        if not args.count and not args.list_paths and args.offset >= total:
            p.error("No paths at this offset")
        if args.list_paths:
            for s in batch:
                print(s.name)
            return
        print(f"{total} matching paths")
        if args.count:
            return
        constants = args.contracts / "constants.vy"
        b = read_bounds(constants)
        rows = list(
            replay(args.replay)
            if args.replay
            else probes(b, args.probe_seed, args.probes or 32)
        )
        validate(rows, b)
        base = (ROOT / "scripts/newton_collection_base.vy").read_text()
        out = args.out
        if out.exists() and any(out.iterdir()):
            raise ValueError("Choose an empty --out directory")
        out.mkdir(parents=True, exist_ok=True)
        if not args.opt4:
            if args.gas_filter:
                from filter6 import start

                batch, rows = start(args, batch, rows, base, b)
            return search5.write(args, total, batch, rows, base, b, constants)
        entries = list(
            explore(
                batch,
                rows,
                base,
                out if args.emit else None,
                args.collapse_sampled,
                args.workers,
            )
        )
        suite = digest(v for row in rows for v in row)
        compare_prior(entries, args.against, suite, b)
        if args.emit:
            (out / "constants.vy").write_bytes(constants.read_bytes())
        with (out / "probes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["A", "gamma", "x", "y", "K0_prev"])
            w.writerows(rows)
        with (out / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[k for k in entries[0] if k != "outputs"],
                extrasaction="ignore",
            )
            w.writeheader()
            w.writerows(entries)
        report = {
            "schema": 1,
            "bounds": b,
            "matching": total,
            "options": vars(args),
            "probe_hash": suite,
            "methods": entries,
        }
        (out / "manifest.json").write_text(
            json.dumps(report, default=str, indent=2) + "\n"
        )
        print(
            f"{len(entries)} selected, {len(rows)} probes, "
            f"{sum(bool(e['identical_source_to']) for e in entries)} repeated sources, "
            f"{sum(bool(e['same_outputs_as']) for e in entries)} repeated nonempty vectors (including identical sources), "
            f"{sum(e['successes'] == 0 for e in entries)} all-revert paths"
        )
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()

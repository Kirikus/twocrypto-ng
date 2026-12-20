"""Reproducible graph benchmark. Run from the project root in the Opt6 or Opt7 environment."""

import argparse
from collections import Counter
import gc
import hashlib
import json
from random import Random
from statistics import median
from time import perf_counter
from explore_guesses import ROOT, replay
from guess_search.catalogue import Catalogue, EXACT, APPROX
from guess_search.formulas import compile_graph
from filter6 import screen


def sample(blocks):
    # Draw contiguous sibling sets from each equation. Use the same actual
    # candidates, probe suite and cutoff for the baseline and optimized runs.
    rng = Random(1701)
    for eq in EXACT + APPROX:
        cat = Catalogue(filters={"equation": [eq]}, include_old=False)
        for _ in range(blocks):
            start = rng.randrange(cat.total - 47)
            for i in range(start, start + 48):
                yield cat.at(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.blocks < 1 or args.repeat < 1:
        parser.error("Use positive counts")
    if not args.reference:
        from guess_search.prefix import PrefixCompiler
    specs = list(sample(args.blocks))
    costs = json.loads((ROOT / "results/opt6/report.json").read_text())["costs"]
    rows = list(replay(ROOT / "results/opt6.2/probes.csv"))
    limit = 17346.23

    def run(stage):
        compiler = compile_graph if args.reference else PrefixCompiler()
        gc.collect()
        results = []
        t = perf_counter()
        for s in specs:
            if stage == "graphs":
                graph = compiler(s)
                results.append((graph.nodes, graph.output))
            else:
                call = (s, rows, "", costs, limit)
                reason, n, gas, info = (
                    screen(*call) if args.reference else screen(*call, compiler)
                )
                results.append((reason, n, gas, info and info.get("_outputs")))
        dt = perf_counter() - t
        h = hashlib.sha256()
        for result in results:
            h.update(repr(result).encode())
        counts = Counter(r[0] for r in results) if stage == "screen" else None
        return dt, h.hexdigest(), counts

    print(
        json.dumps(
            dict(
                candidates=len(specs),
                probes=len(rows),
                gas_limit=limit,
                reference=args.reference,
            )
        )
    )
    for stage in ("graphs", "screen"):
        trials = [run(stage) for _ in range(args.repeat)]
        assert len({item[1] for item in trials}) == 1
        elapsed = median(t[0] for t in trials)
        print(
            json.dumps(
                dict(
                    stage=stage,
                    seconds=[t[0] for t in trials],
                    median=elapsed,
                    paths_per_second=len(specs) / elapsed,
                    digest=trials[0][1],
                    decisions=trials[0][2],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

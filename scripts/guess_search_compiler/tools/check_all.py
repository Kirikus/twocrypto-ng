"""Compile and execute every standalone candidate; compare EVM and integer IR."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from guess_search.native import specs, build
from guess_search.codegen import render

SAMPLES = [
    (400, 10**10, (10**18, 10**18), 10**18),
    (400, 10**10, (10**18, 10**18 - 1), 10**18),
    (400, 10**10, (10**18, 10**14), 10**18),
    (40000000, 5 * 10**16, (10**33, 10**29), 10**18),
    (400, 5 * 10**16, (10**33, 10**29), 10**18),
    (40000000, 10**10, (10**33, 10**29), 10**18),
    (40000, 10**14, (10**21, 9 * 10**20), 9 * 10**17),
    (4000000, 10**15, (10**25, 10**23), 5 * 10**17),
    (200000, 5 * 10**16, (10**9, 10**5), 10**18),
    (400, 10**10, (10**9, 10**9 - 1), 10**18),
    (40000, 10**14, (10**21, 10**21 - 1), 10**18),
    (40000, 10**16, (10**21, 10**20), 10**18),
]


def check(spec):
    import boa

    p = build(spec)
    result = {
        "name": spec.name,
        "legacy": spec.legacy,
        "compiled": False,
        "samples": len(SAMPLES),
        "ok": 0,
        "failures": [],
    }
    try:
        contract = boa.loads(render(p))
    except Exception as e:
        result["compile_error"] = str(e)
        return result
    result["compiled"] = True
    for i, sample in enumerate(SAMPLES):
        try:
            expected = p.evaluate(*sample)
        except Exception as e:
            expected = None
        try:
            actual = contract.guess(*sample)
        except Exception as e:
            # Do not compare reverts as numeric successes.
            result["failures"].append(
                {
                    "sample": i,
                    "kind": "revert",
                    "detail": str(e).splitlines()[-1][:200],
                    "ir_expected": expected,
                }
            )
            continue
        if actual != expected:
            result["failures"].append(
                {
                    "sample": i,
                    "kind": "mismatch",
                    "actual": actual,
                    "expected": expected,
                }
            )
        else:
            result["ok"] += 1
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="validation.json")
    a = p.parse_args()
    ss = list(specs())
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(check, ss):
            results.append(r)
            if not r["compiled"] or any(x["kind"] == "mismatch" for x in r["failures"]):
                print(
                    r["name"],
                    str(r.get("compile_error", r["failures"]))[:500],
                    flush=True,
                )
            if len(results) % 50 == 0:
                print(len(results), "/", len(ss), flush=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print(
        "compiled",
        sum(r["compiled"] for r in results),
        "of",
        len(results),
        "calls OK",
        sum(r["ok"] for r in results),
        "of",
        sum(r["samples"] for r in results),
    )

    raise SystemExit(
        int(
            any(
                not r["compiled"]
                or any(
                    f["kind"] == "mismatch" or f.get("ir_expected") is not None
                    for f in r["failures"]
                )
                for r in results
            )
        )
    )

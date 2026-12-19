"""Compare generated guesses against actual legacy code in an isolated ABI.

Only this testing tool reads the .in and imports the user's splitter. Generated
contracts are created independently by the native compiler.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
from random import Random
import re
from guess_search.native import specs, build
from guess_search.codegen import render
from check_all import SAMPLES


def reference_sources(template, splitter):
    module_spec = importlib.util.spec_from_file_location("user_splitter", splitter)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    text = Path(template).read_text(encoding="utf-8")
    compiled = mod.render(text)
    registry = {
        name: int(i)
        for name, i in re.findall(
            r"Method_(\w+): public\(constant\(uint256\)\) = (\d+)", compiled[0]
        )
    }
    start = text.index("@internal\n@pure\ndef _snekmate_log_2")
    end = text.index("@internal\n@pure\ndef _newton_y")
    helper = text[start:end]
    sources = {}
    for name, i in registry.items():
        if name == "BASELINE":
            continue
        source = compiled[i]
        a = (
            source.index(
                "\n",
                source.index("    ret_obj: Result = Result(D=0, steps=0, D0=0, Ds=[])"),
            )
            + 1
        )
        b = source.index("    ret_obj.D0 = D", a)
        block = source[a:b].replace("c.A_MULTIPLIER", "10000").replace("N_COINS", "2")
        sources[name] = (
            i,
            "# pragma version 0.4.1\n"
            + helper
            + """
@external
@pure
def guess(ANN: uint256, gamma: uint256, x: uint256[2], K0_prev: uint256 = 0) -> uint256:
    S: uint256 = x[0] + x[1]
    D: uint256 = 0
"""
            + block
            + "    return D\n",
        )
    return sources


def samples():
    rng = Random(811)
    yield from SAMPLES
    # Stratified random input scales, imbalance and parameters.
    for i in range(28):
        big = 10 ** (9 + i % 25)
        small = max(big // 10 ** (i % 5), 1)
        if i % 5:
            small += rng.randrange(0, max(1, small // 2))
        yield (
            min(40000000, 400 * 10 ** (i % 6)),
            min(5 * 10**16, 10 ** (10 + i % 7) * rng.randrange(1, 10)),
            (big, small),
            rng.randrange(10**16, 10**18),
        )


def compare(task):
    import boa

    spec, (method_id, source) = task
    report = {
        "candidate": spec.name,
        "legacy": spec.legacy,
        "manual_file": f"TwocryptoMath_{method_id:03}.vy",
        "cases": [],
    }
    try:
        manual = boa.loads(source)
        auto = boa.loads(render(build(spec)))
    except Exception as e:
        report["compile_error"] = str(e)
        return report
    for i, params in enumerate(samples()):
        actual = expected = None
        err_a = err_m = None
        try:
            expected = manual.guess(*params)
        except Exception as exc:
            err_m = str(exc).splitlines()[-1][:200]
        try:
            actual = auto.guess(*params)
        except Exception as exc:
            err_a = str(exc).splitlines()[-1][:200]
        row = {"sample": i, "inputs": params, "manual": expected, "generated": actual}
        if err_m:
            row["manual_error"] = err_m
        if err_a:
            row["generated_error"] = err_a
        if err_m or err_a:
            row["status"] = (
                "both_revert"
                if err_m and err_a
                else ("manual_revert" if err_m else "generated_revert")
            )
        else:
            row["relative_error"] = abs(actual - expected) / max(1, expected)
            row["status"] = (
                "exact"
                if expected == actual
                else ("close" if row["relative_error"] <= 1e-12 else "different")
            )
        report["cases"].append(row)
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("template")
    a.add_argument("splitter")
    a.add_argument("--out", default="legacy_validation.json")
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    sources = reference_sources(args.template, args.splitter)
    tasks = [(s, sources[s.legacy]) for s in specs() if s.legacy in sources]
    missing = set(sources) - {s.legacy for s, _ in tasks}
    assert not missing, missing
    from collections import Counter

    with ProcessPoolExecutor(args.workers) as pool:
        reports = []
        for result in pool.map(compare, tasks):
            reports.append(result)
            print(
                result["legacy"],
                Counter(c["status"] for c in result["cases"]),
                result.get("compile_error", "")[:250],
                flush=True,
            )
    Path(args.out).write_text(json.dumps(reports, indent=2))

    raise SystemExit(
        int(
            any(
                r.get("compile_error")
                or any(c["status"] not in ("exact", "both_revert") for c in r["cases"])
                for r in reports
            )
        )
    )

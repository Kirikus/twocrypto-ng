"""Compare old and generated Newton-D CSV files, requiring identical input rows."""

import argparse
from collections import Counter
import csv
from itertools import zip_longest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = json.loads((ROOT / "scripts/collection_methods.json").read_text())
INPUT_COLS = ["A", "gamma", "x", "y", "yx", "perm"]
METRICS = ("gas", "guess", "result", "steps")
COUNTS = [
    "rows", "old_guess_ok", "new_guess_ok", "both_guess_ok", "equal_guess",
    "old_guess_only", "new_guess_only", "both_guess_failed",
    "old_solve_ok", "new_solve_ok", "both_solve_ok", "equal_result", "equal_steps",
    "old_solve_only", "new_solve_only", "both_solve_failed",
    "old_gas_sum_common", "new_gas_sum_common", "old_steps_sum_common",
    "new_steps_sum_common",
]


def get_int(value):
    return None if value in ("", "None") else int(value)


def compare(old_path, new_path):
    stats = {m: Counter() for m in METHODS}
    with Path(old_path).open(newline="", encoding="utf-8-sig") as old_f, \
         Path(new_path).open(newline="", encoding="utf-8-sig") as new_f:
        old = csv.DictReader(old_f)
        new = csv.DictReader(new_f)
        fields = INPUT_COLS + [f"{f}_{m}" for m in METHODS for f in METRICS]
        for reader in (old, new):
            if reader.fieldnames != fields:
                raise ValueError("CSV header differs from the supplied old collector")
        for n, (a, b) in enumerate(zip_longest(old, new), 2):
            if a is None or b is None:
                raise ValueError(f"CSV lengths differ at line {n}; use exact replay")
            if None in a or None in b or any(v is None for v in (*a.values(), *b.values())):
                raise ValueError(f"Malformed/incomplete CSV row at line {n}")
            if tuple(int(a[k]) for k in INPUT_COLS) != tuple(int(b[k]) for k in INPUT_COLS):
                raise ValueError(f"Input mismatch at line {n}; use exact replay")
            for m, c in stats.items():
                c["rows"] += 1
                ag, ad0, ad, ast = (get_int(a[f"{f}_{m}"]) for f in METRICS)
                bg, bd0, bd, bst = (get_int(b[f"{f}_{m}"]) for f in METRICS)
                for phase, oa, nb in (("guess", ad0, bd0), ("solve", ad, bd)):
                    c[f"old_{phase}_ok"] += oa is not None
                    c[f"new_{phase}_ok"] += nb is not None
                    c[f"both_{phase}_ok"] += oa is not None and nb is not None
                    c[f"old_{phase}_only"] += oa is not None and nb is None
                    c[f"new_{phase}_only"] += oa is None and nb is not None
                    c[f"both_{phase}_failed"] += oa is None and nb is None
                if ad0 is not None and bd0 is not None:
                    c["equal_guess"] += ad0 == bd0
                if ad is not None and bd is not None:
                    if None in (ag, ast, bg, bst):
                        raise ValueError(f"Incomplete successful result for {m} at line {n}")
                    c["equal_result"] += ad == bd
                    c["equal_steps"] += ast == bst
                    c["old_gas_sum_common"] += ag
                    c["new_gas_sum_common"] += bg
                    c["old_steps_sum_common"] += ast
                    c["new_steps_sum_common"] += bst
    return stats


def output(stats, path):
    extra = ["old_mean_gas_common", "new_mean_gas_common", "mean_gas_delta",
             "gas_delta_pct", "mean_steps_delta"]
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", *COUNTS, *extra])
        for method, c in stats.items():
            n = c["both_solve_ok"]
            ag, bg = c["old_gas_sum_common"], c["new_gas_sum_common"]
            extra_values = [
                ag/n if n else "", bg/n if n else "",
                (bg-ag)/n if n else "",
                100*(bg-ag)/ag if ag else "",
                (c["new_steps_sum_common"]-c["old_steps_sum_common"])/n if n else "",
            ]
            writer.writerow([method, *(c[k] for k in COUNTS), *extra_values])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--out", default="newton-comparison.csv")
    a = p.parse_args()
    stats = compare(a.old, a.new)
    output(stats, a.out)
    print(f"Compared {stats[METHODS[0]]['rows']} identical rows across {len(METHODS)} methods: {a.out}")


if __name__ == "__main__":
    main()

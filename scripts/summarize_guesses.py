"""Combine paired CSV runs, retaining reverts separately from gas statistics."""
import csv
import sys
from collections import defaultdict
from statistics import mean


def summarize(paths, output):
    groups = defaultdict(list)
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                groups[row["method"]].append(row)
    writer = csv.writer(output)
    writer.writerow(("method comparisons exact both_reverted mismatches cheaper tied slower "
                     "mean_manual_gas mean_generated_gas change_pct min_delta max_delta").split())
    for method, rows in groups.items():
        pairs = [(int(r["old_gas"]), int(r["new_gas"])) for r in rows
                 if r["old_guess"] and r["old_guess"] == r["new_guess"]]
        both = sum(not r["old_guess"] and not r["new_guess"] for r in rows)
        bad = len(rows) - both - len(pairs)
        deltas = [n - o for o, n in pairs]
        stats = [""] * 5
        if pairs:
            old, new = map(mean, zip(*pairs))
            stats = [round(old, 2), round(new, 2), round(100 * (new / old - 1), 3),
                     min(deltas), max(deltas)]
        writer.writerow([method, len(rows), len(pairs), both, bad,
                         sum(d < 0 for d in deltas), deltas.count(0),
                         sum(d > 0 for d in deltas), *stats])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass one or more benchmark CSV files")
    summarize(sys.argv[1:], sys.stdout)

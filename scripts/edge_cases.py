"""Additional deterministic contract-boundary inputs for --replay."""
import csv
import sys
from itertools import product
from pathlib import Path

from benchmark_bounds import read_bounds


def edges(bounds):
    for a, g, high in product(
        (bounds["MIN_A"], bounds["MAX_A"]),
        (bounds["MIN_GAMMA"], bounds["MAX_GAMMA"]),
        (10**9, 10**33),
    ):
        for low in (high, high - 1, high // 10000, high // 10000 + 1):
            for x, y in ((high, low), (low, high)) if low != high else ((high, low),):
                yield a, g, x, y, ""


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(["A", "gamma", "x", "y", "K0_prev"])
    writer.writerows(edges(read_bounds(Path(sys.argv[1]))))

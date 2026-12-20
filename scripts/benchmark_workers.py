"""Small parallel screening comparison using saved test costs, excluding calibration."""

from itertools import chain
from explore_guesses import ROOT, replay, read_bounds
from search5 import Catalogue
from pathlib import Path
from types import SimpleNamespace
import json, time, tempfile
from itertools import islice


def main():
    import filter6

    c = json.loads((ROOT / "results/opt6/report.json").read_text())["costs"]
    filter6.calibrate = lambda *args: c
    rows = list(replay(ROOT / "results/opt6.2/probes.csv"))
    cat = Catalogue(
        filters={"equation": ["A5"], "seed": ["pade_2_2"]}, include_old=False
    )
    base = (ROOT / "scripts/newton_collection_base.vy").read_text()
    result = None
    for workers in [1, 4]:
        with tempfile.TemporaryDirectory() as d:
            opts = SimpleNamespace(
                out=Path(d),
                workers=workers,
                gas_seed=42,
                gas_checks=3,
                gas_tolerance=0.05,
                replay=True,
                gas_budget=None,
                gas_k=1.05,
                gas_weight=0.8,
                gas_audit=False,
            )
            t = time.perf_counter()
            seed = Catalogue(include_old=False)
            batch = chain(
                (
                    seed.named(name)
                    for name in [
                        "E1__low__none__identity__none__none",
                        "E1__high__none__identity__none__none",
                        "A7__cardano__none__inverse__none__none",
                    ]
                ),
                islice(cat.grouped(), 59997),
            )
            stream, _ = filter6.start(opts, batch, rows, base, {})
            survivors = list(stream)
            report = json.loads((Path(d) / "filter.json").read_text())
            elapsed = time.perf_counter() - t
            comparison = (survivors, report["decisions"], report["limit"])
            if result is not None:
                assert comparison == result
            result = comparison
            print(
                "BENCH",
                workers,
                elapsed,
                report["evaluated"] / elapsed,
                report["decisions"],
                flush=True,
            )


if __name__ == "__main__":
    main()

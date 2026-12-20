"""Regression checks for ordered multiprocessing with Windows-style spawn."""

import json
from types import SimpleNamespace
import pytest

from explore_guesses import ROOT, read_bounds, replay
from search5 import Catalogue, write
from workers import reconcile


def test_recheck_partial():
    result = ("keep", 4, 900, {}, [300, 400, 600, 800])
    assert reconcile(result, 250) == ("static", 0, 300, None)
    assert reconcile(result, 400) == ("partial", 2, 600, None)
    assert reconcile(result, 800)[0] == "over_budget"
    assert reconcile(result, 900)[0] == "keep"
    assert reconcile(("newton_failed", 3, None, None, [None, 150, 300]), 200) == (
        "partial",
        2,
        300,
        None,
    )


@pytest.mark.parametrize("weight", [0, 0.8])
def test_parallel_matches_serial(tmp_path, monkeypatch, weight):
    pytest.importorskip("boa")
    import filter6
    from itertools import islice

    c = json.loads((ROOT / "results/opt6/report.json").read_text())["costs"]
    calls = []

    def calibrate(*args):
        calls.append(1)
        return c

    monkeypatch.setattr(filter6, "calibrate", calibrate)
    const = ROOT / "benchmark_fixture/constants.vy"
    base = (ROOT / "scripts/newton_collection_base.vy").read_text()
    rows = list(replay(ROOT / "results/opt6.2/probes.csv"))
    cat = Catalogue(filters=dict(equation=["E1"], seed=["low"]), include_old=False)
    specs = list(islice(cat.grouped(), 620))
    specs.append(Catalogue().named("normalized_lower_none_identity_none"))
    results = []
    for workers in (1, 2):
        out = tmp_path / str(workers)
        out.mkdir()
        args = SimpleNamespace(
            workers=workers,
            gas_filter=True,
            gas_k=1.05,
            gas_weight=weight,
            gas_budget=None,
            gas_audit=True,
            gas_seed=42,
            gas_checks=3,
            gas_tolerance=0.05,
            replay=True,
            emit=True,
            collapse_sampled=True,
            against=[],
            out=out,
        )
        batch, probes = filter6.start(args, specs, rows, base, read_bounds(const))
        write(args, len(specs), batch, probes, base, read_bounds(const), const)
        report = json.loads((out / "filter.json").read_text())
        assert report["graph_cache"]["graphs_built"] == 620
        results.append(
            (
                [
                    report[k]
                    for k in (
                        "limit",
                        "best_gas",
                        "best_name",
                        "decisions",
                        "evaluated",
                    )
                ],
                json.loads((out / "manifest.json").read_text())["methods"],
                {
                    p.name: p.read_bytes()
                    for p in out.iterdir()
                    if p.suffix in (".vy", ".csv")
                },
            )
        )
    assert calls == [1, 1]
    assert results[0] == results[1]

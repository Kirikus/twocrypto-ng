"""Small regressions using the saved calibration as test data only."""

from pathlib import Path
import json
import pytest
from explore_guesses import replay, ROOT
from search5 import Catalogue, compile_graph, emit
from solver6 import solve

pytest.importorskip("boa")
from filter6 import screen
from calibrate6 import fit, newton

SAMPLE = ROOT / "results/opt6"
REPORT = json.loads((SAMPLE / "report.json").read_text())
C = REPORT["costs"]
ROWS = list(replay(SAMPLE / "probes.csv"))
BASE = (ROOT / "scripts/newton_collection_base.vy").read_text()
CAT = Catalogue()
LOW = CAT.named("E1__low__none__identity__none__none")


def test_forced_fit():
    intercept, slope = fit(REPORT["forced_points"])
    assert intercept == REPORT["forced_intercept"]
    assert slope - C["gate"] == C["iteration"]
    src = newton(REPORT["bounds"])
    assert "return D" in src and "ret_obj" not in src and "range(255)" in src


def test_cost_modes():
    assert screen(LOW, ROWS, BASE, C, 1)[:2] == ("static", 0)
    assert screen(LOW, ROWS, BASE, C, 5000)[0] == "partial"
    reason, n, score, metrics = screen(LOW, ROWS, BASE, C, 1e9)
    assert reason == "keep" and n == len(ROWS)
    assert score == pytest.approx(
        C["constant"]
        + metrics["guess_gas"]
        + C["iteration"] * metrics["avg_iterations"]
    )
    assert screen(LOW, ROWS, BASE, C, score - 0.01)[0] == "over_budget"
    assert screen(LOW, ROWS, BASE, C, score)[0] == "keep"


def test_failure_is_not_averaged_away():
    bad = tuple(json.loads((SAMPLE / "filter.json").read_text())["excluded"][0]["row"])
    assert screen(LOW, [ROWS[0], bad], BASE, C, 1e9)[0] == "newton_failed"
    assert solve(ROWS[0], 0) is None


def test_large_direct_program():
    graph = compile_graph(
        CAT.named("E6__pade_3_3__none__identity__chebyshev+newton__E1+E8")
    )
    assert len(graph.nodes) > 150
    src = emit(graph, BASE)
    assert "mg_prog" not in src and "mg_inst" not in src and "mg_v150:" in src


def test_runtime_boundary():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from deployment import OversizedRuntime, deploy_checked

    d = SimpleNamespace(
        compiler_data=SimpleNamespace(bytecode_runtime=bytes(24576)), deploy=Mock()
    )
    deploy_checked(d)
    d.compiler_data.bytecode_runtime = bytes(24577)
    with pytest.raises(OversizedRuntime):
        deploy_checked(d)
    d.deploy.assert_called_once()


def test_verify_skips_oversize_and_continues(tmp_path):
    import csv
    from hashlib import sha256
    from shutil import copyfile
    from explore_guesses import digest, read_bounds
    from verify_search import verify

    copyfile(ROOT / "benchmark_fixture/constants.vy", tmp_path / "constants.vy")
    copyfile(SAMPLE / "probes.csv", tmp_path / "probes.csv")
    # Large literal in runtime code forces a real oversize compilation.
    big = (
        '@external\n@pure\ndef payload() -> Bytes[25000]:\n    return b"'
        + "x" * 25000
        + '"\n'
    )
    graph = compile_graph(LOW)
    methods = []
    for name, source in [("large", big), ("low", emit(graph, BASE))]:
        path = tmp_path / (name + ".vy")
        path.write_bytes(source.encode())
        methods.append(
            dict(
                name=name,
                file=path.name,
                source_hash=sha256(path.read_bytes()).hexdigest(),
                outputs=[graph.evaluate(r) for r in ROWS],
            )
        )
    doc = dict(
        schema=1,
        bounds=read_bounds(tmp_path / "constants.vy"),
        probe_hash=digest(v for row in ROWS for v in row),
        methods=methods,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(doc))
    assert verify(tmp_path, 1) == (1, 1)
    with (tmp_path / "verification.csv").open() as f:
        rejected, accepted = csv.DictReader(f)
    assert (
        rejected["status"] == "undeployable" and int(rejected["runtime_bytes"]) > 24576
    )
    assert accepted["status"] == "matched"


def test_rejected_names_not_saved(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import filter6
    from search5 import write
    from explore_guesses import read_bounds

    rejected = CAT.named(
        "A7__pade_2_3__secant_high__rational__halley+secant_prev__E1+E3"
    )
    opts = SimpleNamespace(
        out=tmp_path,
        gas_filter=True,
        gas_audit=False,
        method=[LOW.name, rejected.name],
        gas_budget=28000,
        gas_k=1,
        gas_weight=0.8,
        gas_checks=3,
        gas_seed=42,
        gas_tolerance=0.05,
        replay=True,
        emit=True,
        collapse_sampled=False,
        against=[],
    )
    const = ROOT / "benchmark_fixture/constants.vy"
    bounds = read_bounds(const)
    monkeypatch.setattr(filter6, "calibrate", lambda *args: C)
    batch, rows = filter6.start(opts, [LOW, rejected], ROWS, BASE, bounds)
    write(opts, 2, batch, rows, BASE, bounds, const)
    assert json.loads((tmp_path / "filter.json").read_text())["decisions"] == {
        "static": 1,
        "keep": 1,
    }
    assert (tmp_path / (LOW.name + ".vy")).exists()
    for path in tmp_path.iterdir():
        assert rejected.name not in path.name
        if path.is_file():
            assert rejected.name not in path.read_text()


@pytest.mark.parametrize(
    "weight,expected,limit",
    [(0, [99, 90, 80, 80], 105), (0.8, [80, 80], 85), (1, [80, 80], 80)],
)
def test_weighted_pruning(tmp_path, monkeypatch, weight, expected, limit):
    import csv
    import filter6
    from types import SimpleNamespace

    opts = SimpleNamespace(
        out=tmp_path,
        gas_k=1.05,
        gas_weight=weight,
        gas_budget=100,
        gas_audit=True,
        gas_seed=42,
        gas_checks=3,
        gas_tolerance=0.05,
        replay=True,
    )
    specs = [CAT.at(i) for i in range(5)]
    costs = dict(zip([s.name for s in specs], [99, 90, 80, 80, 101]))
    monkeypatch.setattr(filter6, "calibrate", lambda *args: C)
    for batch in [specs, list(reversed(specs))]:
        thresholds = []

        def fake_screen(spec, rows, base, c, current, compiler):
            thresholds.append(current)
            score = costs[spec.name]
            if score > current or score == 101:
                return "partial", 1, None, None
            return (
                "keep",
                len(rows),
                score,
                dict(total_gas=score, guess_gas=score - 10, avg_iterations=1),
            )

        monkeypatch.setattr(filter6, "screen", fake_screen)
        stream, _ = filter6.start(opts, batch, ROWS, BASE, {})
        found = [m["total_gas"] for _, m in stream]
        assert sorted(found) == sorted(expected)
        assert thresholds == sorted(thresholds, reverse=True)
        assert thresholds[0] == 105
        if batch == specs:
            assert thresholds[1:4] == pytest.approx(
                [(1 - weight) * 105 + weight * x for x in (99, 90, 80)]
            )
        report = json.loads((tmp_path / "filter.json").read_text())
        assert report["best_gas"] == 80 and report["limit"] == pytest.approx(limit)
        assert report["evaluated"] == 5 and report["decisions"]["keep"] == len(expected)
        with (tmp_path / "decisions.csv").open() as f:
            audit = list(csv.DictReader(f))
        assert len(audit) == len(set(row["name"] for row in audit)) == 5


def test_earlier_winner_removed_before_export(tmp_path, monkeypatch):
    import filter6
    from types import SimpleNamespace
    from search5 import write
    from explore_guesses import read_bounds

    opts = SimpleNamespace(
        out=tmp_path,
        gas_filter=True,
        gas_k=1.05,
        gas_weight=0.8,
        gas_budget=27000,
        gas_audit=False,
        gas_seed=42,
        gas_checks=3,
        gas_tolerance=0.05,
        replay=True,
        emit=True,
        collapse_sampled=True,
        against=[],
    )
    high = CAT.named("E1__high__none__identity__none__none")
    const = ROOT / "benchmark_fixture/constants.vy"
    bounds = read_bounds(const)
    monkeypatch.setattr(filter6, "calibrate", lambda *args: C)
    stream, rows = filter6.start(opts, [LOW, high], ROWS, BASE, bounds)
    write(opts, 2, stream, rows, BASE, bounds, const)
    assert json.loads((tmp_path / "filter.json").read_text())["decisions"] == dict(
        keep=1, superseded=1
    )
    assert (tmp_path / (high.name + ".vy")).exists()
    assert not (tmp_path / (LOW.name + ".vy")).exists()
    for name in ("manifest.json", "summary.csv", "decisions.csv"):
        assert LOW.name not in (tmp_path / name).read_text()

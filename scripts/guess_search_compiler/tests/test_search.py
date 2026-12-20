import sys
from pathlib import Path
import ast
import csv
from collections import Counter
import pytest

from guess_search.fingerprint import digest, evaluate, block, U_MAX
from guess_search.space import paths, residual
from guess_search.integrated import render_integrated
from guess_search.native import LEGACY_IDS

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from explore_guesses import explore, validate, probes, read_bounds

BASE = (ROOT / "scripts/newton_collection_base.vy").read_text()
BOUNDS = read_bounds(ROOT / "benchmark_fixture/constants.vy")
POOL = {s.name: s for s in paths()}


def test_inventory_only():
    assert len(POOL) == sum(1 for _ in paths()) == 1024
    assert {s.legacy for s in POOL.values() if s.legacy} == set(LEGACY_IDS) - {
        "BASELINE"
    }
    assert Counter(s.equation for s in POOL.values()) == dict(
        full_cubic=630, reduced_cubic=360, normalized=6, cleared=6, legacy=22
    )
    assert all(residual(s) == "none" for s in POOL.values() if s.refinement == "none")


def test_probes_and_hash():
    rows = list(probes(BOUNDS, 3, 24))
    validate(rows, BOUNDS)
    assert rows == list(probes(BOUNDS, 3, 24))
    assert digest([None, 0]) != digest([0, None]) != digest([0, 0])
    with pytest.raises(ValueError):
        validate([(4000, 10**10, 10**33, 1, 0)], BOUNDS)


def test_duplicate_paths(tmp_path):
    rows = list(probes(BOUNDS, 42, 12))
    group = [POOL[f"{eq}_upper_none_identity_none"] for eq in ("normalized", "cleared")]
    a, b = explore(group, rows, BASE, tmp_path)
    assert a["outputs"] == tuple(x + y for _, _, x, y, _ in rows)
    assert a["probe_hash"] == b["probe_hash"]
    assert b["identical_source_to"] == b["same_outputs_as"] == a["name"]
    assert len(list(tmp_path.glob("*.vy"))) == 1


def test_sampled_equality_is_not_source_identity(tmp_path):
    batch = [
        POOL[f"normalized_{seed}_none_identity_none"] for seed in ("lower", "upper")
    ]
    a, b = explore(batch, list(probes(BOUNDS, 1, 1)), BASE, tmp_path)
    assert b["same_outputs_as"] and not b["identical_source_to"]
    assert b["file"] and a["file"]


def test_intermediate_overflow_and_signed_division():
    row = (4000, 10**10, 10**21, 10**20, 0)
    assert evaluate(ast.parse(f"D = (ANN * {U_MAX}) // ANN").body, row) is None
    assert (
        evaluate(
            ast.parse("q: int256 = -7 // 3\nD = convert(q + 3, uint256)").body, row
        )
        == 1
    )
    assert evaluate(ast.parse("D = 1 // K0_prev").body, row) is None


def test_recorded_evm():
    records = {}
    for name in ("grid", "edges"):
        with (ROOT / "results" / f"{name}-raw.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                records.setdefault(row["method"], []).append(row)
    checked = 0
    for s in POOL.values():
        if not s.legacy:
            continue
        nodes = block(render_integrated(s, BASE))
        for row in records[s.legacy]:
            args = tuple(int(row[k]) for k in ("A", "gamma", "x", "y", "K0_prev"))
            expected = int(row["new_guess"]) if row["new_guess"] else None
            assert evaluate(nodes, args) == expected, (s.name, args)
            checked += 1
    assert checked == 4508


def test_previous_batch_and_mismatched_probes(tmp_path):
    from explore_guesses import compare_prior
    import json

    rows = list(probes(BOUNDS, 42, 12))
    suite = digest(v for row in rows for v in row)
    a, b = [
        next(explore([POOL[f"{eq}_upper_none_identity_none"]], rows, BASE))
        for eq in ("normalized", "cleared")
    ]
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(dict(schema=1, probe_hash=suite, bounds=BOUNDS, methods=[a]))
    )
    compare_prior([b], [path], suite, BOUNDS)
    assert b["prior_same_outputs_as"] == a["name"]
    with pytest.raises(ValueError):
        compare_prior([b], [path], "other", BOUNDS)

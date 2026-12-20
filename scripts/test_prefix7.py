"""Bounded regression checks for graph and traversal equivalence."""

from collections import Counter
from types import SimpleNamespace
from explore_guesses import ROOT, replay
from search5 import choose
from guess_search.catalogue import Catalogue, EXACT, APPROX
from guess_search.formulas import compile_graph
from guess_search.prefix import PrefixCompiler


def test_complete_small_product():
    cat = Catalogue(taylor=0, pade=0, auxdepth=0, depth=1)
    assert Counter(cat.grouped()) == Counter(cat.at(i) for i in range(cat.total))
    assert Catalogue().total == 164678766


def test_slices_keep_their_old_indices():
    opts = SimpleNamespace(
        equation=["E1"],
        seed=None,
        auxiliary=None,
        reconstruction=None,
        refinement=None,
        residual=None,
        legacy_only=False,
        new_only=False,
        taylor_max=1,
        pade_max=0,
        aux_steps=0,
        exact_steps=1,
        catalogue_only=True,
        method=None,
        list_paths=False,
        all=True,
        offset=0,
        order=0,
        gas_filter=True,
        gas_weight=0.8,
        original_order=False,
        no_graph_cache=False,
        limit=None,
    )
    cat = Catalogue(1, 0, 0, 1, {"equation": ["E1"]}, False)
    assert list(choose(opts)[1]) == list(cat.grouped())
    for key, value in [
        ("order", 33),
        ("offset", 3),
        ("no_graph_cache", True),
        ("original_order", True),
        ("gas_weight", 0),
        ("all", False),
    ]:
        custom = SimpleNamespace(**{**vars(opts), key: value})
        assert list(choose(custom)[1]) == list(
            cat.batch(custom.offset, cat.total if custom.all else 12, custom.order)
        )


def test_all_final_chains_and_eviction():
    compiler = PrefixCompiler()
    cat = Catalogue(filters=dict(equation=["E1"], seed=["history"]), include_old=False)
    assert cat.total == 1961
    for s in cat.grouped():
        a, b = compile_graph(s), compiler(s)
        assert (a.nodes, a.output) == (b.nodes, b.output), s
    stats = compiler.stats()
    assert stats["stages"]["first_exact"]["misses"] == 40
    assert stats["stages"]["residual"]["hits"] > 0
    assert all(d["currsize"] <= d["maxsize"] for d in stats["stages"].values())


def test_mixed_probes_and_costs():
    import json
    from filter6 import screen

    rows = list(replay(ROOT / "results/opt6.2/probes.csv"))
    c = json.loads((ROOT / "results/opt6/report.json").read_text())["costs"]
    compiler = PrefixCompiler()
    for eq in EXACT + APPROX:
        cat = Catalogue(filters={"equation": [eq]}, include_old=False)
        for spec in cat.batch(0, 12, 173):
            a, b = compile_graph(spec), compiler(spec)
            assert (a.nodes, a.output) == (b.nodes, b.output), spec
            for row in rows[:3]:
                assert a.evaluate(row) == b.evaluate(row)
            for budget in (17346.23, 1e8):
                old = screen(spec, rows, "", c, budget)
                new = screen(spec, rows, "", c, budget, compiler)
                assert old[:3] == new[:3], spec
                if old[3]:
                    assert {k: v for k, v in old[3].items() if k != "_graph"} == {
                        k: v for k, v in new[3].items() if k != "_graph"
                    }
            b.nodes.clear()
            assert compiler(spec).nodes == a.nodes

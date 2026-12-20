"""Focused Opt5 regressions. No exhaustive generation or compilation."""

from pathlib import Path
from math import isqrt
from decimal import Decimal, localcontext
import pytest
from guess_search.catalogue import EXACT, APPROX, Catalogue, INVERSE_PADE
from guess_search.formulas import compile_graph
from guess_search.emit5 import emit
from guess_search.arithmetic import calc, Q

ROOT = Path(__file__).resolve().parents[3]
CAT = Catalogue()
CASES = [
    "E6__pade_3_3__none__identity__chebyshev+newton__E1+E8",
    "A13__cardano__newton+halley__corrected__newton__E7",
    "A10__taylor_4__secant_low+fixed__damped__none__none",
    "A7__two_point__halley+secant_prev__pade_3_3__newton+secant_prev__E5+E2",
]


def test_count_by_metadata():
    assert {eq for eq, _, _ in CAT.groups} == set(EXACT + APPROX) | {"opt4"}
    assert CAT.total == 164678766
    assert CAT.total - Catalogue(include_old=False).total == 1024
    assert Catalogue(filters={"legacy": [True]}).total == 47
    assert len(INVERSE_PADE) == 7
    assert Catalogue(filters={"equation": ["E2"], "seed": ["cardano"]}).total == 0
    assert Catalogue(filters={"equation": ["A4"], "seed": ["pade_1_1"]}).total == 0
    assert (
        Catalogue(filters={"equation": ["A7"], "seed": ["pade_3_3"]}, pade=2).total == 0
    )


def test_sampling():
    sample = list(CAT.batch(0, 5, 71))
    assert sample[2:] == list(CAT.batch(2, 3, 71))
    for s in sample + [CAT.at(0), CAT.at(CAT.total - 1)]:
        assert CAT.named(s.name) == s
    assert len(set(sample)) == 5
    with pytest.raises(ValueError):
        CAT.named("A4__low__newton__linear__none__none")


def test_three_real_roots():
    # y^3 -3y -1=0
    root = calc("card", -Q, Q // 2)
    assert 18 * Q // 10 < root < 2 * Q
    assert abs(root**3 - 3 * root * Q**2 - Q**3) < 100 * Q**2


def test_a13_against_independent_bisection():
    graph = compile_graph(CAT.named("A13__cardano__none__identity__none__none"))
    x, y = 10**21, 11 * 10**20
    D = graph.evaluate((400000, 10**16, x, y, 10**18))
    with localcontext() as ctx:
        ctx.prec = 55
        L = 2 * isqrt(x * y)
        c = Decimal(x + y) / L
        p = 1 - 1 / c**2
        gamma = Decimal("0.01")
        k = 40 * gamma**2 * (c - 1)
        low, high = Decimal(0), p
        for _ in range(140):
            s = (low + high) / 2
            if s * (s + gamma) ** 2 < k * (1 - s) * (1 - s / p):
                low = s
            else:
                high = s
        assert abs(D / (Decimal(L) / (1 - low).sqrt()) - 1) < Decimal("1e-15")


@pytest.mark.parametrize("name", CASES)
def test_selected_evm(tmp_path, name):
    boa = pytest.importorskip("boa")
    from boa.contracts.base_evm_contract import BoaError

    base = (ROOT / "scripts/newton_collection_base.vy").read_text()
    (tmp_path / "constants.vy").write_bytes(
        (ROOT / "benchmark_fixture/constants.vy").read_bytes()
    )
    graph = compile_graph(CAT.named(name))
    source = emit(graph, base)
    assert base[base.index("    ret_obj.D0 = D") :] in source
    path = tmp_path / "candidate.vy"
    path.write_text(source)
    contract = boa.load(str(path))
    for row in [
        (400000, 10**16, 10**21, 11 * 10**20, 10**18),
        (4000, 10**10, 10**22, 10**20, 10**16),
        (40000000, 199 * 10**15, 10**21, 135 * 10**19, 10**18),
        (4000, 10**17, 10**20, 10**20, 0),
    ]:
        a, g, x, y, k = row
        try:
            result = int(contract.newton_D(a, g, [x, y], k, False).D0)
        except BoaError:
            result = None
        assert graph.evaluate(row) == result

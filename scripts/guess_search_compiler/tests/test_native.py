import json
from pathlib import Path
import pytest
import boa
from guess_search.native import specs, build, LEGACY_IDS
from guess_search.codegen import render
from guess_search.ir import cbrt


@pytest.fixture(scope="module")
def candidates():
    return {c.name: c for c in specs()}


def test_enumeration(candidates):
    assert len(candidates) == 349
    assert {c.legacy for c in candidates.values() if c.legacy} == set(LEGACY_IDS) - {
        "BASELINE"
    }
    for c in candidates.values():
        text = render(build(c))
        assert "def guess(ANN: uint256, gamma: uint256, x: uint256[2]" in text


@pytest.mark.parametrize("n", [0, 1, 2, 7, 8, 9, 10**54, 2**255 - 1])
def test_cbrt(n):
    root = cbrt(n)
    assert root**3 <= n < (root + 1) ** 3


@pytest.mark.parametrize(
    "legacy",
    [
        "ORIGINAL",
        "SUM",
        "C1",
        "DOMINANT",
        "NU",
        "MATCHED",
        "MATCHED_CORRECTED",
        "CARDANO",
        "FULL_CUBIC_EXACT",
        "RATIONAL_CUBIC",
        "RATIONAL_NEWTON",
        "TANGENT_REFINED",
        "PADE_TWO_POINT_HALLEY",
    ],
)
def test_native_evm(candidates, legacy):
    c = next(c for c in candidates.values() if c.legacy == legacy)
    p = build(c)
    v = boa.loads(render(p))
    for args in [
        (400, 10**10, [10**18, 10**18], 10**18),
        (40000000, 5 * 10**16, [10**33, 10**29], 9 * 10**17),
    ]:
        assert v.guess(*args) == p.evaluate(*args)


def test_integrated(candidates):
    base = """# pragma version 0.4.1
struct Result:
    D: uint256
    steps: uint256
    D0: uint256
    Ds: DynArray[uint256, 50]

@external
@pure
def newton_D(ANN: uint256, gamma: uint256, x: uint256[2], K0_prev: uint256 = 0, calculate: bool = True) -> Result:
    S: uint256 = x[0] + x[1]
    D: uint256 = 0
    ret_obj: Result = Result(D=0, steps=0, D0=0, Ds=[])
    D = 123
    ret_obj.D0 = D
    return ret_obj
"""
    p = build(candidates["full_cubic_matched_none_linear_none"])
    source = render(p, "integrated", base)
    assert source[source.index("    ret_obj.D0 = D") :].startswith(
        base[base.index("    ret_obj.D0 = D") :]
    )
    a = boa.loads(render(p))
    b = boa.loads(source)
    args = (40000, 10**15, [10**21, 10**19], 0)
    assert a.guess(*args) == b.newton_D(*args, False).D0


# The stored oracle was obtained by executing the supplied manual contracts,
# independently of the native IR. This is a real regression test for all 47.
ORACLE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "validation" / "manual_comparison.json"
    ).read_text()
)


@pytest.mark.parametrize("reference", ORACLE, ids=[r["legacy"] for r in ORACLE])
def test_manual_oracle(candidates, reference):
    v = boa.loads(render(build(candidates[reference["candidate"]])))
    for row in reference["cases"]:
        if row["status"] == "both_revert":
            with boa.reverts():
                v.guess(*row["inputs"])
        else:
            assert row["status"] == "exact"
            assert v.guess(*row["inputs"]) == row["manual"]


def test_previous_state_evm_arithmetic(candidates):
    from math import isqrt
    spec = next(c for c in candidates.values() if c.legacy == "K0")
    program = build(spec)
    contract = boa.loads(render(program))
    for x, y in [(10**21, 10**20), (10**33, 10**33), (10**33, 10**29)]:
        for prev in (0, 1, 10**10, 10**18, 2**256 - 1):
            args = (4000, 10**10, [x, y], prev)
            quotient = 4 * x * y // prev if prev else 0
            expected = isqrt((quotient * 10**18) % 2**256)
            assert program.evaluate(*args) == expected
            assert contract.guess(*args) == expected

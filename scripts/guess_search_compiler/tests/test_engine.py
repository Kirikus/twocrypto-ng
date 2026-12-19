import sympy as s
from guess_search.engine import F, H, u, c, z, Equation, refine, enumerate_candidates


def test_balance():
    assert F.subs({u: 1, c: 1}) == 0
    assert H.subs({z: 0, c: 1}) == 0


def test_newton():
    eq = Equation("test", z, z * z - 4, "z")
    assert refine(eq, s.Integer(3), "newton") == s.Rational(13, 6)


def test_original_search_space():
    candidates = list(enumerate_candidates())
    assert len(candidates) == 268
    assert len({candidate.name for candidate in candidates}) == 268
    assert all(
        candidate.expression.free_symbols
        <= {s.Symbol("A", positive=True), s.Symbol("gamma", positive=True), c}
        for candidate in candidates
    )

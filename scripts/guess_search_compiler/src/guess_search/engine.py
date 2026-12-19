"""Deterministic mathematical candidate generator (real arithmetic)."""

from dataclasses import dataclass
import sympy as s

u, z, A, g, c = s.symbols("u z A gamma c", positive=True)
lam = 4 * A * g**2
k = lam * (c - 1)
b = g**2 + lam / 2
w = u - 1 / u
F = w * (w + g * u) ** 2 + lam * (u - c)
H = z**3 + 2 * g * z**2 + b * z - k


@dataclass(frozen=True)
class Equation:
    name: str
    variable: s.Symbol
    residual: s.Expr
    coordinate: str


EQUATIONS = {
    e.name: e
    for e in [
        Equation("normalized", u, F, "u"),
        Equation("cleared", u, s.cancel(F * u**3), "u"),
        Equation("full_cubic", z, H, "z"),
        Equation("reduced_cubic", z, z**3 + lam * z / 2 - k, "z"),
    ]
}


@dataclass(frozen=True)
class Candidate:
    name: str
    expression: s.Expr
    equation: str
    seed: str
    auxiliary: str
    reconstruction: str
    refinement: str


def refine(eq, seed, method):
    if method == "none":
        return seed
    x, f = eq.variable, eq.residual
    d = s.diff(f, x)
    step = (
        x - f / d
        if method == "newton"
        else x - 2 * f * d / (2 * d * d - f * s.diff(f, x, 2))
    )
    return step.xreplace({x: seed})


def seeds(eq):
    if eq.coordinate == "u":
        yield "lower", s.Integer(1)
        yield "upper", c
        return
    B = b if eq.name == "full_cubic" else lam / 2
    nu = k ** s.Rational(1, 3)
    yield "linear", k / B
    yield "dominant", nu
    yield "matched", k / (B**3 + k**2) ** s.Rational(1, 3)
    shift = 2 * g / 3 if eq.name == "full_cubic" else 0
    yield "rational", k / (nu**2 + shift * nu + B)
    if eq.name == "full_cubic":
        m = 2 * g * b / (3 * b + 4 * g * g)
        p = 2 * (b - m * g) / 3
        N = nu**2 + m * nu + p
        yield "two_point", k * N / (b * N + k * (nu + m + 2 * g / 3))
    else:
        t = (k / 2 + s.sqrt((k / 2) ** 2 + (B / 3) ** 3)) ** s.Rational(1, 3)
        yield "cardano", t - B / (3 * t)


def reconstruct(coord, value):
    if coord == "u":
        yield "identity", value
        return
    yield "linear", 1 + value / 2
    yield "quadratic", 1 + value / 2 + value**2 / 8
    yield "inverse", (value + s.sqrt(value**2 + 4)) / 2


def enumerate_candidates():
    seen = set()
    for eq in EQUATIONS.values():
        for seed_name, seed in seeds(eq):
            for aux in (
                ("none", "newton", "halley") if eq.coordinate == "z" else ("none",)
            ):
                for rec, v in reconstruct(eq.coordinate, refine(eq, seed, aux)):
                    for final in ("none", "newton", "halley"):
                        expr = refine(
                            EQUATIONS["normalized"] if eq.coordinate == "z" else eq,
                            v,
                            final,
                        )
                        key = expr
                        if key in seen:
                            continue
                        seen.add(key)
                        name = "_".join((eq.name, seed_name, aux, rec, final))
                        yield Candidate(name, expr, eq.name, seed_name, aux, rec, final)

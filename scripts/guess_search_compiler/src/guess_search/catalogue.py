"""Rankable finite products. Only metadata is needed for counts and selection."""

from dataclasses import dataclass
from itertools import product
from math import prod, gcd
from hashlib import sha256
from .space import paths as old_paths, residual as old_residual

EXACT = tuple("E" + str(i) for i in range(1, 9))
APPROX = tuple("A" + str(i) for i in range(1, 14))
COORD = dict(
    zip(EXACT + APPROX, "uuuuwtsv" + "hhu" + "wwwww" + "hhh" + "ss", strict=True)
)
METHODS = ("newton", "halley", "chebyshev", "secant_low", "secant_high")
ROOTS = {"A1": "linear", "A2": "quadratic", "A3": "cube_root", "A4": "cube_root"}
# Normalized Pade systems for I(w) through [3/3]. [1/3] and [3/1]
# have inconsistent coefficient equations for a denominator with Q(0)=1.
INVERSE_PADE = {
    "pade_1_1": ((4, 1), (4, -1)),
    "pade_1_2": ((8,), (8, -4, 1)),
    "pade_2_1": ((8, 4, 1), (8,)),
    "pade_2_2": ((16, 4, 1), (16, -4, 1)),
    "pade_2_3": ((32, 0, 2), (32, -16, 6, -1)),
    "pade_3_2": ((32, 16, 6, 1), (32, 0, 2)),
    "pade_3_3": ((64, 16, 8, 1), (64, -16, 8, -1)),
}
RECS = ("inverse", "linear", "quadratic", "fourth", "rational", *INVERSE_PADE)


@dataclass(frozen=True)
class Path:
    equation: str
    seed: str
    auxiliary: str
    reconstruction: str
    refinement: str
    final_equation: str
    legacy: str | None = None

    @property
    def name(self):
        return "__".join(
            (
                self.equation,
                self.seed,
                self.auxiliary,
                self.reconstruction,
                self.refinement,
                self.final_equation,
            )
        )


def seeds(eq, taylor, pade):
    yield from ("low", "high", "history")
    if eq in APPROX:
        yield ROOTS.get(eq, "cardano")
    if eq not in ("A4",):
        yield from (f"taylor_{i}" for i in range(1, taylor + 1))
        if eq != "A1":
            yield from (
                f"pade_{i}_{j}" for i, j in product(range(1, pade + 1), repeat=2)
            )
    if eq in EXACT:
        yield from ("far", "matched", "two_point")
    elif eq == "A2":
        yield from ("small", "large", "matched")
    elif eq not in ROOTS:
        yield from ("small", "large", "matched", "rational", "two_point")


def seq(items, depth, extra=()):
    yield ()
    for i in range(1, depth + 1):
        yield from product(items, *([items + extra] * (i - 1)))


def finals(depth):
    yield ("none", "none")
    for chain in seq(
        tuple(product(EXACT, METHODS)),
        depth,
        tuple((eq, "secant_prev") for eq in EXACT),
    ):
        if chain:
            yield ("+".join(m for e, m in chain), "+".join(e for e, m in chain))


def axes(eq, taylor, pade, auxdepth):
    recs = (
        tuple(
            r
            for r in RECS
            if r not in INVERSE_PADE or max(map(int, r.split("_")[1:])) <= pade
        )
        if COORD[eq] == "w"
        else ("identity",)
    )
    if eq in APPROX:
        recs += ("corrected", "damped")
    aux = ("none",)
    if eq in APPROX:
        ops = METHODS + (("fixed",) if eq != "A1" else ())
        aux = tuple("+".join(q) or "none" for q in seq(ops, auxdepth, ("secant_prev",)))
    return (tuple(seeds(eq, taylor, pade)), aux, recs)


class Catalogue:
    """A mixed-radix index. No array of the Cartesian product is constructed."""

    def __init__(
        self, taylor=4, pade=3, auxdepth=2, depth=2, filters=None, include_old=True
    ):
        self.groups = []
        self.total = 0
        filt = filters or {}

        def ok(k, v):
            return not filt.get(k) or v in filt[k]

        def add(eq, axes):
            n = prod(map(len, axes))
            if n:
                self.groups.append((eq, axes, n))
                self.total += n

        if include_old:
            old = tuple(
                s
                for s in old_paths()
                if all(
                    ok(k, getattr(s, k))
                    for k in (
                        "equation",
                        "seed",
                        "auxiliary",
                        "reconstruction",
                        "refinement",
                    )
                )
                and ok("residual", old_residual(s))
                and ok("legacy", bool(s.legacy))
            )
            add("opt4", (old,))
        if not ok("legacy", False):
            return
        final = tuple(
            (m, e)
            for m, e in finals(depth)
            if ok("refinement", m) and ok("residual", e)
        )
        for eq in EXACT + APPROX:
            if not ok("equation", eq):
                continue
            choices = tuple(
                tuple(v for v in axis if ok(k, v))
                for k, axis in zip(
                    ("seed", "auxiliary", "reconstruction"),
                    axes(eq, taylor, pade, auxdepth),
                )
            )
            seeds_, steps, recs = choices
            # A secant requires a distinct starting point. Split the small
            # endpoint groups before taking products, without walking any paths.
            for boundary in ("low", "high", None):
                selected = tuple(
                    s
                    for s in seeds_
                    if (s == boundary if boundary else s not in ("low", "high"))
                )
                if not selected:
                    continue
                valid = tuple(
                    step
                    for step in steps
                    if not boundary
                    or (
                        step.split("+")[0] != "secant_" + boundary
                        and not (
                            eq == "A4"
                            and boundary == "low"
                            and step.split("+")[0]
                            in ("fixed", "newton", "halley", "chebyshev")
                        )
                    )
                )
                if not boundary:
                    add(eq, (selected, valid, recs, final))
                    continue
                add(eq, (selected, tuple(z for z in valid if z != "none"), recs, final))
                if "none" in valid:
                    for rec in recs:
                        if (
                            eq == "A4"
                            and boundary == "low"
                            and rec in ("corrected", "damped")
                        ):
                            continue  # zero derivative at the origin
                        same = rec in ("identity", "inverse") or (
                            COORD[eq] == "w" and boundary == "low" and rec in RECS
                        )
                        allowed = tuple(
                            f
                            for f in final
                            if not same or f[0].split("+")[0] != "secant_" + boundary
                        )
                        add(eq, (selected, ("none",), (rec,), allowed))

    def at(self, i):
        if i < 0:
            raise IndexError(i)
        for eq, choices, n in self.groups:
            if i >= n:
                i -= n
                continue
            values = []
            for axis in reversed(choices):
                i, j = divmod(i, len(axis))
                values.append(axis[j])
            if eq == "opt4":
                return values[0]
            (m, e), rec, aux, seed = values
            return Path(eq, seed, aux, rec, m, e)
        raise IndexError(i)

    def named(self, name):
        for eq, axes, n in self.groups:
            if eq == "opt4":
                for s in axes[0]:
                    if name in (s.name, s.legacy):
                        return s
            elif name.startswith(eq + "__"):
                fields = name.split("__")
                if len(fields) == 6 and all(
                    v in a for v, a in zip(fields[1:4] + [tuple(fields[4:])], axes)
                ):
                    return Path(*fields)
        raise ValueError(f"Unknown or incompatible path {name}")

    def grouped(self):
        """Iterate each filtered product exactly once, adjacent by refinement.
        Visit historical EVM recipes last to avoid delaying the first graph.
        """
        for eq, axes, _ in self.groups:
            if eq == "opt4":
                continue
            for seed, aux, rec, (m, e) in product(*axes):
                yield Path(eq, seed, aux, rec, m, e)
        for eq, axes, _ in self.groups:
            if eq == "opt4":
                yield from axes[0]

    def batch(self, offset, size, order):
        if not self.total or offset < 0 or offset >= self.total:
            raise ValueError("No paths at this offset")
        a, b = divmod(
            int.from_bytes(sha256(str(order).encode()).digest(), "big"), self.total
        )
        a %= self.total
        while gcd(a, self.total) != 1:
            a += 1
        for i in range(offset, min(offset + size, self.total)):
            yield self.at((i * a + b) % self.total)

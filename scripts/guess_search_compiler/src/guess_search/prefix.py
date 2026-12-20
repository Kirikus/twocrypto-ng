"""Run-local bounded prefix snapshots. No numerical results or decisions are cached."""

from functools import lru_cache
from itertools import compress
from .formulas import (
    build_seed,
    auxiliary,
    reconstruct,
    exact_step,
    coordinate,
    exact,
    recover,
    derivatives,
    derivative_update,
)


def snapshot(graph, values):
    return graph, tuple(v.i for v in values)


def fork(state):
    graph, indices = state
    return graph.fork(indices)


class PrefixCompiler:
    def __init__(self):
        # Keep common seed series across shuffled batches. Deeper caches only
        # need to cover nearby siblings in catalogue order.
        @lru_cache(maxsize=512)
        def seed(eq, kind):
            return snapshot(*build_seed(eq, kind))

        @lru_cache(maxsize=32)
        def aux(eq, kind, steps):
            state = seed(eq, kind)
            if steps == "none":
                g, ids = state
                return g, (ids[0], *ids[3:])
            g, values = fork(state)
            return snapshot(g, auxiliary(g, values, steps))

        @lru_cache(maxsize=16)
        def reconstruction(eq, kind, steps, rec):
            g, (x, *coeff) = fork(aux(eq, kind, steps))
            u = reconstruct(g, eq, x, rec, coeff)
            return snapshot(g, (u,))

        @lru_cache(maxsize=48)
        def first(prefix, residual, method):
            g, (u,) = fork(reconstruction(*prefix))
            return snapshot(g, (exact_step(g, u, None, residual, method), u))

        @lru_cache(maxsize=16)
        def residual_data(prefix, r, m, residual, secant):
            # Preserve construction order even for unused endpoints. Interning
            # uses insertion order to canonicalize commutative operands.
            g, (u, previous) = fork(first(prefix, r, m))
            c = g.c
            x = coordinate(residual, u, c)
            low = coordinate(residual, g.one, c)
            high = coordinate(residual, c, c)
            prev = coordinate(residual, previous, c)

            def fun(v):
                return exact(g, residual, v, c)

            if secant:
                return snapshot(g, (x, fun(x), low, high, prev))
            return snapshot(g, (x, *derivatives(g, fun, x)))

        self.residual_data = residual_data
        self.reconstruction = reconstruction
        self.first = first
        self.stages = dict(
            seed=seed,
            auxiliary=aux,
            reconstruction=reconstruction,
            first_exact=first,
            residual=residual_data,
        )
        self.built = 0

    def stats(self):
        return dict(
            graphs_built=self.built,
            stages={
                name: fn.cache_info()._asdict() for name, fn in self.stages.items()
            },
        )

    def build(self, s):
        self.built += 1
        key = (s.equation, s.seed, s.auxiliary, s.reconstruction)
        if s.refinement == "none":
            g, (u,) = fork(self.reconstruction(*key))
        else:
            r, _, rest = s.final_equation.partition("+")
            m, _, method = s.refinement.partition("+")
            if not method:
                g, (u, prev) = fork(self.first(key, r, m))
            else:
                secant = method.startswith("secant")
                g, (x, f, *data) = fork(self.residual_data(key, r, m, rest, secant))
                if secant:
                    low, high, prev = data
                    other = (
                        prev
                        if method == "secant_prev"
                        else low if method == "secant_low" else high
                    )
                    y = x - g.op("sec", f, f - exact(g, rest, other, g.c)) * (x - other)
                else:
                    y = derivative_update(x, method, f, *data)
                u = recover(rest, y, g.c)
        return g, u

    def __call__(self, s):
        g, u = self.build(s)
        return g.finish(u)

    def priced(self, s, c, balanced, n, floor, limit):
        # Keep Opt6.2 summation order, including its separate shortcut sum.
        # A static rejection needs the live operations but no dense indices.
        g, u = self.build(s)
        used = g.live(u)
        ops = [node[0] for node in compress(g.nodes, used)]
        price = c["fixed"] + sum(map(c.__getitem__, ops))
        cheap = price + sum(
            min(0, c[o + "_zero"] - c[o]) for o in ops if o in ("cube", "sec", "card")
        )
        minimum = floor + (cheap * (n - balanced) + balanced * c["balanced"]) / n
        return (None if minimum > limit else g.finish(u, used)), price, minimum

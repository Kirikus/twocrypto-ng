"""Generate the equations in their own coordinate. Cubic variables are divided by gamma."""

from .arithmetic import Graph
from .catalogue import COORD, EXACT, APPROX, INVERSE_PADE


class Jet:
    """Truncated power series. Coefficient 2 is the second derivative divided by two."""

    jet = True

    def __init__(self, coeff):
        self.v = coeff
        self.g = coeff[0].g

    def lift(self, a):
        return (
            a
            if isinstance(a, Jet)
            else Jet([self.g.val(a)] + [self.g.zero] * (len(self.v) - 1))
        )

    def __add__(self, b):
        return Jet([x + y for x, y in zip(self.v, self.lift(b).v, strict=True)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-a for a in self.v])

    def __sub__(self, b):
        return self + -self.lift(b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        u = self.lift(b).v
        return Jet(
            [
                sum((self.v[j] * u[i - j] for j in range(i + 1)), self.g.zero)
                for i in range(len(u))
            ]
        )

    __rmul__ = __mul__

    def __truediv__(self, b):
        u = self.lift(b).v
        out = []
        for i, v in enumerate(self.v):
            out.append((v - sum(out[j] * u[i - j] for j in range(i))) / u[0])
        return Jet(out)

    def __rtruediv__(self, b):
        return self.lift(b) / self

    def __pow__(self, n):
        if n == 0:
            return self.lift(1)
        if n == 1:
            return self
        return self * self ** (n - 1)


def sqrt(x):
    if not isinstance(x, Jet):
        return x.g.op("sqrt", x)
    out = [sqrt(x.v[0])]
    for i in range(1, len(x.v)):
        out.append(
            (x.v[i] - sum(out[j] * out[i - j] for j in range(1, i))) / (2 * out[0])
        )
    return Jet(out)


def inverse(w):
    return (w + sqrt(w * w + 4)) / 2


def coordinate(eq, u, c):
    kind = COORD[eq]
    if kind == "w":
        return u - 1 / u
    if kind == "s":
        return 1 - 1 / u**2
    if kind == "t":
        return 1 / u**2
    if kind == "v":
        return u / c
    if kind == "h":
        return u - 1
    return u


def recover(eq, x, c):
    kind = COORD[eq]
    if kind == "w":
        return inverse(x)
    if kind == "s":
        return 1 / sqrt(1 - x)
    if kind == "t":
        return 1 / sqrt(x)
    if kind == "v":
        return x * c
    if kind == "h":
        return 1 + x
    return x


def exact(G, eq, x, c):
    # All factors omitted from the residual are constant in the solve coordinate.
    g, a = G.g, G.a
    if eq in ("E1", "E3"):
        s = 1 - 1 / x**2
        d = (1 + s / g) ** 2
        if eq == "E1":
            return (x * x - 1) / g + a * ((1 - c / x) / g) / d
        return ((x * x - 1) / g) * d + a * ((1 - c / x) / g)
    if eq == "E2":
        return ((x * x - 1) / g) * (((1 + g) * x * x - 1) / g) ** 2 + a * x**3 * (
            (x - c) / g
        )
    if eq in ("E4", "E5"):
        u = inverse(x) if eq == "E5" else x
        w = x if eq == "E5" else x - 1 / x
        return (w / g) * (w / g + u) ** 2 + a * ((u - c) / g)
    if eq in ("E6", "E7"):
        t = x if eq == "E6" else 1 - x
        s = 1 - x if eq == "E6" else x
        return (s / g) * (s / g + 1) ** 2 - a * t * ((c * sqrt(t) - 1) / g)
    if eq == "E8":
        h = 1 / c**2
        return ((x * x - h) / g) * (((1 + g) * x * x - h) / g) ** 2 + a * h * x**3 * (
            (x - 1) / g
        )
    raise ValueError(eq)


def poly(G, eq, c):
    # a3*r^3 + a2*r^2 + a1*r = k, r = physical coordinate/g
    a, g, one, zero = G.a, G.g, G.one, G.zero
    k = a * ((c - 1) / g)
    if eq == "A1":
        return zero, zero, 2 + a, k
    if eq == "A2":
        return zero, 8 + 3 * g, 2 + a, k
    if eq == "A3":
        return (1 + g) ** 2, zero, zero, a * g * g * c
    if eq == "A4":
        return one, zero, zero, k
    if eq == "A5":
        return one, zero, a / 2, k
    if eq == "A6":
        return one, zero, 1 + a / 2, k
    if eq == "A7":
        return one, G.val(2), 1 + a / 2, k
    if eq == "A8":
        return one, G.val(2), a / 2, k
    if eq == "A9":
        return 2 * (2 + g) ** 2, 4 * (2 + g), 2 + a, k
    if eq == "A10":
        return 8 + g * g, 8 + 3 * g, 2 + a, k
    if eq == "A11":
        return (1 + g) ** 2, 2 * (1 + g), 1 + a, k
    if eq in ("A12", "A13"):
        # delta/p=c^2/(c+1), including its limit at balance.
        j = c / 2 if eq == "A12" else c * c / (c + 1)
        return one, 2 - a * g * j, 1 + a * (c - 1 + j), k
    raise ValueError(eq)


def polynomial(coeff, x):
    a, b, d, k = coeff
    return ((a * x + b) * x + d) * x - k


def derivatives(G, fun, x):
    return fun(Jet([x, G.one, G.zero])).v


def derivative_update(x, method, f, fp, h):
    if method == "newton":
        return x - f / fp
    elif method == "chebyshev":
        change = f / fp
        return x - change - h * change**2 / fp
    elif method == "halley":
        return x - f / (fp - f * h / fp)
    else:
        raise ValueError(method)


def iterate(G, fun, x, ops, low, high, coeff=None, prev=None):
    for method in ops:
        if method == "none":
            continue
        if method.startswith("secant"):
            other = (
                prev
                if method == "secant_prev"
                else low if method == "secant_low" else high
            )
            f = fun(x)
            step = G.op("sec", f, f - fun(other)) * (x - other)
            new = x - step
        elif method == "fixed":
            a, b, d, k = coeff
            new = k / ((a * x + b) * x + d)
        else:
            f, fp, h = derivatives(G, fun, x)
            new = derivative_update(x, method, f, fp, h)
        prev, x = x, new
    return x


def analytic(G, eq, coeff):
    a, b, d, k = coeff
    if eq == "A1":
        return k / d
    if eq == "A2":
        return 2 * k / (d + sqrt(d * d + 4 * b * k))
    if eq in ("A3", "A4"):
        return G.op("cube", k / a)
    shift = b / (3 * a)
    p = d / (3 * a) - shift**2
    q = (k / a + shift * d / a - 2 * shift**3) / 2
    # For negative quadratic coefficient and three positive roots, take
    # the smallest branch by reflecting the depressed variable.
    y = G.op("card", p, G.op("sign", shift, q))
    return G.op("sign", shift, y) - shift


def bridge(G, kind, coeff):
    a, b, d, k = coeff
    if kind == "small":
        return k / d
    if kind == "large" and a.i == G.zero.i:
        return sqrt(k / b)
    if a.i == G.zero.i:
        return k / sqrt(d * d + b * k)
    nu = G.op("cube", k / a)
    if kind == "large":
        return nu
    if kind == "matched":
        return k / G.op("cube", d**3 + a * k * k)
    e, B = b / a, d / a
    if kind == "rational":
        return (k / a) / (nu**2 + e * nu / 3 + B)
    if kind != "two_point":
        raise ValueError(kind)
    m = e * B / (3 * B + e**2)
    r = (2 * B - m * e) / 3
    return (k / a) / (B + (k / a) * (nu + m + e / 3) / (nu**2 + m * nu + r))


def series(G, eq, n):
    # Expand at c=1, with d=(c-1)/gamma. At each degree the unknown
    # coefficient enters linearly with the same nonzero slope.
    if eq == "A3":
        val = analytic(G, eq, poly(G, eq, G.one))
        terms = [val]
        for i in range(1, n + 1):
            terms.append(terms[-1] * (4 - 3 * i) / (3 * i))
        return terms
    is_exact = eq in EXACT
    start = coordinate(eq, G.one, G.one) if is_exact else G.zero

    def residual(x, c):
        if is_exact:
            return exact(G, eq, x, c)
        return polynomial(poly(G, eq, c), x)

    slope = residual(Jet([start, G.one]), G.one).v[1]
    terms = [start]
    for i in range(1, n + 1):
        c = Jet([G.one, G.g] + [G.zero] * (i - 1))
        coeff = residual(Jet(terms + [G.zero]), c).v[i]
        terms.append(-coeff / slope)
    return terms


def horner(terms, x):
    y = terms[-1]
    for v in reversed(terms[:-1]):
        y = y * x + v
    return y


def det(mat):
    if len(mat) == 1:
        return mat[0][0]
    return sum(
        ((-1) ** j) * v * det([r[:j] + r[j + 1 :] for r in mat[1:]])
        for j, v in enumerate(mat[0])
    )


def local(G, eq, seed):
    d = G.c - 1 if eq == "A3" else (G.c - 1) / G.g
    if seed.startswith("taylor"):
        return horner(series(G, eq, int(seed.split("_")[1])), d)
    _, m, n = seed.split("_")
    m, n = int(m), int(n)
    vals = series(G, eq, m + n)
    # Rescale displacement coefficients before forming determinants.
    if eq in EXACT:
        scale = G.g
    else:
        scale = G.one
    center = vals[0]
    vals = [center / scale] + [v / scale for v in vals[1:]]
    mat = [
        [vals[i - j] if i >= j else G.zero for j in range(1, n + 1)]
        for i in range(m + 1, m + n + 1)
    ]
    right = [-vals[i] for i in range(m + 1, m + n + 1)]
    den = det(mat)
    q = [G.one] + [
        det([r[:j] + [v] + r[j + 1 :] for r, v in zip(mat, right)]) / den
        for j in range(n)
    ]
    num = [sum(q[j] * vals[i - j] for j in range(min(i, n) + 1)) for i in range(m + 1)]
    return scale * (horner(num, d) / horner(q, d))


def reconstruct(G, eq, x, rec, coeff):
    c, g = G.c, G.g
    factor = G.one if eq in EXACT or eq == "A3" else g
    z = factor * x
    if rec in ("identity", "inverse"):
        return recover(eq, z, c)
    if rec == "linear":
        return 1 + z / 2
    if rec == "quadratic":
        return 1 + z / 2 + z * z / 8
    if rec == "fourth":
        return 1 + z / 2 + z * z / 8 - z**4 / 128
    if rec in INVERSE_PADE:
        num, den = INVERSE_PADE[rec]
        return horner([G.val(v) for v in num], z) / horner([G.val(v) for v in den], z)
    if rec == "rational":
        return 1 + z / 2 + (z * z / 8) / (1 + z * z / 16)
    if rec not in ("corrected", "damped"):
        raise ValueError(rec)
    u, du, _ = derivatives(G, lambda r: recover(eq, r * factor, c), x)
    f, df, _ = derivatives(G, lambda r: polynomial(coeff, r), x)
    target = exact(
        G, "E7" if COORD[eq] == "s" else "E4", z if COORD[eq] == "s" else u, c
    )
    if eq == "A3":
        target = target * g * g * g
    change = du * (target - f) / df
    if rec == "damped":
        change = change / (1 + G.op("abs", change))
    return u - change


def build_seed(eq, seed):
    G = Graph()
    g, a, c = G.g, G.a, G.c
    coeff = poly(G, eq, c) if eq in APPROX else None
    factor = G.one if eq in EXACT or eq == "A3" else g

    def coord(u):
        return coordinate(eq, u, c) / factor

    low, high = coord(G.one), coord(c)
    if seed == "low":
        x = low
    elif seed == "high":
        x = high
    elif seed == "history":
        x = coord(1 / sqrt(G.prev))
    elif seed.startswith(("taylor_", "pade_")):
        x = local(G, eq, seed)
    elif eq in EXACT:
        if seed == "far":
            x = coord(G.op("cube", a * g * g * c / (1 + g) ** 2))
        else:
            # Bridge in displacement using the exact endpoint slope and far coefficient.
            model = ((1 + g) ** 2, 8 + 3 * g, 2 + a, a * ((c - 1) / g))
            x = coord(1 + g * bridge(G, seed, model))
    elif seed in ("linear", "quadratic", "cube_root", "cardano"):
        x = analytic(G, eq, coeff)
    else:
        x = bridge(G, seed, coeff)
    return G, (x, low, high, *(coeff or ()))


def auxiliary(G, values, steps):
    x, low, high, *coeff = values
    x = iterate(
        G, lambda r: polynomial(coeff, r), x, steps.split("+"), low, high, coeff
    )
    return (x, *coeff)


def exact_step(G, u, previous, residual, method):
    c = G.c
    r = coordinate(residual, u, c)
    r = iterate(
        G,
        lambda v: exact(G, residual, v, c),
        r,
        [method],
        coordinate(residual, G.one, c),
        coordinate(residual, c, c),
        prev=coordinate(residual, previous, c) if previous is not None else None,
    )
    return recover(residual, r, c)


def compile_graph(s):
    """Independent per-path construction, also used as the reference for tests."""
    G, values = build_seed(s.equation, s.seed)
    x, *coeff = auxiliary(G, values, s.auxiliary)
    u = reconstruct(G, s.equation, x, s.reconstruction, coeff)
    previous = None
    for residual, method in zip(
        s.final_equation.split("+"), s.refinement.split("+"), strict=True
    ):
        if method != "none":
            previous, u = u, exact_step(G, u, previous, residual, method)
    return G.finish(u)

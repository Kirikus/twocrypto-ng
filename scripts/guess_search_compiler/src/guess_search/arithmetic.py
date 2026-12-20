"""A common typed arithmetic graph for Python and integrated Vyper."""

from .ir import convert, trunc, cbrt
from math import isqrt

Q = 10**21


def checked(a):
    return convert(a, "int256")


def cube(a):
    n = checked(abs(a))
    if n > 2**256 - 1:
        raise OverflowError
    # Equal chunks of three decimal digits maintain a common output scale.
    scale = 10**14
    while n * scale**3 >= 2**256:
        scale //= 10
    return (-1 if a < 0 else 1) * cbrt(n * scale**3) * (10**14 // scale)


def calc(op, a, b):
    if op == "card":
        # y^3+3ay-2b=0. For three real roots evaluate the largest
        # inverse triple-angle branch on [1/2,1].
        disc = calc("add", calc("mul", b, b), calc("mul", calc("mul", a, a), a))
        if disc >= 0:
            t = cube(checked(abs(b) + calc("sqrt", disc, 0)))
            if not t:
                return 0
            v = checked(t - calc("div", a, t))
            return -v if b < 0 else v
        r = calc("sqrt", -a, 0)
        target = calc("div", b, calc("mul", -a, r))
        lo, hi = Q // 2, Q
        for _ in range(72):
            mid = (lo + hi) // 2
            if calc("mul", mid, 4 * calc("mul", mid, mid) - 3 * Q) < target:
                lo = mid
            else:
                hi = mid
        return calc("mul", 2 * r, hi)
    if op == "add":
        return checked(a + b)
    if op == "sub":
        return checked(a - b)
    if op == "mul":
        return trunc(checked(a * b), Q)
    if op == "div":
        return checked(trunc(checked(a * Q), b))
    if op == "sqrt":
        if a < 0:
            raise ArithmeticError
        return isqrt(checked(a * Q))
    if op == "cube":
        return cube(a)
    if op == "abs":
        return checked(abs(a))
    if op == "positive":
        return max(0, a)
    if op == "sign":
        return checked(-b) if a < 0 else b
    if op == "sec":
        return 0 if a == 0 else checked(trunc(checked(a * Q), b))
    raise ValueError(op)


class V:
    def __init__(self, g, i):
        self.g, self.i = g, i

    def __add__(self, b):
        return self.g.op("add", self, b)

    __radd__ = __add__

    def __sub__(self, b):
        return self.g.op("sub", self, b)

    def __rsub__(self, b):
        return self.g.op("sub", b, self)

    def __mul__(self, b):
        return self.g.op("mul", self, b)

    __rmul__ = __mul__

    def __truediv__(self, b):
        return self.g.op("div", self, b)

    def __rtruediv__(self, b):
        return self.g.op("div", b, self)

    def __neg__(self):
        return 0 - self

    def __pow__(self, n):
        if n == 0:
            return self.g.val(1)
        if n == 1:
            return self
        t = self ** (n // 2)
        return t * t if n % 2 == 0 else t * t * self


class Graph:
    def __init__(self):
        self.nodes = []
        self.cache = {}
        self.g, self.a, self.c, self.prev = [
            self.intern((k, 0, 0)) for k in ("gamma", "alpha", "ratio", "prior")
        ]
        self.zero = self.val(0)
        self.one = self.val(1)

    def intern(self, t):
        if t not in self.cache:
            self.cache[t] = len(self.nodes)
            self.nodes.append(t)
        return V(self, self.cache[t])

    def val(self, x):
        if isinstance(x, V):
            return x
        if type(x) != int:
            raise TypeError(x)
        return self.intern(("lit", x * Q, 0))

    def op(self, op, x, y=0):
        if getattr(y, "jet", False):
            return NotImplemented
        a, b = self.val(x).i, self.val(y).i
        z, u = self.zero.i, self.one.i
        if op in ("add", "mul") and a > b:
            a, b = b, a
        if op == "add" and a == z:
            return V(self, b)
        if op in ("add", "sub") and b == z:
            return V(self, a)
        if op == "sub" and a == b:
            return self.zero
        if op == "mul" and z in (a, b):
            return self.zero
        if op == "mul" and a == u:
            return V(self, b)
        if op in ("mul", "div") and b == u:
            return V(self, a)
        if op == "div" and a == z and b != z:
            return self.zero
        if self.nodes[a][0] == self.nodes[b][0] == "lit":
            try:
                return self.intern(
                    ("lit", calc(op, self.nodes[a][1], self.nodes[b][1]), 0)
                )
            except ArithmeticError:
                pass
        return self.intern((op, a, b))

    def finish(self, value):
        # Drop unused branches of symbolic construction, e.g. derivative terms.
        used = {self.val(value).i}
        for i in reversed(range(len(self.nodes))):
            op, a, b = self.nodes[i]
            if i in used and op in OPS:
                used.update((a, b))
        indices = {i: j for j, i in enumerate(sorted(used))}
        self.output = indices[self.val(value).i]
        self.nodes = [
            (op, indices[a], indices[b]) if op in OPS else (op, a, b)
            for i, (op, a, b) in enumerate(self.nodes)
            if i in used
        ]
        return self

    def evaluate(self, row, events=None):
        ann, g, x, y, k = row
        L = 2 * isqrt(x * y)
        if L == x + y:
            return L
        inputs = {
            "alpha": ann * Q // 10000,
            "gamma": g * (Q // 10**18),
            "ratio": (x + y) * Q // L,
            "prior": k * (Q // 10**18),
        }
        v = []
        try:
            for op, a, b in self.nodes:
                value = (
                    calc(op, v[a], v[b])
                    if op in OPS
                    else a if op == "lit" else inputs[op]
                )
                if events is not None:
                    if op == "card":
                        disc = calc("mul", v[b], v[b]) + calc(
                            "mul", calc("mul", v[a], v[a]), v[a]
                        )
                        events.append(
                            "card_neg"
                            if disc < 0
                            else "card_zero" if not disc and not v[b] else "card"
                        )
                    elif op in ("sec", "cube") and not v[a]:
                        events.append(op + "_zero")
                v.append(checked(value))
            u = convert(v[self.output], "uint256")
            return convert(L * u, "uint256") // Q
        except ArithmeticError:
            return None


OPS = (
    "add",
    "sub",
    "mul",
    "div",
    "sqrt",
    "cube",
    "abs",
    "positive",
    "sign",
    "sec",
    "card",
)

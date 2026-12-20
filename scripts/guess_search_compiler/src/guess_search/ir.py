"""Small straight-line/conditional integer IR, shared by both backends.

Expressions use a restricted Python-compatible syntax. All locals have explicit
Vyper types; the simulator evaluates the same expression trees with truncating
division, so it is not a floating-point approximation of generated code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from math import isqrt

U = 10**18
I_MAX = 2**255 - 1
U_MAX = 2**256 - 1


def trunc(a: int, b: int) -> int:
    if not b:
        raise ZeroDivisionError("integer division by zero")
    return (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)


def cbrt(n: int) -> int:
    if n < 0:
        raise ValueError("negative cube-root argument")
    if n == 0:
        return 0
    a = 1 << ((n.bit_length() + 2) // 3)
    while True:
        b = (2 * a + n // a // a) // 3
        if b >= a:
            return a
        a = b


def scaled_rad(q: int, p: int) -> tuple[int, int]:
    """Return scaled q² + p³, shift. q has degree 3, p degree 2."""
    assert q >= 0
    shift = 0
    while q >> (3 * shift) >= 2**125 or abs(p) >> (2 * shift) >= 2**83:
        shift += 1
    a, b = q >> (3 * shift), abs(p) >> (2 * shift)
    disc = a * a + (b * b * b if p >= 0 else -b * b * b)
    # Full cubic has a nonnegative discriminant on our domain. Dynamic
    # truncation can change its sign extremely close to the boundary.
    return max(disc, 0), shift


def gs_matched(k: int, b: int) -> int:
    rad, shift = scaled_rad(k, b)
    return k // (cbrt(rad) << (2 * shift))


def gs_cardano(q: int, p: int) -> int:
    rad, shift = scaled_rad(q, p)
    return cbrt(q + (isqrt(rad) << (3 * shift)))


def gs_md(a: int, b: int, d: int) -> int:
    """Quotient/remainder muldiv, truncation toward zero.
    Intended for bounded residual corrections, not an unbounded 512-bit muldiv.
    """
    q = trunc(a, d)
    r = a - q * d
    return q * b + trunc(r * b, d)


def convert(n: int, kind: str) -> int:
    low, high = (0, U_MAX) if kind == "uint256" else (-(2**255), I_MAX)
    if not low <= n <= high:
        raise OverflowError(f"{kind}: {n}")
    return n


@dataclass(frozen=True)
class Assign:
    name: str
    expr: str
    kind: str = "int256"


@dataclass(frozen=True)
class Set:
    name: str
    expr: str


@dataclass(frozen=True)
class When:
    condition: str
    yes: tuple
    no: tuple = ()


@dataclass
class Program:
    statements: list = field(default_factory=list)
    helpers: set[str] = field(default_factory=set)

    def let(self, name, expr, kind="int256"):
        self.statements.append(Assign(name, str(expr), kind))
        return name

    def set(self, name, expr):
        self.statements.append(Set(name, str(expr)))
        return name

    def when(self, condition, yes, no=()):
        self.statements.append(When(condition, tuple(yes), tuple(no)))

    def optimized(self):
        """Backward liveness: avoid preparing values unused by the final D."""

        def reads(expr):
            return {
                n.id
                for n in ast.walk(ast.parse(expr, mode="eval"))
                if isinstance(n, ast.Name)
            }

        def sweep(stmts, live):
            kept = []
            live = set(live)
            for st in reversed(stmts):
                if isinstance(st, When):
                    yes, a = sweep(st.yes, live)
                    no, b = sweep(st.no, live)
                    if yes or no:
                        if not yes:
                            kept.append(When(f"not ({st.condition})", tuple(no)))
                        else:
                            kept.append(When(st.condition, tuple(yes), tuple(no)))
                        live = a | b | reads(st.condition)
                elif st.name in live or (
                    isinstance(st, Assign)
                    and any(isinstance(k, Set) and k.name == st.name for k in kept)
                ):
                    live.discard(st.name)
                    live |= reads(st.expr)
                    kept.append(st)
            return list(reversed(kept)), live

        statements, _ = sweep(self.statements, {"D"})
        return Program(statements, set(self.helpers))

    def evaluate(self, ANN, gamma, x, K0_prev=0):
        env = {
            "ANN": ANN,
            "gamma": gamma,
            "x": x,
            "K0_prev": K0_prev,
            "S": sum(x),
            "D": 0,
            "U": U,
            "uint256": "uint256",
            "int256": "int256",
            "M": 10000,
            "isqrt": isqrt,
            "unsafe_div": lambda x, y: x // y if y else 0,
            "unsafe_mul": lambda x, y: (x * y) % (1 << 256),
            "convert": convert,
            "min": min,
            "max": max,
            "abs": abs,
            "gs_cbrt": cbrt,
            "gs_matched": gs_matched,
            "gs_cardano": gs_cardano,
            "gs_md": gs_md,
        }
        types = {"D": "uint256"}

        def ev(expr):
            # Replace divisions/modulo with EVM signed semantics; all generated
            # local declarations and assignments are range-checked.
            class Lower(ast.NodeTransformer):
                def visit_BinOp(self, node):
                    self.generic_visit(node)
                    if isinstance(node.op, ast.FloorDiv):
                        return ast.Call(
                            ast.Name("trunc", ast.Load()), [node.left, node.right], []
                        )
                    if isinstance(node.op, ast.Mod):
                        return ast.Call(
                            ast.Name("rem", ast.Load()), [node.left, node.right], []
                        )
                    return node

            tree = ast.fix_missing_locations(
                Lower().visit(ast.parse(expr, mode="eval"))
            )
            return eval(
                compile(tree, "<integer IR>", "eval"),
                {
                    "__builtins__": {},
                    "trunc": trunc,
                    "rem": lambda a, b: a - trunc(a, b) * b,
                },
                env,
            )

        def run(stmts):
            for st in stmts:
                if isinstance(st, Assign):
                    types[st.name] = st.kind
                    env[st.name] = convert(ev(st.expr), st.kind)
                elif isinstance(st, Set):
                    env[st.name] = convert(ev(st.expr), types[st.name])
                else:
                    run(st.yes if ev(st.condition) else st.no)

        run(self.statements)
        return env["D"]

    def source(self, indent=4):
        def fmt(expr):
            # The helper call spelling is the only backend-specific binding.
            import re

            return re.sub(
                r"\b(gs_cbrt|gs_matched|gs_cardano|gs_md)\(", r"self._\1(", expr
            )

        def render(stmts, depth):
            out = []
            for st in stmts:
                prefix = " " * depth
                if isinstance(st, Assign):
                    out.append(f"{prefix}{st.name}: {st.kind} = {fmt(st.expr)}")
                elif isinstance(st, Set):
                    out.append(f"{prefix}{st.name} = {fmt(st.expr)}")
                else:
                    out.append(f"{prefix}if {fmt(st.condition)}:")
                    out.extend(render(st.yes, depth + 4))
                    if st.no:
                        out.append(f"{prefix}else:")
                        out.extend(render(st.no, depth + 4))
            return out

        return "\n".join(render(self.statements, indent))

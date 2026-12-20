"""Emit one integrated guess. Use direct arithmetic at every graph size."""

from .arithmetic import OPS
from textwrap import indent

HELPERS = """
@internal
@pure
def _m5(xa: int256, xb: int256) -> int256:
    return xa * xb // 10**21

@internal
@pure
def _d5(xa: int256, xb: int256) -> int256:
    return xa * 10**21 // xb

@internal
@pure
def _s5(xa: int256) -> int256:
    return convert(isqrt(convert(xa * 10**21, uint256)), int256)
"""

CUBE = """
@internal
@pure
def _c5(xa: int256) -> int256:
    if xa == 0:
        return 0
    nn: uint256 = convert(abs(xa), uint256)
    sc: uint256 = 10**14
    for jj: uint256 in range(15):
        if nn <= max_value(uint256) // (sc * sc * sc):
            break
        sc = sc // 10
    nn = nn * sc * sc * sc
    root5: uint256 = 1 << ((self._snekmate_log_2(nn, False) + 3) // 3)
    for jj: uint256 in range(12):
        nxt: uint256 = (2 * root5 + nn // root5 // root5) // 3
        if nxt >= root5:
            break
        root5 = nxt
    out5: int256 = convert(root5 * (10**14 // sc), int256)
    return -out5 if xa < 0 else out5
"""
CARD = """
@internal
@pure
def _card5(xa: int256, xb: int256) -> int256:
    disc5: int256 = self._m5(xb, xb) + self._m5(self._m5(xa, xa), xa)
    if disc5 >= 0:
        tt: int256 = self._c5(abs(xb) + self._s5(disc5))
        if tt == 0:
            return 0
        vv: int256 = tt - self._d5(xa, tt)
        return -vv if xb < 0 else vv
    rr: int256 = self._s5(-xa)
    target5: int256 = self._d5(xb, self._m5(-xa, rr))
    lo5: int256 = 5 * 10**20
    hi5: int256 = 10**21
    for jj: uint256 in range(72):
        mm: int256 = (lo5 + hi5) // 2
        if self._m5(mm, 4 * self._m5(mm, mm) - 3 * 10**21) < target5:
            lo5 = mm
        else:
            hi5 = mm
    return self._m5(2 * rr, hi5)
"""

FORM = {
    "add": "{a} + {b}",
    "sub": "{a} - {b}",
    "mul": "self._m5({a}, {b})",
    "div": "self._d5({a}, {b})",
    "sqrt": "self._s5({a})",
    "cube": "self._c5({a})",
    "abs": "abs({a})",
    "positive": "max(0, {a})",
    "sign": "-{b} if {a} < 0 else {b}",
    "sec": "0 if {a} == 0 else self._d5({a}, {b})",
    "card": "self._card5({a}, {b})",
}
INPUT = {
    "alpha": "convert(ANN, int256) * 10**17",
    "gamma": "convert(gamma, int256) * 1000",
    "ratio": "convert(S * 10**21 // mg_l, int256)",
    "prior": "convert(K0_prev, int256) * 1000",
}


def program(graph):
    lines = []
    for i, (op, a, b) in enumerate(graph.nodes):
        expr = (
            FORM[op].format(a=f"mg_v{a}", b=f"mg_v{b}")
            if op in OPS
            else INPUT.get(op, str(a))
        )
        lines.append(f"mg_v{i}: int256 = {expr}")
    lines.append(f"D = mg_l * convert(mg_v{graph.output}, uint256) // 10**21")
    return (
        "    mg_l: uint256 = 2 * isqrt(x[0] * x[1])\n    D = mg_l\n    if S != mg_l:\n"
        + indent("\n".join(lines), "        ")
    )


def emit(graph, base):
    # Benchmark only D. Drop unrelated y solvers and calculate_F to leave
    # room for straight-line arithmetic under the runtime bytecode limit.
    if "def _newton_y(" in base:
        base = (
            base[: base.rindex("@internal", 0, base.index("def _newton_y("))]
            + base[base.index("struct Result:") :]
        )
    start = base.index("\n", base.index("    ret_obj: Result = Result(")) + 1
    end = base.index("    ret_obj.D0 = D", start)
    ops = {node[0] for node in graph.nodes}
    extra = (
        HELPERS
        + (CUBE if ops & {"card", "cube"} else "")
        + (CARD if "card" in ops else "")
    )
    return base[:start] + program(graph) + "\n\n" + base[end:] + extra

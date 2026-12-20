"""Emit one integrated guess. Use a packed program for long arithmetic graphs."""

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
    # Renumber leaves first. Instructions only reference earlier entries.
    leaves = [i for i, t in enumerate(graph.nodes) if t[0] not in OPS]
    ops = [i for i, t in enumerate(graph.nodes) if t[0] in OPS]
    index = {i: j for j, i in enumerate(leaves + ops)}
    n = len(index)
    compact = len(ops) > 150
    name = lambda i: f"mg_v[{i}]" if compact else f"mg_v{i}"
    lines = [f"mg_v: int256[{n}] = empty(int256[{n}])"] if compact else []
    decl = "" if compact else ": int256"
    for i in leaves:
        op, a, _ = graph.nodes[i]
        lines.append(f"{name(index[i])}{decl} = {INPUT.get(op, str(a))}")
    instructions = bytearray()
    for i in ops:
        op, a, b = graph.nodes[i]
        if compact:
            instructions += (
                bytes([OPS.index(op)])
                + index[a].to_bytes(2, "big")
                + index[b].to_bytes(2, "big")
            )
        else:
            lines.append(
                f"{name(index[i])}: int256 = "
                + FORM[op].format(a=name(index[a]), b=name(index[b]))
            )
    if compact:
        payload = "".join(f"\\x{b:02x}" for b in instructions)
        lines.extend(
            [
                f'mg_prog: Bytes[{len(instructions)}] = b"{payload}"',
                f"for mg_i: uint256 in range({len(ops)}):",
                "    mg_inst: uint256 = convert(slice(mg_prog, 5 * mg_i, 5), uint256)",
                "    mg_op: uint256 = mg_inst >> 32",
                "    mg_a: int256 = mg_v[(mg_inst >> 16) & 65535]",
                "    mg_b: int256 = mg_v[mg_inst & 65535]",
                "    mg_y: int256 = 0",
            ]
        )
        choices = [op for op in OPS if any(t[0] == op for t in graph.nodes)]
        for j, op in enumerate(choices):
            lines.append(
                ("    if" if not j else "    elif") + f" mg_op == {OPS.index(op)}:"
            )
            lines.append("        mg_y = " + FORM[op].format(a="mg_a", b="mg_b"))
        lines.append(f"    mg_v[mg_i + {len(leaves)}] = mg_y")
    lines.append(f"D = mg_l * convert({name(index[graph.output])}, uint256) // 10**21")
    return (
        "    mg_l: uint256 = 2 * isqrt(x[0] * x[1])\n    D = mg_l\n    if S != mg_l:\n"
        + indent("\n".join(lines), "        ")
    )


def emit(graph, base):
    start = base.index("\n", base.index("    ret_obj: Result = Result(")) + 1
    end = base.index("    ret_obj.D0 = D", start)
    ops = {node[0] for node in graph.nodes}
    extra = (
        HELPERS
        + (CUBE if ops & {"card", "cube"} else "")
        + (CARD if "card" in ops else "")
    )
    return base[:start] + program(graph) + "\n\n" + base[end:] + extra

"""Interpret only the emitted guess block from the bundled integrated backend.

No eval or execution of input text. Unsupported syntax stops the search.
"""

import ast
import hashlib
import operator
from math import isqrt
from textwrap import dedent
from .ir import U, U_MAX, convert, trunc, cbrt, scaled_rad

I, V = "int256", "uint256"
THRESHOLD = 115792089237316195423570985008687907853269


def host_root(x):
    scale = 1 if x >= THRESHOLD * U else U if x >= THRESHOLD else U * U
    xx = x * scale & U_MAX
    power, rem = divmod(max(0, xx.bit_length() - 1), 3)
    a = (1 << power) * 1260**rem // 1000**rem
    for _ in range(7):
        square = a * a & U_MAX
        a = ((2 * a + (xx // square if square else 0)) & U_MAX) // 3
    return (a * {1: 10**12, U: 10**6, U * U: 1}[scale]) & U_MAX


def helper(name, args):
    if name == "_cbrt":
        return host_root(*args), V
    if name == "_gs_cbrt":
        if args[0] < 0:
            raise ArithmeticError
        return cbrt(*args), I
    if name == "_gs_md":
        a, b, d = args
        q = convert(trunc(a, d), I)
        term = convert(q * b, I)
        product = convert((a - q * d) * b, I)
        return convert(term + convert(trunc(product, d), I), I), I
    if name in ("_gs_matched", "_gs_cardano"):
        q, p = args
        if q < 0:
            raise ArithmeticError
        convert(abs(p), I)
        rad, shift = scaled_rad(q, p)
        if name == "_gs_matched":
            root = convert((cbrt(convert(rad, I)) << (2 * shift)) & U_MAX, I)
            return trunc(q, root), I
        extra = convert((isqrt(rad) << (3 * shift)) & U_MAX, I)
        return cbrt(convert(q + extra, I)), I
    raise ValueError(f"Unknown helper {name}")


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: trunc,
    ast.Mod: lambda a, b: a - trunc(a, b) * b,
    ast.Pow: operator.pow,
    ast.LShift: lambda a, b: (a << b) & U_MAX,
    ast.RShift: operator.rshift,
}
CMP = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def binary(op, left, right):
    a, kind = left
    b, other = right
    kind = kind or other
    value = OPS[type(op)](a, b)
    return (convert(value, kind) if kind else value), kind


def expr(n, env):
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.Constant):
        return n.value, None
    if (
        isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and n.value.id == "x"
    ):
        return env["x"][n.slice.value], V
    if isinstance(n, ast.BinOp):
        return binary(n.op, expr(n.left, env), expr(n.right, env))
    if isinstance(n, ast.UnaryOp):
        a, t = expr(n.operand, env)
        if isinstance(n.op, ast.Not):
            return not a, "bool"
        if isinstance(n.op, ast.USub):
            return (convert(-a, t) if t else -a), t
    if isinstance(n, ast.Compare) and len(n.ops) == 1:
        return CMP[type(n.ops[0])](
            expr(n.left, env)[0], expr(n.comparators[0], env)[0]
        ), "bool"
    if isinstance(n, ast.BoolOp):
        test = all if isinstance(n.op, ast.And) else any
        return test(expr(v, env)[0] for v in n.values), "bool"
    if isinstance(n, ast.Call):
        name = n.func
        if isinstance(name, ast.Name) and name.id == "convert":
            kind = n.args[1].id
            return convert(expr(n.args[0], env)[0], kind), kind
        values = [expr(v, env) for v in n.args]
        args = [a for a, _ in values]
        if isinstance(name, ast.Attribute) and name.value.id == "self":
            return helper(name.attr, args)
        if name.id == "isqrt":
            return isqrt(*args), V
        if name.id in ("min", "max"):
            return (min if name.id == "min" else max)(args), next(
                (t for _, t in values if t), None
            )
        if name.id == "unsafe_mul":
            return (args[0] * args[1]) & U_MAX, V
        if name.id == "unsafe_div":
            return (args[0] // args[1] if args[1] else 0), V
    raise ValueError(f"Unsupported generated expression {ast.dump(n)}")


def run(nodes, env):
    for n in nodes:
        if isinstance(n, ast.If):
            run(n.body if expr(n.test, env)[0] else n.orelse, env)
            continue
        if isinstance(n, ast.AnnAssign):
            name, t = n.target.id, n.annotation.id
            val = expr(n.value, env)[0]
        elif isinstance(n, ast.Assign):
            name = n.targets[0].id
            t = env[name][1]
            val = expr(n.value, env)[0]
        elif isinstance(n, ast.AugAssign):
            name = n.target.id
            t = env[name][1]
            val = binary(n.op, env[name], expr(n.value, env))[0]
        else:
            raise ValueError(f"Unsupported generated statement {ast.dump(n)}")
        env[name] = (val if t == "bool" else convert(val, t)), t


def block(source):
    start = source.index("\n", source.index("    ret_obj: Result = Result(")) + 1
    return ast.parse(
        dedent(source[start : source.index("    ret_obj.D0 = D", start)])
    ).body


def evaluate(nodes, row):
    a, g, x, y, k = row
    env = {
        "ANN": (a, V),
        "gamma": (g, V),
        "x": (max(x, y), min(x, y)),
        "S": (x + y, V),
        "D": (0, V),
        "K0_prev": (k, V),
    }
    try:
        run(nodes, env)
    except ArithmeticError:
        return None
    return env["D"][0]


def digest(values):
    # Distinguish zero, missing/reverted, and all possible uint256 values.
    h = hashlib.sha256()
    for value in values:
        h.update(b"R" if value is None else b"D" + value.to_bytes(32, "big"))
    return h.hexdigest()

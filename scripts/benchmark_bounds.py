"""Read integer Vyper constants without executing source code."""

import ast
import operator
import re
from math import isqrt
from pathlib import Path

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
DECL = re.compile(
    r"^([A-Za-z_]\w*)\s*:\s*(?:public\s*\(\s*)?constant\s*\(\s*uint256\s*\)\s*\)?\s*=\s*(.+)$"
)
REQUIRED = ("MIN_A", "MAX_A", "MIN_GAMMA", "MAX_GAMMA", "MAX_GAMMA_SMALL")


def read_bounds(path: Path):
    expressions = {}
    for line in path.read_text().splitlines():
        match = DECL.fullmatch(line.split("#", 1)[0].strip())
        if match:
            name, expr = match.groups()
            if name in expressions:
                raise ValueError(f"Duplicate constant: {name}")
            expressions[name] = expr
    values = {}
    active = set()

    def resolve(name):
        if name in values:
            return values[name]
        if name in active:
            raise ValueError(f"Cyclic constant: {name}")
        if name not in expressions:
            raise ValueError(f"Missing integer constant: {name}")
        active.add(name)
        value = evaluate(ast.parse(expressions[name], mode="eval").body)
        active.remove(name)
        values[name] = value
        return value

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = node.value
        elif isinstance(node, ast.Name):
            value = resolve(node.id)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)) and right > 256:
                raise ValueError("Unsupported exponent or shift")
            value = OPS[type(node.op)](left, right)
        else:
            raise ValueError(f"Unsupported constant expression: {ast.dump(node)}")
        if not 0 <= value < 2**256:
            raise ValueError("uint256 constant out of range")
        return value

    bounds = {name: resolve(name) for name in REQUIRED}
    if not (
        0 < bounds["MIN_A"] <= bounds["MAX_A"]
        and 0 < bounds["MIN_GAMMA"] <= bounds["MAX_GAMMA_SMALL"] <= bounds["MAX_GAMMA"]
    ):
        raise ValueError(f"Invalid bounds: {bounds}")
    return bounds


def grid(bounds):
    a, b = bounds["MIN_A"], bounds["MAX_A"]
    g, h = bounds["MIN_GAMMA"], bounds["MAX_GAMMA"]
    return (
        sorted({a, isqrt(a * b), b}),
        sorted({g, isqrt(g * h), bounds["MAX_GAMMA_SMALL"], h}),
    )

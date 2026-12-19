"""Vyper 0.4.1 helpers. Exact integer roots; dynamic degree-aware rescaling."""

CBRT = """
@internal
@pure
def _gs_cbrt(n: int256) -> int256:
    assert n >= 0
    if n == 0:
        return 0
    # Upper initial bound using bit length. Newton descends monotonically.
    v: uint256 = convert(n, uint256)
    bits: uint256 = 1
    t: uint256 = v
    for j: uint256 in range(8):
        shift_g: uint256 = 128 >> j
        if (t >> shift_g) > 0:
            t = t >> shift_g
            bits += shift_g
    a: uint256 = 1 << ((bits + 2) // 3)
    for j: uint256 in range(10):
        next_a: uint256 = (2 * a + v // a // a) // 3
        if next_a >= a:
            return convert(a, int256)
        a = next_a
    assert a <= v // a // a and (a + 1) > v // (a + 1) // (a + 1)
    return convert(a, int256)
"""
RAD = """
@internal
@pure
def _gs_rad(q: int256, p: int256) -> (uint256, uint256):
    assert q >= 0
    qa: uint256 = convert(q, uint256)
    pa: uint256 = convert(abs(p), uint256)
    shift_g: uint256 = 0
    for j: uint256 in range(86):
        if (qa >> (3 * shift_g)) < 2**125 and (pa >> (2 * shift_g)) < 2**83:
            break
        shift_g += 1
    qs: uint256 = qa >> (3 * shift_g)
    ps: uint256 = pa >> (2 * shift_g)
    p3: uint256 = ps * ps * ps
    q2: uint256 = qs * qs
    if p < 0:
        return q2 - min(q2, p3), shift_g
    return q2 + p3, shift_g
"""
MATCHED = """
@internal
@pure
def _gs_matched(k: int256, b: int256) -> int256:
    rad: uint256 = 0
    shift_g: uint256 = 0
    rad, shift_g = self._gs_rad(k, b)
    root: uint256 = convert(self._gs_cbrt(convert(rad, int256)), uint256) << (2 * shift_g)
    return k // convert(root, int256)
"""
CARDANO = """
@internal
@pure
def _gs_cardano(q: int256, p: int256) -> int256:
    rad: uint256 = 0
    shift_g: uint256 = 0
    rad, shift_g = self._gs_rad(q, p)
    return self._gs_cbrt(q + convert(isqrt(rad) << (3 * shift_g), int256))
"""
MD = """
@internal
@pure
def _gs_md(a: int256, b: int256, d: int256) -> int256:
    q: int256 = a // d
    r: int256 = a % d
    return q * b + r * b // d
"""


def helpers(required: set[str]) -> str:
    root = bool(required & {"cbrt", "matched", "cardano"})
    return (
        ("\n" + CBRT if root else "")
        + (RAD if required & {"matched", "cardano"} else "")
        + (MATCHED if "matched" in required else "")
        + (CARDANO if "cardano" in required else "")
        + (MD if "md" in required else "")
    )

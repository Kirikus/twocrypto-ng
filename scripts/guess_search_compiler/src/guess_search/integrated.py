"""Opt2: stage-based lowering for the guarded two-coin solver.

No legacy IDs, manual source, or per-contract snapshots are compiler inputs.
Use the host's scaled cube root and its rounding policy. Other targets keep
the general signed backend. Arithmetic remains checked except for the product
of guarded balances and the explicitly modular previous-state formula.
"""
from .native import build, cube_seed
from .ir import Program
from .codegen import render, source
from textwrap import indent


def root(value, name="gs_n"):
    return [
        f"{name}: uint256 = self._cbrt({value}) // 10**12",
        f"if {name} > {value} // ({name} * {name}):",
        f"    {name} -= 1",
    ]


def discriminant(signed):
    # Find the smallest multiple of four meeting BOTH bit-width bounds.
    # Test the original unscaled magnitudes at constant shifts. Match the
    # legacy truncation point of p^3. The guard bounds imply <=7 increments.
    # The seventh increment always suffices for the research bounds.
    # Emit increasing constant thresholds, avoiding dynamic products,
    # shifts and loop jumps for the common small-magnitude case.
    lines = ["gs_shift: uint256 = 0"]
    for shift in range(0, 28, 4):
        branch = "if" if shift == 0 else "elif"
        lines += [f"{branch} gs_q < 2**{126 + 3*shift} and gs_pc < 2**{84 + 2*shift}:",
                  f"    gs_shift = {shift}"]
    lines += ["else:", "    gs_shift = 28"]
    lines += [
        "gs_qs: uint256 = gs_q >> (3 * gs_shift)",
        "gs_cube: uint256 = ((gs_pc * gs_pc) >> (6 * gs_shift)) * gs_pc",
        "gs_disc: uint256 = gs_qs * gs_qs",
    ]
    if signed:
        lines += ["if gs_neg:", "    gs_disc -= min(gs_disc, gs_cube)",
                  "else:", "    gs_disc += gs_cube"]
    else:
        lines.append("gs_disc += gs_cube")
    return lines


def seed_code(seed, full):
    if seed in ("dominant", "rational", "two_point"):
        # Reuse existing symbolic stage lowering. All operands are positive
        # here, including b - m*g because m*g <= b/2.
        stage = Program()
        cube_seed(stage, seed, full)
        return root("gs_k") + [f"{a.name}: uint256 = {a.expr}"
                               for a in stage.statements if a.name != "gs_n"]
    matched = seed == "matched"
    shifted = full and seed == "cardano"
    if matched:
        out = ["gs_q: uint256 = gs_k", "gs_pc: uint256 = gs_b"]
    elif shifted:
        out = ["gs_q: uint256 = (gs_k + gs_lam * gamma // 3 + 2 * gamma**3 // 27) // 2",
               "gs_neg: bool = 3 * gs_lam < 2 * gamma * gamma",
               "gs_pc: uint256 = (max(3 * gs_lam, 2 * gamma * gamma) - min(3 * gs_lam, 2 * gamma * gamma)) // 18"]
    else:
        out = ["gs_q: uint256 = gs_k // 2",
               "gs_pc: uint256 = " + ("gs_b // 3" if full else "gs_lam // 6")]
    out += discriminant(shifted)
    if matched:
        return out + root("gs_disc") + ["gs_z: uint256 = gs_k // (gs_n << (2 * gs_shift))"]
    out += ["gs_rad: uint256 = gs_q + (isqrt(gs_disc) << (3 * gs_shift))"]
    out += root("gs_rad") + ["gs_z: uint256 = gs_n"]
    quotient = "(gs_pc + gs_n - 1) // gs_n" if seed == "cardano_ceil" else "gs_pc // gs_n"
    sub = f"gs_z -= min(gs_z, {quotient})"
    if shifted:
        out += ["if gs_neg:", "    gs_z += gs_pc // gs_n", "else:", "    " + sub,
                "gs_z -= min(gs_z, 2 * gamma // 3)"]
    else:
        out.append(sub)
    if seed == "cardano_rearranged":
        out.append("gs_z = 2 * gs_k // (gs_lam + 2 * gs_z * gs_z)")
    return out


def correction(z, a, b, magnitude):
    # Explicit magnitude and direction instead of signed residual arithmetic.
    return [f"if {a} >= {b}:", f"    {z} += " + magnitude.format(diff=f"({a} - {b})"),
            "else:", f"    {z} -= " + magnitude.format(diff=f"({b} - {a})")]


def refine(kind):
    if kind == "none":
        return []
    deriv = "3 * gs_z * gs_z + 4 * gamma * gs_z + gs_b"
    if kind == "newton":
        return [f"gs_z = (gs_k + 2 * gs_z * gs_z * (gs_z + gamma)) // ({deriv})"]
    assert kind == "halley"
    out = ["gs_left: uint256 = gs_z * (gs_z * gs_z + 2 * gamma * gs_z + gs_b)",
           f"gs_fp: uint256 = {deriv}"]
    for branch, diff, op in (("if gs_left > gs_k:", "gs_left - gs_k", "-"),
                             ("else:", "gs_k - gs_left", "+")):
        out += [branch, f"    gs_diff: uint256 = {diff}",
                f"    gs_z {op}= gs_diff // (gs_fp {op} gs_diff * (3 * gs_z + 2 * gamma) // gs_fp)"]
    return out


def finish(spec):
    rec = spec.reconstruction
    if spec.refinement == "newton" or (rec == "quadratic" and spec.seed == "rational"):
        out = ["gs_v: uint256 = U + gs_z // 2"]
        if rec == "quadratic":
            out.append("gs_v += gs_z * gs_z // (8 * U)")
        if spec.refinement == "newton":
            out += ["gs_w: uint256 = gs_v - 10**36 // gs_v",
                    "gs_hv: uint256 = gs_w + gamma * gs_v // U",
                    "gs_der: uint256 = (U + 10**54 // (gs_v * gs_v)) * gs_hv * (2 * gs_w + gs_hv) // U",
                    "gs_der += 2 * gamma * gs_w * gs_hv // U + gs_lam",
                    "gs_v = (gs_v * gs_der + gs_k + gs_lam * U - gs_lam * gs_v - gs_w * gs_hv * gs_hv) // gs_der"]
        return out + ["D = 2 * gs_r * gs_v // U"]
    if rec == "inverse":
        return ["D = gs_r * (gs_z + isqrt(gs_z * gs_z + 4 * 10**36)) // U"]
    out = []
    if rec == "quadratic":
        out.append("gs_z += gs_z * gs_z // (4 * U)")
    elif rec in ("positive", "corrected"):
        out += ["gs_sq: uint256 = gs_z * gs_z", "gs_g2: uint256 = gamma * gamma",
                "gs_den: uint256 = 3 * gs_sq + 4 * gamma * gs_z + " +
                ("gs_g2 + gs_lam // 2" if spec.seed == "cardano" else "gs_b"),
                "gs_scale: uint256 = 3 * gs_sq // (4 * U)"]
        if rec == "positive":
            out.append("gs_z += gs_scale * gs_sq // gs_den")
        else:
            out += correction("gs_z", "gs_sq", "gs_g2", "gs_scale * {diff} // gs_den")
    elif rec == "damped":
        out.append("gs_z += 3 * gs_z * gs_z * gs_z // ((12 * gs_z + 16 * gamma) * U + 3 * gs_lam)")
    else:
        assert rec == "linear"
    return out + ["D += gs_r * gs_z // U"]


def cubic(spec):
    full = spec.equation == "full_cubic"
    stages = seed_code(spec.seed, full) + refine(spec.auxiliary) + finish(spec)
    if any("gs_b" in line for line in stages):
        stages.insert(0, "gs_b: uint256 = " + ("gamma * gamma + " if full else "") + "gs_lam // 2")
    import re
    inner = re.sub(r"\bgs_g\b", "gamma", "\n".join(stages))
    inner = re.sub(r"\bU\b", "10**18", inner)
    return """    gs_r: uint256 = isqrt(unsafe_mul(x[0], x[1]))
    D = 2 * gs_r
    gs_lam: uint256 = ANN * gamma * gamma // 10000
    gs_prod: uint256 = (S - D) * gs_lam
    gs_k: uint256 = gs_prod // D * 10**18 + gs_prod % D * 10**18 // D
    if gs_k > 0:
""" + indent(inner, "        ")


def render_integrated(spec, base):
    import re
    program = build(spec)
    normal = render(program, "integrated", base)
    if not all(x in base for x in ("def _cbrt(x: uint256)", "if x[0] < x[1]:",
                                   "x[0] < 10**15 * 10**18 + 1")):
        raise ValueError("Opt2 needs the supplied guarded two-coin host and scaled _cbrt")
    if (spec.final_equation != "cleared" and
            spec.equation in ("full_cubic", "reduced_cubic") and
            spec.seed in ("two_point", "rational", "matched", "dominant", "cardano",
                          "cardano_ceil", "cardano_modified", "cardano_rearranged") and
            spec.refinement in ("none", "newton") and
            (spec.refinement == "none" or spec.reconstruction in ("linear", "quadratic")) and
            (spec.auxiliary == "none" or full_supported(spec))):
        body = cubic(spec)
    elif spec.seed == "ASYMPTOTIC":
        body = source(program).split("    D = S * convert(")[0].rstrip()
        body += "\n" + indent("\n".join(root("gs_rad") + ["D = S * gs_n // 10**18"]), "    ")
    else:
        if program.helpers:
            return normal
        body = source(program).replace("x[0] * x[1]", "unsafe_mul(x[0], x[1])")
        body = body.replace("gamma * 1 // 2", "gamma // 2")
        body = re.sub(r"    gs_r: uint256 = isqrt\(unsafe_mul\(x\[0\], x\[1\]\)\)\n    D = 2 \* gs_r$",
                      "    D = 2 * isqrt(unsafe_mul(x[0], x[1]))", body)
    # Fold single-use product/root locals and adjacent D updates. The
    # second assignment must consume D exactly once as its left operand.
    body = body.replace("x[0] * x[1]", "unsafe_mul(x[0], x[1])")
    for name in ("gs_p", "gs_r"):
        decl = re.search(rf"^    {name}: uint256 = (.+)$", body, re.M)
        if decl and len(re.findall(rf"\b{name}\b", body)) == 2:
            expr = decl[1]
            if expr.startswith(("unsafe_mul(", "isqrt(")):
                rest = body[:decl.start()] + body[decl.end()+1:]
                body = re.sub(rf"\b{name}\b", expr, rest)
    body = re.sub(r"^    D = (S(?: - [^\n]+)?|2 \* gs_r)\n    D = D ([+-]) ",
                  r"    D = \1 \2 ", body, flags=re.M)
    start = base.index("\n", base.index("    ret_obj: Result = Result(")) + 1
    if spec.seed == "ASYMPTOTIC":
        unit = str(10**18)
        body = body.replace(f"({unit} + gamma) * ({unit} + gamma)", "(10**18 + gamma)**2")
        body = body.replace(f"* {unit} * {unit}", "* 10**36")
    return base[:start] + "\n" + body + "\n\n" + base[base.index("    ret_obj.D0 = D", start):]


def full_supported(spec):
    return spec.equation == "full_cubic" and spec.seed in ("matched", "rational", "two_point")

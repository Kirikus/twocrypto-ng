"""Stages for contract-native lowering.

Each operation is a reusable scaled formula. The symbolic registry selects the
stages; this backend preserves useful polynomial degrees instead of expanding
everything to WAD. No fallback on arithmetic errors is inserted.
"""

from dataclasses import dataclass
from itertools import product

from .ir import Program, Set, U
from .engine import enumerate_candidates


@dataclass(frozen=True)
class Spec:
    name: str
    equation: str
    seed: str
    auxiliary: str = "none"
    reconstruction: str = "identity"
    refinement: str = "none"
    legacy: str | None = None
    final_equation: str | None = None


# Mapping is to the current contract registry, not the old paper IDs.
LEGACY = {
    "normalized_lower_none_identity_none": "ORIGINAL",
    "normalized_upper_none_identity_none": "SUM",
    "full_cubic_linear_none_linear_none": "C1",
    "full_cubic_dominant_none_linear_none": "DOMINANT",
    "full_cubic_dominant_none_inverse_none": "NU",
    "full_cubic_matched_none_linear_none": "MATCHED",
    "full_cubic_matched_newton_linear_none": "MATCHED_CORRECTED",
    "full_cubic_rational_none_linear_none": "RATIONAL_CUBIC",
    "full_cubic_rational_newton_quadratic_none": "RATIONAL_NEWTON",
    "full_cubic_rational_none_linear_newton": "TANGENT_LINEAR",
    "full_cubic_rational_none_quadratic_newton": "TANGENT_QUADRATIC",
    "full_cubic_rational_newton_quadratic_newton": "TANGENT_REFINED",
    "full_cubic_two_point_none_linear_none": "PADE_TWO_POINT",
    "full_cubic_two_point_halley_linear_none": "PADE_TWO_POINT_HALLEY",
    "full_cubic_two_point_halley_corrected_none": "PADE_TWO_POINT_CORRECTED",
    "reduced_cubic_cardano_none_linear_none": "CARDANO",
    "reduced_cubic_cardano_ceil_none_linear_none": "CARDANO_CEIL",
    "reduced_cubic_cardano_rearranged_none_linear_none": "CARDANO_REARRANGED",
    "full_cubic_cardano_modified_none_linear_none": "CARDANO_MODIFIED",
    "full_cubic_cardano_none_linear_none": "FULL_CUBIC_LINEAR",
    "full_cubic_cardano_none_inverse_none": "FULL_CUBIC_EXACT",
    "full_cubic_cardano_none_quadratic_none": "FULL_CUBIC_QUADRATIC",
    "full_cubic_cardano_none_corrected_none": "FULL_CUBIC_CORRECTED",
    "full_cubic_cardano_none_positive_none": "FULL_CUBIC_POSITIVE",
    "full_cubic_cardano_none_damped_none": "FULL_CUBIC_DAMPED",
}
# Manual CARDANO receives the subtraction in a shared block before reconstruction.

# Reference identifiers from the supplied registry (no generation dependency).
LEGACY_IDS = {
    name: i
    for i, name in enumerate(
        (
            "BASELINE",
            "ORIGINAL",
            "SUM",
            "A",
            "B",
            "C_OLD",
            "C",
            "C1",
            "S_ANCHORED",
            "P_ANCHORED",
            "S_ANCHORED_EXACT",
            "P_ANCHORED_EXACT",
            "S_ANCHORED_MIXED",
            "MINE",
            "K0",
            "PADE",
            "QUADRATIC",
            "ARITHMETIC_EXPANSION",
            "ASYMPTOTIC",
            "DOMINANT",
            "NU",
            "MATCHED",
            "MATCHED_CORRECTED",
            "CARDANO",
            "CARDANO_MODIFIED",
            "FULL_CUBIC_LINEAR",
            "FULL_CUBIC_EXACT",
            "RATIONAL_CUBIC",
            "RATIONAL_NEWTON",
            "TANGENT_LINEAR",
            "TANGENT_QUADRATIC",
            "TANGENT_REFINED",
            "FULL_CUBIC_QUADRATIC",
            "FULL_CUBIC_CORRECTED",
            "FULL_CUBIC_POSITIVE",
            "FULL_CUBIC_DAMPED",
            "CARDANO_CEIL",
            "CARDANO_REARRANGED",
            "PADE_21",
            "PADE_12",
            "PADE_22",
            "PADE_SAFE_22_B",
            "PADE_SAFE_22",
            "PADE_SAFE_22_3B",
            "PADE_SAFE_22_3B_C",
            "PADE_TWO_POINT",
            "PADE_TWO_POINT_HALLEY",
            "PADE_TWO_POINT_CORRECTED",
        ),
        1,
    )
}


def specs():
    for c in enumerate_candidates():
        yield Spec(
            c.name,
            c.equation,
            c.seed,
            c.auxiliary,
            c.reconstruction,
            c.refinement,
            LEGACY.get(c.name),
        )
    # Extend the existing grammar with the actual full cubic solution and
    # reconstruction corrections; include specialized Cardano rounding variants.
    for seed, aux, rec, final in product(
        ("cardano",),
        ("none", "newton", "halley"),
        ("linear", "inverse", "quadratic", "corrected", "positive", "damped"),
        ("none", "newton", "halley"),
    ):
        name = f"full_cubic_{seed}_{aux}_{rec}_{final}"
        yield Spec(name, "full_cubic", seed, aux, rec, final, LEGACY.get(name))
    for seed, aux, rec, final in [
        ("cardano_term", "none", "linear", "none"),
        ("cardano_ceil", "none", "linear", "none"),
        ("cardano_rearranged", "none", "linear", "none"),
    ]:
        name = f"reduced_cubic_{seed}_{aux}_{rec}_{final}"
        yield Spec(name, "reduced_cubic", seed, aux, rec, final, LEGACY.get(name))
    for seed, aux, rec in [
        ("cardano_modified", "none", "linear"),
        ("two_point", "halley", "corrected"),
    ]:
        name = f"full_cubic_{seed}_{aux}_{rec}_none"
        yield Spec(name, "full_cubic", seed, aux, rec, "none", LEGACY[name])
    yield from legacy_specs()


def legacy_specs():
    # These are additional mathematical families, not aliases to the cubic.
    for method in (
        "A",
        "B",
        "C_OLD",
        "C",
        "S_ANCHORED",
        "P_ANCHORED",
        "S_ANCHORED_EXACT",
        "P_ANCHORED_EXACT",
        "S_ANCHORED_MIXED",
        "MINE",
        "K0",
        "PADE",
        "QUADRATIC",
        "ARITHMETIC_EXPANSION",
        "ASYMPTOTIC",
        "PADE_21",
        "PADE_12",
        "PADE_22",
        "PADE_SAFE_22_B",
        "PADE_SAFE_22",
        "PADE_SAFE_22_3B",
        "PADE_SAFE_22_3B_C",
    ):
        yield Spec("legacy_" + method.lower(), "legacy", method, legacy=method)


def cubic_inputs(p: Program, full: bool):
    p.let("gs_lam", "convert(ANN, int256) * gs_g * gs_g // M")
    # Decomposed muldiv avoids multiplying balance * lambda * U all at once.
    p.let("gs_prod", "convert(S - D, int256) * gs_lam")
    p.let("gs_k", "gs_prod // gs_l * U + gs_prod % gs_l * U // gs_l")
    p.let("gs_b", "gs_g * gs_g + gs_lam // 2" if full else "gs_lam // 2")


def cube_seed(p: Program, seed: str, full: bool):
    let = p.let
    if seed == "linear":
        let("gs_z", "gs_k // gs_b")
    elif seed == "matched":
        p.helpers.add("matched")
        let("gs_z", "gs_matched(gs_k, gs_b)")
    elif seed in ("dominant", "rational", "two_point"):
        p.helpers.add("cbrt")
        let("gs_n", "gs_cbrt(gs_k)")
        if seed == "dominant":
            let("gs_z", "gs_n")
        elif seed == "rational":
            let(
                "gs_z",
                "gs_k // (gs_n * gs_n + gs_b"
                + (" + 2 * gs_g * gs_n // 3" if full else "")
                + ")",
            )
        else:
            let("gs_m", "2 * gs_g * gs_b // (3 * gs_b + 4 * gs_g * gs_g)")
            let("gs_p0", "2 * (gs_b - gs_m * gs_g) // 3")
            let("gs_n2", "gs_n * gs_n + gs_m * gs_n + gs_p0")
            let(
                "gs_z", "gs_k // (gs_b + gs_k * (gs_n + gs_m + 2 * gs_g // 3) // gs_n2)"
            )
    elif seed.startswith("cardano"):
        p.helpers.add("cardano")
        shifted = full and seed != "cardano_modified"
        if shifted:
            let(
                "gs_q",
                "(gs_k + gs_lam * gs_g // 3 + 2 * gs_g * gs_g * gs_g // 27) // 2",
            )
            let("gs_pc", "(3 * gs_lam - 2 * gs_g * gs_g) // 18")
        else:
            let("gs_q", "gs_k // 2")
            let("gs_pc", "gs_b // 3")
        let("gs_t", "gs_cardano(gs_q, gs_pc)")
        if seed == "cardano_term":
            let("gs_z", "gs_t")
        elif seed == "cardano_ceil":
            let("gs_z", "max(0, gs_t - (gs_pc + gs_t - 1) // gs_t)")
        else:
            let("gs_z", "max(0, gs_t - gs_pc // gs_t)")
        if shifted:
            p.set("gs_z", "max(0, gs_z - 2 * gs_g // 3)")
        if seed == "cardano_rearranged":
            p.set("gs_z", "2 * gs_k // (gs_lam + 2 * gs_z * gs_z)")
    else:
        raise ValueError(seed)


def cubic_step(p: Program, method: str, full: bool):
    if method == "none":
        return
    let = p.let
    let("gs_z2", "gs_z * gs_z")
    let("gs_hp", "3 * gs_z2 + gs_b" + (" + 4 * gs_g * gs_z" if full else ""))
    if method == "newton":
        # Algebraically eliminate cancellation in z H' - H.
        p.set(
            "gs_z",
            "(gs_k + 2 * gs_z2 * gs_z"
            + (" + 2 * gs_g * gs_z2" if full else "")
            + ") // gs_hp",
        )
    elif method == "halley":
        let(
            "gs_h",
            "gs_z * (gs_z2 + gs_b"
            + (" + 2 * gs_g * gs_z" if full else "")
            + ") - gs_k",
        )
        let("gs_hpp2", "3 * gs_z" + (" + 2 * gs_g" if full else ""))
        p.helpers.add("md")
        p.set("gs_z", "gs_z - gs_h // (gs_hp - gs_md(gs_h, gs_hpp2, gs_hp))")
    else:
        raise ValueError(method)


def reconstruct(
    p: Program, method: str, full: bool, final: str, quadratic_v: bool = False
):
    let = p.let
    if method == "inverse" and final == "none":
        p.set(
            "D",
            "gs_r * convert(gs_z + convert(isqrt(convert(gs_z * gs_z + 4 * U * U, uint256)), int256), uint256) // U",
        )
        return
    if method in ("corrected", "positive", "damped"):
        if method == "damped":
            p.set(
                "gs_z",
                "gs_z + 3 * gs_z * gs_z * gs_z // ((12 * gs_z + 16 * gs_g) * U + 3 * gs_lam)",
            )
        else:
            let("gs_w2", "gs_z * gs_z")
            let("gs_den", "3 * gs_w2 + 4 * gs_g * gs_z + gs_b")
            let("gs_scale", "3 * gs_w2 // (4 * U)")
            p.set(
                "gs_z",
                "gs_z + gs_scale * (gs_w2"
                + (" - gs_g * gs_g" if method == "corrected" else "")
                + ") // gs_den",
            )
        method = "linear"
    if final == "none":
        if method == "quadratic" and quadratic_v:
            let("gs_v", "U + gs_z // 2 + gs_z * gs_z // (8 * U)")
            p.set("D", "2 * gs_r * convert(gs_v, uint256) // U")
            return
        if method == "quadratic":
            p.set("gs_z", "gs_z + gs_z * gs_z // (4 * U)")
        p.set("D", "D + gs_r * convert(gs_z, uint256) // U")
    else:
        if method == "inverse":
            let(
                "gs_v",
                "(gs_z + convert(isqrt(convert(gs_z * gs_z + 4 * U * U, uint256)), int256)) // 2",
            )
        else:
            let(
                "gs_v",
                "U + gs_z // 2"
                + (" + gs_z * gs_z // (8 * U)" if method == "quadratic" else ""),
            )


def invariant_step(p: Program, method: str, equation: str):
    if method == "none":
        return
    let = p.let
    # F, F', F''/2 are scaled by U³, U², U respectively, so F/F'
    # is a native WAD correction. No independent WAD reciprocals of small F'.
    let("gs_w", "gs_v - U * U // gs_v")
    let("gs_hv", "gs_w + gs_g * gs_v // U")
    let("gs_wp", "U + U * U * U // (gs_v * gs_v)")
    let("gs_f", "gs_w * gs_hv * gs_hv + gs_lam * (gs_v - U) - gs_k")
    let(
        "gs_fp",
        "gs_wp * gs_hv * (2 * gs_w + gs_hv) // U + 2 * gs_g * gs_w * gs_hv // U + gs_lam",
    )
    if method == "halley":
        let("gs_hp2", "gs_wp + gs_g")
        let("gs_wpp", "-2 * U * U * U * U // (gs_v * gs_v * gs_v)")
        let(
            "gs_fpp2",
            "(gs_wpp * gs_hv * gs_hv // 2 + 2 * gs_wp * gs_hv * gs_hp2 + gs_w * gs_hp2 * gs_hp2 + gs_w * gs_hv * gs_wpp) // (U * U)",
        )
        if equation == "cleared":
            p.set("gs_fpp2", "gs_fpp2 + 3 * gs_fp // gs_v + 3 * gs_f // (gs_v * gs_v)")
    if equation == "cleared":
        p.set("gs_fp", "gs_fp + 3 * gs_f // gs_v")
    if method == "newton":
        # Combining into single numerator also matches the unsigned manual
        # tangent's final truncation for positive iterates.
        p.set("gs_v", "(gs_v * gs_fp - gs_f) // gs_fp")
    else:
        p.helpers.add("md")
        p.set("gs_v", "gs_v - gs_f // (gs_fp - gs_md(gs_f, gs_fpp2, gs_fp))")
    p.set("D", "2 * gs_r * convert(gs_v, uint256) // U")


def c1(p):
    p.set("D", "(ANN * S + 4 * M * gs_r) // (ANN + 2 * M)")


def build_raw(spec: Spec) -> Program:
    p = Program()
    if spec.equation == "legacy":
        return legacy_program(spec.seed)
    if spec.name in ("normalized_upper_none_identity_none", "cleared_upper_none_identity_none"):
        p.set("D", "S")
        return p
    p.let("gs_r", "isqrt(x[0] * x[1])", "uint256")
    p.set("D", "2 * gs_r")
    if spec.name in (
        "normalized_lower_none_identity_none",
        "cleared_lower_none_identity_none",
    ):
        return p
    if spec.name in (
        "full_cubic_linear_none_linear_none",
        "normalized_lower_none_identity_newton",
    ):
        c1(p)
        return p
    # Local stage bindings. Balanced state is an exact root (not error fallback).
    q = Program()
    q.let("gs_l", "convert(D, int256)")
    q.let("gs_g", "convert(gamma, int256)")
    full = spec.equation == "full_cubic"
    cubic_inputs(q, full)
    if spec.equation.endswith("cubic"):
        r = Program()
        cube_seed(r, spec.seed, full)
        cubic_step(r, spec.auxiliary, full)
        reconstruct(
            r,
            spec.reconstruction,
            full,
            spec.refinement,
            quadratic_v=spec.seed == "rational",
        )
        invariant_step(r, spec.refinement, spec.final_equation or "normalized")
        q.when("gs_k > 0", r.statements)
        q.helpers.update(r.helpers)
    else:
        q.let("gs_v", "U" if spec.seed == "lower" else "convert(S, int256) * U // gs_l")
        invariant_step(q, spec.refinement, spec.equation)
    p.when("S > D", q.statements)
    p.helpers.update(q.helpers)
    return p


def legacy_program(method: str) -> Program:
    """Explicit additional formula families, with shared setup and coefficients.
    These reproduce named prior methods; they are not discovered automatically.
    """
    p = Program()
    let = p.let
    let("gs_p", "x[0] * x[1]", "uint256")
    let("gs_r", "isqrt(gs_p)", "uint256")
    p.set("D", "2 * gs_r")
    if method in ("A", "B"):
        p.set(
            "D",
            f"(2 * U + gamma * {1 if method == 'A' else 5} // {2 if method == 'A' else 4}) * gs_r // U",
        )
    elif method == "C_OLD":
        p.set(
            "D",
            "(4 * gs_p // S * gs_r * M + ANN * gs_r * S - gs_p * (2 * M + ANN)) // (ANN * S // 4)",
        )
    elif method == "C":
        p.set(
            "D",
            "2 * gs_r * (2 * ANN * (S - gs_r) + 4 * M * gs_r) // (ANN * S + 4 * M * gs_r)",
        )
    elif method.startswith("P_ANCHORED"):
        if method == "P_ANCHORED":
            p.set("D", "D + (S * S - 4 * gs_p) // 4 // gs_r")
        else:
            p.set("D", "D + (S * S - 4 * gs_p) // gs_r * ANN // 8 // (ANN // 2 + M)")
    elif method.startswith("S_ANCHORED"):
        let("gs_gap", "S - 4 * gs_p // S", "uint256")
        if method != "S_ANCHORED":
            p.set("D", "S - gs_gap * M // (2 * M + ANN)")
        else:
            p.set("D", "S")
        if method != "S_ANCHORED_EXACT":
            p.set("D", "D - 2 * gs_gap * gs_gap // S * U // gamma * M // ANN")
    elif method == "MINE":
        p.set("D", "4 * gs_p // S + S // 4")
    elif method == "K0":
        # The previous-state formula uses EVM DIV (zero on zero) and
        # modular scaling. A checked scale can revert at large balances.
        p.set("D", "isqrt(unsafe_mul(unsafe_div(unsafe_mul(4, gs_p), K0_prev), U))")
    elif method in ("PADE", "QUADRATIC"):
        let("gs_delta", "(S - D) * U // D", "uint256")
        let("gs_ag", "U + 2 * M * U // ANN", "uint256")
        let("gs_dg", "M * (3 * U + 8 * U * U // gamma) // ANN", "uint256")
        if method == "PADE":
            p.set("D", "D + (S - D) * U // (gs_ag + gs_dg * gs_delta // gs_ag)")
        else:
            p.set(
                "D",
                "D + 2 * (S - D) * U // (gs_ag + isqrt(gs_ag * gs_ag + 4 * gs_dg * gs_delta))",
            )
    elif method in ("ARITHMETIC_EXPANSION", "ASYMPTOTIC"):
        let("gs_pg", "(4 * gs_p // S) * U // S", "uint256")
        if method == "ARITHMETIC_EXPANSION":
            let("gs_gap", "U - gs_pg", "uint256")
            let("gs_fit", "ANN * gs_pg // M * gamma // (gamma + gs_gap)", "uint256")
            p.set("gs_fit", "gs_fit * gamma // (gamma + gs_gap)")
            p.set("D", "S - S * gs_gap // (2 * U + gs_fit)")
        else:
            let("gs_num", "ANN * gamma * gamma // M * gs_pg", "uint256")
            let("gs_den", "(U + gamma) * (U + gamma)", "uint256")
            let(
                "gs_rad",
                "gs_num // gs_den * U * U + gs_num % gs_den * U * U // gs_den",
                "uint256",
            )
            p.helpers.add("cbrt")
            p.set("D", "S * convert(gs_cbrt(convert(gs_rad, int256)), uint256) // U")
    elif method.startswith("PADE_"):
        local_pade(p, method)
    else:
        raise ValueError(method)
    return p


def local_pade(p, method):
    let = p.let
    let("gs_span", "(S - D) * ANN // (ANN + 2 * M)", "uint256")
    let("gs_xg", "gs_span * U // D", "uint256")
    h = "gs_xg * (8 * U + 3 * gamma) * M // gamma // (ANN + 2 * M)"
    jexpr = "gs_xg * (8 * U * U + gamma * gamma) // (gamma * (8 * U + 3 * gamma))"
    if method.startswith("PADE_SAFE_"):
        n, j = {"PADE_SAFE_22_B": (1, 0), "PADE_SAFE_22": (2, 0),
                "PADE_SAFE_22_3B": (3, 0), "PADE_SAFE_22_3B_C": (3, 1)}[method]
        def linear(a, b):
            return " + ".join(name if k == 1 else f"{k} * {name}"
                              for k, name in ((a, "gs_h"), (b, "gs_j")) if k)
        let("gs_h", h, "uint256")
        let("gs_j", jexpr, "uint256")
        let("gs_num", "U + " + linear(n, j), "uint256")
        let("gs_den", f"gs_num + gs_h + gs_h * ({linear(n-1, j+1)}) // U", "uint256")
        p.set("D", "D + gs_span * gs_num // gs_den")
        return
    let("gs_h", f"convert({h}, int256)")
    let("gs_j", f"convert({jexpr}, int256)")
    if method == "PADE_21":
        let("gs_num", "convert(U, int256) + gs_h - gs_j")
        let("gs_den", "gs_num + gs_h")
    elif method == "PADE_12":
        let("gs_num", "convert(U, int256)")
        let("gs_den", "gs_num + gs_h + gs_h * (gs_j - gs_h) // U")
    elif method == "PADE_22":
        r = Program()
        r.let("gs_gap", "gs_h - gs_j")
        r.let(
            "gs_e",
            "convert(gs_xg * gs_xg * (12 * U - 2 * gamma) // (gamma * (8 * U + 3 * gamma)), int256)",
        )
        r.let("gs_num", "gs_gap + gs_h * (2 * gs_h - 3 * gs_j) // U - gs_e")
        r.let("gs_den", "gs_num + gs_h * (gs_num - gs_gap * gs_gap // U) // U")
        r.set(
            "D",
            "convert(convert(D, int256) + convert(gs_span, int256) * gs_num // gs_den, uint256)",
        )
        p.when("gs_xg > 0", r.statements)
        return
    else:
        raise ValueError(method)
    p.set(
        "D",
        "convert(convert(D, int256) + convert(gs_span, int256) * gs_num // gs_den, uint256)",
    )


def build(spec: Spec) -> Program:
    return build_raw(spec).optimized()

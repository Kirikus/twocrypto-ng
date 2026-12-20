"""Metadata only. Do not simplify real expressions before fixed-point lowering."""

from itertools import product
from .native import Spec, LEGACY, legacy_specs

STEPS = ("none", "newton", "halley")
BASE = ("linear", "dominant", "matched", "rational", "cardano")
SEEDS = {
    "full_cubic": BASE + ("two_point", "cardano_modified"),
    "reduced_cubic": BASE + ("cardano_term", "cardano_ceil", "cardano_rearranged"),
}
RECONSTRUCTIONS = ("linear", "quadratic", "inverse")
CORRECTIONS = ("corrected", "positive", "damped")


def paths():
    for eq, seed, step in product(("normalized", "cleared"), ("lower", "upper"), STEPS):
        name = f"{eq}_{seed}_none_identity_{step}"
        yield Spec(name, eq, seed, "none", "identity", step, LEGACY.get(name))
    for eq, seeds in SEEDS.items():
        recs = RECONSTRUCTIONS + (CORRECTIONS if eq == "full_cubic" else ())
        for seed, aux, rec, step in product(seeds, STEPS, recs, STEPS):
            name = f"{eq}_{seed}_{aux}_{rec}_{step}"
            yield Spec(name, eq, seed, aux, rec, step, LEGACY.get(name))
            if step != "none":
                yield Spec(
                    name + "_cleared",
                    eq,
                    seed,
                    aux,
                    rec,
                    step,
                    final_equation="cleared",
                )
    yield from legacy_specs()


def residual(spec):
    if spec.refinement == "none":
        return "none"
    if spec.equation in SEEDS:
        return spec.final_equation or "normalized"
    return spec.equation

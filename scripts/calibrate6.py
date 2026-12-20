"""Small, independently compiled probes. Never use a trace contract for the gas fit."""

import json
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from hashlib import sha256
from guess_search.arithmetic import OPS, Q
from guess_search.emit5 import HELPERS, CUBE, CARD, program
from guess_search.catalogue import Catalogue
from guess_search.formulas import compile_graph
from solver6 import solve
from deployment import OversizedRuntime, deploy_checked

HEAD = """# pragma version 0.4.1
@external
@pure
def guess(ANN: uint256, gamma: uint256, x: uint256[2], K0_prev: uint256, S: uint256) -> uint256:
"""


def helpers(base, g):
    ops = {o for o, a, b in g.nodes}
    extra = HELPERS
    if ops & {"cube", "card"}:
        extra += CUBE + "\n" + "@internal" + base.split("@internal", 2)[1]
    if "card" in ops:
        extra += CARD
    return extra


def standalone(base, g):
    if g is None:
        return HEAD + "    return 0\n"
    return (
        HEAD
        + "    D: uint256 = 0\n"
        + program(g)
        + "\n    return D\n"
        + helpers(base, g)
    )


def arguments(r):
    a, g, x, y, k = r
    return a, g, [max(x, y), min(x, y)], k, x + y


ORIGINAL = Path(__file__).with_name("TwocryptoMathOld.vy")


def newton(bounds):
    # Isolate the public entry point without the surrounding interface imports.
    text = ORIGINAL.read_text()
    start = text.rindex("@external", 0, text.index("def newton_D("))
    end = text.index('    raise "Did not converge"', start) + len(
        '    raise "Did not converge"'
    )
    src = (
        "# pragma version 0.4.1\nN_COINS: constant(uint256) = 2\n"
        + text[start:end]
        + "\n"
    )
    for k, v in dict(bounds, A_MULTIPLIER=10000).items():
        src = src.replace("c." + k, str(v))
    return src


def substitute(src, body):
    return (
        src[: src.index("    D: uint256 = 0")]
        + body
        + "\n"
        + src[src.index("    __g1k0:") :]
    )


def fit(points):
    xs, ys = zip(*points)
    x, y = mean(xs), mean(ys)
    slope = sum((a - x) * (b - y) for a, b in points) / sum((a - x) ** 2 for a in xs)
    return y - slope * x, slope


def graph(nodes):
    return SimpleNamespace(nodes=nodes, output=len(nodes) - 1)


def price(g, c):
    return c["fixed"] + sum(c[o] for o, a, b in g.nodes)


def adjusted(g, r, c, p):
    events = []
    d = g.evaluate(r, events)
    if r[2] == r[3]:
        return d, c["balanced"]
    return d, p + sum(c[e] - c[e.split("_")[0]] for e in events)


def calibrate(out, base, bounds, seed, checks, tolerance):
    import boa
    import vyper
    from boa.contracts.base_evm_contract import BoaError
    from vyper.compiler.utils import build_gas_estimates

    out.mkdir(exist_ok=True)
    boa.interpret.disable_cache()
    from importlib.metadata import version

    report = {
        "titanoboa": version("titanoboa"),
        "bounds": bounds,
        "checks": checks,
        "vyper": vyper.__version__,
        "seed": seed,
        "tolerance": tolerance,
        "contracts": {},
        "validation": [],
        "oversized_checks": [],
        "passed": False,
        "source": ORIGINAL.name,
        "sha256": sha256(ORIGINAL.read_bytes()).hexdigest(),
    }

    def deploy(label, src, fn="guess"):
        (out / (label + ".vy")).write_text(src)
        d = boa.loads_partial(src)
        contract = deploy_checked(d)
        est = build_gas_estimates(d.compiler_data.function_signatures)[fn]
        entry = {
            "vyper": est,
            "evm": [],
            "runtime_bytes": len(d.compiler_data.bytecode_runtime),
        }
        report["contracts"][label] = entry

        def call(*args):
            try:
                value = getattr(contract, fn)(*args)
                gas = contract._computation.get_gas_used()
            except BoaError:
                value = gas = None
            entry["evm"].append(gas)
            return value, gas

        return call

    def save():
        for entry in report["contracts"].values():
            good = [gas for gas in entry["evm"] if gas is not None]
            if good:
                entry["mean_evm"] = mean(good)
                entry["vyper_over_evm"] = entry["vyper"] / entry["mean_evm"]
        txt = json.dumps(report, indent=2, allow_nan=False)
        (out / "report.json").write_text(txt + "\n")
        print(txt, flush=True)

    a, g = bounds["MIN_A"], bounds["MIN_GAMMA"]
    row = (a, g, 10**21, 2 * 10**21, 10**18)
    even = (a, g, 10**21, 10**21, 0)

    def measure(name, nodes, r=row):
        _, gas = deploy(name, standalone(base, graph(nodes) if nodes else None))(
            *arguments(r)
        )
        if gas is None:
            raise ValueError("Calibration reverted: " + name)
        return gas

    try:
        wrapper = measure("empty", [])
        lit = ("lit", Q, 0)
        one = measure("one", [lit])
        c = {"wrapper": wrapper, "balanced": measure("balanced", [lit], even) - wrapper}
        c["lit"] = (measure("literals", [lit] * 17) - one) / 16
        c["fixed"] = one - wrapper - c["lit"]
        for op in ("alpha", "gamma", "ratio", "prior"):
            c[op] = measure(op, [(op, 0, 0)]) - one + c["lit"]
        for op in (*OPS, "sec_zero", "cube_zero", "card_neg", "card_zero"):
            typ = op.split("_")[0]
            n = 1 if typ == "card" else 5 if typ == "cube" else 20
            # Fixed operands avoid singular denominators and growing powers.
            x = -Q if op == "card_neg" else 0 if op.endswith("_zero") else Q
            y = 0 if op in ("card_neg", "card_zero", "add", "sub") else Q
            nodes = [lit, ("lit", x, 0), ("lit", y, 0)]
            for j in range(n):
                nodes.append(
                    (
                        typ,
                        (
                            len(nodes) - 1
                            if j
                            and typ in ("mul", "div", "sec", "sqrt", "add", "sub")
                            and not op.endswith("_zero")
                            else 1
                        ),
                        2,
                    )
                )
            c[op] = (measure(op, nodes) - one - 2 * c["lit"]) / n
        report["costs"] = c
        report["calibration_row"] = row
        report["balanced_row"] = even
        original = newton(bounds)
        normal = substitute(original, "    D: uint256 = K0_prev")
        orig = deploy("newton_original", original, "newton_D")
        anchor = "if diff * 10**14 < max(10**16, D):"
        if normal.count(anchor) != 1:
            raise ValueError("Unknown convergence criterion")
        # At an exact fixed point the normal comparison always succeeds.
        # Use identical ABI and original initialization in both controls.
        control_src = original.replace(
            "K0_prev: uint256 = 0)", "K0_prev: uint256, last: uint256)"
        )
        forced = control_src.replace(anchor, anchor[:-1] + " and i == last:")
        run = deploy("newton_normal", normal, "newton_D")
        force = deploy("newton_forced", forced, "newton_D")
        counter = deploy(
            "newton_verify_count",
            normal.replace("            return D\n", "            return i + 1\n"),
            "newton_D",
        )
        pair = [even[2], even[3]]
        root = sum(pair)
        points = []
        for n in (1, 2, 4, 8, 16, 32, 64):
            value, gas = force(a, g, pair, 0, n - 1)
            if value != root:
                raise ValueError("Forced Newton did not return fixed point")
            points.append((n, gas))
        # Measure the per-pass extra condition against a matched one-pass control.
        control = deploy("newton_control", control_src, "newton_D")
        overhead = points[0][1] - control(a, g, pair, 0, 0)[1]
        intercept, slope = fit(points)
        c.update(forced_slope=slope, gate=overhead, iteration=slope - overhead)
        c["constant"] = run(a, g, pair, root)[1] - c["iteration"]
        c["original_guess_at_balance"] = (
            orig(a, g, pair, 0)[1] - c["iteration"] - c["constant"]
        )
        report["forced_points"] = points
        report["forced_intercept"] = intercept
        if max(abs(gas - intercept - slope * n) for n, gas in points) > 1:
            raise ValueError("Nonlinear forced iteration costs")
        if min(c.values()) < 0 or c["iteration"] <= 0:
            raise ValueError("Invalid calibration")
        rng = Random(seed)
        cat = Catalogue(include_old=False)
        rows = [
            (
                rng.randint(a, bounds["MAX_A"]),
                rng.randint(g, bounds["MAX_GAMMA"]),
                10**21,
                rng.randint(10**20, 9 * 10**20),
                10**18,
            )
            for _ in range(6)
        ]
        report["validation_rows"] = rows
        for idx in rng.sample(range(cat.total), checks * 10):
            spec = cat.at(idx)
            gr = compile_graph(spec)
            p = price(gr, c)
            data = [adjusted(gr, r, c, p) for r in rows]
            if sum(solve(r, d) is not None for r, (d, _) in zip(rows, data)) < 3:
                continue
            label = "check_" + str(idx)
            try:
                guess = deploy(label, standalone(base, gr))
                full = deploy(
                    label + "_total",
                    substitute(original, "    D: uint256 = 0\n" + program(gr))
                    + "\n"
                    + helpers(base, gr),
                    "newton_D",
                )
            except OversizedRuntime as exc:
                report["oversized_checks"].append(
                    dict(name=spec.name, label=label, runtime_bytes=exc.size)
                )
                continue
            guesses = []
            totals = []
            counts = []
            for r, (d, pred) in zip(rows, data):
                got, cost = guess(*arguments(r))
                if d != got:
                    raise ValueError("Guess mismatch " + label)
                if d is not None:
                    guesses.append((pred, cost - wrapper))
                ref = solve(r, d)
                result, total = full(*arguments(r)[:4])
                if (ref[0] if ref else None) != result:
                    raise ValueError("Newton mismatch " + label)
                if ref:
                    if run(*arguments(r)[:3], d)[0] != result:
                        raise ValueError("Control mismatch")
                    if counter(*arguments(r)[:3], d)[0] != ref[1]:
                        raise ValueError("Iteration mismatch " + label)
                    counts.append(ref[1])
                    totals.append(
                        (pred + c["constant"] + ref[1] * c["iteration"], total)
                    )

            def compare(data):
                pred, actual = map(mean, zip(*data))
                return dict(predicted=pred, actual=actual, error=abs(pred / actual - 1))

            report["validation"].append(
                dict(
                    name=spec.name,
                    label=label,
                    iterations=counts,
                    guess=compare(guesses),
                    total=compare(totals),
                    vyper_guess=report["contracts"][label]["vyper"]
                    - report["contracts"]["empty"]["vyper"],
                )
            )
            if len(report["validation"]) == checks:
                break
        errors = [
            v[k]["error"] for v in report["validation"] for k in ("guess", "total")
        ]
        if errors:
            report["max_error"] = max(errors)
        if len(errors) != 2 * checks or max(errors) > tolerance:
            raise ValueError("Gas validation failed. Search was not started.")
        # Independent natural convergence check with the original guess.
        from math import isqrt

        natural = []
        for x, y in [
            (10**21, 10**21),
            (10**21, 10**20),
            (10**21, 10**19),
            (10**21, 10**18),
        ]:
            d = 2 * isqrt(x * y)
            result, n = solve((a, g, x, y, 0), d)
            got, gas = orig(a, g, [x, y], 0)
            if got != result:
                raise ValueError("Original solver mismatch")
            predicted = (
                c["constant"] + c["original_guess_at_balance"] + n * c["iteration"]
            )
            natural.append(
                dict(
                    iterations=n,
                    actual=gas,
                    predicted=predicted,
                    error=abs(predicted / gas - 1),
                )
            )
        report["natural"] = natural
        if max(item["error"] for item in natural) > tolerance:
            raise ValueError("Natural convergence check failed")
        report["passed"] = True
        return c
    finally:
        save()

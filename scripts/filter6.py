"""One calibration per search, streaming cost screening and an optional audit trail."""

import csv, json
from collections import Counter
from math import isqrt
from statistics import mean
import boa
from boa.contracts.base_evm_contract import BoaError
from solver6 import solve
from deployment import OversizedRuntime, deploy_checked
from search5 import Extended, compile_graph, lower
from calibrate6 import HEAD, arguments, calibrate, adjusted, price


def legacy(src, base, rows, wrapper):
    # Historical recipes do not share the typed graph. Measure the actual
    # generated code instead of imposing Opt6 weights on these 1,024 cases.
    start = src.index("\n", src.index("    ret_obj: Result = Result(")) + 1
    end = src.index("    ret_obj.D0 = D", start)
    extra = src.split(base[base.index("    ret_obj.D0 = D") :], 1)[1]
    helpers = base[
        base.index("@internal") : base.index("@internal", base.index("def _cbrt"))
    ]
    deployer = boa.loads_partial(
        HEAD
        + "    D: uint256 = 0\n"
        + src[start:end]
        + "    return D\n"
        + helpers
        + extra
    )
    contract = deploy_checked(deployer)
    for row in rows:
        try:
            d = contract.guess(*arguments(row))
            yield d, contract._computation.get_gas_used() - wrapper
        except BoaError:
            yield None, 0


def screen(s, rows, base, c, limit):
    n = len(rows)
    floor = c["constant"] + c["iteration"]
    if isinstance(s, Extended):
        gr = compile_graph(s)
        p = price(gr, c)
        cheap = p + sum(
            min(0, c[op + "_zero"] - c[op])
            for op, a, b in gr.nodes
            if op in ("cube", "sec", "card")
        )
        balanced = sum(r[2] == r[3] for r in rows)
        minimum = floor + (cheap * (n - balanced) + balanced * c["balanced"]) / n
        if minimum > limit:
            return "static", 0, minimum, None
        pairs = (adjusted(gr, r, c, p) for r in rows)
    else:
        src, run = lower(s, base)
        pairs = legacy(src, base, rows, c["wrapper"])
    gas = steps = 0
    outputs = []
    for i, (r, (d, cost)) in enumerate(zip(rows, pairs, strict=True), 1):
        if not isinstance(s, Extended) and run(r) != d:
            raise ValueError("Legacy mismatch " + s.name)
        if d is None:
            return "guess_failed", i, None, None
        result = solve(r, d)
        if not result:
            return "newton_failed", i, None, None
        outputs.append(d)
        gas += cost
        steps += result[1]
        # Remaining rows get one iteration and zero guess cost.
        score = c["constant"] + (gas + (steps + n - i) * c["iteration"]) / n
        if score > limit and i < n:
            return "partial", i, score, None
    metrics = dict(guess_gas=gas / n, avg_iterations=steps / n, total_gas=score)
    if score <= limit:
        metrics["_outputs"] = outputs
        metrics["_graph"] = gr if isinstance(s, Extended) else None
        return "keep", n, score, metrics
    return "over_budget", n, score, metrics


def start(args, batch, rows, base, bounds):
    out = args.out
    print("Calibrating gas and checking random guesses before search...", flush=True)
    c = calibrate(
        out / "calibration",
        base,
        bounds,
        args.gas_seed,
        args.gas_checks,
        args.gas_tolerance,
    )
    selected = []
    reference = []
    excluded = []
    for j, r in enumerate(rows):
        result = solve(r, 2 * isqrt(r[2] * r[3]))
        if not result:
            if args.replay:
                if args.gas_budget is None:
                    raise ValueError(
                        f"Reference fails on replay row {j+1}. Specify --gas-budget to score all replay rows."
                    )
            else:
                excluded.append(dict(index=j, row=r))
                continue
        else:
            reference.append(result[1])
        selected.append(r)
    if not selected:
        raise ValueError("No valid reference probes")
    budget = args.gas_budget
    if budget is None:
        budget = (
            c["original_guess_at_balance"]
            + c["constant"]
            + mean(reference) * c["iteration"]
        )
    limit = budget * (1 + args.gas_margin)
    settings = dict(
        budget=budget,
        margin=args.gas_margin,
        limit=limit,
        probes=len(selected),
        excluded=excluded,
    )

    def log():
        data = json.dumps(settings, indent=2)
        print(data, flush=True)
        (out / "filter.json").write_text(data + "\n")

    log()

    def stream():
        counts = Counter()
        with (out / "decisions.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "name",
                    "decision",
                    "evaluated",
                    "total_or_optimistic_gas",
                    "mean_guess_gas",
                    "mean_iterations",
                ]
            )
            for j, s in enumerate(batch, 1):
                try:
                    reason, num, score, metrics = screen(s, selected, base, c, limit)
                except OversizedRuntime:
                    reason, num, score, metrics = "undeployable", 0, None, None
                counts[reason] += 1
                if args.gas_audit or reason == "keep":
                    w.writerow(
                        [
                            s.name,
                            reason,
                            num,
                            score,
                            *(
                                [metrics["guess_gas"], metrics["avg_iterations"]]
                                if metrics
                                else ["", ""]
                            ),
                        ]
                    )
                if j % 10000 == 0:
                    f.flush()
                    print(j, dict(counts), flush=True)
                if reason == "keep":
                    yield s, metrics
        settings["decisions"] = dict(counts)
        log()

    return stream(), selected

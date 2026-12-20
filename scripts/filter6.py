"""One calibration per search, streaming cost screening and an optional audit trail."""

import csv, json, sqlite3
from contextlib import closing
from math import isfinite
from guess_search.space import paths
from guess_search.prefix import PrefixCompiler
from collections import Counter
from math import isqrt
from statistics import mean
from solver6 import solve
from deployment import OversizedRuntime, deploy_checked
from search5 import Extended, compile_graph, lower
from calibrate6 import HEAD, arguments, calibrate, adjusted, price


def legacy(src, base, rows, wrapper):
    import boa
    from boa.contracts.base_evm_contract import BoaError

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


def screen(s, rows, base, c, limit, compiler=compile_graph, trace=None):
    n = len(rows)
    floor = c["constant"] + c["iteration"]
    if isinstance(s, Extended):
        balanced = sum(r[2] == r[3] for r in rows)
        if isinstance(compiler, PrefixCompiler):
            gr, p, minimum = compiler.priced(s, c, balanced, n, floor, limit)
        else:
            gr = compiler(s)
            p = price(gr, c)
            cheap = p + sum(
                min(0, c[op + "_zero"] - c[op])
                for op, a, b in gr.nodes
                if op in ("cube", "sec", "card")
            )
            minimum = floor + (cheap * (n - balanced) + balanced * c["balanced"]) / n
        if trace is not None and minimum <= limit:
            trace.append(minimum)
        if minimum > limit:
            return "static", 0, minimum, None
        pairs = (adjusted(gr, r, c, p) for r in rows)
    else:
        if trace is not None:
            trace.append(None)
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
        if trace is not None and i < n:
            trace.append(score)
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
    ceiling = budget * args.gas_k
    if not isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Invalid starting gas limit")
    weight = args.gas_weight
    workers = getattr(args, "workers", 1)
    settings = dict(
        workers=workers,
        budget=budget,
        k=args.gas_k,
        weight=weight,
        initial_limit=ceiling,
        limit=ceiling,
        best_gas=None,
        best_name=None,
        probes=len(selected),
        excluded=excluded,
    )

    def stream():
        counts = Counter()
        compiler = (
            compile_graph
            if getattr(args, "no_graph_cache", False)
            else PrefixCompiler()
        )

        worker_stats = {}

        def report(phase):
            if workers > 1:
                from workers import combined_stats

                settings["worker_processes_seen"] = len(worker_stats)
                if worker_stats and isinstance(compiler, PrefixCompiler):
                    settings["graph_cache"] = combined_stats(worker_stats)
            elif isinstance(compiler, PrefixCompiler):
                settings["graph_cache"] = compiler.stats()
            settings.update(
                phase=phase, decisions=dict(counts), evaluated=sum(counts.values())
            )
            temp = out / "filter.json.tmp"
            temp.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
            temp.replace(out / "filter.json")
            print(
                f"{phase} evaluated={settings['evaluated']} best={settings['best_gas']} "
                f"limit={settings['limit']:.2f} decisions={dict(counts)}",
                flush=True,
            )

        report("screening")
        # Keep a compact temporary index so tightening cannot leave stale files
        # or duplicate links to candidates removed later.
        with closing(sqlite3.connect("")) as db, (out / "decisions.csv").open(
            "w", newline=""
        ) as f:
            db.execute(
                "CREATE TABLE candidates(name TEXT, gas REAL, guess REAL, steps REAL)"
            )
            db.execute("CREATE INDEX ranking ON candidates(gas,name)")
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

            def decision(name, reason, num, score, guess="", steps=""):
                if args.gas_audit or reason == "keep":
                    w.writerow([name, reason, num, score, guess, steps])

            def serial():
                for s in batch:
                    try:
                        result = screen(
                            s, selected, base, c, settings["limit"], compiler
                        )
                    except OversizedRuntime:
                        result = "undeployable", 0, None, None
                    yield s, result

            if workers > 1:
                from workers import screened

                decisions = screened(
                    batch,
                    workers,
                    selected,
                    base,
                    isinstance(compiler, PrefixCompiler),
                    c,
                    settings,
                    worker_stats,
                )
            else:
                decisions = serial()
            for j, (s, (reason, num, score, metrics)) in enumerate(decisions, 1):
                counts[reason] += 1
                guess, steps = (
                    (metrics["guess_gas"], metrics["avg_iterations"])
                    if metrics
                    else ("", "")
                )
                if reason == "keep":
                    if settings["best_gas"] is None or score < settings["best_gas"]:
                        old = settings["limit"]
                        settings.update(
                            best_gas=score,
                            best_name=s.name,
                            limit=weighted_limit(ceiling, score, weight),
                        )
                        if settings["limit"] < old:
                            params = (settings["limit"],)
                            if args.gas_audit:
                                for name, total, g, it in db.execute(
                                    "SELECT * FROM candidates WHERE gas>?", params
                                ):
                                    decision(
                                        name, "superseded", len(selected), total, g, it
                                    )
                            removed = db.execute(
                                "DELETE FROM candidates WHERE gas>?", params
                            ).rowcount
                            if removed:
                                counts["keep"] -= removed
                                counts["superseded"] += removed
                        report("screening")
                    if weight:
                        db.execute(
                            "INSERT INTO candidates VALUES(?,?,?,?)",
                            (s.name, score, guess, steps),
                        )
                    else:
                        decision(s.name, reason, num, score, guess, steps)
                        yield s, metrics
                elif args.gas_audit:
                    decision(s.name, reason, num, score, guess, steps)
                if j % 10000 == 0:
                    db.commit()
                    f.flush()
                    report("screening")

            if weight:
                report("exporting")
                legacy_specs = {s.name: s for s in paths()}
                for name, score, guess, steps in db.execute(
                    "SELECT * FROM candidates ORDER BY gas,name"
                ):
                    s = (
                        legacy_specs[name]
                        if name in legacy_specs
                        else Extended(*name.split("__"))
                    )
                    decision(name, "keep", len(selected), score, guess, steps)
                    yield s, dict(
                        total_gas=score, guess_gas=guess, avg_iterations=steps
                    )
        report("screened")

    return stream(), selected


def weighted_limit(ceiling, best, weight):
    """Interpolate from the original ceiling, never from the last limit."""
    if weight == 0:
        return ceiling
    if weight == 1:
        return best
    return min(ceiling, max(best, (1 - weight) * ceiling + weight * best))

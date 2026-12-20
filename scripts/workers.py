"""Process-local graph caches and bounded, ordered delivery to one writer."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, islice
import multiprocessing as mp
import os

# The CLI adds the bundled compiler to sys.path before loading this module.
from search5 import Extended, PrefixCompiler, compile_graph, emit, lower


def _init(rows, base, costs, cache, weight):
    global _rows, _base, _costs, _compiler, _weight
    _rows, _base, _costs, _weight = rows, base, costs, weight
    _compiler = PrefixCompiler() if cache else compile_graph


def _screen(specs, limit):
    from filter6 import screen
    from deployment import OversizedRuntime

    # Most workers only need arithmetic. Load the EVM for legacy jobs.
    if not isinstance(specs[0], Extended):
        import boa

        boa.interpret.disable_cache()
    results = []
    for spec in specs:
        # Keep intermediate cutoffs so the coordinator can reproduce an earlier
        # exit if a preceding chunk finds a better score while this one runs.
        trace = [] if _weight else None
        try:
            reason, n, score, metrics = screen(
                spec, _rows, _base, _costs, limit, _compiler, trace
            )
        except OversizedRuntime:
            reason, n, score, metrics = "undeployable", 0, None, None
        if metrics:
            metrics.pop("_graph", None)
            if _weight:
                metrics.pop("_outputs", None)
        results.append((reason, n, score, metrics, trace))
    stats = _compiler.stats() if isinstance(_compiler, PrefixCompiler) else None
    return os.getpid(), stats, results


def _generate(specs, limit):
    results = []
    for spec in specs:
        if isinstance(spec, Extended):
            graph = _compiler(spec)
            src, run = emit(graph, _base), graph.evaluate
        else:
            src, run = lower(spec, _base)
        results.append((src, [run(row) for row in _rows]))
    return results


def _chunks(batch, filtered):
    for indexed, group in groupby(batch, lambda s: isinstance(s, Extended)):
        size = (256 if indexed else 1) if filtered else 16
        while block := tuple(islice(group, size)):
            yield block


def _ordered(batch, workers, rows, base, cache, costs=None, settings=None):
    filtered = costs is not None
    work = _screen if filtered else _generate
    blocks = _chunks(batch, filtered)
    queue = deque()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init,
        initargs=(rows, base, costs, cache, settings["weight"] if filtered else 0),
    ) as pool:
        while True:
            while len(queue) < 2 * workers:
                specs = next(blocks, None)
                if not specs:
                    break
                limit = settings["limit"] if filtered else None
                queue.append((specs, limit, pool.submit(work, specs, limit)))
            if not queue:
                break
            specs, limit, future = queue.popleft()
            yield specs, limit, future.result()


def generated(batch, workers, rows, base, cache):
    for specs, _, results in _ordered(batch, workers, rows, base, cache):
        for spec, (src, outputs) in zip(specs, results, strict=True):
            yield spec, src, outputs


def reconcile(result, limit):
    reason, n, score, metrics, trace = result
    if trace:
        # trace[0] is the static minimum (None for historical implementations).
        if trace[0] is not None and trace[0] > limit:
            return "static", 0, trace[0], None
        for i in range(1, len(trace)):
            if trace[i] > limit:
                return "partial", i, trace[i], None
    if reason == "keep" and score > limit:
        return "over_budget", n, score, metrics
    return reason, n, score, metrics


def screened(batch, workers, rows, base, cache, costs, settings, worker_stats):
    for specs, original, (pid, stats, results) in _ordered(
        batch, workers, rows, base, cache, costs, settings
    ):
        worker_stats[pid] = stats
        for spec, result in zip(specs, results, strict=True):
            current = settings["limit"]
            decision = result[:4] if current == original else reconcile(result, current)
            yield spec, decision


def combined_stats(worker_stats):
    active = [s for s in worker_stats.values() if s]
    if not active:
        return None
    return dict(
        graphs_built=sum(s["graphs_built"] for s in active),
        stages={
            name: {k: sum(s["stages"][name][k] for s in active) for k in fields}
            for name, fields in active[0]["stages"].items()
        },
    )

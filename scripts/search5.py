"""Indexed selection and bounded-memory output for the extended search."""

import csv
from dataclasses import asdict
from hashlib import sha256
import json
import sqlite3
from collections import Counter
from guess_search.catalogue import Catalogue, Path as Extended
from guess_search.space import residual, paths
from guess_search.formulas import compile_graph
from guess_search.prefix import PrefixCompiler
from guess_search.emit5 import emit
from guess_search.integrated import render_integrated
from guess_search.fingerprint import digest, block, evaluate


def choose(args):
    fields = (
        "equation",
        "seed",
        "auxiliary",
        "reconstruction",
        "refinement",
        "residual",
    )
    filters = {k: getattr(args, k) for k in fields}
    if args.legacy_only or args.new_only:
        filters["legacy"] = [args.legacy_only]
    cat = Catalogue(
        args.taylor_max,
        args.pade_max,
        args.aux_steps,
        args.exact_steps,
        filters,
        not args.catalogue_only,
    )
    if args.method:
        named = {s.name: s for s in map(cat.named, args.method)}
        return len(named), iter(list(named.values())[args.offset :][: args.limit])
    if getattr(args, "breakdown", False):
        groups = Counter()
        for eq, _, size in cat.groups:
            groups[eq] += size
        for eq, size in groups.items():
            print(eq, size)
    if args.list_paths:
        return cat.total, (cat.at(i) for i in range(args.offset, cat.total))
    # Only reorder a complete dynamic search. Limited slices must retain
    # their original indexed membership, and fixed runs keep first-wins order.
    if (
        args.all
        and not args.offset
        and not args.order
        and args.gas_filter
        and args.gas_weight
        and not args.original_order
        and not args.no_graph_cache
    ):
        return cat.total, cat.grouped()
    return cat.total, cat.batch(
        args.offset, cat.total if args.all else args.limit or 12, args.order
    )


def lower(s, base):
    if isinstance(s, Extended):
        graph = compile_graph(s)
        return emit(graph, base), graph.evaluate
    src = render_integrated(s, base)
    nodes = block(src)
    return src, lambda row: evaluate(nodes, row)


def records(db, batch, rows, base, suite, args):
    existing = {s.name: s for s in paths()}
    compiler = (
        compile_graph if getattr(args, "no_graph_cache", False) else PrefixCompiler()
    )
    workers = getattr(args, "workers", 1)
    filtered = getattr(args, "gas_filter", False)
    if workers > 1 and not filtered:
        from workers import generated

        prepared = (
            (s, {}, src, outputs)
            for s, src, outputs in generated(
                batch, workers, rows, base, isinstance(compiler, PrefixCompiler)
            )
        )
    else:
        prepared = (
            ((s, m, None, m.pop("_outputs", None)) for s, m in batch)
            if filtered
            else ((s, {}, None, None) for s in batch)
        )
    for s, metrics, src, screened in prepared:
        if src is None:
            graph = metrics.pop("_graph", None)
            if graph is None and isinstance(s, Extended):
                graph = compiler(s)
            if graph is not None:
                src, run = emit(graph, base), graph.evaluate
            else:
                src, run = lower(s, base)
        code = sha256(src.encode()).hexdigest()
        hit = db.execute(
            "select name,vec from sources where hash=?", (code,)
        ).fetchone()
        if hit:
            original, vec = hit
            outputs = json.loads(vec)
            ref = (
                existing[original]
                if original in existing
                else Extended(*original.split("__"))
            )
            if lower(ref, base)[0] != src:
                raise ValueError("Source hash collision")
        else:
            original = None
            outputs = screened if screened is not None else [run(row) for row in rows]
            vec = json.dumps(outputs, separators=(",", ":"))
            db.execute("insert into sources values(?,?,?)", (code, s.name, vec))
        key = sha256(bytes.fromhex(suite) + bytes.fromhex(digest(outputs))).hexdigest()
        successes = sum(v is not None for v in outputs)
        prior = previous = None
        if successes:
            for name, old, values in db.execute(
                "select name,prior,vec from vectors where hash=?", (key,)
            ):
                if values != vec:
                    continue
                if old:
                    prior = name
                else:
                    previous = name
            if previous is None:
                db.execute("insert into vectors values(?,?,?,0)", (key, s.name, vec))
        filename = None
        if args.emit and original is None and not (args.collapse_sampled and previous):
            filename = s.name + ".vy"
            (args.out / filename).write_text(src, encoding="utf-8")
        yield {
            "name": s.name,
            **metrics,
            **asdict(s),
            "residual": s.final_equation if isinstance(s, Extended) else residual(s),
            "source_hash": code,
            "probe_hash": key,
            "identical_source_to": original,
            "same_outputs_as": previous,
            "prior_same_outputs_as": prior,
            "successes": successes,
            "reverts": len(rows) - successes,
            "file": filename,
            "outputs": outputs,
        }


def prior_entries(path, suite, bounds):
    with path.open() as f:
        first = f.readline()
        if first.endswith(',"methods":[\n'):
            doc = json.loads(first.rstrip() + "]}")
            entries = (
                json.loads(line.strip().rstrip(","))
                for line in f
                if line.strip() != "]}"
            )
        else:
            f.seek(0)
            doc = json.load(f)
            entries = doc["methods"]
        if doc["schema"] != 1 or doc["bounds"] != bounds or doc["probe_hash"] != suite:
            raise ValueError(f"Incompatible {path}. Reuse the same bounds and probes")
        yield from entries


def write(args, total, batch, rows, base, bounds, constants):
    out = args.out
    suite = digest(v for row in rows for v in row)
    options = vars(args).copy()
    if options.get("gas_filter") and not options.get("gas_audit"):
        # Explicit input names can include discarded candidates.
        options.pop("method", None)
    header = {
        "schema": 1,
        "bounds": bounds,
        "matching": total,
        "options": options,
        "probe_hash": suite,
    }
    if args.emit:
        (out / "constants.vy").write_bytes(constants.read_bytes())
    with (out / "probes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["A", "gamma", "x", "y", "K0_prev"])
        w.writerows(rows)
    # A temporary disk database keeps Python memory independent of batch size.
    db = sqlite3.connect("")
    try:
        db.executescript(
            """create table sources(hash text primary key,name text,vec text);
        create table vectors(hash text,name text,vec text,prior integer);
        create index hashes on vectors(hash);"""
        )
        for path in args.against:
            for old in prior_entries(path, suite, bounds):
                if old["successes"] and not old["same_outputs_as"]:
                    db.execute(
                        "insert into vectors values(?,?,?,1)",
                        (
                            old["probe_hash"],
                            old["name"],
                            json.dumps(old["outputs"], separators=(",", ":")),
                        ),
                    )
        count = identical = sampled = failed = 0
        with (
            (out / "summary.csv").open("w", newline="") as f,
            (out / "manifest.json").open("w") as manifest,
        ):
            manifest.write(json.dumps(header, default=str)[:-1] + ',"methods":[\n')
            for e in records(db, batch, rows, base, suite, args):
                if count == 0:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[k for k in e if k != "outputs"],
                        extrasaction="ignore",
                    )
                    writer.writeheader()
                else:
                    manifest.write(",\n")
                writer.writerow(e)
                manifest.write(json.dumps(e))
                count += 1
                identical += bool(e["identical_source_to"])
                sampled += bool(e["same_outputs_as"])
                failed += not e["successes"]
                if count % 1000 == 0:
                    db.commit()
                    f.flush()
                    manifest.flush()
                    print(f"{count} output records written", flush=True)
            manifest.write("\n]}\n")
        print(
            f"{count} selected, {len(rows)} probes, {identical} repeated sources, {sampled} repeated nonempty vectors (including identical sources), {failed} all-revert paths"
        )
    finally:
        db.close()

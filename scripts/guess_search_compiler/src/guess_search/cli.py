"""Enumerate, lower and emit native Vyper contracts."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from .native import specs, build, LEGACY_IDS
from .codegen import render
from .integrated import render_integrated


def generate(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.scale != 10**18:
        raise ValueError(
            "native backend uses heterogeneous powers of the contract WAD (10**18); --scale cannot be changed"
        )
    targets = ("standalone", "integrated") if args.target == "both" else (args.target,)
    if "integrated" in targets and not args.base:
        raise ValueError("--base required for integrated output")
    base = Path(args.base).read_text(encoding="utf-8") if args.base else None
    manifest = []
    counts = Counter()
    for s in specs():
        if args.family and s.equation != args.family:
            continue
        if args.legacy_only and not s.legacy:
            continue
        if args.method and s.legacy != args.method and s.name != args.method:
            continue
        if args.limit is not None and len(manifest) >= args.limit:
            break
        entry = asdict(s) | {
            "targets": {},
            "legacy_id": LEGACY_IDS.get(s.legacy),
            "legacy_file": f"TwocryptoMath_{LEGACY_IDS[s.legacy]:03}.vy"
            if s.legacy
            else None,
            "integer_policy": "native_degree_scaled",
            "fallback": False,
        }
        try:
            p = build(s)
            for target in targets:
                path = (out if args.target != "both" else out / target) / (
                    s.name + ".vy"
                )
                path.parent.mkdir(exist_ok=True)
                if target == "integrated" and getattr(args, "opt2", False):
                    code = render_integrated(s, base)
                    entry["integer_policy"] = "opt2_host_with_generic_fallback"
                else:
                    code = render(p, target, base)
                path.write_text(code, encoding="utf-8")
                entry["targets"][target] = {
                    "file": str(path.relative_to(out)),
                    "status": "generated",
                }
                if args.compile:
                    cmd = [sys.executable, "-m", "vyper", str(path)]
                    if args.base:
                        cmd.extend(["-p", str(Path(args.base).resolve().parent)])
                    run = subprocess.run(cmd, capture_output=True, text=True)
                    entry["targets"][target]["status"] = (
                        "compiled" if run.returncode == 0 else "compile_failed"
                    )
                    if run.returncode:
                        entry["targets"][target]["error"] = run.stderr
            entry["status"] = (
                "failed"
                if any(
                    t["status"] == "compile_failed" for t in entry["targets"].values()
                )
                else "ok"
            )
        except Exception as exc:
            entry |= {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        counts[entry["status"]] += 1
        manifest.append(entry)
        if entry["status"] == "failed":
            print(
                f"FAILED {s.name}: {entry.get('error', entry['targets'])}",
                file=sys.stderr,
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"{len(manifest)} candidates: {counts['ok']} generated"
        + (" and compiled" if args.compile else "")
        + f", {counts['failed']} failed; {sum(len(m['targets']) for m in manifest)} files"
    )
    if not manifest:
        raise ValueError("no candidates matched filters")
    return int(counts["failed"] > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="generated")
    p.add_argument("--scale", type=int, default=10**18)
    p.add_argument(
        "--family",
        choices=["normalized", "cleared", "full_cubic", "reduced_cubic", "legacy"],
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--opt2", action="store_true", help="Optimize integrated sources for the guarded research host")
    p.add_argument("--legacy-only", action="store_true")
    p.add_argument("--method")
    p.add_argument(
        "--target", choices=["standalone", "integrated", "both"], default="standalone"
    )
    p.add_argument(
        "--base", help="plain split TwocryptoMath .vy (required for integrated)"
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="compile each result using installed Vyper",
    )
    a = p.parse_args()
    if a.compile:
        import importlib.util

        if importlib.util.find_spec("vyper") is None:
            p.error(
                "Vyper unavailable; run uv run --with vyper==0.4.1 guess-search --compile ..."
            )
    try:
        return generate(a)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

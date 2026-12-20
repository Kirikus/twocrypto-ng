"""Generate one integrated solver per method in the old Newton-D CSV."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "guess_search_compiler" / "src"))

from guess_search.native import specs
from guess_search.codegen import render
from guess_search.ir import Program
from guess_search.integrated import render_integrated


def digest(data):
    return hashlib.sha256(data).hexdigest()


def generate(base, out):
    methods = json.loads((ROOT / "scripts/collection_methods.json").read_text())
    base_bytes = base.read_bytes()
    base_text = base_bytes.decode("utf-8").replace("\r\n", "\n")
    signature = re.search(
        r"def newton_D\s*\((.*?)\)\s*->\s*Result\s*:", base_text, re.S
    )
    names = (
        [arg.split(":", 1)[0].strip() for arg in signature[1].split(",")]
        if signature
        else []
    )
    if names != ["ANN", "gamma", "x_unsorted", "K0_prev", "calculate"]:
        raise ValueError("The base must have the split five-argument newton_D ABI")
    # No legacy numeric IDs, no hand-coded guess blocks. The compiler's
    # legacy field identifies the mathematical counterpart of each old column.
    by_method = {}
    for spec in specs():
        if spec.legacy:
            if spec.legacy in by_method:
                raise ValueError(f"Duplicate generated counterpart: {spec.legacy}")
            by_method[spec.legacy] = spec
    expected = set(methods) | {"K0"}
    if len(set(methods)) != len(methods) or set(methods) & {"BASELINE", "K0"}:
        raise ValueError("Invalid historical CSV inventory")
    missing = expected - by_method.keys()
    if missing:
        raise ValueError(f"Missing generated counterparts: {sorted(missing)}")
    sources = []
    entries = []
    # Keep the historical CSV schema. The two extra contracts are
    # available to the benchmark without changing the solver collector.
    for method in [*methods, "K0", "BASELINE"]:
        spec = by_method.get(method)
        source = (
            render_integrated(spec, base_text)
            if spec
            else render(Program(), "integrated", base_text)
        )
        path = f"TwocryptoMath_generated_{method}.vy"
        data = source.encode("utf-8")
        sources.append((path, data))
        entries.append(
            {
                "method": method,
                "candidate": spec.name if spec else "empty_control",
                "file": path,
                "sha256": digest(data),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "compiler": "guess-search 0.2.0 + opt3",
        "base": str(base.resolve()),
        "base_sha256": digest(base_bytes),
        "methods": entries[: len(methods)],
        "extras": entries[len(methods) :],
    }
    # Write all source files first; the manifest is the deployment inventory.
    for filename, data in sources:
        (out / filename).write_bytes(data)
    manifest_path = out / "newton_generated_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(entries)} integrated contracts: {manifest_path.resolve()}")
    print(f"Common solver: {base.resolve()}")
    return manifest_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, help="Ordinary split solver (.vy)")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "contracts/main",
        help="Write alongside the original constants.vy/imports",
    )
    a = p.parse_args()
    base = a.base or ROOT / "contracts/main/TwocryptoMath_001.vy"
    if a.base is None and not base.is_file():
        base = ROOT / "scripts/newton_collection_base.vy"
    generate(base, a.out)


if __name__ == "__main__":
    main()

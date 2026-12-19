"""Run integrated guess-only code against the archived independent manual oracle."""
import argparse
import json
from pathlib import Path
import boa
from boa.contracts.base_evm_contract import BoaError

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contracts", type=Path, default=ROOT/"contracts/main")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error("shard must be in [0, shards)")
    oracle = json.loads((ROOT/"scripts/guess_search_compiler/validation/manual_comparison.json").read_text())
    methods = json.loads((ROOT/"scripts/collection_methods.json").read_text())
    if args.methods:
        assert set(args.methods) <= set(methods)
        methods = args.methods
    methods = methods[args.shard::args.shards]
    found = set()
    success = reverted = 0
    for record in oracle:
        m = record['legacy']
        if m not in methods:
            continue
        found.add(m)
        contract = boa.load(str(args.contracts/f'TwocryptoMath_generated_{m}.vy'))
        for case in record['cases']:
            expected_revert = case['status'] == 'both_revert'
            try:
                d = int(contract.newton_D(*case['inputs'],False).D0)
            except BoaError:
                if not expected_revert:
                    raise
                reverted += 1
            else:
                if expected_revert or d != case['manual']:
                    raise AssertionError((m, case['inputs'], case['manual'], d))
                success += 1
        print(f"{m} passed", flush=True)
    assert found == set(methods)
    print(f"{len(found)} methods, {success} exact values, {reverted} expected reverts")


if __name__ == '__main__':
    main()

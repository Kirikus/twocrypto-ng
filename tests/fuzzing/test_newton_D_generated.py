"""Old Newton-D data collection, using integrated guess-search contracts.

Set NEWTON_REPLAY_CSV to a legacy CSV to replay its exact rows, or leave
unset to use the original Hypothesis strategy. Run this module with -n 0
if the project's pytest configuration enables xdist.
"""
# flake8: noqa
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from dataclasses import dataclass
from itertools import permutations

import boa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
METHODS = json.loads((ROOT / "scripts/collection_methods.json").read_text())
N_CASES = 1
N_COINS = 2
MAX_SAMPLES = int(os.environ.get("NEWTON_MAX_SAMPLES", 10000 // N_CASES))

A_MUL = 10000 * 2 ** 2
MIN_A = int(0.01 * A_MUL)
MAX_A = 1000 * A_MUL
MIN_GAMMA = 10 ** 10
MAX_GAMMA = 5 * 10 ** 16
REPLAY = os.environ.get("NEWTON_REPLAY_CSV")
OUTPUT = Path(os.environ.get("NEWTON_OUTPUT_CSV", "resN2-generated.csv"))
MANIFEST = Path(os.environ.get(
    "NEWTON_GENERATED_MANIFEST",
    str(ROOT / "contracts/main/newton_generated_manifest.json"),
))
INPUT_COLS = ["A", "gamma", "x", "y", "yx", "perm"]
FIELDS = INPUT_COLS + [
    f"{field}_{method}" for method in METHODS
    for field in ("gas", "guess", "result", "steps")
]


@pytest.fixture(scope="module")
def generated_contracts(deployer):
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail("Run this collector in one process (disable xdist with -n 0).")
    if not MANIFEST.is_file():
        pytest.fail(f"Missing {MANIFEST}; run scripts/generate_newton_collection.py")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["methods"]
    if manifest["schema"] != 1 or [e["method"] for e in entries] != METHODS:
        pytest.fail("Manifest must contain exactly the 46 original methods in CSV order")
    contracts = {}
    with boa.env.prank(deployer):
        for entry in entries:
            path = MANIFEST.parent / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                pytest.fail(f"Generated source changed: {path}. Regenerate collection.")
            contracts[entry["method"]] = boa.load(str(path))
    for method, contract in contracts.items():
        if not callable(getattr(contract, "newton_D", None)):
            pytest.fail(f"Missing newton_D in generated contract {method}")
    return contracts


@dataclass
class Results:
    gas: int | None = None
    guess: int | None = None
    result: int | None = None
    steps: int | None = None

    def cells(self):
        # Preserve the old literal 'None' for reverted/absent fields.
        return [str(v) for v in (self.gas, self.guess, self.result, self.steps)]


class Collector:
    def __init__(self, writer, output_file, contracts):
        self.writer = writer
        self.output_file = output_file
        self.contracts = contracts
        self.progress = self.passed_cases = self.bad_cases = 0
        self.failures = {}
        self.start = time.time()

    def note_failure(self, method, phase, exc):
        key = (method, phase)
        self.failures[key] = self.failures.get(key, 0) + 1
        if self.failures[key] == 1:
            print(f"First {method} {phase} failure: {type(exc).__name__}: {exc}")

    def measure(self, method, A, gamma, X):
        contract = self.contracts[method]
        values = Results()
        # Same as the historical collector: ORIGINAL is measured only in full
        # mode, whereas all other candidates are first evaluated guess-only.
        # The split/new ABI has no method selector; arg 5 is calculate.
        if method != "ORIGINAL":
            try:
                obj = contract.newton_D(A, gamma, X, 0, False)
            except (TypeError, AttributeError):
                raise  # ABI or harness error, not a failed guess
            except Exception as exc:
                self.note_failure(method, "guess", exc)
                return values
            values.guess = int(obj.D0)

        try:
            obj = contract.newton_D(A, gamma, X, 0, True)
        except (TypeError, AttributeError):
            raise  # ABI or harness error, not a failed solve
        except Exception as exc:
            self.note_failure(method, "solve", exc)
            return values
        gas = int(contract._computation.get_gas_used())
        result = int(obj.D)
        steps = int(obj.steps)
        guess = int(obj.D0) if method == "ORIGINAL" else values.guess
        return Results(gas, guess, result, steps)

    def collect(self, A, gamma, X, yx, perm, *, replay=False):
        if X[0] == X[1] and not replay:
            return
        self.progress += 1
        original = self.measure("ORIGINAL", A, gamma, X)
        if original.result is None:
            self.bad_cases += 1
        # Random mode matches the old baseline filter; replay mode must never
        # drop an old input row, even if the new ORIGINAL fails.
        if original.result is not None or replay:
            row = [A, gamma, X[0], X[1], yx, perm, *original.cells()]
            for method in METHODS[1:]:
                row.extend(self.measure(method, A, gamma, X).cells())
            self.writer.writerow(row)
            self.output_file.flush()
            self.passed_cases += 1
        if self.progress % 10 == 0:
            print(f"Worker 0, {self.progress} | {self.passed_cases} cases recorded "
                  f"in {time.time() - self.start:.1f} seconds. "
                  f"{self.bad_cases} bad ORIGINAL cases.")

    def report(self):
        print(f"Finished: {self.progress} attempted, {self.passed_cases} written, "
              f"{self.bad_cases} ORIGINAL failures")
        for (method, phase), count in sorted(self.failures.items()):
            print(f"  {method} {phase}: {count}")


@pytest.fixture(scope="module")
def collector(generated_contracts):
    if REPLAY and OUTPUT.resolve() == Path(REPLAY).resolve():
        pytest.fail("Replay input and generated CSV must be different files")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # No append: prevent mixed runs and preserve exact replay row alignment.
    with OUTPUT.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        f.flush()
        c = Collector(writer, f, generated_contracts)
        try:
            yield c
        finally:
            c.report()


def read_replay(path):
    # Old x/y columns already contain the permuted balances. Never apply perm
    # twice or reconstruct them from a floating-point ratio.
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or reader.fieldnames[:6] != INPUT_COLS:
            raise ValueError(f"Expected the historical input header {INPUT_COLS}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Duplicate column in replay input")
        for row_number, row in enumerate(reader, 2):
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("wrong number of fields (possibly an incomplete row)")
                A, gamma, x, y, yx, perm = (int(row[key]) for key in INPUT_COLS)
                if perm not in (0, 1):
                    raise ValueError("perm must be 0 or 1")
                low, high = (x, y) if perm == 0 else (y, x)
                if low <= 0 or high != low * yx // 10**18:
                    raise ValueError("stored balances, ratio and permutation disagree")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}: line {row_number}: {exc}") from exc
            yield A, gamma, [x, y], yx, perm


@pytest.mark.skipif(bool(REPLAY), reason="Exact CSV replay requested")
@pytest.mark.parametrize("_tmp", range(N_CASES))
@given(
    A=st.integers(min_value=MIN_A, max_value=MAX_A),
    x=st.integers(min_value=10 ** 18, max_value=10 ** 8 * 10 ** 18),
    yx=st.integers(min_value=int(1.001e18), max_value=int(0.999e20)),
    perm=st.integers(min_value=0, max_value=1),
    gamma=st.integers(min_value=MIN_GAMMA, max_value=MAX_GAMMA),
)
@settings(max_examples=MAX_SAMPLES, deadline=None)
def test_newton_D_generated(collector, A, x, yx, perm, gamma, _tmp):
    i, j = list(permutations(range(2)))[perm]
    X = [x, x * yx // 10 ** 18]
    X = [X[i], X[j]]
    collector.collect(A, gamma, X, yx, perm)


@pytest.mark.skipif(not REPLAY, reason="No previous CSV requested")
def test_newton_D_replay(collector):
    for A, gamma, X, yx, perm in read_replay(REPLAY):
        collector.collect(A, gamma, X, yx, perm, replay=True)

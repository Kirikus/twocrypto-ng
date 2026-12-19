# Guess Search 0.2.0

Native-contract initial-guess compiler for the two-coin CryptoSwap invariant.
Python 3.12, managed by **uv**. Vyper 0.4.1 and Titanoboa 0.2.6 are locked development dependencies.

## Quick start

```sh
uv sync --locked
uv run guess-search --out generated
uv run guess-search --legacy-only --out generated_legacy
uv run guess-search --family full_cubic --out cubic
uv run guess-search --method MATCHED --out matched --compile
uv run pytest -q
```

Default output: one standalone .vy per candidate, plus manifest.json. Each
contract exposes the same native ABI:

```vyper
@external
@pure
def guess(ANN: uint256, gamma: uint256, x: uint256[2], K0_prev: uint256 = 0) -> uint256:
    ...
```

Return value is D0 in balance units, **not** normalized u. ANN is 4 * 10000 * A;
gamma is the integer 10^18-scaled parameter. Balances can be in either order.
The standalone assertions use the research input bounds ANN=[400,40000000],
gamma=[10^10,5*10^16], max balance=[10^9,10^33], and min/max>=10^-4.
K0 requires actual previous-state data to be a useful guess. It returns zero for
K0_prev=0, matching the original unsafe division semantics.

Use a fresh output directory when filtering; files from previous runs are not
automatically removed. Manifest entries identify files successfully produced in
this run, the equation/seed/refinement/reconstruction, legacy registry number,
legacy filename, and generation or compilation status. Failed generation or
compilation is printed and causes a nonzero process exit. By default generation
does not compile. Use --compile to run Vyper on each generated contract.

## What was implemented

* The existing SymPy equation/seed/refinement registry (268 original candidates).
* Native, composition-oriented lowering in native.py. Full cubic Cardano,
  auxiliary Newton/Halley, corrected/positive/damped reconstruction and
  Cardano rounding policies extend the grammar. A total of 327 composed paths.
* 22 further explicitly specified mathematical recipes for previous methods
  (anchored, arithmetic, local Pade, asymptotic, etc.). These are registered
  formula families, not newly discovered mathematics. They are not copies of
  the original contract's marker blocks.
* 349 standalone candidate sources in total; 47 carry a legacy reference ID.
* Integer IR (assignments, updates, branches, integer helper operations) shared
  by both output contexts. Backward liveness removes unused calculations.
* Degree-dependent U, U^2 and U^3 scales for gamma/z, lambda/b, and k;
  quotient-remainder lowering, dynamic binary rescaling for degree-six
  discriminants, integer cube roots and paired numerator/denominator Newton
  correction. No expensive generic normalized-to-native round trip for SUM,
  ORIGINAL or C1.
* The formulas are evaluated using checked Vyper arithmetic except where an
  explicit algorithmic choice reproduces legacy semantics. The generator
  does not silently substitute the geometric mean when a method fails.
  Exact-balance exits in cubic methods are intentional formula branches.
* All 47 legacy counterparts are listed in validation/manual_mapping.csv and
  pre-generated under examples/. Other candidates can be generated on demand.

Note that the present backend is intentionally domain-specific. A completely
new symbolic expression does not automatically acquire an optimal integer
lowering. Register the relevant reusable stage implementation in native.py.
Changing --scale is rejected: the native contract WAD is 10^18 and higher-degree
quantities have distinct scales. Mixed arbitrary precision search is future work.
The old standalone normalized backend has been retired.

## Integrated output (optional)

The generator does not use .vy.in or the legacy splitter in its generation path.
Give it an ordinary **already split** unmodified .vy contract which uses the
supplied newton_D interface. E.g.:

```sh
uv run guess-search --legacy-only --target both --base ../contracts/main/TwocryptoMath_001.vy --out comparison
```

For --target both, the standalone/ and integrated/ directories contain the
respective .vy files; manifest paths are relative to the output directory.
For --target integrated only the ordinary full contracts are emitted.
The renderer replaces the initialization statements between the Result
constructor and ret_obj.D0 assignment. It preserves the rest of the contract,
its original guards, the Newton loop and calculate=False interface, and appends
only the required generated helper functions. It does not parse or merge
standalone Vyper files. It rejects .in marker files and previously generated bases.
Maintain the original imports/constants next to the integrated outputs or on the
compiler import search path. --compile uses the base's directory as an import
search path. Existing input files are never modified.

## Validation

Run the deterministic EVM checks (all candidates, 12 inputs each):
```sh
uv run python tools/check_all.py --out validation_run.json
```

Run the **independent** manual reference comparison with the original template
and splitter. Only this test tool reads .in or calls the splitter; the compiler
itself does not depend on either. It constructs isolated reference wrappers
from the actual hand-written guess blocks and original cube-root helper.
```sh
uv run python tools/compare_manual.py path/to/TwocryptoMath.vy.in path/to/generate.py --out manual_run.json
```

Both tools preserve failure/revert details and return a nonzero exit code for
unexpected discrepancies. The EVM uses Vyper 0.4.1 and Titanoboa.

The regression test suite passes all 73 tests, including EVM comparisons
against the stored manual oracle.

Results included in validation/:
- all_candidates.json: all 349 standalone contracts compiled; 4,175
  successful EVM calls matched the Python integer IR, 13 reverted.
- manual_comparison.json: 47 legacy methods, 40 inputs per method; 1,823
  exact EVM-to-EVM matches, 57 matching reverts, zero other discrepancies.
- manual_mapping.csv: one row per existing method with actual snapshot registry
  filename and candidate filename.
- Integrated smoke test: 9 representative methods had identical full Result
  for calculate=False and calculate=True against supplied original solver on
  one common input. Test-only constants and an unused wad_exp stub were used
  because the original imported modules were not supplied. Use your original
  deps for actual benchmarking.

The samples include endpoint, near-balanced, severely imbalanced, extreme
amplification/gamma and balance-scale cases. They are not a formal proof over
all possible inputs. The standalone and integrated gas costs are not yet
benchmarked. Cubic dynamic rescaling and exact cube root can differ from the
manual helper at other inputs. The IR simulator checks declarations/assignments,
not all EVM intermediate overflow conditions, so EVM checks are authoritative.

Matching reverts are intentional research evidence: C_OLD, S_ANCHORED and
S_ANCHORED_MIXED can revert in the supplied hand-written implementation;
the compiler retains their behavior rather than disguising it with a fallback.
A cleared-residual Newton candidate is also unsafe on one stress input.
Do not use these experimental contracts in production without additional
testing and proof. An unsafe guess is not a code-generation failure.

Current supplied registry numbering starts BASELINE=1, ORIGINAL=2, SUM=3.
The manual CARDANO block receives its subtraction from a shared marker block;
it is mapped to a complete reduced-cubic Cardano seed, not the radical-only
variant (which is generated separately as cardano_term).

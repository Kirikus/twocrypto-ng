"""Run against the original, unsplit Vyper source."""
import argparse
import re
from pathlib import Path

# Inclusive method IDs. Keep both occurrences of a duplicate ID together.
GROUPS = [(0, 18), (19, 23), (24, 27), (28, 31), (32, 34), (35, 40), (41, 46)]


def generate(source, out, unique):
    if unique:
        for name, old, new in [('C', 35, 5), ('C1', 36, 6)]:
            line = f'Method_{name}: public(constant(uint256)) = {old}'
            assert source.count(line + '\n') == 1
            source = source.replace(line, line[:-2] + str(new))
    ids = {k: int(v) for k, v in re.findall(
        r'^(Method_\w+): public\(constant\(uint256\)\) = (\d+)$', source, re.M)}
    end = source.index('    ret_obj.D0 = D')
    checks = list(re.finditer(r'^    if method == (Method_\w+):\n', source[:end], re.M))
    assert len(checks) == len(ids) == 47
    assert {m[1] for m in checks} == ids.keys()
    assert [i for a,b in GROUPS for i in range(a,b+1)] == list(range(47))
    out.mkdir(parents=True, exist_ok=True)
    for first, last in GROUPS:
        parts = [source[:checks[0].start()]]
        for j, check in enumerate(checks):
            stop = checks[j+1].start() if j+1 < len(checks) else end
            parts.append(check[0])
            if first <= ids[check[1]] <= last:
                parts.append(source[check.end():stop])
            else:
                parts.append('        raise\n\n')
        parts.append(source[end:])
        (out / f'TwocryptoMath_{first:02}_{last:02}.vy').write_text(''.join(parts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--unique-ids', action='store_true')
    args = parser.parse_args()
    generate(args.source.read_text(), args.out, args.unique_ids)

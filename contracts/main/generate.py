"""Expand the ordered method list and inline guess blocks into Vyper sources."""

import argparse
import re
from pathlib import Path

START = "# === METHODS_START ==="
END = "# === METHODS_END ==="
MARKER = re.compile(r"    # === GUESS_(START|END) ([A-Z0-9_ ]+) ===")


def render(source: str) -> list[str]:
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError("Expected a single METHODS section")
    header, rest = source.split(START)
    declarations, body = rest.split(END)
    names = []
    for line in declarations.strip().splitlines():
        match = re.fullmatch(r"# ([A-Z][A-Z0-9_]*)", line.strip())
        if not match or match[1] in names:
            raise ValueError(f"Invalid or duplicate method: {line}")
        names.append(match[1])
    if names[:1] != ["BASELINE"] or len(names) < 2 or len(names) > 999:
        raise ValueError("Start with BASELINE and declare 1 to 998 guesses")
    registry = header.split('"""', 2)
    if len(registry) != 3:
        raise ValueError("Missing contract header")
    registry = (
        registry[0]
        + '"""'
        + registry[1].replace(
            "@title TwocryptoMath", "@title TwocryptoMath method registry"
        )
        + '"""\n\n'
    )
    registry += "".join(
        f"Method_{name}: public(constant(uint256)) = {i}\n"
        for i, name in enumerate(names, 1)
    )

    pre, init, body = body.partition("    D: uint256 = 0\n")
    middle, stop, post = body.partition("    ret_obj.D0 = D\n")
    if not init or not stop or "def newton_D(" not in pre:
        raise ValueError("Missing newton_D, zero initialization or D0 assignment")
    if re.search(r"\bmethod\s*(?:==|:)|\bMethod_\w+", header + pre + body):
        raise ValueError("Unexpected method selector")
    common, first, remainder = middle.partition("    # === GUESS_START")
    if not first or "GUESS_" in header + pre + common + post:
        raise ValueError("Guess blocks must be between initialization and D0")
    if re.search(r"^ +D\s*[-+*/%]*=", common, re.MULTILINE):
        raise ValueError("Baseline must stay zero")
    guesses = {name: [] for name in names}
    active = ()
    lines = []
    for line in (first + remainder).splitlines():
        marker = MARKER.fullmatch(line)
        if marker:
            group = tuple(marker[2].split())
            if (
                not group
                or len(set(group)) != len(group)
                or set(group) - set(names[1:])
            ):
                raise ValueError(f"Invalid method group: {line}")
            if marker[1] == "START":
                if active:
                    raise ValueError(f"Nested block: {line}")
                active = group
                lines = []
            else:
                if active != group or not any(s.strip() for s in lines):
                    raise ValueError(f"Mismatched or empty block: {line}")
                for name in active:
                    guesses[name].extend(lines)
                active = ()
        elif "GUESS_" in line or (not active and line.strip()):
            raise ValueError(f"Malformed marker or unscoped code: {line}")
        elif active:
            lines.append(line)
    if active:
        raise ValueError(f"Unclosed block: {active}")
    result = [registry]
    for name, lines in guesses.items():
        code = "\n".join(lines)
        if name != "BASELINE" and not re.search(r"^ +D\s*=", code, re.MULTILINE):
            raise ValueError(f"Missing guess assignment for {name}")
        result.append(
            header
            + pre.lstrip("\n")
            + init
            + common.rstrip()
            + "\n"
            + code
            + "\n\n"
            + stop
            + post
        )
    return result


def generate(template: Path, output: Path) -> None:
    contracts = render(template.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    for i, code in enumerate(contracts):
        path = output / f"TwocryptoMath_{i:03d}.vy"
        path.write_text(code, encoding="utf-8")
    print(
        f"Wrote registry and {len(contracts) - 1} computational contracts in {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "template",
        type=Path,
        nargs="?",
        default=Path("contracts/main/TwocryptoMath.vy.in"),
    )
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    generate(args.template, args.output or args.template.parent)

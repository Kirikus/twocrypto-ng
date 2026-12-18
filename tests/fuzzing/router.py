"""Eager deployment inside the caller's Boa prank and fixture scope."""

import re
from pathlib import Path

import boa

CONSTANT = re.compile(
    r"Method_([A-Z][A-Z0-9_]*): public\(constant\(uint256\)\) = (\d+)"
)


def method_names(directory="contracts/main"):
    """Read the registry off-chain. The returned mapping excludes index zero."""
    registry = Path(directory) / "TwocryptoMath_000.vy"
    names = {}
    for line in registry.read_text(encoding="utf-8").splitlines():
        if line.startswith("Method_"):
            m = CONSTANT.fullmatch(line)
            if not m or int(m[2]) != len(names) + 1 or m[1] in names.values():
                raise ValueError(f"Invalid registry entry: {line}")
            names[int(m[2])] = m[1]
    if names.get(1) != "BASELINE":
        raise ValueError("Expected BASELINE at index 1")
    return names


def deploy(directory="contracts/main"):
    """Index 0 holds the registry. Only indices 1 and up implement newton_D."""
    names = method_names(directory)
    return [
        boa.load(str(Path(directory) / f"TwocryptoMath_{i:03d}.vy"))
        for i in range(len(names) + 1)
    ]

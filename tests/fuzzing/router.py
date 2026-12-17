"""Select a deployed contract in Python, outside the measured EVM call."""
from pathlib import Path

import boa


def deploy(directory=None):
    folder = Path(directory) if directory else Path(__file__).resolve().parent
    contracts = {}
    for path in sorted(folder.glob("TwocryptoMath_[0-9][0-9]_[0-9][0-9].vy")):
        _, first, last = path.stem.split("_")
        contract = boa.load(str(path))
        for method in range(int(first), int(last) + 1):
            if method in contracts:
                raise ValueError(f"Overlapping method {method}")
            contracts[method] = contract
    if set(contracts) != set(range(47)):
        raise ValueError(f"Incomplete contract set in {folder}")
    return contracts

"""Check the replay at fixed numerical inputs without comparing machine timings."""

import csv
import sys
from pathlib import Path


def numerical_rows(path):
    """Exclude CPU-selected prefixes, which depend on machine timing."""
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row.get("comparison") != "cpu":
                del row["cpu"]
                yield row


def main():
    """Compare every numerical column and the propagation-matched endpoints."""
    reference, output = map(Path, sys.argv[1:])
    for name in ("gain-history.csv", "gain-matched.csv"):
        saved = numerical_rows(reference / "original" / name)
        replay = numerical_rows(output / name)
        count = 0
        for expected, result in zip(saved, replay, strict=True):
            count += 1
            if expected != result:
                raise ValueError(f"{name}, row {count}: {expected} != {result}")
        print(f"{name}: {count} identical numerical rows")


if __name__ == "__main__":
    main()

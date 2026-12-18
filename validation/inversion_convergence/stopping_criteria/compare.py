"""Reconstruct the numerical histories and paired budgets from saved runs."""

import csv
import json
import sys
from pathlib import Path

CASES = ("F0", "F1", "H0", "HC0")
MODES = ("alt", "x1000", "x100", "x10", "off", "base")


def histories(folder: Path, case: str, prior: list[dict]) -> dict:
    """Check prior trajectories and exclude the initial receiver consistency call."""
    data = {mode: json.loads((folder / case / mode).read_text()) for mode in MODES}
    for ref in prior:
        if ref["name"] == case and ref["method"] in ("material_search", "alternating"):
            rows = data["base" if ref["method"] == "material_search" else "alt"]
            assert [r["J"] for r in rows[: len(ref["js"])]] == ref["js"]
    for row, extended in zip(data["base"], data["off"]):
        assert all(row[k] == extended[k] for k in ("J", "c", "nu", "pg", "F", "R", "A"))
    for mode, rows in data.items():
        for row in rows:
            row["discarded_trials"] -= int(mode != "alt")
            assert row["discarded_trials"] >= 0
    return data


def stop_only(rows: list[dict], divisor: int) -> list[dict]:
    """Apply two weak gains to the unchanged original recovery trajectory."""
    weak = 0
    for row in rows[1:]:
        weak = (
            weak + 1 if row["rescue"] and row["gain"] < row["useful"] / divisor else 0
        )
        if weak >= 2:
            break
    reason = "minimum_useful_gain_reached" if weak >= 2 else "budget_exhausted"
    return rows[: row["iteration"]] + [dict(row, stop=reason)]


def matched(data: dict):
    """Compare the last complete states within each common ceiling."""
    baseline = data["alt"]
    variants = {
        **data,
        **{f"stop_only_{f}": stop_only(data["off"], f) for f in (10, 100, 1000)},
    }
    for mode, run in variants.items():
        if mode == "alt":
            continue
        for key in ("cpu", "solves"):
            limit = min(run[-1][key], baseline[-1][key])
            for seq in (run, baseline):
                row = [r for r in seq if r[key] <= limit][-1]
                yield dict(comparison=key, budget=limit, variant=mode, **row)


def main() -> None:
    """Write both original CSV layouts into a fresh output directory."""
    reference, folder, output = map(Path, sys.argv[1:])
    prior = (reference / "original/reference/results").read_text().splitlines()
    runs = [histories(folder, case, list(map(json.loads, prior))) for case in CASES]
    fields = list(runs[0]["alt"][0]) + ["stop"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "gain-history.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for data in runs:
            for rows in data.values():
                writer.writerows(rows)
    with (output / "gain-matched.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["comparison", "budget", "variant"] + fields
        )
        writer.writeheader()
        for data in runs:
            writer.writerows(matched(data))


if __name__ == "__main__":
    main()

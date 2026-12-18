"""Recover accepted H0 states using the original experiment at e3606e2."""

import csv
import json
import os
import runpy
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REGIONS = ("groove_sb1", "gouge_1", "groove_cb1", "groove_cb2", "gouge_2", "groove_sb2")


def capture(state, iteration, truth, nodes, records):
    """Copy only the fitted nodes and the scaled trace at accepted states."""
    if iteration not in (15, 16, 17):
        return
    model = state["self"]
    fields = model.velocity_model_handler
    labels = [key for key in REGIONS for _ in fields.idx_dict[key]]
    np.testing.assert_array_equal(
        nodes, np.concatenate([fields.idx_dict[k] for k in REGIONS])
    )
    records[iteration] = dict(
        nodes=nodes,
        labels=labels,
        x=fields.x[nodes],
        c_true=truth[0],
        nu_true=truth[1],
        c=state["best_velocity_model"][nodes],
        nu=state["best_damping_model"][nodes],
        predicted=state["best_synthetic_waveform"].copy(),
        scale=state["best_trace_scale"],
        observed=model.observed_waveform.copy(),
        t=model.observed_time,
        dx=model.grid_handler.dx,
        dt=model.sim_time_handler.dt,
        nx=len(fields.x),
        nt=model.sim_time_handler.num_t,
    )


def verify(rows, records, reference):
    """Require exact equality of every original non-timing column."""
    with (reference / "original/gain-history.csv").open() as stream:
        expected = [
            r
            for r in csv.DictReader(stream)
            if r["case"] == "H0" and r["mode"] == "off"
        ]
    assert len(rows) == len(expected) == 41
    for row, ref in zip(rows, expected, strict=True):
        row["discarded_trials"] -= (
            1  # Exclude initial consistency check as in compare.py.
        )
        for key, value in ref.items():
            if key != "cpu":
                actual = "" if row.get(key) is None else str(row[key])
                assert actual == value, (row["iteration"], key, actual, value)

    for i, state in records.items():
        window = (state["t"] >= 2) & (state["t"] <= 6)
        obs = state["observed"][window]
        residual = obs - state["predicted"][window]
        np.testing.assert_allclose(
            residual @ residual / (obs @ obs), rows[i]["J"], rtol=1e-13
        )
        for key in ("c", "nu"):
            truth = state[key + "_true"]
            err = 100 * np.linalg.norm(state[key] - truth) / np.linalg.norm(truth)
            np.testing.assert_equal(err, rows[i][key])


def export(records, destination):
    """Export a compact node table and a time table after trajectory verification."""
    destination.mkdir(parents=True, exist_ok=True)
    first = records[15]
    with (destination / "profiles.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "node",
                "region",
                "x_cm",
                "c_true",
                "nu_true",
                "c15",
                "nu15",
                "c16",
                "nu16",
                "c17",
                "nu17",
            ]
        )
        writer.writerows(
            zip(
                first["nodes"],
                first["labels"],
                first["x"],
                first["c_true"],
                first["nu_true"],
                *[r[k] for r in records.values() for k in ("c", "nu")],
                strict=True,
            )
        )
    with (destination / "waveforms.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_us", "observed", "p15", "p16", "p17"])
        writer.writerows(
            zip(
                first["t"],
                first["observed"],
                *[r["predicted"] for r in records.values()],
                strict=True,
            )
        )
    print({k: first[k] for k in ("dx", "dt", "nx", "nt")})
    print("Profiled gains", [r["scale"] for r in records.values()])


def main():
    """Run the original off branch in isolation without changing the source checkout."""
    reference, target = map(Path, sys.argv[1:])
    records = {}
    with tempfile.TemporaryDirectory() as work:
        os.environ["B"] = work
        sys.argv = ["study.py", "H0"]
        runpy.run_path(
            str(ROOT / "study.py"),
            init_globals={"collect_state": partial(capture, records=records)},
        )
        verify(json.loads((Path(work) / "H0/off").read_text()), records, reference)
    export(records, target)


if __name__ == "__main__":
    main()

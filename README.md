# lab_UW

Analyze ultrasonic waveforms from rock mechanics experiments, run DDS
(double-direct-shear) workflows, and validate their numerical models.

## Install and check

From a Git checkout with Python 3.11 or later and Poetry:

```bash
poetry install
poetry run python tools/check.py
```

GitHub Actions runs the same command. To run one part, pass `quality`,
`tests`, or `docs`. The documentation check rebuilds the complete Sphinx
site with warnings treated as errors. To keep the HTML output, run
`poetry run build-docs -E -a -W -b html docs docs/_build/html`.

Quality checks cover tracked and new non-ignored Python files. Ruff checks
lint, imports, formatting at 88 columns, and cyclomatic complexity. The
structural checks measure physical function and module lines and control
statement nesting. Existing findings are recorded in
[`tools/quality-baseline.json`](tools/quality-baseline.json) so they cannot
grow silently. Reduce baseline entries explicitly when removing debt.
Use `poetry run python tools/check.py quality --against <base>` to verify
that a proposed baseline has only shrunk, as CI does. Scientific campaigns
are opt-in and have separate instructions.

## Run a DDS experiment

```bash
poetry run python local_optimization_FWI_velocity_1D.py --validate-config
poetry run python local_optimization_FWI_velocity_1D.py --config path/to/dds.json
```

The [default DDS control file](configs/experiments/dds.json) uses the
[bundled S-wave run-in example](lab_uw/examples/dds_s/README.md).
See the [control file and analysis guide](docs/experiment_control.md) for
record selection, synchronization, restart, and plots of saved results.

## Numerical validation

The installed `validate-reference` command and
`python -m lab_uw.validation.reference` accept the same arguments,
including the `pzt-block` subcommand.

- [S10938 model and conventions](docs/validation/s10938_method.rst)
- [S10938 reproduction commands and inputs](docs/validation/s10938_reproduction.rst)
- [Coupled PZT chain and block reproduction](docs/validation/pzt_instrumentation.rst)

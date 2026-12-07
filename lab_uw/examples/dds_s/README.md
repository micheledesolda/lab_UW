# DDS S-wave run-in example

The example from `r0072suw03anhdol_6035` includes the original B-scan
`waves/002_runin_S.bscan.tsv` with 9,232 S-wave acquisitions.
`mechanical/window.tsv` contains the original mechanical segment
and both synchronization triggers. The DDS workflow matches 9,179
acquisitions from 3268.65 to 4186.45 s. The example also includes the
`s_70V_100nm` source time function and metadata for the three blocks.

From the repository root, generate the diagnostics and save the preselection:

```sh
poetry run python local_optimization_FWI_velocity_1D.py
```

Results are written under `example_output/dds_s/runin/`. Inspection
figures are under
`images/adaptive_noise/mechanical_selection_inspection/002_runin_S/`.
The NPZ archive, decision CSV, and `initial_comparisons/` figures are under
`adaptive_noise/adaptive_noise_preselection/002_runin_S.bscan/`.

To run the global search and local inversion using the same command, set
`record_selection.preselection.mode` to `run` in
`configs/experiments/dds.json`. To start from the saved archive, set
`inspection.mode` to `off`, `preselection.mode` to `from_npz`, and
`preselection.input_npz` to this path relative to the control file:

```text
../../example_output/dds_s/runin/adaptive_noise/adaptive_noise_preselection/002_runin_S.bscan/S_adaptive_selected.npz
```

To select a different fixed interval, edit
`record_selection.mechanical.interval_s` and use mode `fixed`. To choose
it interactively, use `choose` with `interval_s` set to `null`. After
saving an interval you can use `reuse`.

# DDS experiment control file

From the repository root, after `poetry install`:

```bash
poetry run python local_optimization_FWI_velocity_1D.py --validate-config
poetry run python local_optimization_FWI_velocity_1D.py
poetry run python local_optimization_FWI_velocity_1D.py --config ~/run/dds.json --validate-config
poetry run python local_optimization_FWI_velocity_1D.py --config ~/run/dds.json
```

Copy `configs/experiments/dds.json` for a new experiment.
For example, replace the corresponding fields in the complete copy with:

```json
{
  "experiment": {
    "wave_type": "_p",
    "base_directory": "../laboratory",
    "uw_files": ["005_reload_ss_1_P", "011_reload_ss_1_P"]
  },
  "record_selection": {
    "mechanical": {
      "mode": "fixed",
      "interval_s": [30.0, 120.0]
    }
  },
  "output": {
    "outfolder_name": "p_example"
  }
}
```

Update the explicit paths for the UW data, mechanical data, blocks, STF
(source time function), and output. The distributed file points to the
bundled example. Configuration validation resolves paths and grids without
reading waveforms, experimental metadata, P2 matrices or checkpoints,
starting solvers, opening windows, or creating output directories.
Consumers check file contents, actual geometry, Nyquist and window
coverage when data are available. The filter requires
`0 < frequency_min_mhz < frequency_cutoff_mhz`.

## Formats 2 and 1

The distributed control file uses format 2. Format 1 files retain their
original field names and behavior. JSON accepts comments on separate lines
starting with `//`. Duplicate and unknown keys are errors. Runtime inputs
are resolved from a copy of the document. The document remains separate
from data, handlers, and continuation state.

### Record selection and continuation

Format 2 groups the following options under `record_selection`.

| Group | Modes |
| --- | --- |
| `mechanical.mode` | `choose` opens the selector, `reuse` requires a saved interval, `fixed` uses `interval_s`, and `all` skips mechanical selection. |
| `inspection.mode` | `off`, `save` to save figures and continue, or `save_only` to stop after inspection. |
| `preselection.mode` | `off`, `save_only` to write the NPZ and stop, `run` to continue in memory, or `from_npz` to start from a saved plan. |
| `consecutive_comparison.mode` | `off`, `report` to compute the comparison and continue, or `report_only` to stop after the comparison. |

A missing saved interval is an error with `mechanical.mode: reuse`.
To reuse an interval and run the inversion, select `reuse`,
`preselection.mode: run`, and `inspection.mode: off` or `save`.
`preselection.save_figures` and `consecutive_comparison.save_figures`
control their respective figures. `adaptive_runner` holds the scientific
and execution settings for the adaptive runner. In format 1,
`mechanical_selection.time_interval_s: null` lets the user reuse or choose
the interval during execution.

### Shared rules

- For active density, every selected block in `experiment.blocks_file` needs
  `material.rho` (g/cm³). The forward model uses these densities for the blocks
  and the candidate density for the gouge. For a P2 bank, the declared
  densities must match the matrices. `use_bank_metal_properties` applies
  to velocity only.
- `experiment.wave_type` selects `_p` or `_s`. Its explicit fields override
  `profiles.common`, including nested `source` fields. Grids are replaced
  in full. An omitted setting inherits the common value when available,
  otherwise an optional setting is left to its consumer. Required fields
  must exist after merging. Supported explicit `null` values override
  common values.
- Omit `experiment.uw_files` to use `profiles.*.uw_basename`, use `null`
  for all files, or provide a list of basenames. A basename is the part
  before the first dot. Synchronization indices come from the full
  ordered list for the polarization, independent of the selected subset.
  Numbers in filenames are unrelated to those indices. Point
  `uw_directory` at the full directory associated with the mechanical triggers.
- Grid fields such as `velocity_values_cm_us` accept a nonempty numeric
  list or `{"start": 0.16, "stop": 0.26, "count": 10}`. The latter produces
  an inclusive floating-point `np.linspace`. Intervals and other lists
  keep their own representation.
- Forward units are cm, µs, MHz, cm/µs, cm²/µs, and g/cm³. Mechanical
  acquisition intervals are in seconds, geometry diagnostic offsets are
  in mm, and the adaptive limit ending in `_m_s` is in m/s.
  Points per wavelength, step counts, gamma, taper, and scales are dimensionless.
- Explicit paths are absolute or relative to the control file directory.
  `~` is expanded. If `experiment.base_directory` is omitted or null, the
  fallback is `LAB_UW_BASE`, then the parent of the working directory.
  Logical filenames and automatically named subdirectories remain names.

### Runtime mapping and default paths

| Section | Runtime consumer |
| --- | --- |
| `experiment` | Machine, experiment, polarization, data directory, UW file list, mechanical basename, and block keys |
| `profiles.*` and `source` | Effective profile, HDF5 STF or calibrated source, and `source_receiver_config.source_amplitude` |
| Scientific profile fields | `velocity_initial_list`, `damping_initial_list`, impedance grids, `min_velocity2simulate`, `max_velocity2simulate`, `maxtime2simulate`, `frequency_min`, `frequency_cutoff`, `misfit_duration_us`, and `local_misfit_duration_us` |
| `preprocessing`, `forward`, `global_search`, `local_inversion`, `diagnostics`, `restart`, `parallelism` | Existing `params` keys, including nested groups |
| `record_selection` (format 2) | Selection, inspection, preselection, consecutive comparisons, and adaptive execution |
| `mechanical_selection` (format 1) | `params.mechanical_selection` with `experiment_key` derived from machine and experiment |
| `output` | Saving policy, `outdir_path_l2norm`, and `outdir_path_image` |

Defaults are rooted at `experiments_<machine_name>/<experiment_name>`:
`uw_data/data_tsv_files_p` or `_s`, `mechanical_data` with basename
`<experiment_name>_data_rp`, and `data_analysis/inversion_mechanical_interval.json`.
The shipped controls resolve `experiment.blocks_file` relative to the control
file, at `../modeling/blocks.json`.
Output goes to `data_analysis/<outfolder_name>` and the corresponding
`<outfolder_name>_images_and_movie` directory. When `stf_h5_path` is null,
the ordinary STF comes from `source_time_functions_p/stf.h5` or
`source_time_functions_s/stf.h5` under the STF experiment's analysis
directory. Explicit paths override these conventions.

### Source inputs and gain scan

| Entry point | Inputs and products |
| --- | --- |
| `identify_effective_source_wavelet.py` | Uses the reference B-scan, block metadata, and interactive direct-arrival picking. `lab_uw.workflows.wavelet` prepares the data. Outputs include `stf.h5`, `*_reference_calibration.json`, and figures. |
| `validate-reference` | Uses a steel trace, wavelet, packet JSON and geometry. Fits the scale on the direct arrival and checks reflections. `--source-duration-us` exports a `*.source.npz` usable as DDS `calibrated_source_path`. |
| `validate-reference pzt-block` | Regenerates the Green response for the 50 mm steel block, calculates coupled voltage, and compares with fixtures. The [PZT guide](validation/pzt_instrumentation.rst) describes the case, numerical checks, and scientific limits. |

The installed reference command and `python -m lab_uw.validation.reference`
share the same argument dispatch. Select an ordinary wavelet with
`stf_h5_path` and `stf_name`. A `calibrated_source_path` selects the NPZ
with its verified identity and embedded gain and requires unit gain in
the profile. Calibrated filter order and frequencies are checked on load.
STF truncation, global misfit and local misfit windows remain independent.
The local value `"stf"` uses the effective STF duration.

`diagnostics.source_gain_scan` runs the separate DDS gain diagnostic in
`lab_uw.workflows.source_gain_scan` with the FD backend and a unit source
amplitude. Its gains are relative to the nominal HDF5 amplitude or to
the embedded gain of the calibrated source. The effective source and
receiver response is identified jointly in this diagnostic.

The scan selects `record_numbers` (null selects the first valid record),
runs one propagation per velocity, damping, and density triple, then
evaluates the scaled unit response for each `gain_values` entry. The best
gain is diagnostic. An explicit `window_us` wins. A null value uses the
global `misfit_duration_us`, independent of STF duration.
`velocity_points` and `damping_points` subsample the impedance grids.
Use the explicit `velocity_values_cm_us`, `damping_values_cm2_us` and
`density_values_g_cm3` to override them. An explicit
`points_per_wavelength` overrides the impedance search resolution.
`export_only` saves inputs without propagation. `plot_maps: false`
retains tables and NPZ arrays.

With multiple records, `common_gain_*/ranked_minima.csv` ranks gains by
mean misfit and records each waveform's winning materials and boundary
flags. `all_interior_rank` ranks gains whose winners are interior for
every waveform. `common_gain_minima.png` plots misfit and the winning
materials. `best_fits.csv` and the per-record PNGs compare independent
winners for L2, squared Hellinger and their sum. The Hellinger time plot
matches RMS in the window. Run-in examples are
`configs/experiments/dds_runin_gain_scan.json` and
`configs/experiments/dds_runin_gain_scan_spectral.json` (gamma 1).

Runs reuse saved forward responses only for matching effective inputs.
The NPZ identity covers effective arguments, including materials and the
velocity limits used for spatial and temporal discretization. Output
names carry an identity prefix and map products are distinguished.
Missing or different identity prevents publishing over an occupied path.

### Alternative modes and inspection

- For global P2, disable local inversion and adaptive execution, select
  one P2 backend, and retain `free/body_force/velocity`. The bank resolves
  matrices via `teeth_bank.directory`, `LAB_UW_TEETH_BANK`, then the
  historical path next to the repository. The continuous model uses
  `teeth_continuous.model_directory`, `LAB_UW_TEETH_CONTINUOUS` or the
  provider defaults. Both take optional axes or materials. With an absent
  or null `misfit_interval_us`, use the automatic window. Explicit windows
  contain two increasing endpoints in µs.
- Local DDS material inversion requires `effective_surface`, the coupled
  operators, and L-BFGS. Global and calibration modes have their own
  requirements.
- Adaptive `output_subdirectory` is a single relative directory name or
  null. An omitted or null `local_inversion_workers` selects the existing
  automatic worker count for independent execution.
- In adaptive preselection, an explicit `signal_window_us` wins.
  With null and `signal_window_source: "local"`, the arrival uses the
  geometry of the first acquisition passing SNR and the available gouge
  velocities. For absent or null velocity fields it uses the median
  homogeneous velocity for the active polarization, for the gate only.
  Duration follows `local_misfit_duration_us`, including `"stf"`.
  The independent runner uses the frozen masks. The solver resolves the
  window for the subsequent local inversion.
- For same-waveform continuation, enable `restart.local_restart.enabled`
  and use the original `local_inversion.reduce_factor`. A null
  `pickle_path` uses the current result pickle. A null `output_directory`
  uses `local_continuations` beside it. The default is 200
  `additional_iterations`. Open only trusted checkpoints.
- Mechanical inspection uses the same API as the standalone program and
  receives the preprocessed, synchronized data. Remove the retired key
  `diagnostics.mechanical_selection_inspection.script_path` from old files.
  `only: true` stops after inspection for this diagnostic.
  `spectrum_max_mhz` defaults to the DDS cutoff. Null selects Nyquist and
  values above Nyquist are capped. The distributed file uses 8 MHz.
  `spectral_remove_mean`, `spectral_taper_fraction` and
  `spectral_zero_padding_factor` control this diagnostic only and default
  to true, 0.10 and 4. The taper is in [0, 1] and padding is a positive integer.

### Standalone inspection

Run the same inspection workflow for the original S calibration and DDS
run-in acquisitions:

```bash
poetry run python inspect_waveforms.py --config configs/inspection/s_100ns.json --output /tmp/uw-inspection-s100
poetry run python inspect_waveforms.py --config configs/inspection/dds_s_runin_002.json --output /tmp/uw-inspection-dds002
```

The presets use the same structure as `configs/inspection/default.json`.
Start with `input.data_root` relative to the JSON file, then choose
`input.files` relative to that directory or an `input.experiment` location.
Set `output.output_directory` relative to the JSON file and list the
requested `output.image_types`. `--output` overrides that directory.
Then specify channel and example selection, windows, processing and
plot settings. Use null for unused input alternatives or to select all
channels. Channel names are matched case-insensitively.

Both demonstrations use the full, original TSV in the shared collection
beside the repository. The S calibration has 100 rows and the DDS run-in
002 S acquisition has 9,232. Set the data root explicitly when that
collection is elsewhere. The DDS driver sends its existing preprocessed,
synchronized samples to the same numerical and plotting APIs. Only
the file-based entry reads acquisitions and filters them.

For library use, open the acquisition with
`lab_uw.data_io.ultrasonic.UltrasonicDataHandler.open(path)` and select
channels with `select_channels`. Use `with channel.select_waveforms(records) as raw:`
to scope temporary storage. The corresponding renderer
is `lab_uw.visualization.ultrasonic.UltrasonicPlotter`. Mechanical traces
and block metadata use `lab_uw.data_io.mechanical` and
`lab_uw.data_io.block_metadata`. Update Python imports before replaying
old scripts. Pickled class instances with retired module paths require
export from the old environment.

Windows are in µs, frequency is in MHz, and acquisition clocks are
converted to seconds using the declared unit. Full traces are filtered
before cropping. Example-only products visit only the selected rows.
Map and difference products process bounded blocks and keep large arrays
in temporary disk mappings. `processing.cache_directory` is relative to
the JSON file. The supported products include waveform examples and
overlays, amplitude and spectrum maps, spectrum distributions and
examples, waveform and spectral differences, and difference spectra.

The channel selection is a context manager. Use derivatives and their
mapped arrays inside that scope. `filtered` and `window` return new handlers.
The latter borrows the inclusive sample interval. `compute_spectrum`
replaces the window's spectrum in place. Copy values needed after the
next transform or scope exit. Access through `complex_spectrum` checks
the selected samples, their indices, both axes and the sampling interval
against a digest. A new selection or window starts without bins.
Example-only transforms retain the requested order. Filtered traces have
shape (records, samples), complex spectra (transformed records, bins).

For a window of $N$ samples at spacing $\Delta t$ in µs, optionally remove
each trace mean, then apply the configured Tukey taper. The unnormalized
real-input FFT uses $L=\max(256,p\,2^{\lceil\log_2 N\rceil})$ for padding
factor $p$. Keep frequencies $k/(L\Delta t)$ in MHz through the inclusive
cutoff. Magnitude and wrapped phase in radians come from those same
complex bins. Adjacent waveforms use $u_{i+1}-u_i$ at the pair midpoint.
Spectral differences use $|X_{i+1}|-|X_i|$ and difference spectra use
$|X_{i+1}-X_i|$. Each difference map has one fewer row. A single record
has no adjacent pairs. The block budget covers numerical working arrays.
The input reader, example displays and Matplotlib use additional memory.
Temporary storage includes the full filtered rows, complex bins and at
most one derived map at a time.

The distributed presets export PNG only. The personal profile
`configs/inspection/local.json` retains PNG plus PDF and the historical
PDF raster DPI. With an experiment input and no output override, its
figures go to that experiment's `standard_images` directory. The common
inspection publication profile in `lab_uw/visualization/_style.py`
inherits the semantic palette and typography from `PlotStyle`. The
`plots` section can override export settings and map dimensions.

Explicit `selection.example_indices` are zero-based. Figures and picks
follow the declared order, with only the first occurrence of each index
used. Acquisition identifiers such as `s.10` are preserved in figure
names. Files with the same acquisition stem in one batch get separate
`source-<id>` directories under the output root. Figure and pick exports
fail if the destination already exists. Use a fresh output directory to
repeat a run.

Batch export uses Agg. On a desktop, use the existing arrival-time picker
on the first filtered example for each file and channel. Use the button to
enable each pick, click the trace, then close the figure. Picks are stored
separately as JSON in `picks/`. Closing without a pick creates no file.
The configured windows remain intact.

```bash
MPLBACKEND=TkAgg poetry run python inspect_waveforms.py \
  --config configs/inspection/s_100ns.json --output /tmp/uw-inspection-picks --pick
```

The driver's historical `diagnostic_plot_only=true` prepares data and
creates directories, then skips the entire per-file workflow.
Diagnostic modes with their own `only` settings have separate behavior.

## Configuration API and provenance

`lab_uw.configuration.experiment.read_control_file(path)` reads a
document. `resolve_experiment(document, control_path=path)` validates
and resolves the in-memory document relative to the given path, which
may name an unsaved file. `load_experiment(path)` combines these steps.
`select_uw_files(paths, selection)` returns synchronization-index
and path pairs after indexing the entire list.

Each real run saves a new `<basename>.effective-config.<id>.json` alongside
the results, including the adaptive or restart subdirectory when used.
It records the effective profile, paths, runtime inputs, sync index,
resolved mechanical interval and normalized control-document hash.
On restart it records resolved control inputs. The restored scale and
window come from the checkpoint. For historical checkpoints without a
window, the runner reconstructs it or uses the explicit continuation
interval.

## Analyze saved DDS results

```bash
poetry run python -m lab_uw.analysis export results.pkl compact.analysis.pkl.gz
poetry run python -m lab_uw.analysis waveforms --results results_P.pkl --output analysis/waveforms
poetry run python -m lab_uw.analysis profiles --p results_P.pkl --gouge both --output analysis/profiles
poetry run python -m lab_uw.analysis pca results.pkl --all-times --output analysis/pca
poetry run python -m lab_uw.analysis mechanics results.pkl --output analysis/mechanics
```

Use trusted, complete pickle streams. Compact exports discard restart
state. Use complete results for waveform maps. Profiles preserve native
coordinates and thicknesses and distinguish estimated, reused, missing
and historically unknown profiles. Use `--mechanical` for a separate
mechanical input. The PCA default cut is 11000 s. Override it with
`--t-start-s` or `--all-times`. Mechanics uses the density-normalized
modulus `V²`, saved thicknesses and saved displacement. Specify
`--loading-rate-cm-s` explicitly to impose a ramp. To supply stiffness
instead of estimating it in this diagnostic, use `--stiffness-mpa-per-cm`.
Figures are PNG.

Waveform maps use saved observations, axes, scaled synthetic traces and
checkpoint windows. `--input-npz` redraws a cache. For old caches with
missing windows use `--window-results`, or specify `--window-us` or
`--full-window`. To reconstruct missing observations or build a dense
map, explicitly prepare the original acquisitions:

```bash
poetry run python -m lab_uw.analysis waveforms --results results.pkl \
  --output analysis/waveforms --reconstruct-observed --config ~/run/dds.json \
  --wave P --uw-basename 005_reload_ss_1_P --dense
```

Polarization and basename override the control file. The synthetics
still come from checkpoints. The control file resolves its relative
paths from its own directory. If omitted, the repository default applies.
`--main` can locate a control file beside a DDS driver without executing it.

### Material search and restart

| `global_search.global_material_mode` | Search axes | Fixed properties |
| --- | --- | --- |
| `kelvin_voigt_fixed_density` | Velocity and damping | `fixed_gouge_density_g_cm3` |
| `elastic` | Velocity and density | Zero damping |
| `kelvin_voigt_variable_density` | Velocity, damping and density | Block densities from the forward configuration |

The search uses P/S `impedance_*_values` and
`impedance_points_per_wavelength`. Velocity is in cm/µs, kinematic
damping in cm²/µs, and density in g/cm³. Each family selects the
sampled minimum of its objective. For a primary KV search,
`compare_elastic_material` adds a diagnostic elastic search without
changing the KV grid or local seed. The distributed DDS profile uses
variable-density KV.

| Optional stage | Search |
| --- | --- |
| `velocity_contrast_search_enabled` | Velocity contrast at constant gouge/groove travel time and fixed thickness and damping |
| `gouge_thickness_search_enabled` | Thickness redistribution at constant total thickness and fixed common velocity and damping |
| `joint_kinematic_search_enabled` | Joint redistribution and contrast at constant travel time. Axes can inherit individual search axes. |
| `density_search_enabled` | Common density diagnostic with fixed velocity and damping in physical-density propagation |
| `post_impedance_thickness_search_enabled` | Thickness redistribution with the selected KV properties |

Contrast, preliminary thickness and common-density analysis use the
historical homogeneous seed calculated at normalized density. The
ordinary physical global path skips this grid when those stages are
disabled. The operators for normalized and prescribed physical density
differ. The checkpoint records the effective optional axes, including
inherited joint axes, discretization and thickness parity tolerance.

`local_inversion.local_material_mode` uses the same three modes. In
fixed-density KV the seed density profile is retained. Where density is
active, only pure gouge nodes can vary it. Local elastic inversion
requires an elastic seed and zero damping.
`local_optimizer.parameterization` selects `velocity_damping` or
`modulus_viscosity`. `density_bounds_g_cm3` gives explicit bounds.
With null, active density uses the configured impedance-axis bounds.

The projected L-BFGS controls below are a fragment of `local_optimizer`.

```json
{
  "active_parameters": null,
  "recovery_gain_absolute": 0.001,
  "recovery_gain_relative": 0.00001,
  "stopping_gain_absolute": 0.001,
  "stopping_gain_relative": 0.00001,
  "weak_cycles": 2
}
```

Null selects all coordinates allowed by the material mode. Otherwise supply
a nonempty subset of `["c", "nu", "rho"]` or `["M", "eta", "rho"]` in the
selected parameterization. Elasticity excludes dissipation and fixed-density
KV excludes density. Inactive coordinates stay fixed. When density varies,
fixed velocity and kinematic viscosity imply varying modulus and dynamic
viscosity. Conversely fixed M and eta imply c = sqrt(M/rho) and nu = eta/rho.
Physical bounds still apply.

Each gain threshold is max(absolute, relative × current J). A smaller
L-BFGS decrease triggers recovery. The final decrease after recovery
determines weak cycles. Set **both** stopping entries to null to disable
gain stopping alone. Stalled searches still count toward the cycle limit.
A complete historical minimum-gain pair represents equal thresholds.
Mixing historical and split settings is invalid.

Read `reason` for termination. Only `projected_gradient_converged` sets
`mathematically_converged`. The legacy adaptive readiness flag `converged`
also admits `insufficient_improvement` and `no_active_parameters`.
After `budget_exhausted`, a compatible continuation retains search state.
After `insufficient_improvement` or `search_failed`, continuation requires
an allowed policy change and resets weak cycles. This is a new batch,
distinct from exact restart. A zero budget gives `evaluation_only`.
Numerical breakdown reports `numerical_failure` and propagates the error.

### Coupled modulus and density projection

At pure gouge nodes with both modulus and density active, the speed
limits couple the two coordinates. Assume positive density, positive
velocity limits and fixed positive optimizer scales. Write
`m = M/s_M`, `r = rho/s_rho` and `e = eta/s_eta`.
With `a = c_min² s_rho/s_M` and `b = c_max² s_rho/s_M`, the feasible
polygon has `r_min <= r <= r_max` and `a r <= m <= b r`. Density limits
here are divided by `s_rho`. Active viscosity projects independently
onto `e >= 0`. The metric is Euclidean in the scaled coordinates.

For input (u, v), first clip v to the density interval and clip u to
the corresponding modulus interval. This gives the input for a feasible
point and covers a nearest point on either constant-density face.
For each slope k in {a, b}, project orthogonally onto the line, then
restrict the result to the segment:

```text
t = clip((k u + v)/(1 + k²), r_min, r_max)
(m, r) = (k t, t)
```

Choose the closest of the three candidates. The endpoints include all
four corners. At fixed M, intersect the physical density bounds with
[M/c_max², M/c_min²]. At fixed density, clip M directly. The physical
velocity and kinematic viscosity parameterization keeps independent
bounds. Frozen coordinates are stored in the selected parameterization.

Let P denote this projection and g the scaled gradient of J/2. Stop for
stationarity when the infinity norm of x − P(x − g) is within tolerance.
For d = P(x − g) − x, the projection inequality gives g·d ≤ −‖d‖².
For a quasi-Newton proposal P(x − H g) − x this guarantee does not hold.
Test its actual slope, discard unreliable curvature and fall back to d
if the proposal fails the descent safeguard. For example, on m = r at
(1, 1), g = (−2, 1) and −H g = (0.1, −0.2) give an uphill projected
step (−0.05, −0.05) despite an initially negative slope.

Each trial uses y = P(x + alpha p). Require strict improvement and
J(y) ≤ J(x) + armijo g·(y − x). This historical coefficient corresponds
to half the configured value when expressed with the gradient of J.
The cache key, model evaluation and accepted curvature displacement use
the feasible point. The trial direction name identifies the originating
proposal. A modulus recovery may also move density. For coupled searches
`increment_inf` reports the maximum absolute accepted change in each
unscaled optimization coordinate, including zeros for frozen coordinates.

At c = 0.35, rho = 2 and nu = 0.001 with speed bounds [0.15, 0.35]
and density bounds [1, 4], take J = (M − 0.30)². With scales
(0.245, 0.002, 2), the upper face is m = r. The projected negative
gradient increases both m and r by 0.0067375. Sequential clipping
incorrectly gives a zero step. Coupled continuations now require
`projection_revision = scaled_modulus_density_polygon_v1`. Earlier
scientific results remain readable. Start a fresh optimization from a
verified model to change projection rules, without importing old curvature.

### Saved objectives and continuation

`global_objective_list` stores the global objective. Results include
the axes, primary family and local selection. Local checkpoints save
policy, bounds, profiles and amplitude scale. Ordinary continuation
also requires the saved global row with gamma, taper, and direct-arrival
local window contract, including padding and the origin and value of its
duration. The global window remains independent. Missing or incompatible
contracts stop restart before writing. `local_restart` opens a new
L-BFGS batch on the same record using the verified policy and scale.
This differs from resuming a pending adaptive job. Checkpoints without
the R035 contract must be regenerated.

### Figures from saved searches and inversions

In `output`, `plot_objective_maps` enables sampled maps,
`plot_candidate_waveforms` sets per-candidate figures, and
`plot_constitutive_maps` enables constitutive and spectral diagnostics.
DDS writes the primary sections together to `global_objective.png`
under `joint_impedance_material_search` or `elastic_material_search`.
`plot_waveform_comparisons`, `plot_material_profiles`,
`plot_local_convergence`, and `plot_local_summary` select their
respective products. `plot_save_interval` sets their cadence. Inspection,
gate and calibration diagnostics have separate switches. The historical
`l2norm_plot` supplies the fallback for absent `plot_objective_maps`
and retains the homogeneous seed figures. Optional `*_plot_all` flags
further limit per-candidate figures.

`objective_map_levels` gives finite, strictly increasing color thresholds.
Cells meet at sample midpoints. Out-of-range values are triangles,
missing samples gray, failures crosses and minima stars. The 3D winner
is circled in its section. At repeated coordinates the cell shows the
lowest valid score. Diamonds identify differing scores or a mixture of
success and failure. Maps report both evaluations and unique coordinates
and do not interpolate the grid.

```sh
poetry run python -m lab_uw.visualization.material_maps results.pkl \
  --record 42 --phase both --output figures
```

For paired P/S figures add `--paired-input results_s.pkl --paired-record 91`.
The pair needs opposite polarizations, the same search phase,
compatible actual UW times within `--pair-time-tolerance-s` (default
zero), and matching material mode and gamma for paired maps. Results
store the synchronized `uw_acquisition_time_s` and the associated
`mechanical_sample_time_s` in seconds. The historical field
`acquisition_time_s` remains the mechanical time for reports and restart.
Without actual UW times the pair is unverifiable (exit code 2).
Use `--products` and `--levels` to control rendering. CSV and NPZ inputs
continue to support constitutive figures. If local convergence history
is missing, the CLI reports the unavailable product and writes the
other requested, available figures (exit code 0).

Time comparisons use the saved amplitudes. Both spectra use the same
window, mean removal, a 10% Tukey taper and padding to four times the
next power of two, with at least 256 samples. Peak normalization is for
display. The figure uses the saved diagnostic band when available
and displays spectral distance and objective from the result.
Incomplete, reused, or teeth-only results can lack some products.

### Adaptive execution and preselection

`adaptive_inversion` holds gate windows, thresholds, confirmation and
iteration budgets. Sequential execution starts from the last accepted
model. Independent execution starts from the homogeneous model or
the first local estimate according to `initial_model`. A reused record
inherits the model and provenance without a new forward evaluation.
The replaced optimizer monitor keys (`noise_stop_factor`,
`plateau_noise_fraction`, `block_accepted_updates`, `patience_blocks`,
`update_block_accepted_updates`, `update_patience_blocks`,
`update_plateau_noise_fraction` and `probe_factors`) are retired.

With `record_selection.preselection.mode: save_only` the runner stops
after export. For `run` with `adaptive_runner.mode: sequential`, the
first selected waveform supplies the global seed and first local
reference. All selected waves are inverted in plan order, using the
previous accepted model. The same applies with `from_npz`. In-memory
execution keeps the full matrix and original UW indices. Without a
preselection plan, the sequential gate can select reuse.
`all_gate_decisions.csv` records associations, SNR, references, metrics,
thresholds, decision reasons and frozen windows, including rejections.
These comparisons do not supply inversion objectives. To rerun an old
sequence that reused preselected waves, select a new output directory.
A consistent already-inverted prefix can be resumed there.

`preselection.save_figures` controls figures for selected acquisitions
after the first reference. `consecutive_comparison.save_figures` controls
the separate consecutive comparison. `plot_gate_updates` and
`plot_gate_reused_records` control gate figures, including pending
comparisons according to their outcomes. Figure switches leave the
numerical outputs unchanged. The workflow reuses matching preselection
products under `adaptive_noise_preselection/<dataset>`, including a
previously suffixed directory. It uses a new suffixed directory when
the standard destination contains a valid plan for different inputs.

To continue in a second process, select `from_npz` with the generated
`P_adaptive_selected.npz` or `S_adaptive_selected.npz`. The path is relative
to the control file. Enable sequential execution and disable inspection.
The saved samples, axes (µs), clocks (s), source, geometry and selection
are inputs. The compact array position is distinct from the original
`uw_idx`. The result stream inherits the saved original input name.
Use the same result directory when resuming an existing stream.
NPZ input is separate from manual restart, gain scans, inspection and
independent execution.

Schema 2 verifies a SHA-256 digest of the arrays and metadata, including
associations, windows, source, and provenance. Provenance covers all
matched records considered during preselection, including gate
rejections, and metadata for unmatched associations. Samples from
unmatched traces are outside the digest. The loader verifies the
available payload without reconstructing provenance from selected
records alone. Export and load require finite samples inside the plan
windows. Samples outside the windows remain intact. The runner
checks the samples in its own windows.

Adaptive restart uses identity version 2. Scientific settings,
effective geometry, and inputs must match. Diagnostic annotations,
allowed iteration budgets and figure switches can change. Independent
R036 checkpoints remain compatible when equivalent. Schema 1 exports
and older incompatible checkpoints require a fresh preparation or run.

## Read, filter and inspect a single channel trace

From the checkout, pass the path of a TSV acquisition to this example.
The channel name is needed only for a multichannel TSV and must match
the recorded name. For a cycle-based HDF5 acquisition, replace the
`open` call with `UltrasonicDataHandler.open(path, channel=2, average=False)`
to read channel 2 without averaging cycles.

```bash
poetry run python - acquisition.tsv ch1 <<'PY'
import sys
from pathlib import Path

from lab_uw.data_io.ultrasonic import (
    MultiChannelUltrasonicDataHandler,
    UltrasonicDataHandler,
)

path = Path(sys.argv[1])
acquisition = UltrasonicDataHandler.open(path)
channel = (
    acquisition[sys.argv[2]]
    if isinstance(acquisition, MultiChannelUltrasonicDataHandler)
    else acquisition
)
raw = channel.waveform_data[0]
filtered = channel.copy_trace(0).bandpass(freqmin=0.1, freqmax=6.0)
frequency_mhz, magnitude, phase_rad = filtered.compute_amplitude_phase_spectrum(
    remove_mean=True, taper_fraction=0.1
)
print(raw.shape, filtered.waveform_data[0].shape, len(frequency_mhz))
PY
```

Choose cutoffs within the channel's Nyquist frequency. The
`sampling_interval_us` property is in µs per sample. Its reciprocal
is the sampling frequency in MHz. The on-disk metadata key
`sampling_rate` still stores the interval for compatibility with existing
files. The waveform axis is in µs and the magnitudes are unnormalized.
`bandpass` replaces samples on its receiver and returns that handler.
Here only the copied trace is filtered. The original acquisition and
its trace remain available.

## Inspecting a physical specimen and DDS before discretization

Run from the repository root with the default DDS control. The example uses
the historical mechanical input for record 10938. No waveform or grid is needed.

```python
from lab_uw.configuration.experiment import load_experiment
from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.modeling.medium import HomogeneousMedium, GougeLayer
from lab_uw.modeling.dds import DDS

config = load_experiment()
blocks = BlockMetadataHandler.open(config["blocks_file"])
steel = HomogeneousMedium.from_metadata(blocks["steel_reference_Q80"])
side1, central, side2 = (
    HomogeneousMedium.from_metadata(blocks[config[key]])
    for key in ("side1", "central", "side2")
)
h = 0.7906467018815103 / 10  # rgt_lt_mm per layer, converted to cm
medium = DDS(side1, GougeLayer(h), central, GougeLayer(h), side2)
print(steel.length_cm, medium.regions_cm, medium.core_travel_time_us("S"))
```

The example gives a 5 cm reference, nine ordered DDS intervals and
19.227504 µs through the three solid cores. Local lateral +z runs from
bond to tooth tips. DDS reverses side2 and puts the origin at the Tx bond.
The external envelope includes cavities outside the rectangular acoustic
volume. Use the central tip planes and the mean gap between opposing tips.
Each layer receives the measured thickness. The alternate input
`lt_ec_mm` gives 0.840429 mm per layer. Numerical snapping is separate.

The lateral blocks are `MDS_side1` and `MDS_side2`. Their sensor and mounting
IDs use the same prefixes. Only `provenance.entry` refers to the original
archive keys. Regenerate products bound to the previous catalog digest.

Catalog version 1 groups geometry, material, permanently mounted transducers
and provenance. Map old x/y/z to x_cm/y_cm/z_cm, z_pzt2grove to
bonding_to_tips_cm, h_grooves to tooth_height_cm, density_g_cm3 to rho
and velocity_s/p to c_s/p. Explicitly supply side1, central and side2
IDs. Choose tx_sensor and rx_sensor by ID or leave null for a unique
matching wave type on each side. The two PZT speeds in the historical
lateral records describe the P sensor alone. The S sensor supports
effective_surface. An explicit stack requires known compatible thicknesses
and wave speeds on both mounts. For variable-density DDS propagation
with explicit layers, supply matching `physical_constants.rho` in g/cm³.
The density-normalized operator uses unity throughout. The separate
reference waveform solver uses speeds only. Solid `nu: null` means
unknown and `nu: 0` means explicitly elastic. Both use the elastic
approximation. Nonzero solid viscosity is unsupported.

The P sensor measures 5 × 7 × 0.5 mm and the PIC255 S sensor measures
5 × 5 × 0.25 mm. Only thickness sets the axial layer width. The scalar
1D stack selects the speed for the requested wave type. Sensor orientation,
polarization, local position, transverse size and bond data are retained
as metadata. They do not set a directional response, aperture, operator
offset or adhesive layer. The effective surface has no PZT grid nodes.
Unknown values stay null. Preserve
measured bonding data per sensor and change mounting_id after rebonding.

Use cm, µs and g. Convert rho, speed and kinematic viscosity to SI by
multiplying by 1000, 10000 and 100 respectively. Convert the native
modulus, impedance and dynamic viscosity by 1e11, 1e7 and 1e5 respectively.
Access missing properties only after identification. Use
`layer.with_properties(normalized_position=[0, 1], c_s=[0.12, 0.15])`
for a two-point profile. Use `medium.with_gouges(layer1, layer2)` at
fixed thickness or `medium.with_gouge_thicknesses(h1, h2)` for scalar
models. These return new objects. Profile resizing requires explicit transport.

For active DDS runs, migrate external flat records to the versioned catalog.
Keep the original S10938 evidence untouched. Regenerate preselections
and restart products if catalog bytes, block placement or mounting identity
change or cannot be verified. Archive the exact catalog alongside controls.
The explicit PZT domain now terminates in receiver PZT. Even a formerly
zero-width backing could affect an inclusive endpoint and velocity limits.
Recompute such references before comparing predictions.

## Sampling media for 1D propagation

Continue from the specimen and DDS example above. The following material
values and bandwidth illustrate the API. They do not establish calibration
or adequate experimental resolution.

```python
import numpy as np
from lab_uw.modeling.grid import Grid1D, SimulationTime
from lab_uw.modeling.materials import MaterialModel1D

steel_grid = Grid1D.from_medium(steel, intervals=500)
steel_fields = MaterialModel1D.from_medium(steel, steel_grid, wave_type="S")

first = medium.gouge1.with_properties(
    normalized_position=[0.0, 0.5, 1.0],
    c_s=[0.14, 0.12, 0.14], rho=1.9, nu=0.0002,
)
second = medium.gouge2.with_properties(c_s=0.14, rho=1.9, nu=0.0002)
dds = medium.with_gouges(first, second)
grid = Grid1D.from_medium(
    dds, minimum_velocity=0.10, maximum_frequency=2.0, points_per_wavelength=12,
)
fields = MaterialModel1D.from_medium(dds, grid, wave_type="S", transition="ramp")
time = np.arange(0.0, 7.0, 0.025)
clock = SimulationTime(time, grid.dx, max_velocity=0.32, maximum_nu=0.0005)
for name in grid.transition_regions:
    nodes = grid.region_indices(name)
    print(name, grid.region_coordinates(name), fields.velocity_array[nodes])

fine = Grid1D.from_medium(dds, dx=0.003)
print(fine.requested_dx, fine.dx, fine.interval_count)
fixed = SimulationTime(time, fine.dx, max_velocity=0.32, maximum_nu=0.0005, dt=0.001)
```

Choose exactly one resolution. The wavelength bound is
`(minimum_velocity / maximum_frequency) / points_per_wavelength` in cm
for speed in cm/µs and frequency in MHz. For this bound or a prescribed
`dx`, use at least two intervals and round the required count up. The
realized step is the full domain length divided by that count. An explicit
integer count directly fixes the resolution and leaves `requested_dx`
unset. N intervals have N+1 nodes, including both ends.

The default effective domain starts at the entry bond. Passing
`embedding="legacy_stack"` and `pzt_thickness_cm` extends the axis on
both sides. Supply matching mounted sensor records keyed by `tx` and
`rx` in `transducers` for explicit layers. Effective regions own their
left endpoint. The last region includes the final node. Explicit layers
retain closed, potentially overlapping memberships and the historical
field assignment order. A zero-width PZT has no nodes. A single terminal
node retains the receiver material.

Numerical fields are vectors of length `grid.total_grid_points`.
`velocity_array`, `density_array` and `damping_array` carry cm/µs, g/cm³
and kinematic viscosity in cm²/µs respectively. Setting
`density_model_enabled=False` selects the unit-density operator.
Profile samples use strictly increasing normalized physical coordinates
in [0, 1]. Evaluate linearly at `(x - left) / (right - left)` within
the region. Reject extrapolation. This operation does not move an
accepted profile to a new acquisition. The ramp interpolates squared
speed, density and kinematic viscosity in contact order. Ramps use the facing
numerical gouge sample (first at entry, last at exit). A physical endpoint
can lie between nodes or belong to the next region. For example, two
samples at normalized positions 0 and 0.5 of a linear 0.10 to 0.18 cm/µs
profile give an exit speed of 0.14 cm/µs. A one-node ramp takes speed and
kinematic viscosity from that facing sample and keeps the starting density
(solid at entry, sampled gouge at exit). Transfer matrices use their own propagation operator.

Use `fields.with_properties(velocity=c, density=rho, nu=nu)` for a trial
with prescribed full nodal vectors on the same grid. Omitted arrays are
copied. This retains independently inverted effective transitions.
The number of physical profile samples, propagation nodes and inversion
parameters can differ. The inverse parameter mapping remains future work.

The clock uses µs and the upper bounds on speed and kinematic viscosity.
Choose bounds valid throughout the search. With CFL factor C (default 0.4)
the clock requires `max_velocity**2 * dt**2 + 2 * maximum_nu * dt <= (C * dx)**2`.
The automatic step divides the first observation interval into the minimum
stable integer number of steps. If that estimate misses observation ticks,
retry using the full duration divided by the number of observation intervals.
This limits accumulated subtraction error at nonzero origins. Accept the retry
only with a constant integer stride and the same alignment tolerance.
Prescribed steps are never re-estimated. Both automatic and prescribed steps must
place every distinct observation on a distinct simulation tick relative
to the first observation (absolute tolerance 1e-8 ticks).

The axis starts at zero and includes the rounded final tick. Incompatible
axes raise an error. For observations at 0, 0.01 and 0.021 µs with an
automatic step of 0.01 µs, prescribe a stable aligned step such as 0.001 µs.

### Sequential DDS initialization on a fixed lattice (4B.2a)

Start with a prepared FD modeler whose grid was built from a physical DDS.
The measured input is the thickness of **one** layer in mm. For an
acquisition with the same observation clock and mounting, prepare the
next numerical chain before replacing the accepted model.

```python
medium = modeler.medium
h = measured_thickness_mm / 10
next_medium = medium.with_gouge_thicknesses(h, h)
next_modeler = modeler.with_medium(next_medium)
next_grid = next_modeler.grid_handler
print(next_medium.gouge1.thickness_cm, next_grid.region_thickness_cm("gouge_1"))
```

The returned chain has independent fields, Tx/Rx weights and time samples.
It has no current observation, synthetic trace, misfit or wavefield.
Update the acquisition and inversion inputs separately. The five operational
inversion, reuse and restart paths still use their previous initialization.
Do not pass an adapted chain into those legacy paths or treat it as an
exact restart. The schema 1 checkpoint excludes transient grid identity
and adaptation data. Physical profiles with prescribed normalized positions
require explicit replacement via `DDS.with_gouges` when changing thickness.

Use `adapt` and `with_medium` only for geometry changes. They compare
the two layers' physical prescriptions, including profile coordinates.
This leaves independently estimated nodal fields free to differ from
their initialization. To prescribe a different material at the same
physical thickness, reconstruct the fields explicitly. For example, on
an effective-surface S model with physical density enabled:

```python
replacement = next_medium.with_gouges(
    next_medium.gouge1.with_properties(c_s=0.20), next_medium.gouge2
)
rebuilt = MaterialModel1D.from_medium(replacement, next_grid, wave_type="S")
```

Reconstruction checks the physical region lengths and the stored
numerical partition independently. It resamples the prescriptions and
rebuilds the ramps, discarding independent nodal estimates in the new
fields. A replacement gets its own grid binding. Use `rebuilt.grid`
for further adaptations. The original model and grid remain unchanged.

For a diagnostic on a prepared chain the same operations are available
individually. Each transfer requires the actual originating grid.

```python
next_grid = modeler.grid_handler.adapt(next_medium)
initial = modeler.velocity_model_handler.transfer_to(next_grid, method="affine")
tx = modeler.source_handler.transfer_to(next_grid)
rx = modeler.receiver_handler.transfer_to(next_grid)
```

- The transmitting end stays fixed. Physical central and receiving blocks
  translate by dh1 and dh1 + dh2. Each numerical gap keeps its realized
  span while the requested thickness is within 0.51 dx. Otherwise it
  changes by whole intervals, preserving the original subcell offset of
  rigid interfaces. Round the target count to nearest even after removing
  that offset. Keep at least one nominal interval and one existing sample.
  A layer initially at six or seven intervals retains that count at 6.5 dx.
  Always read the physical dimensions from DDS. A closed legacy interval
  can contain both endpoints and thus one more sample than intervals.
- Transfer the three nodal arrays (cm/µs, g/cm³, cm²/µs) by linear
  interpolation in each numerical layer's local normalized coordinate.
  Hold the nearest available sample at an unsampled end. A singleton
  extends constantly. Empty source layers fail. Unchanged partitions
  copy exactly. Keep the existing shared-node ownership and transfer
  inverted teeth and solid properties by local index. The density seed
  implies no mass balance. A normalized initialization does not predict
  deformation or prevent cumulative smoothing of narrow bands.
- For a restriction comparison use
  `modeler.with_medium(next_medium, transfer="central_boundary")`.
  Drop samples next to the central block and reject insertion in either
  gap. This reproduces the old restriction on matching disjoint partitions.
  The old total-length guard could miss redistribution or count a shared
  endpoint as another interval.
- Spatial operators must be supported on their respective rigid ends.
  Their weights move by the numerical block offset without renormalization.
  A changed block, incompatible grid, unsupported operator or violated
  resolution or stability bound requires a new preparation. No automatic
  time resampling or solver execution occurs during adaptation.

### Evaluating a prepared finite-difference experiment (4B.2b.2)

After preparing the measurement chain, evaluate a MaterialModel1D on the
same Grid1D instance as the spatial operators. A trial can be constructed
with `material.with_properties(...)`. A matching array length alone is
insufficient. For a prescribed real scale and the verified effective surface
operator, use the following sequence.

```python
from lab_uw.inversion.objective import relative_waveform_objective

trace, field = modeler.forward(material, store_wavefield=True)
loss = relative_waveform_objective(
    observed, scale * trace, interval, spectral_gamma=gamma, return_gradient=True
)
dc, dnu, drho = modeler.material_gradient(
    material, field, scale * loss["gradient_predicted"], include_density=True
)
```

The trace is unscaled and sampled at observation times. Receiver-only
evaluation returns the same observable and None for the field. Neither
evaluation publishes a trial model or prediction, including on failure.
The derivative reads the supplied displacement without modifying it.
The inverse problem must pair each field with its generating material,
clock, forcing, boundary conditions and receiver. Shapes cannot establish
provenance. Gradients are Euclidean nodal derivatives in the input units
(cm/µs, cm²/µs and g/cm³). The third result is None by default.

Row k of the (time, space) field stores the displacement **after** the
update driven by source sample k, starting with two zero states. The code
labels that row with simulation time k times dt, without an extra initial
row. Receiver weights sample displacement. Velocity uses centered temporal
differences with one-sided first and last differences. Linear interpolation
then samples observation times, extending endpoint values outside the
simulation axis. Use a common zero origin. The clock starts at zero while
the sampler uses observation times directly.

The verified adjoint transposes interpolation and velocity sampling before
reversing the free-boundary Kelvin–Voigt update. The body_force input is
prescribed acceleration independent of density. Unsupported combinations
and diagnostic interface models have no verified material derivative.
The historical legacy_stack exception retains fixed ends, legacy_increment
and displacement sampling, without density inversion. Its reverse
interpolation generally differs from the discrete transpose. For example,
sampling three equally spaced times at the two endpoints sends a central
unit pulse to zero. Reverse interpolation of two ones gives three ones,
whereas the transpose gives (1, 0, 1). Do not use this branch as evidence
of gradient accuracy.

#### Prescribed observation gain and local inversion

Each polarization source specifies `gain`, `gain_provenance`,
`instrument_configuration` and `excitation`. The gain is a dimensionless,
finite positive multiplier on the receiver trace after the source settings
have been applied. The shipped value 1 preserves the assigned source
amplitude. It does not certify an absolute calibration. Select a value
using the independent gain scan or a compatible calibration and record
the evidence and validity in the profile. Use unity with the embedded
steel-reference correction or future absolute Tx/Rx calibration.
Reassess the choice after rebonding or changing voltage or electronics.
The experimenter must identify hardware changes outside the recorded
configuration. Never apply the same correction at both source and receiver.

For a prepared modeler, one selected UltrasonicDataHandler and local
sample indices, use the resolved experimental settings.

```python
from lab_uw.inversion.local_setup import MaterialInversionConfig
from lab_uw.inversion.medium_properties import MaterialInversion

settings = MaterialInversionConfig.from_experiment(params)
inversion = MaterialInversion(modeler, observed, interval, settings)
inversion.run_local(parameterization="profiles", method="lbfgs")
accepted = inversion.modeler
```

The constructor checks the recorded gain identity by default. Only for a
fresh unbound numerical model, explicitly pass `first_association=True`
to bind it to the prescribed experiment. Never use this for restoring a
checkpoint with missing provenance. Prepared experimental models must
already carry their gain identity.

The observation contains one trace of shape (1, nt) on the prepared
microsecond axis. Keep the acquired units and processing metadata on the
handler. The inverse problem copies the samples and window. Do not change
the prepared chain during the run. The same modeler retains accepted
material arrays, raw trace, scaled trace and optionally the full field.
Trials are private until the full forward confirms the receiver-only
objective and strict improvement. A rejected proposal records diagnostics.
An interrupted step restores accepted references and optimizer memory.
A zero budget evaluates and finalizes the initial prediction.

For unscaled receiver trace F(m), set p = a F(m). With W selecting
and tapering the interval, the reported objective for nonzero signals is
`J_gamma = ||W(p-d)||² / ||Wd||² + gamma D_f²`. The spectral term is one
minus the dot product of the unit-norm Fourier magnitudes of Wd and Wp.
The numerical zero-norm conventions are unchanged. The adjoint receives
`a grad_p(J_gamma/2)`, so the material derivative is
`F'(m)^T [a grad_p(J_gamma/2)]`. The gain is independent of m.
For d = q, Wq nonzero, gamma zero and unit gain, predictions q and 2q
give losses 0 and 1. Refitting would erase that amplitude information.

When M = rho c² and eta = rho nu, the components of the half-loss gradient
in constitutive coordinates are `g_M = g_c/(2 rho c)`,
`g_eta = g_nu/rho` and
`g_rho|M,eta = g_rho|c,nu - c g_c/(2 rho) - nu g_nu/rho`.
Transform before masking inactive coordinates. Global, local and continued
fits share the prescribed gain even when their objective windows differ.
Historical profiled results remain available for analysis. Exact restart
rejects incompatible or unidentified scales and obsolete optimizer states.

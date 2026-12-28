# Scientific procedures

[Plan](../development_plan.md) · [Settings](configuration.md) · [Questions](open_questions.md)

## External interface

Start with the [numbered commit card](../development_plan.md#6-development-sequence).
Read the short example there as the external scientific sequence. The detail
below expands its steps and exceptional paths. The script owns the choice to
publish. Functions in data_io own the format. Names ending in `_io` in examples are
local aliases for the corresponding product modules. Names of unimplemented
writer functions illustrate this boundary without requiring new wrappers.

**Design by example.** Read the relevant example before touching its callers.
The visible sequence, object responsibilities, scientific decisions and data
lifetimes constrain the implementation. A scientist should be able to follow
the experiment without opening a second orchestration module. Keep decisions
visible even when a kernel takes hundreds of lines internally.

In all examples `plotter` denotes the relevant visualization view supplied by
the rendering context. CLI setup, imports and view opening may be omitted.
The examples consolidate discussion and subsequent corrections. They are
pseudocode, not literal transcripts. Keep approved public names and behavior.
Local names, configuration spelling not yet in a schema, imports, constructor
keywords and rendering details illustrate intent. A call in a sketch alone
does not authorize a new class, wrapper or public method. Reuse an existing
equivalent operation. An ellipsis in a comment refers to the adjacent text.
If an architectural or scientific change is needed, show the smallest
before/after usage example and explain why.

| Commit | Read the example | Then consult only the relevant details |
|---|---|---|
| 03–04 | [Inspection](#inspection) | [Selection](#selection-decisions) and [payload](#selection-payload) |
| 05 | [Physical construction](#target-physical-construction) | [DDS geometry](#dds-geometry) |
| 06–07 | [Calibration](#calibration) | [Echoes](#steel-and-echoes), [correction](#numerical-correction), [payload](#calibration-payload) |
| 08 | [Global](#global) | [Objective](#global-score) and [payload](#global-payload) |
| 09 | [Local](#local) | [Transfer](#transfer-symmetry-and-gradient), [restart](#interruption-and-restart), [payload](#local-payload) |
| 10 | [Validation](#validation) | Corresponding production example |

### Three patterns from the working code

The extracts below are copied from the supplied source. Read them for style.
Only the fragments in this section keep the original spelling. Apply the
approved changes below when implementing the target.

**One level of scientific detail per block.** From `inspect_waveforms.py`,
inside `inspect_channel`. Every operation names its input. Filtering precedes
windowing. The two spectra are evaluated only when needed.

```python
examples = raw.example_records(config.selection.examples)
records = None if config.requires_all_waveforms else examples
settings = config.filter.for_channel(channel.name)
filtered = raw.filtered(settings, records=records)
plotter.filter_settings = settings
plotter.plot_waveforms(raw, filtered, examples)

if config.requires_direct_arrival:
    arrival = config.direct_arrival.for_channel(channel.name)
    direct_raw = raw.window(arrival)
    direct_filtered = filtered.window(arrival)

    if config.requires_raw_spectrum:
        direct_raw.compute_spectrum(config.spectrum, records=examples)
    if config.requires_filtered_spectrum:
        records = None if config.requires_all_spectra else examples
        direct_filtered.compute_spectrum(config.spectrum, records=records)
```

**A derived data object owns its metadata.** From `lab_uw/data_io/ultrasonic.py`.
A new window has no stale spectrum. The caller never handles storage internals.

```python
def window(self, arrival: tuple[float, float]) -> UltrasonicDataHandler:
    """Return an inclusive view with independent metadata and no spectrum."""
    direct = self._derived(self.waveform_data, np.arange(len(self.waveform_data)))
    return direct.select_waveform_window(*arrival)
```

**Let each owner perform its part of the transfer.** From
`lab_uw/modeling/modeler.py`, inside `with_medium`. These lines prepare
an independent candidate before validation. They do not publish it.

```python
grid = self.grid_handler.adapt(next_medium, hysteresis_grid=hysteresis_grid)
fields = self.velocity_model_handler.transfer_to(grid, method=transfer)
source = self.source_handler.transfer_to(grid)
receiver = self.receiver_handler.transfer_to(grid)
```

### Target script surface

Each root script exposes `main(argv=None)`. Parse the CLI there. The body of
the scientific procedure takes the resolved configuration. Follow this
pattern for the four scripts rather than creating a common runner.

```python
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = InspectionConfig.from_file(args.config)
    return inspect_waveforms(config)
```

Preserve the supported inspection CLI options for output and picking. The
short example omits them. Use the same settings validation for the GUI.
Root scripts do not import each other. When the main procedure grows, follow
the file-level and channel-level split of inspection. Keep numerical loops
inside the responsible scientific object.

```python
from lab_uw.data_io import selection, calibration, global_inversion, local_inversion

config = LocalInversionConfig.from_dict(settings)
resolved = config.to_dict()
dataset = selection.load(selection_path)
source, receiver = calibration.load(calibration_path)
seed = global_inversion.load_best(global_path)
profiles = local_inversion.load_profiles(local_path)
```

These are independent reading examples. The earlier product binding calls
`load_calibration` and `load_global_result` stand for imports from data_io.
Only the matching product module implements each read. In a script that defines
`calibration(config)`, `global_inversion(config)` or `local_inversion(config)`,
use explicit imports or module aliases for the like-named I/O module. Product
readers own file formats. Choose one binding of a calibration to the actual
ports. Do not apply a correction twice. The direct pair read above is useful
for inspecting the saved calibration. When loading onto a different installation
preserve the actual sensor identities and geometry. No generic project object
is required.

### Product identity and axes

Every payload table below is a **logical requirement**. Proposed storage
names outside the agreed local groups are sketches. No additional schema
classes are implied. Each run has an independent ID, human-readable name,
parent IDs and roles, input digests where available, creation time, software
revision, schema version, resolved settings, units, provenance and completion
state. Preserve a stable experimental record identifier across reads, views
and saved results. A row number after selection is never the original ID.

| Symbol | Meaning |
|---|---|
| N | Raw records in one channel before screening |
| K | Selected records of that channel in one interval |
| T | Samples per waveform on the recorded time axis |
| M | Mechanical samples on the mechanical clock |
| B | Frequency bins for a stated transform and band |
| Xᵢ | Number of spatial nodes at acquisition i |
| P | Number of sampled global candidates |
| Uᵢ | Accepted updates stored for acquisition i |

A waveform array is indexed by record then time. Each channel retains its
own record IDs and emission times. Equal time axes are stored once. Preserve
noncoincident shots. Incompatible sample axes require separate declared
groups or an explicit conversion with original timing retained. Do not
silently interpolate raw observations to match a solver.

### Target physical construction

```python
catalog = BlockMetadata.open("configs/modeling/blocks.json")
metadata = catalog["steel_reference_Q80"]
steel = HomogeneousMedium.from_metadata(metadata)
source = Source(steel.transducers["reference_S_z-"])
receiver = Receiver(steel.transducers["reference_S_z+"])
source.connect("Mistras", cable=tx_cable_id)
receiver.connect("Mistras", cable=rx_cable_id)
source.excitation = VoltageProfile.trapezoidal(
    voltage_V=-70, plateau_s=100e-9, rise_s=5.2e-9, fall_s=4.8e-9,
)
experiment = Calibration(steel, source, receiver)
modeler = UltrasonicModeler(experiment, analytical=settings)
wave = modeler.forward_simulation(
    method="analytical", propagation="finite_aperture", simulation_time=clock,
)
```

The identifiers are examples from the S study. Select the actual installed
pair. Omit unknown cable IDs and state electrical assumptions explicitly.
The physical catalog name does not set attenuation. The voltage values above
are example input assumptions, not measurements or universal defaults.

```python
# Alternative drives. Use exactly one for a given observation.
source.excitation = VoltageProfile.rectangular(voltage_V=-70, duration_s=100e-9)
source.excitation = VoltageProfile.from_samples(time_s=time, voltage_V=voltage)

# Independent port quantities, evaluated with the selected physical settings.
source.compute_response(frequencies)
receiver.compute_response(frequencies)
```

Record the voltage reference separately if the call does not encode it.
When changing the drive, invalidate dependent numerical and fitted responses
before the next prediction. An electrical voltage history is distinct from
a mechanical STF and from the recorded ADC data. A sensor can exist without
a role. For DDS the outer blocks can have different mounting coordinates.
For the reference and DDS cases, identify Tx and Rx from the acquisition.
Conventional electrodes cover the major faces. Preserve polarity and local
to global axis mapping. Do not infer tangential orientation from a face label.

## Inspection

Run `poetry run python lab_UW.py` for the local GUI. Choose a directory
with the desktop dialog (XDG Desktop Portal on Linux, with Zenity fallback) or pass `--project DIRECTORY`. The external scientific
scripts remain independent. The Development and Theory views retain a frozen
reference snapshot. Maintain the live interface in the application assets.

The inventory lists visible `*.bscan.tsv` exports directly under
`{DDS,calibrazione}/uw_data/{data_tsv_files,data_tsv_files_p,data_tsv_files_s}`
and in `only_p` or `only_s` directly under `data_tsv_files`. At least one
export suffices. The optional mechanical series is
`DDS/mechanical_data/<project directory name>_data_rp`. Opening a recording
indexes byte positions. The overview samples the B-scan for display. The
stress plot retains the native minima and maxima in chronological order per
horizontal interval. Full-resolution records stay in Python. Maps, overlays
and distributions use the requested record interval. Maps process all its
native samples in bounded blocks backed by temporary files.

The desktop inspection starts with processing presets from
`configs/inspection/local.json` for DDS and `default.json` for calibration.
Check these examples against the current acquisition. Enter missing channel
windows explicitly. Edits are scoped to the current project, export and
channel, and do not write the JSON files. A/B products use the two original
record IDs in the indicated order. Individual products start with A. Activating
B stacks the two records with shared axes for each physical quantity. Explicit
comparisons use both records. When synchronization is resolved, plot the
emission times in seconds, including the channel offset. Preserve the native
nominal coordinates on the source. With normalization enabled, divide each
filtered waveform by its own absolute peak in the displayed window (one for
zero traces). Apply the same divisor to its raw overlay and Fourier bins.
Differences are B minus A after this scaling. Magnitude differences and the
magnitude of complex differences remain separate. Maps use original scaling.

The peak SNR uses the supplied cutoff in µs on the active raw record.
Manual picks are click coordinates in µs on the full waveform of A.
Publication export reruns the displayed operation from native samples with
the same controls. CLI output and the browser use the same inspection
plotter. Map pooling uses the configured column and row limits before
encoding. Unsigned positive spectral maps use magma and logarithmic scaling
over the configured dynamic range. Signed differences retain symmetric limits.
The three spectral distribution panels show examples, logarithmic counts and
linear counts.

The server keeps up to two TSV indices, two reduced overviews, one mechanical
series and the active associations per project. File identities include device,
inode, size and nanosecond modification and status-change times. Reopening a
project releases these references. Acquisition and plot requests check the
source and configuration before reusing data. The browser keeps up to twelve
previews per active channel and reuses the overview bitmap between cursor moves.
For batch export allow multiple downloads from the local application.

Use `--config FILE` to override `configs/inspection/dds_project.json`.
Match the project basename and acquisition path relative to the project.
Local settings override shared synchronization settings. PRF in Hz records
source cadence only. Supply offsets independently in seconds. For R0102 the
1 kHz offset of +1 ms is a hypothesis. The 10 kHz offset is unspecified.
The fifth acquisition lacks a complete consecutive trigger pair. These
recordings remain inspectable without mechanical association.

**inspect_waveforms.py** · Keep the existing file/channel split. New behavior
must extend inspection. A bench recording can be inspected with no mechanics,
no calibration and no inversion. Open each file once per pass and isolate
file and channel failures as in the working script.

```python
def inspect_waveforms(config):
    for path in config.files:
        acquisition = UltrasonicData.open(path)
        channels = acquisition.select_channels(config.channels)
        experiment = None

        if config.mechanical.enabled:
            mechanical = MechanicalData.open(config.mechanical.file)
            experiment = ExperimentalData(acquisition, mechanical)
            experiment.synchronize(config.synchronization)

        for channel in channels:
            with inspection_plotter(config, channel) as plotter:
                inspect_channel(channel, config, experiment, plotter)
    return 0
```

The return shown is the success path. Keep the existing count of failures.
The following example shows one interval and one channel, with selection and
all diagnostic views available. Use the existing conditional computation
pattern above for a subset. Do not exit just because no plots were requested.

```python
def inspect_channel(channel, config, experiment, plotter):
    with channel.select_waveforms(config.selection.records) as raw:
        config = config.for_record_count(len(raw.waveform_data))
        examples = raw.example_records(config.selection.examples)
        settings = config.filter.for_channel(channel.name)
        filtered = raw.filtered(settings)
        arrival = config.direct_arrival.for_channel(channel.name)
        direct = filtered.window(arrival)
        direct_raw = raw.window(arrival)
        direct_raw.compute_spectrum(config.spectrum, records=examples)
        direct.compute_spectrum(config.spectrum)

        noise = filtered.window(config.noise_window)
        direct.compute_snr(noise)

        if config.plots.enabled:
            plotter.plot_waveforms(raw, filtered, examples)
            plotter.plot_direct_arrival(direct_raw, direct, examples)
            plotter.plot_spectra(direct_raw, direct, examples)
            plotter.plot_amplitude_maps(direct)
            plotter.plot_spectral_maps(direct)
            plotter.plot_differences(direct)
            if experiment is not None:
                plotter.plot_synchronized(direct, experiment)

        if config.selection.enabled:
            eligible = direct.select(
                interval=config.selection.interval,
                minimum_snr=config.selection.minimum_snr,
            )
            match config.selection.method:
                case "all":
                    selected = eligible
                case "uniform":
                    selected = eligible.select_uniform(config.selection.count)
                case "adaptive":
                    selected = eligible.select_adaptive(
                        noise, config.selection.threshold,
                    )
                case "manual":
                    selected = eligible.select_records(config.selection.indices)

            if config.plots.enabled:
                plotter.plot_selection(direct, selected)

            selection.save(
                config.output,
                waveforms=raw,  # writer reads only the selected IDs, in blocks
                records=selected.record_ids,
                experiment=experiment,
                diagnostics=direct,
            )
        selection.save_inspection(config.output, diagnostics=direct)
```

Here `plotter` denotes the existing inspection view in the script's context.
No common Plotter base. If the raw spectrum is requested, retain a single
`direct_raw = raw.window(arrival)` and compute its spectrum before plotting,
as in the source example. Make noise and window requirements depend on the
requested products. Use block processing for all-record decisions.

### DDS acquisition timing

The controller sends a common 5 V start pulse and a common stop pulse. On
the mechanical clock, the rising edge is bracketed by the last sample below
the configured threshold (initially 2.5 V) and the first sample at or above
it. Reconstruction uses the latter sample for each endpoint. Each endpoint
can be late by up to its bracket width. The reported bound within the
interval is the affine combination of those two widths. It excludes
nonuniform cadence, trigger latency and errors in the channel offsets.

Use the nominal Mistras coordinates of the recorded rows. The header maximum
is a configured duration. Map the first nominal row of the earliest channel
to the start edge and the latest nominal row plus one nominal step to the
stop edge. This half-open convention assumes the first nominal slot begins
at the start trigger, recording continues through the last occupied slot,
and cadence is uniform throughout. The nominal axis and reconstructed axis
are retained separately. The per-channel recording rate of 10 Hz, source
PRF of 1000 Hz and averaging of 1 in the examined projects describe different
parts of the acquisition. An explicit per-channel emission offset in seconds
is added after transforming the nominal axis. For multiplexed data +1 ms is
a timing hypothesis that must be supplied in configuration, for example
`"offsets_s": {"Ch:1": 0.0, "Ch:2": 0.001}` for P then S. For a single
channel the default offset is zero.

Associate each reconstructed shot with the nearest native mechanical row
within the configured tolerance and the recorded interval. A tie uses the
earlier row. The bundled DDS window uses 0.05 s for a nominal 0.1 s
mechanical step. R0102 uses 0.005 s for a nominal 0.01 s step.
Compare the native time to the inclusive endpoints of the emission interval
to avoid cancellation in the absolute residual at the boundary. Record the row identifier, time residual and both measured
thickness fields when available. Missing associations remain visible.

### Selection decisions

The mechanical clock belongs to ExperimentalData. Resolve each mechanical
interval through `experiment.between(start_s, stop_s)` and pass the associated
channel IDs to selection. Do not synchronize an already cropped signal by
guessing a new clock. For a bench dataset use the appropriate shot range.

**Critical correction to the original example.** Selection operates on
processed packets, but the writer retrieves complete original traces by
stable record ID. Never serialize the selected packet as the inversion input.
The inspection result stores diagnostics and choices, not a second waveform
copy. Keep the implementation of persistence in data_io.

For two linked channels collect decisions before publishing either channel.
When either triggers retention, resolve partners by cycle, attach each actual
emission time and mechanical state and record missing or rejected partners.
If a retained partner becomes the next comparison reference, commit both
decisions before evaluating the next cycle. Preserve chronology across file
boundaries. Write one complete dataset per independent interval.

The adaptive reference starts at the first qualifying shot. Compare the next
eligible shot with the last selected shot. Preserve both IDs, noise estimate,
change statistic and decision. The precise noise estimator must be documented
before a default is changed. Uniform selection must state whether distances
are defined by shot index or experiment time. Never duplicate a shot to
satisfy a requested count. The empty set cannot unlock inversion.

| Display concept | Meaning |
|---|---|
| Examined acquisition | Freely browsed original record, possibly outside the current interval. Changing it only moves the cursor. |
| In interval | Emission lies within the chosen mechanical range. |
| Eligible | Passes interval, coverage and declared signal-quality checks. |
| Selected | Retained by the active rule. Persist rule, rejection reason and predecessor used for the comparison. |
| Example | Chosen to illustrate a figure independently of eligibility or selection. |

Keep all nine existing inspection identifiers available in the view menu.

| Identifier | Information displayed |
|---|---|
| full_record_examples | Full original and filtered traces |
| direct_waveforms | Direct packets and window limits |
| direct_amplitude_maps | Direct waveform amplitude over the acquisition series |
| direct_spectrum_maps | Spectral magnitude over the acquisition series |
| direct_spectrum_distributions | Distribution across the selected records |
| direct_spectrum_examples | Individual spectra with requested phase and filter response |
| direct_waveform_differences | Time-domain differences with reference IDs |
| direct_spectral_differences | Difference between packet spectra |
| direct_difference_spectra | Spectrum of the time-domain difference |

A difference of magnitudes and the magnitude of a difference are distinct.
Expose the actual formula and reference on each figure.

### Selection payload

| Content | Shape or key | Required information |
|---|---|---|
| Time | T | Sampling, emission-relative origin, µs |
| Raw data | K × T per channel | Original amplitudes, units and unmodified sample values |
| Record index | K | Source file, original record, cycle, channel, emission time in s and offsets |
| Mechanical association | K per DDS channel | All corresponding mechanical fields, units, source row or interpolation evidence, sync uncertainty |
| Screening | N | Interval, eligibility, SNR, comparison statistic, reference, decision and exclusion |
| Settings | Run and channel | Windows, filtering used for inspection, selection method and thresholds |

**Target usage.** `data = selection.load(path)`, `record = data.record(record_id, channel=channel)`,
`record.waveform`, `record.mechanical`, `record.experiment_time`.
This access pattern does not prescribe a public Record class. A bench
selection has no artificial mechanical rows. The loader must support one
trace without reading all K traces. Keep the physical record window complete.

Process only the records required by the requested views. Support waveform,
direct packet, spectrum, amplitude and spectral maps, record differences and
the existing inspection outputs. Preserve manual picking. Synchronize cursors
with mechanical series and B-scans. Permit A/B comparisons, following the last
selected record and browsing any record independently of eligibility.

Distinguish waveform time in µs relative to emission from experiment time in s.
Store a common waveform axis once for aligned traces. Preserve actual acquisition
IDs, channel, cycle, offset, synchronization method and timing uncertainty.
For DDS attach the complete mechanical row at each emission, including both
thickness measures when available. P and S in a multiplexed cycle may sample
different mechanical states. Never silently distribute shots across an interval.
Unresolved timing permits inspection but blocks publication as synchronized DDS.

For each interval and channel, record why each shot is eligible or excluded.
Support all eligible, manual, uniform count from the first SNR-qualified shot
and adaptive selection. Initialize with the first eligible shot. Compare each
eligible packet with the last selected packet using a documented noise estimate.
A zero variation threshold admits every eligible shot. Preserve the statistic,
threshold, comparison record and decision. For paired selection either channel
can trigger retention. Record missing partners explicitly. Keep disjoint
intervals separate. Save full original selected traces, inspection settings
and diagnostics. Filtering for inversion remains independent.

## Calibration

**calibration.py** · Keep the analytical study, numerical transfer and optional
correction visible in this order. The example is one compatible installation
and excitation condition. Repeat it with independent state for each condition
in the calibration product. The example assumes verification repeats are
available. No automatic fit or parameter acceptance is required for exploration.

### 1. Reference observations

Use the following body inside `def calibration(config)`. The original
per-measurement loop is still the model for direct input.
When inspection has already saved the chosen records, open the selection
with `selection.load` and use the same processing sequence. Do not select
different records behind the user's back.

```python
observations = []
for measurement in config.measurements:
    acquisition = UltrasonicData.open(measurement.file)
    for channel in acquisition.select_channels(measurement.channels):
        with channel.select_waveforms(measurement.records) as raw:
            filtered = raw.filtered(measurement.filter)
            direct = filtered.window(measurement.direct_arrival)
            direct.compute_spectrum(measurement.spectrum)
            observations.append(
                filtered.observation(
                    excitation=measurement.excitation,
                    averaging=measurement.averaging,
                    direct_window=measurement.direct_arrival,
                )
            )
```

Preserve emission-relative time, pre-arrival samples, echoes, repeat IDs and
the original data reference. A view used outside a resource context needs
owned samples or a stable reloadable reference. Assign fit and verification
IDs before averaging, tuning or fitting. Each measurement group above must belong
to just one split. Below, `fitting` and `verification` denote those subsets. Retain the single-shot scatter.
Keep each observation as a scientific value without requiring a new class.

### 2–3. Physical experiment and prior identification

```python
catalog = BlockMetadata.open(config.catalog)
steel = HomogeneousMedium.from_metadata(catalog[config.block])
source = Source(steel.transducers[config.tx])
receiver = Receiver(steel.transducers[config.rx])
source.connect(config.generator, cable=config.tx_cable)
receiver.connect(config.acquisition, cable=config.rx_cable)
experiment = Calibration(steel, source, receiver)

if config.previous_calibration:
    experiment.load_calibration(config.previous_calibration)
```

Check the inherited hypothesis and drive compatibility. A previous study
is an explicit starting point. Recover the following echo analysis from
`identify_effective_source_wavelet.py` and `workflows/wavelet.py` before
modifying any source delay. Use the complete filtered recording for each
fit observation. The search window is independent of the trigger offset.

```python
spacing = 2 * steel.length_cm / steel.velocity(config.wave_type)
for observation in fitting:
    filtered = observation.waveform  # already filtered once
    direct = filtered.window(config.direct_window)
    echoes = filtered.identify_echoes(
        reference=direct,
        expected_spacing=spacing,
        search_margin=config.search_margin,
    )
    echoes.compute_correlations()
    echoes.compute_spectral_ratios()
```

Retain every usable order and competing lag peaks, velocity estimates,
uncertainty and decay diagnostics. Apply a reviewed velocity to the steel
before building the final analytical model. Keep intrinsic steel loss zero.
Use a documented external speed if observations cannot resolve it.

### 4–6. Analytical prediction, optional fit and progressive wave

```python
modeler = UltrasonicModeler(experiment, analytical=config.analytical)
for observation in fitting:
    source.excitation = observation.excitation
    synthetic = modeler.forward_simulation(
        method="analytical",
        propagation=config.propagation,
        simulation_time=observation.time,
    )
    observation.compare(synthetic, config.objective)

if config.instrument_inversion.enabled:
    inversion = CalibrationInversion(modeler, fitting, config.instrument_inversion)
    inversion.fit_instrument()
    if physical_solution_accepted:
        experiment.accept_parameters(inversion.solution)

source.compute_response(config.frequencies)
receiver.compute_response(config.frequencies)
for observation in fitting:
    source.excitation = observation.excitation
    modeler.forward_simulation(
        method="analytical",
        propagation=config.propagation,
        simulation_time=observation.time,
    )
    modeler.compute_progressive_wave(
        plane="steel_bond",
        quantity="particle_velocity",
    )
```

The acceptance decision belongs to the scientist. Check plausible ranges,
trade-offs and predictions under alternative equations. Recompute derived
responses after parameter changes. Keep each analytical case and the chosen
case ID. Compare plane wave and finite aperture under identical observation
conventions. The progressive-wave call expresses the physical quantity sought.
For finite aperture the projection, area averaging and separation of incident
and reflected fields remain open under Q07. Never label the total interface
velocity as an identified progressive wave without a justified decomposition.

### 7–9. Numerical transfer, optional correction and verification

```python
grid = Grid1D.from_medium(steel, **config.spatial_discretization)
clock = SimulationTime(**config.temporal_discretization)
for observation in fitting:
    source.excitation = observation.excitation
    source.discretize(grid, clock)
    receiver.discretize(grid, clock)
    synthetic = modeler.forward_simulation(
        method="numerical", grid=grid, simulation_time=clock,
        response="analytical",
    )
    observation.compare(synthetic, config.objective)

if config.source_correction.enabled:
    inversion = CalibrationInversion(modeler, fitting, config.source_correction)
    inversion.correct_source()
    source.set_corrected_response(inversion.solution)

for observation in verification:
    source.excitation = observation.excitation
    synthetic = modeler.forward_simulation(
        method="numerical", grid=grid, simulation_time=clock,
        response="corrected",
    )
    observation.compare(synthetic, config.objective)
```

Use the DDS FD solver on the reference steel. The numerical method selector
above denotes that solver. The analytical response selector denotes the
uncorrected port prior. Discretize once per changed condition or grid. Ensure
that the solver uses those same operators. Reassigning an identical excitation
must not discard a valid correction. A changed drive requires a compatible
condition. Keep the receiver fixed for this correction. When no correction is
needed, explicitly verify the unchanged response and reference it as corrected.
An incomplete study must remain readable without claiming numerical validity.

### 10–11. Persist the identification and inspect it

```python
calibration_io.save(
    config.output,
    experiment=experiment,
    observations=observations,
    numerical_model=modeler,
)
if config.plots.enabled:
    plotter.plot_calibration(experiment, observations)
```

Keep one writer per product. Reopen the product and reproduce a prediction with fixed
scale before marking it usable for DDS. No extra driver for the S experiment.

### Steel and echoes

Prescribe perfectly elastic steel, ν = 0 and zero intrinsic attenuation.
An exploratory Q80 comparison is not the material prescription. Keep numerical
Laplace damping distinct from physical loss. Measure spacing independently of
the direct window start. In an ideal plane-wave model, with thickness L,

    t_n = τ + (2n + 1)L/c,     t_n − t_0 = 2nL/c.

Cross-correlate the direct packet with each usable echo. Inspect competing
correlation peaks, phase coherence, residuals versus order and sensitivity to
window choice. Preserve the absolute time origin for FFT phase differences
or restore the phase due to the window offsets explicitly. A packet maximum
is not a travel-time estimator. Compare echo shape and decay with modeled
reflection, diffraction and mount loading. These can also bias inferred speed.
A delay inferred from direct phase alone cannot identify instrument latency.

### Analytical chain

Construct the physical pair from materials, blocks, bonds, contacts and circuits.
Distinguish commanded voltage, Thévenin voltage and terminal voltage. State
the assumption when using nominal command as Thévenin input. In the adopted
local force/velocity convention for a passive receiver,

    F_T = H_T V_in − Z_T v_T,    F_R = −Z_R v_R,    v = Y F.

H_T is blocked drive in N/V, Z is mechanical impedance in N·s/m, Y is mobility
in (m/s)/N. The measured electrical response also depends on receiver sensitivity
and acquisition electronics. Solve both reactions jointly. Compare plane-wave
and finite-aperture propagation with identical conventions. Check magnitude,
phase, waveform and residual on matching windows. Compare absolute amplitudes
only with a documented scale. Do not silently align, normalize or change signs.

Fit uncertain physical parameters only within explicit plausible bounds.
Report trade-offs and held-out predictions. A good fit of a pair does not
separately identify both ports. Record the mechanical quantity in steel,
direction, reference surface and area convention. Document any conversion
from interface force or velocity to the actual discrete injection.

### Numerical correction

Use the same FD implementation as DDS on known steel. Verify the analytical
prior s₀ in the numerical injection units. Keep the chosen receiver fixed.
Let A map the discrete drive to the recorded observable, including the fixed
observation scale. Let F filter full traces and W select the comparison window.
For a fixed linear time-invariant discretization with zero initial state,
compare impulse convolution with explicit FD on an independent drive. Account
for sample interval, boundary convention, receiver sampling and finite support.

For one excitation, the starting correction model is

    s = s₀ + δs
    J = ‖WF(As − d)‖² / ‖WFd‖² + λ² ‖δs‖² / ‖s₀‖².

Require nonzero reference norms. Apply windowing to the residual. With finite
windows solve the corresponding linear least-squares problem. A frequency-wise
quotient generally solves a different problem. Record correction support,
sensitivity to λ and validation error on withheld repetitions. Keep any
residual scale separate and count it once. Resolve gain and timing conventions
before fitting them jointly with a free correction. See Q04–Q08.

Preserve analytical and corrected Tx/Rx responses for each excitation. An
unchanged receiver can refer to the analytical response. Save validation
status, band, units, excitation, sensor mapping, scale, uncertainty and
transfer assumptions. Permit transfer to distinct DDS sensors under documented
mounting and drive equivalence. Numerical use defaults to the verified
correction. Do not interpolate between drive conditions implicitly.

### What the fit must expose

For hypothesis θ and input V, let the loaded electrical transfer be Hcal.
Predict the time trace from Hcal(ω,θ)V(ω), using one transform convention,
then apply the declared measurement response and sampling. Fit only selected
uncertain physical parameters within Θ. A proposed baseline score is

    J(θ) = ‖WF[p(θ) − d]‖² / ‖WFd‖²,  θ ∈ Θ.

Retain raw counts separately from predicted volts. If conversion is unknown,
label scale assumptions and normalized shape diagnostics. A normalized
spectrum cannot validate amplitude. Report timing correction, sign, gain and
unit conversion separately. Never silently distribute a pair correction
between ports. Preserve the final attribution and test its effect on transfer.

For a discrete impulse response g, use Aδs = g * δs only after checking
causality, initial conditions, temporal support and discrete impulse units.
With B = WFA, b = WF(d − As₀), E = ‖WFd‖ and S = ‖s₀‖, the initial
regularized least-squares problem has the augmented form

    minimize ‖(Bδs − b)/E‖² + ‖λδs/S‖²

Stack these two residual vectors for a least-squares solve. Solve on the allowed drive samples.
A penalty on δs is the starting choice. Derivative penalties or a shared
transfer across multiple excitations remain research options. Do not force
a common transfer for the current data. An optional decomposition
s(t) = a s₀(t − τ) + δs(t) requires independent constraints on a and τ or
a stated convention that removes their ambiguity with δs. Check steel
velocity first. Fix scale exactly once before DDS.

Compute repeat mean and scatter within each condition. With N > 1, use

    ε² = Σᵢ ‖W(dᵢ − d̄)‖² / ((N − 1) ‖Wd̄‖²)

on identically processed traces. Distinguish single-shot scatter from
uncertainty of a mean. Plot held-out error against correction norm for
candidate λ values. State the accepted accuracy and physical rationale.
Keep an untouched test subset if other repeats are used to select λ.
The exact acceptance rule remains open. Record a failure as a diagnostic
study and never unlock DDS through a failed correction.

### Calibration payload

| Logical group | Retain per condition |
|---|---|
| Observation | Selection ID, channel, repeated shot IDs, training and verification roles, sampling, units, noise, windows and uncertainties |
| Assembly | Reference solid, measured length, velocity estimate and uncertainty, steel ν = 0, port IDs, materials, contacts, circuits, polarity, area assumption and electrical reference |
| Excitation | Voltage profile type, signed amplitude, timing in s, original samples if measured, provenance and condition key |
| Analytical | Hypothesis ID, equations or revision, parameters, admissible ranges, propagation method, frequency axis, complex Tx drive and Rx sensitivity, both impedances, loaded prediction and mechanical observable |
| Numerical | Grid and clock, injection convention, spatial weights, receiver observable, prior and corrected drive samples, fixed receiver or correction, validity band, residual gain with units and ownership |
| Evidence | Prior and corrected predictions, echo and phase diagnostics, correction support and norm, λ, repeatability, held-out tests, limitations and authorization for numerical use |

Keep a single correction for each selected condition within a product.
Analytical and corrected responses must be inspectable on **both** objects.
An unchanged Rx may reference the analytical array. Do not store a calibrated
pair’s loaded slab transfer as an independent Tx response. A loader must bind
the calibrated characteristics to the selected DDS installation without
overwriting its actual mount coordinates, identity or provenance.

## DDS geometry

Use the construction in [Global](#global). For a single forward the modeler owns the sampled fields. Explicit grid and clock choices must be visible.

| Physical fact | Required numerical behavior |
|---|---|
| Five acoustic lengths | Use side1, gap1, central, gap2, side2 in Tx-to-Rx order. Preserve bonding-to-tip distances separately from external block dimensions. |
| Four toothed contacts | Represent by ordered groove_sb1, groove_cb1, groove_cb2, groove_sb2 with the two gouges and three cores. Ramps approximate teeth in 1D. Do not add them again to the physical length. |
| Both DDS outer bonding faces at local z− | For the documented mounting use x = z on side1 and x = L − z on side2. Preserve offsets to the corresponding outer surfaces. |
| Constitutive parameters | For a given polarization M = ρc², Z = ρc and η = ρν. Use consistent units. Keep intrinsic steel viscosity zero. |
| Clock and grid | Validate actual active fields against stability and spatial resolution. No silent clipping. Distinguish clock design values from physical bounds. |

## Global

**global_inversion.py** · One chosen channel, one interval, one compatible
calibration, one fixed comparison window. The user must see the chain from
the measured thickness to both gouges and the selected installed pair.
The calibration read for port binding below denotes the compatible condition
of the named product. Product I/O owns that read.

```python
def global_inversion(config):
    dataset = selection.load(config.dataset)
    calibration = load_calibration(config.calibration)
    record = dataset.records[0]
    observed = record.waveform.filtered(config.filter)

    catalog = BlockMetadata.open(config.catalog)
    side1 = HomogeneousMedium.from_metadata(catalog[config.side1])
    central = HomogeneousMedium.from_metadata(catalog[config.central])
    side2 = HomogeneousMedium.from_metadata(catalog[config.side2])

    h = record.mechanical[config.thickness_column] / 10
    gouge1 = GougeLayer(thickness_cm=h)
    gouge2 = GougeLayer(thickness_cm=h)

    source = Source(side1.transducers[config.tx])
    receiver = Receiver(side2.transducers[config.rx])
    source.load_calibration(calibration)
    receiver.load_calibration(calibration)

    experiment = DDS(
        side1=side1,
        gouge1=gouge1,
        central=central,
        gouge2=gouge2,
        side2=side2,
        source=source,
        receiver=receiver,
    )
    grid = Grid1D.from_medium(experiment, **config.spatial_discretization)
    clock = SimulationTime(**config.temporal_discretization)
    modeler = UltrasonicModeler(experiment)
    modeler.discretize(grid, clock)

    inversion = MaterialInversion(
        modeler, observed, config.direct_arrival, config.inversion,
    )
    inversion.run_global()
    global_inversion_io.save(config.output, inversion)

    if config.plots.enabled:
        plotter.plot_misfit_landscape(inversion)
        plotter.plot_best_waveforms(inversion)
        plotter.plot_candidate_models(inversion)
```

`dataset.records[0]` means the first selected chronological record after
resolving the interval and channel, never the first row of an unrelated
recording. Reuse an explicit first-selected query when the reader is lazy.
The two layers initially carry measured geometry. Supply prescribed properties
and valid discretization bounds before any operation requiring material fields.
The common candidate assigns the active values before each solve. If the
current grid builder needs a material seed, make the prescribed seed explicit.

The early example cropped `observed` to the direct window. Keep the complete
filtered trace here, including its original time origin. Only the objective
takes the fixed comparison interval. Apply the same filter once to the complete
predicted trace on the observation clock. Never align a candidate by its peak.

Inside `run_global`, evaluate the Cartesian grid of configured common c, ρ
and ν. Use one value for each fixed coordinate. Record a rejection reason for
infeasible candidates. Do not mask unexpected solver failures. Publish a
physical seed only when at least one valid evaluation exists. Report ties.

### Global score

Use a finite positive measurement in mm for **one** layer. Default lt_ec_mm,
explicit alternative rgt_lt_mm. Set h₁ = h₂ = h_cm. Keep steel and central
block prescribed. Numerical ramps represent teeth holding the gouge.
Sample the configured axes of common homogeneous c, ρ, ν with inactive
parameters fixed. Reject invalid candidates with reasons. Hold the time
window, observed data, filtering and instrument gain fixed across candidates.
Simulate from excitation time. Preserve pre-arrival samples.

For observed d and predicted p in the same units define y = WFd and x = WFp.
The default score is

    J₀ = ‖x − y‖² / ‖y‖² = 1 + r² − 2rC,
    r = ‖x‖ / ‖y‖,    C = ⟨x,y⟩ / (‖x‖ ‖y‖).

Require positive observed energy. If x vanishes, J₀ = 1 and C is undefined.
No per-trial rescaling. Store waveform score, norm ratio and correlation.
Keep spectral diagnostics separate. Any optional spectral term must state its
formula, FFT, taper, weight and gradient convention. Zero weight recovers J₀.

Return the best valid **sampled** candidate. Retain the full sampled landscape,
fixed-parameter slices and minima projected over remaining axes as distinct
views. Preserve physical parameters and coordinates independently of dx and dt.
Permit later studies from other minima without requiring them in the first run.

### Global payload

| Data | Dimensions or key | Reuse |
|---|---|---|
| Inputs | Selection, interval, first original record, channel, calibration and condition | Check local ancestry and display the correct observation |
| Physical seed | Five lengths, blocks and mount identities, both layers, active axes, fixed values, sampled minimum and tied candidates | Rebuild independently of numerical resolution |
| Search | P rows or equivalent indexed tensor with physical axes | Preserve valid mask, rejection reasons, objective components, r and C. Identify the selected row. |
| Numerical choices | Actual grid, time sampling, filters, window, band, objective and weights | Reproduce and compare global and local initial predictions |
| Diagnostics | Best full synthetic, comparison coordinates, spectra, residual and model assumptions | Reopen best result without recomputing. Other samples may be explicitly reevaluated if their traces were not retained. |

**Target reads.** `result = global_inversion.load(path)` for maps and
`initial_model = global_inversion.load_best(path)` for the physical seed.
For a c–ρ view distinguish J(c,ρ,ν₀) from min over ν of J(c,ρ,ν).
Report the minimizing hidden value for a projected selection. Use the same
distinction for the other two coordinate pairs. Never display interpolation
as a forward evaluation. Keep the landscape for alternative seeds later.

## Local

**local_inversion.py** · Keep the three product reads, physical reconstruction,
independent discretization, time loop and acceptance decision visible.
The reference below shows the ordinary path. The exact pending restart is
expanded under [Interruption and restart](#interruption-and-restart).

```python
def local_inversion(config):
    dataset = selection.load(config.dataset)
    calibration = load_calibration(config.calibration)
    global_result = load_global_result(config.global_result)

    if config.resume:
        accepted = restore_local_solution(
            config.output, dataset, calibration, config,
        )
    else:
        experiment = global_result.reconstruct_experiment(
            solution=config.initial_solution,
        )
        experiment.source.load_calibration(calibration)
        experiment.receiver.load_calibration(calibration)

        grid = Grid1D.from_medium(experiment, **config.spatial_discretization)
        clock = SimulationTime(**config.temporal_discretization)
        modeler = UltrasonicModeler(experiment)
        modeler.discretize(grid, clock)
        accepted = modeler

    for record in dataset.pending_records(config.output):
        observed = record.waveform.filtered(config.filter)
        h = record.mechanical[config.thickness_column] / 10
        medium = accepted.medium.with_gouge_thicknesses(h, h)
        candidate = accepted.with_medium(medium, transfer="affine")

        inversion = MaterialInversion(
            candidate, observed, config.direct_arrival, config.inversion,
        )
        inversion.run_local()

        if inversion.accepted:
            local_inversion_io.save_local_result(
                config.output, inversion,
                record=record,
                predecessor=accepted,
            )
            accepted = candidate
        else:
            local_inversion_io.save_diagnostics(config.output, inversion)
            break

    if config.plots.enabled:
        plotter.plot_material_profiles(config.output)
        plotter.plot_convergence(config.output)
        plotter.plot_waveform_comparison(config.output)
```

Here `load_global_result` denotes `data_io.global_inversion.load`. Only one
ordinary reader is needed. Use a single seed initially. Check all three
parents, the channel, the drive and the first shot before any write. For
the first record the predecessor is the global seed. Reevaluate the physical
seed on the local grid before accepting any update. Save that initial score
separately. If the first geometry is unchanged, prepare an independent
candidate without interpolation. Do not count the seed as an inverted shot.

When there is a pending shot, the resume branch below replaces the simple
restore call. A pending optimizer state must be restored **before** the ordinary loop and
completed using its saved fields and observation. Do not send that record
through `with_medium`. Only subsequent untouched records use the loop.
The conservative break illustrates a failure policy. Automatic continuation
past rejected records requires an explicit policy and preserved predecessor.
`inversion.accepted` represents a checked publication decision. The current
`run_local()` returns None. Never infer acceptance from a normal return.

### Decisions governing the local interface

| Decision | Observable behavior |
|---|---|
| A · Symmetry | Default shared mirrored profiles. Free profiles are available from the same physical seed in a separate run. |
| B · Unknowns | Independently fix or invert velocity, density and kinematic viscosity. Keep prescribed fields unchanged. |
| C · Order | Selected shots in time order, starting from the previous accepted solution. Parallel predecessor schedules remain a later study. |
| D · Stopping | Record quantitative improvement and stopping reason. Distinguish small improvement, convergence and budget exhaustion. Keep the exact rule open under Q14. Noise decides selection. |
| E · Restart | Extend the iteration budget of the same pending problem. Resume at the last complete update. Never mix scientific parametrizations in one product. |

Keep the hysteresis question separate under Q01. No extra grid argument is
required in the simple chronological example. When the last published grid
differs from the last inverted fields, pass it explicitly as hysteresis_grid.

### Transfer, symmetry and gradient

Under affine transfer use normalized position within each gouge and interpolate
c, ρ, ν from the last accepted fields directly. Preserve solid fields and the
four numerical transitions according to their nodal ownership. Preserve both
outer sensor offsets. Do not silently impose integral conservation. Keep dx
fixed during a campaign. An observed change below the existing hysteresis
threshold can change the physical prescription while leaving the numerical
partition unchanged. Track both. Equal total length does not imply the same
interface indices. Invalidate affected travel-time diagnostics on partition
change and retain the original global kinematic reference.

Only selected shots need solves. When advancing geometry without a forward,
retain the last inverted field owner separately from the geometry used for
hysteresis. A skipped record has no fresh prediction, score or convergence.
Do not chain interpolations. The treatment of unselected intermediate geometry
is Q01. No automatic waveform peak is a physical first-arrival time.

For symmetric profiles let q run from the outer block toward the central block
on each side. In Tx-to-Rx order the second interior is reversed. If the
parameter vector is b and the discrete fields are m₁ = P₁b and m₂ = P₂b,

    ∇ᵦJ = P₁ᵀ∇ₘ₁J + P₂ᵀ∇ₘ₂J.

Use the actual interpolation and coordinate Jacobians for unequal node counts,
units and nonlinear parameter transforms. Test a mirrored perturbation and a
free one-sided perturbation. Preserve the chosen FD interface convention.
Rebuild c and ν masks on active gouge and numerical transition nodes. Restrict
density variation to pure interiors. Keep inactive values and zero elastic
viscosity. Enforce separate lower and upper constraints without clipping.

For p(m) on the solver clock let S map to observed samples with fixed receiver
and gain, F filter complete traces, W window or taper and r = WF(Sp − d).
For half the relative quadratic objective the trace derivative is

    Sᵀ Fᵀ Wᵀ r / ‖WFd‖².

Include the factor two for the full objective. Verify the transpose of the
actual boundary handling, resampling, gain and filters. Zero phase alone
does not establish self-adjointness. Check directional derivatives for every
active parameter family and for the mapped symmetric case.

### Interruption and restart

**Pending update inside the resume branch**. The error exit illustrates one
policy. A recoverable budget stop may return normally with pending status.

```python
saved = local_inversion_io.read_last_complete_checkpoint(config.output)
saved.verify(dataset, calibration, global_result, config)
restored = saved.restore_modeler()
record = dataset.record(saved.record_id, channel=config.channel)
observed = record.waveform.filtered(config.filter)
inversion = MaterialInversion(
    restored, observed, saved.window, config.inversion,
)
inversion.run_local()
if inversion.accepted:
    local_inversion_io.save_local_result(
        config.output, inversion, record=record, predecessor=saved.predecessor,
    )
    accepted = restored
else:
    local_inversion_io.save_diagnostics(config.output, inversion)
    # End this invocation before entering the ordinary loop.
    raise RuntimeError(inversion.diagnostics["reason"])
```

When a complete update is recoverable, persist the pending record separately
from completed records. Never re-adapt an exact restart. A fresh solve on the
same accepted fields discards optimizer history and monitors. A new shot
does the same. Increased iteration budget may continue the pending record.
Do not expose a change of memory or other optimizer policy as exact replay.
A changed active set, symmetry, band, observation, scale, material law or
discretization requires a new scientific product. Preserve the previous run.

| Event | Required visible result |
|---|---|
| Rejected line-search trial | No mutation of the last accepted numerical state |
| Failure during checkpoint write | Previous complete state remains recoverable |
| Interruption after a complete update | Pending shot resumes from that update with the correct record and predecessor |
| Exhausted budget or small improvement | Explicit operational stop, best accepted state available, no fabricated convergence |
| Verified projected-gradient criterion | Report the criterion and value, including a stationary initial state |
| Resume mismatch | Explain the mismatched field and preserve the original file |
| Completed shot | Publish diagnostics and full synthetic for exactly the saved fields |

### Local payload

One HDF5 file contains all seven groups. Keep record identity independent of
its physical row number. Use variable-length storage or per-shot groups when
Xᵢ changes. Do not pad physical profiles with invented material.

| Group | Logical contents |
|---|---|
| /configuration | Resolved local settings, active parameters, coordinate mapping, symmetry, masks, bounds, objective, optimizer, grid, clock and permitted budget extensions |
| /provenance | Selection, calibration and global identities, channel, interval, drive, sensor mapping, scale convention, seed and software revision |
| /acquisitions | K original IDs, experiment times, cycle and channel, predecessor or seed, mechanical values, prescribed thickness and transfer evidence |
| /profiles | Physical coordinates, actual node partition and region indices, c, ρ and ν over Xᵢ, physical and discretized thickness, units and active masks |
| /synthetics | Full final unfiltered prediction for each completed solve, time axis shared when identical, observable, units and scale already applied |
| /diagnostics | Initial and final scores, waveform and spectral components, update history Uᵢ, stop reason, acceptance, assessment of convergence and model origin |
| /checkpoint | Last complete pending state, record, field and problem identity, operators, coordinate and optimizer state including memory, counters and monitors, completion evidence |

Reconstruct residuals
from the selected raw observation and stored prediction with the saved filter,
sampling and window. Do not persist a second copy of the observation merely
for plotting. Keep completed profiles readable without restoring the optimizer.

## Validation

External studies generate a synthetic observation product compatible with the
ordinary procedures. Keep truth separate and inaccessible to inversion.
Compare independent forward references and refined grids. Use the same global
and local search, diagnostics and visualization as for experiments. Add truth
overlays, errors by field and region, residuals and sensitivity to initialization.

Preserve homogeneous, impedance contrast, asymmetric velocity, asymmetric
thickness, joint kinematic and subwavelength studies. Test false localization
and resolution. Varying true thickness in a study does not enable thickness
inversion in production. Preserve the existing stopping counterexample as a
separate study. Repeat it with a global seed and prescribed gain before drawing
conclusions about the new procedure. See Q09–Q16.

### Synthetic study sequence

**Sketch.** The first operational study should answer whether a realistic
global initialization and a prescribed gain change the H0 observation.

```python
truth = prescribe_known_profiles_and_geometry()
reference = UltrasonicModeler(truth)
observation = reference.forward_simulation(
    method="numerical", grid=finer_grid, simulation_time=reference_clock,
)
sample_and_store_as_ordinary_selected_observation(observation, known_timing)
keep_truth_separate_for_evaluation()
# Run global_inversion.py and local_inversion.py normally on that product.
grid_result = global_inversion.load(global_path)
profiles = local_inversion.load_profiles(local_path)
compare_sampled_global_solution_with_truth(grid_result, truth)
compare_field_errors_and_waveform_residuals_by_update(profiles, truth)
```

Where possible generate the target with an independent analytical reference.
For a numerical reference refine space and time, report the convergence
observed and map the recovered solution to comparable physical coordinates.
Instrument diagnostics for intermediate profiles only when the study requires
them. Ordinary local output need not contain every intermediate field.
Use the same display code as for observations with optional truth overlays.

| Study | Question answered | Required control |
|---|---|---|
| Homogeneous | Does the optimizer manufacture localization? | Flat truth, separate errors for interiors and tooth transitions |
| Impedance contrast | Is density resolved at the calibrated scale? | Known gain, alternative density and viscosity combinations |
| Asymmetric velocity | Does mirror symmetry hide a difference? | Free and tied campaigns with identical observations |
| Asymmetric thickness | Can geometry error mimic a material contrast? | Change truth thickness independently of the prescribed inversion geometry |
| Joint kinematics | Can distinct models share travel time? | Construct equal-time pairs and compare whole waveforms |
| Subwavelength layers | What thickness and contrast remain resolvable? | Refined truth and multiple near-equivalent parameter sets |

Show the global landscape, physical seed, predicted and reference packets,
spectra, signed residual, J and √J over accepted steps, field overlays for both
gouges and errors by region. Include iteration zero. Compare initialized
travel time with truth using the physical travel-time model. Avoid identifying
arrival from a peak. Later use recovered DDS profiles for perturbation studies.

### Minimum checks at the script boundaries

- Inspection alone works on a single channel without a mechanical file.
  A partial selection round trip preserves raw samples and original IDs.
  A multiplexed pair crossing a mechanical change retains separate times.
- A reference window shifted relative to the trigger leaves ideal echo
  spacing unchanged. A measured voltage trace cannot silently stand in for
  a differently referenced drive. Rejected fits cannot become default ports.
- A small known global grid recovers its best sampled row, preserves ties
  and produces correct projected minima. Changing candidate order leaves the
  fixed comparison window and gain unchanged.
- Contract, dilate and exchange node counts between layers at fixed total
  length. Compare affine profiles with analytical values. Verify rejection
  leaves the original material, clock, source and receiver unchanged.
- Predict and restart the same pending shot. Compare the next accepted update
  with uninterrupted execution. Attempt a changed calibration and a changed
  profile symmetry. Both must fail before publication.

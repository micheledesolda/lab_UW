# lab_UW development plan

## Current status

**01 · Development strategy** — this document set defines the target. On adoption,
the next deliverable is **02 · Development map**. Once 02 is integrated, start
application work at **03 · Experimental data**. Update this paragraph at delivery.
Keep the existing map untouched until author review. The new card text is a proposal until approved. After 02 the approved HTML and section 6 must agree.

Scope was checked against the supplied source and patches through the analytical
calibration candidate. Verify the actual checkout before editing. The last confirmed
base for that candidate was `52cbef5`. Obtain subsequent revisions from Git.
No implementation or new scientific validation is claimed by this document.

Read only the relevant numbered entry, corresponding object rows and procedure.
[Development rules](AGENTS.md) · [Procedures](docs/procedures.md) ·
[Configuration](docs/configuration.md) · [Open questions](docs/open_questions.md)

## 1. Scientific objectives

Recover evolving effective velocity, density and kinematic viscosity across two
fault-gouge layers from ultrasonic transmission during double direct shear (DDS).
A shot probes the small-perturbation response of the current mechanical state.
The primary deliverable is a reproducible series of profiles with measured and
predicted waveforms, mechanical context and quantified limitations.

Identify the instrumental response on homogeneous steel first. Check how well
the same numerical solver used for DDS reproduces that observation. Keep the
assumptions transferring calibration to DDS visible. Test which features of the
profiles are resolved before interpreting localization. Inferring macroscopic
stress or slip requires a separately tested constitutive hypothesis.

## 2. Target architecture

Four root procedures own the scientific sequence. The future local browser
application uses the same Python operations. No per-experiment root drivers.
Examples of public usage in the procedures express intended behavior.
Check actual signatures locally. A pseudocode verb alone does not require
a new function, class or module.

| Package | Responsibilities and target public objects | Boundary |
|---|---|---|
| modeling | HomogeneousMedium owns geometry, constitutive values and optional installed sensors. GougeLayer owns prescribed thickness and scalar or spatial properties. | Remove Medium. Share private constitutive calculations in medium.py. No Block wrapper. |
| modeling | Calibration and DDS require the selected Source and Receiver. Calibration contains the reference solid. DDS contains side1, gouge1, central, gouge2 and side2. | Choose installed sensors in the script. Check mount, channel, orientation and wave type. No common experiment base. |
| modeling | Source and Receiver own connection, excitation where applicable, analytical and corrected responses, spatial support and derived numerical operators. | Corrected response by default in numerical runs. A change of mount invalidates its response. A drive change invalidates excitation-specific corrections. |
| modeling | Grid1D owns the partition. SimulationTime owns the clock. MaterialModel1D samples and transfers fields. UltrasonicModeler composes experiments, solves and computes derivatives. | Move slab mobility here. Keep FD and analytical kernels independent. Move misfit, graphics and file writing to responsible packages. |
| instrumentation | VoltageProfile replaces Pulse in voltage.py. Rectangular, trapezoidal and sampled voltages retain their electrical reference. ReferenceScales names the nondimensionalization scales. | Keep constitutive, circuit, backing, lateral-mode and coupled kernels. Separate independent SI checks. Avoid duplicating mounted hardware. |
| processing | Filtering, windows, taper, spectra, correlation, SNR, record differences and memory-bounded operations. | No inversion policy. Preserve FilterConfig and SpectrumConfig. Window choices belong to procedures. |
| data_io | UltrasonicData, MultiChannelUltrasonicData, MechanicalData, BlockMetadata replace corresponding Handler names. ExperimentalData relates ultrasound and mechanics. | Keep single-channel and bench use independent of mechanics. Preserve raw samples. Use filtered() and migrate in-place bandpass callers. |
| data_io | selection, calibration, global_inversion and local_inversion read, validate and write products. | Selective reads, explicit units and provenance. No scientific scheduling. |
| inversion | CalibrationInversion.fit_instrument and correct_source. MaterialInversion.run_global and run_local. Shared objectives, parameter maps, optimizers. | Optimization operates on models and observations. No project paths, selection or plotting. No generic inversion superclass. |
| configuration | InspectionConfig, CalibrationConfig, GlobalInversionConfig and LocalInversionConfig. | Standard JSON, validation and resolved settings. Reuse specialist settings. No execution. |
| visualization | Common preparation of plotted data, PlotStyle, Matplotlib publication figures and Plotly.js interaction. | Eliminate multiple-inheritance Plotter. Evaluate each specialist plotter on actual state. No file discovery or inversion inside renderers. |

**Dependency direction.** External procedures assemble configuration, I/O, domain
objects and views. Inversion may use modeling and processing. Modeling may use
instrument kernels and signal operations. Data objects may delegate to processing.
Keep shared numerical kernels free of application imports. Pass explicit values
across package boundaries. Keep serialization at the edge and avoid reverse
imports from kernels into I/O, graphics or scripts.

The external validation/ suite prepares experiments and evaluates predictions.
Ordinary tests check software and mathematical invariants. Preserve independent
benchmarks outside the production path. Defer the placement and design of
analysis until the thesis material is reviewed.

## 3. Scientific procedures

| Entry point | Approved procedure | Required result |
|---|---|---|
| inspect_waveforms.py | [Inspection and selection](docs/procedures.md#inspection) | Standalone Mistras inspection and optional selected dataset |
| calibration.py | [Calibration](docs/procedures.md#calibration) | Analytical study and verified numerical response for one excitation |
| global_inversion.py | [Global inversion](docs/procedures.md#global) | Sampled objective and reconstructible physical starting model |
| local_inversion.py | [Local inversion](docs/procedures.md#local) | Chronological profiles, synthetic data and restart state |

## 4. Scientific products

Use distinct HDF5 products for independent runs. Keep a human-readable name,
unique identity, schema version, creation time, software revision, effective
configuration, input identities, units and completion status. Preserve source
record and channel identities. Resolve compatibility from content and ancestry.
A new run keeps prior results available. Never infer identity from a filename.
A diagnostic plot or temporary checkpoint alone cannot mark a product complete.

| Product | Minimum content and use |
|---|---|
| Selection | Complete original traces of selected records, shared waveform time, per-channel emission and cycle information, synchronized mechanics when applicable, selection diagnostics and timing assumptions. No duplicate filtered traces. |
| Calibration | Input conditions, response of each port before and after correction, physical hypotheses, parameters, residual scale convention, numerical injection and observable, valid band, uncertainties and validation evidence. Preserve analytical-only studies with status. |
| Global | Selected dataset and calibration identities, record, fixed window, bandwidth, geometry, parameter axes and constraints, all sampled candidates and scores, numerical settings and physical seeds. |
| Local | One incrementally updated file. Groups /configuration, /provenance, /acquisitions, /profiles, /synthetics, /diagnostics and /checkpoint. Preserve variable grids, physical coordinates, parent records, final full synthetics before comparison filtering, time axes and applied scale. |

Expose completed local records independently of the optimizer. Checkpoints must
survive interrupted publication of a subsequent update. Test recovery using the
actual storage protocol. HDF5 alone does not guarantee atomic updates.

## 5. Current implementation and retirement

- Extend inspect_waveforms.py and configuration/inspection.py. Recover useful
  DDS inspection from lab_uw/analysis/dds_inspection.py. Separate data-only
  selection from the inversion-dependent checks in adaptive_preselection.py.
- Reuse the analytical S solution, independent references and echo diagnostics.
  Replace identify_effective_source_wavelet.py and workflows/wavelet.py with
  the calibration procedure once the required operations have migrated.
- Replace local_optimization_FWI_velocity_1D.py by the two inversion procedures.
  Reuse verified FD, material transfer, constraints, gradients and optimizer.
  Retire configuration/experiment.py and _schema.py as their consumers migrate.
- Replace calibrated_source.py, adaptive_results.py and adaptive_checkpoint.py
  with product-specific I/O. No compatibility path for abandoned pickle formats.
- Retire lab_uw/execution, lab_uw/workflows and lab_uw/validation as their last
  required uses migrate. Preserve source studies, evidence and user changes.
  Delete obsolete tests together with discarded behavior. Retain independent
  coverage of supported scientific properties.

## 6. Development sequence

### Reading the approved map

Each numbered heading below identifies one commit and one Development card.
Read the relevant card, its example and the indicated procedure section.
The card is the text Codex must see when the author selects that commit.
The first two examples describe documentation behavior. The others show
scientific use. Code illustrates the visible sequence and ownership. Only
approved interfaces are binding. A local name, keyword or illustrative
operation does not authorize a new public abstraction.

After the author approves the HTML map, use that revision as the reference.
The cards below are its textual counterpart. Compare the selected ID, inputs,
result, sequence, constraints, exclusions and evidence before editing. A
mismatch requires a decision before implementing the disputed change.
Keep one plan. Display these cards verbatim in Development, with navigable
links to the applicable examples, theory, implementation and open questions.
For offline use the HTML may embed the approved text. Verify agreement
statically. Never derive new policy from the current implementation.

Only the author may authorize changes to the map, including status changes.
Present the affected ID, current wording, proposed replacement and consequence
for products or dependencies. Approval to implement code does not itself
authorize map edits. Record implementation evidence in Git and the current
status section independently. Do not silently change approved cards to make
an implementation conform. At 01 the cards are a candidate for review.
At 02 compare against the author's approved visual design before adoption.

Each delivery includes its relevant tests, settings, documentation, plots
and removal of displaced code and obsolete tests. Report evidence by card ID.
Examples in sections 7–9 and the procedures supply detail without expanding
the scope of the selected card. A dependency identifies a required capability,
not a new reason to split work into smaller commits.

### 01 · Development strategy

**Depends on** — None.

**Input → result** — Agreed decisions and representative code → five English documents.

```text
Choose the intended scientific result.
Read the example as a user would write it.
Locate the object responsible for each operation.
Check the decision against the recorded constraints.
```

**Preserve** — AGENTS.md governs work. This file owns the sequence. Procedures show usage. Configuration documents options. Open questions separate research from defaults.

**Exclude** — Application edits, new entry points, changes to the HTML map, invented approval status or revision hashes.

**Evidence** — Check file inventory, links, examples and consistency of decisions. Show unresolved issues separately.

**Read** — AGENTS.md and docs/procedures.md, External interface.

### 02 · Development map

**Depends on** — 01.

**Input → result** — Reviewed cards and approved visual references → offline docs/architecture.html, subject to explicit approval.

```text
Open Scientific, Development or Theory from the same horizontal map.
Choose a procedure. Show its products above and its inputs and outputs below.
Choose a commit. Show its full card and example beside its actual implementation.
Choose an object. Highlight every procedure and commit that uses it.
```

**Preserve** — Follow the agreed v3/v4 visual design. Keep all modes accessible. Differentiate implemented, partial, planned, replace and remove states. Link each equation to units, assumptions and checks. Show ancestry and reasons for disabled actions.

**Exclude** — No new project manager, experimental driver or live scientific execution. Do not reconstruct missing visual details and claim they were approved. Label previews.

**Evidence** — Exercise navigation offline, all 12 cards, reverse lookup, product selection and return to overview. Compare the embedded card contents with this section. Require author approval before replacing the reference.

**Read** — Plan section 8 and docs/procedures.md, External interface.

### 03 · Experimental data

**Depends on** — 02.

**Input → result** — Mistras recording with optional mechanical series → accessible channels and, for DDS, an explicit shot-to-mechanics relation.

```python
ultrasonic = UltrasonicData.open(uw_path)
channels = ultrasonic.select_channels(config.channels)
if config.mechanical.enabled:
    mechanical = MechanicalData.open(config.mechanical.file)
    data = ExperimentalData(ultrasonic, mechanical)
    data.synchronize(config.synchronization)
    interval = data.between(start_s, stop_s)
```

**Preserve** — Bench inspection works alone. ExperimentalData owns synchronization. Keep waveform time in µs separate from emission time in s. Multiplexed P and S can sample different mechanical states. Preserve source IDs, offsets, uncertainty and every relevant mechanical field.

**Exclude** — No uniform distribution over a mechanical interval when timing is missing. No empty mechanics for bench data. Remove Handler suffixes consistently and migrate in-place filtering without deleting the electrical bandpass kernel.

**Evidence** — Open a single channel, check two offset shots across a mechanical change and reject unsupported pairing. Verify filtering preserves the source and record IDs.

**Read** — Procedures, Inspection and Selection payload. Q02–Q03. Plan row 03.

### 04 · Inspection and selection

**Depends on** — 03.

**Input → result** — Recorded shots and optional synchronized mechanics → inspection figures and independently reusable selection HDF5 per interval.

```python
with channel.select_waveforms(config.selection.records) as raw:
    filtered = raw.filtered(config.filter.for_channel(channel.name))
    direct = filtered.window(config.direct_arrival.for_channel(channel.name))
    noise = filtered.window(config.noise_window)
    direct.compute_snr(noise)
    eligible = direct.select(interval=interval, minimum_snr=minimum_snr)
    match method:
        case "all":
            selected = eligible
        case "uniform":
            selected = eligible.select_uniform(count)
        case "adaptive":
            selected = eligible.select_adaptive(noise, threshold)
        case "manual":
            selected = eligible.select_records(indices)
    selection.save(output, waveforms=raw, records=selected.record_ids,
                   experiment=experiment, diagnostics=direct)
```

**Preserve** — Extend inspect_waveforms.py. Keep all nine views and picking. Compute only requested products. Filter before cutting. The example shows one channel. Resolve paired triggers before writing both channels. Adaptive comparison uses the last selected shot. Save full raw samples once, shared time once and mechanics at each emission.

**Exclude** — No select_data.py, inverted-model dependency, mandatory graphics or duplicated filtered arrays. Moving a browsing cursor never changes eligibility. Do not use noise as an inversion stop.

**Evidence** — Reopen original samples and mechanics exactly. Check zero threshold, first SNR-qualified shot, empty set, disjoint intervals and paired triggers. Plot selected versus eligible and compare A/B.

**Read** — Procedures, Inspection through Selection payload. Q02–Q03. Plan row 04.

### 05 · Physical modeling

**Depends on** — 03.

**Input → result** — Three hardware catalogs, actual mounts and specified drive → complete Calibration and DDS experiments with independent numerical representations.

```python
steel = HomogeneousMedium.from_metadata(catalog[config.block])
source = Source(steel.transducers[config.tx])
receiver = Receiver(steel.transducers[config.rx])
source.connect(config.generator, cable=config.tx_cable)
receiver.connect(config.acquisition, cable=config.rx_cable)
source.excitation = VoltageProfile.from_samples(time_s=time, voltage_V=voltage)
experiment = Calibration(steel, source, receiver)
modeler = UltrasonicModeler(experiment, analytical=config.analytical)
```

**Preserve** — VoltageProfile also supports rectangular and trapezoidal commands. Mark the voltage reference. Keep mount identity distinct from removable connections. Use separate installed ports for DDS. The experiment owns physical geometry, Grid1D owns partition, MaterialModel1D owns sampled fields. Keep Tx and Rx mechanical reactions coupled.

**Exclude** — No Medium inheritance, extra Block, Mount, generic Experiment or source identity wrapper. No assumed polarity, adhesive thickness or measured terminal voltage. Do not add tooth lengths twice.

**Evidence** — Test asymmetric blocks, distinct sensor widths, independent port transfer, both propagation choices, consistent units and intact accepted state after rejection.

**Read** — Procedures, Target physical construction and DDS geometry. Q04–Q08. Both plan rows 05.

### 06 · Analytical calibration

**Depends on** — 04, 05.

**Input → result** — Inspected bench repeats, physical hypotheses and known thickness → independently readable analytical study in calibration HDF5.

```python
spacing = 2 * steel.length_cm / steel.velocity(config.wave_type)
echoes = filtered.identify_echoes(reference=direct, expected_spacing=spacing,
                                  search_margin=config.search_margin)
echoes.compute_correlations()
echoes.compute_spectral_ratios()
for observation in fitting:
    source.excitation = observation.excitation
    synthetic = modeler.forward_simulation(
        method="analytical", propagation=config.propagation,
        simulation_time=observation.time,
    )
    observation.compare(synthetic, config.objective)
if config.instrument_inversion.enabled:
    inversion = CalibrationInversion(modeler, fitting, config.instrument_inversion)
    inversion.fit_instrument()
```

**Preserve** — Recover the useful echo work from identify_effective_source_wavelet.py. Check velocity before correcting latency. Compare both propagations, all usable echoes, phase, amplitude and repeated observations. Allow different equations and manual scientific selection. State what is known about progressive particle velocity in steel.

**Exclude** — Zero intrinsic steel loss. No fixed 83 ns delay, forced zero phase intercept, peak-based travel time or automatic acceptance of a physically implausible fit. Do not equate total interface velocity with a separated progressive wave.

**Evidence** — Verify an independent shift of the direct window does not prescribe echo spacing. Show observations, synthetic traces, spectra, phase and residuals under stated units. Report limitations if size, timing or scale is unresolved.

**Read** — Procedures, Calibration steps 1–6, Steel and echoes and Analytical chain. Q04–Q08.

### 07 · Corrective calibration

**Depends on** — 06.

**Input → result** — Chosen analytical case and reference observations → calibrated numerical ports for one excitation in the same HDF5 product.

```python
grid = Grid1D.from_medium(steel, **config.spatial_discretization)
clock = SimulationTime(**config.temporal_discretization)
source.discretize(grid, clock)
receiver.discretize(grid, clock)
if config.source_correction.enabled:
    inversion = CalibrationInversion(modeler, fitting, config.source_correction)
    inversion.correct_source()
    source.set_corrected_response(inversion.solution)
for observation in verification:
    source.excitation = observation.excitation
    synthetic = modeler.forward_simulation(
        method="numerical", grid=grid, simulation_time=clock, response="corrected",
    )
    observation.compare(synthetic, config.objective)
```

**Preserve** — Compare the prior through the same FD solver as DDS first. Keep Rx fixed during the residual source fit. Store both responses for each port, including the verified unchanged case. Document gain ownership and apply it once. Numerical use defaults to the verified correction for a matching excitation.

**Exclude** — No common response assumed across excitations. No attribution of residual gain to an individual port without evidence. A failed verification cannot unlock DDS.

**Evidence** — Check discrete impulse convolution against a separate FD drive before using linearity. Plot residual versus correction size and withheld repeats. Reopen and reproduce without fitting. Report limitations if repeats are insufficient.

**Read** — Procedures, Calibration steps 7–11, Numerical correction and Calibration payload. Q04–Q08.

### 08 · Global inversion

**Depends on** — 04, 07.

**Input → result** — One selected interval and compatible calibration → global HDF5 containing the sampled landscape and physical seed.

```python
dataset = selection.load(config.dataset)
record = dataset.records[0]
observed = record.waveform.filtered(config.filter)
h = record.mechanical[config.thickness_column] / 10
gouge1 = GougeLayer(thickness_cm=h)
gouge2 = GougeLayer(thickness_cm=h)
source = Source(side1.transducers[config.tx])
receiver = Receiver(side2.transducers[config.rx])
source.load_calibration(calibration)
receiver.load_calibration(calibration)
experiment = DDS(side1, gouge1, central, gouge2, side2, source, receiver)
modeler = UltrasonicModeler(experiment)
modeler.discretize(grid, clock)
inversion = MaterialInversion(modeler, observed, config.direct_arrival, config.inversion)
inversion.run_global()
global_inversion_io.save(config.output, inversion)
```

**Preserve** — Resolve the first chronological shot separately for each channel and interval. Supply a compatible numerical calibration and actual DDS mounts. Use positive single-layer thickness in mm, default lt_ec_mm or explicitly rgt_lt_mm. Keep thickness equal and prescribed. Start with one band and homogeneous tied properties. Keep every score and invalidity reason.

**Exclude** — No candidate-specific window, gain, timing alignment or silent column substitution. Compare the direct window after filtering full traces. The sampled winner is not proof of a unique continuous minimum.

**Evidence** — Recover a known sampled candidate. Show c–ρ, c–ν and ρ–ν slices and projected minima, selected model, traces, spectra and residual. Reopen the winner on another grid. Compare J₀, norm ratio and correlation.

**Read** — Procedures, DDS geometry and Global through Global payload. Q09–Q11, Q13, Q16.

### 09 · Local inversion

**Depends on** — 08.

**Input → result** — Selection, calibration and corresponding global result → one incremental local HDF5 with final profiles, full synthetics and restart state.

```python
experiment = global_result.reconstruct_experiment(solution=config.initial_solution)
experiment.source.load_calibration(calibration)
experiment.receiver.load_calibration(calibration)
grid = Grid1D.from_medium(experiment, **config.spatial_discretization)
clock = SimulationTime(**config.temporal_discretization)
accepted = UltrasonicModeler(experiment)
accepted.discretize(grid, clock)
for record in dataset.pending_records(config.output):
    observed = record.waveform.filtered(config.filter)
    h = record.mechanical[config.thickness_column] / 10
    medium = accepted.medium.with_gouge_thicknesses(h, h)
    candidate = accepted.with_medium(medium, transfer="affine")
    inversion = MaterialInversion(candidate, observed, config.direct_arrival, config.inversion)
    inversion.run_local()
    if inversion.accepted:
        local_inversion_io.save_local_result(
            config.output, inversion, record=record, predecessor=accepted,
        )
        accepted = candidate
    else:
        local_inversion_io.save_diagnostics(config.output, inversion)
        break
```

**Preserve** — Example shows a new run. Reevaluate the physical seed before the first update. Use a separate exact restart branch. A mirrored profile is default, free profiles are optional. Fix or invert c, ρ and ν individually. Follow selected shots chronologically. Preserve a completed state until its successor is safely published.

**Exclude** — No mixing of scientific settings within one campaign. No interpolation chain over skipped shots, memory transfer between records or promotion merely because run_local returned. Extra iterations may resume the same pending problem. Noise governs selection only. Hysteresis across skipped records remains open.

**Evidence** — Check mapped gradients, instability rejection, reversal and opposite thickness changes, exact next update after interruption and mismatched restart rejection. Show full synthetics, residuals, convergence, profiles and corresponding mechanics. Distinguish budget exhaustion from convergence.

**Read** — Procedures, Local, A–E decisions, Interruption and restart and all seven Local payload groups. Q01, Q09–Q16.

### 10 · Synthetic validation

**Depends on** — 09.

**Input → result** — Assigned truth, sensor assumptions and known timing → ordinary observation products, inversion outputs and independent recovery diagnostics.

```python
reference = UltrasonicModeler(truth)
observation = reference.forward_simulation(
    method="numerical", grid=finer_grid, simulation_time=reference_clock,
)
# Publish the observation with ordinary timing and mechanics. Keep truth separate.
# Run the two production scripts on that dataset, then open their products.
landscape = global_inversion.load(global_path)
profiles = local_inversion.load_profiles(local_path)
```

**Preserve** — Use root validation/ for studies. Reuse the production forward and inversions, supplemented by independent references. Keep six synthetic experiments. Repeat H0 from the global winner with prescribed gain. Compare sampled initialization and truth, including travel time, before interpreting later iterations.

**Exclude** — No lab_uw.validation package in the target, dedicated search loop, truth leakage or separate scientific GUI. Keep independent verification kernels available outside production. A smaller J alone cannot establish closer material recovery.

**Evidence** — Reopen one complete synthetic case through ordinary readers. Add truth overlays, J and √J, errors by region and iteration to ordinary plots. Preserve homogeneous controls, equal-time alternatives and the distinction between resolution and node spacing.

**Read** — Procedures, Validation. Q09–Q16. Keep perturbations of recovered experimental profiles for later publication studies.

### 11 · Scientific application

**Depends on** — 02, 09.

**Input → result** — Approved map, Python procedures and saved products → a local browser application.

```text
Open one acquisition or project folder.
Inspect the recording. Select or create a dataset.
Choose a compatible calibration and interval to enable Global.
Choose its matching global result to enable Local.
Reopen an earlier branch, change the view and export the figure.
```

**Preserve** — Scientific, Development and Theory remain accessible. Keep all four procedures horizontal with named products above them. Derive availability from inspected inputs, compatibility and ancestry. Use the same numerical objects from CLI and GUI. Share prepared data between Plotly.js interaction and Matplotlib publication export.

**Exclude** — No browser-side scientific reimplementation, overwriting earlier branches, invented products or automatic map redesign. The archival HTML remains usable offline.

**Evidence** — Exercise bench and DDS startup, unavailable calibration, mismatched global input, linked navigation, A/B cursors, all nine views and export with restored axes, annotations and selected records.

**Read** — Plan section 8 and procedures for the selected operation.

### 12 · Scientific analysis

**Depends on** — 09. Deferred until the author's thesis material is reviewed.

**Input → result** — Profiles, mechanical measurements and thesis code → agreed studies of state variables, macroscopic stress or slip.

```text
Open local profiles and pair them with mechanical time.
Specify a hypothesis linking small-signal properties to large deformation.
Identify the extra measurements it needs.
Predict stress or slip and test on an independent interval.
```

**Preserve** — Separate observed quantities, assumptions and predictions. Consider PCA, alternative constitutive mappings, multiple amplitudes or frequencies, images, comminution and healing as research options.

**Exclude** — No final package layout, mandatory PCA, constitutive law or predictive claim before scientific review. This card does not authorize implementation.

**Evidence** — Author approves the hypothesis, data requirements, validation design and intended public usage before coding.

**Read** — Plan section 9 and the thesis studies when supplied.

**Scientific milestones.** Selected thesis data at 04, usable instrument correction
at 07, first profiles at 09. Full GUI and publication studies do not block 09.
Use small synthetic controls throughout development.

**Structural limits.** Functions at most 80 physical lines, C901 at most 10,
control nesting at most 3, no nested definitions. Module ceilings are 400
ordinary, 600 with multiple behavioral classes and 1200 with a single behavioral
class occupying at least half the file. Explicit class review above 800 lines
or 25 public members. The repository checker defines counting details.

## 7. Implementation map for the four entry points

This section fixes the public boundary before any code is moved. Use
[the external interface](docs/procedures.md#external-interface) as a design
constraint. Preserve the visible scientific sequence and ownership shown in the examples.
Use approved names. A rendering label or illustrative argument does not require
a new public API. The examples include later scientific corrections. Keep the
reference code fragments as style examples only. Implement the portion scheduled
for this delivery. Consult the author on genuine departures.

| Commit | Start with these source locations, relative to lab_uw/ unless noted | Required change, with no second implementation |
|---|---|---|
| 03 | data_io/ultrasonic.py, mechanical.py, schema.py, readers/, processing/filters.py, execution/selection.py | Keep channel indexing, lazy reads, sample metadata and block processing. Move time pairing out of build_time_paired_waveform_mech_table. Remove uniform-time fallback. Introduce ExperimentalData only for the paired case. |
| 04 | Root inspect_waveforms.py, configuration/inspection.py, analysis/dds_inspection.py, workflows/adaptive_preselection.py, execution/selection.py | Retain working plots and pickers. Absorb mechanical inspection in this script. Pull signal comparisons and interval selection out of the old export procedure. Write selection without constructing a DDS, generating an STF or reading inversion settings. |
| 05 | modeling/medium.py, dds.py, calibration.py, source.py, receiver.py, operators.py, grid.py, materials.py, modeler.py | Keep constituent methods and grid integrity. Remove Medium inheritance and its type-only uses. Replace optional ports in completed DDS experiments. Keep the ability to prepare solid geometry before assigning gaps. |
| 05 | instrumentation/pulses.py, equations.py, support.py, materials.py, coupled.py, lateral.py, lateral_electrical.py, mobility.py, response.py | Generalize voltage input. Keep independent and loaded responses distinct. Place backing in mount equations, slab mobility in modeling and SI verification outside the application. Check actual uses before dropping mechanics_si.py. |
| 06 | Root identify_effective_source_wavelet.py, workflows/wavelet.py, validation/reference/pzt_block.py, s_calibration_data.py, pzt_comparison.py | Recover picking, packet comparisons and decay diagnostics. Decouple direct window from inter-echo spacing. Use general settings and selected observations, without loading fixture parameters as measurements. |
| 07 | inversion/, modeling/fd1d.py, modeling/forward.py, data_io/calibrated_source.py, data_io/writers/ | Identify the effective drive with a fixed receiver. Replace the single-source NPZ and special STF packet writer for this purpose. Preserve verified readers needed for original acquisitions. |
| 08 | Root local_optimization_FWI_velocity_1D.py, inversion/candidates.py, search_profiles.py, objective.py, kinematics.py, processing/windows.py | Recover candidate construction and scoring. Replace the combined driver’s global loops and synthetic duplicate with one MaterialInversion.run_global. Retain alternative studies outside the first production search. |
| 09 | inversion/medium_properties.py, local_setup.py, material_coordinates.py, optimizer.py, parameters.py, execution/{local,sequential,independent,reuse}.py, workflows/{continuation,ordinary_resume}.py | Keep verified accepted-state logic. Put chronological choices in local_inversion.py, restoration in product I/O and numerical state in the optimizer. Retire the combined driver and its discarded entry points after coverage migrates. |
| 10 | Internal validation/{synthetic,elastic,reference}/ and root validation/ | Move independent reference calculations and studies outside lab_uw. Preserve evidence and reproducibility. Use production objects for synthetic recovery. Check imports, CLI registrations, packaging and tests before removal. |

These are navigation hints from the reviewed snapshot. They do not authorize a
directory-wide rewrite. Verify only touched signatures, callers and actual
dependencies. A test of an abandoned class name can disappear. A test of
a physical invariant must follow its owner.

### Responsibilities at the public boundary

| Owner | Public operations and state | Must stay elsewhere |
|---|---|---|
| UltrasonicData | open, select_channels, select_waveforms, filtered, window, traces, compute_spectrum, complex_spectrum, example_records, channel identity, waveform time and acquisition times | Mechanics, optimization policy, synchronous plotting |
| MultiChannelUltrasonicData | Named channel access, items, select_channels, original file metadata and cycle identity | Mechanical pairing and implicit merging into one simultaneous shot |
| MechanicalData | open, time series, channel names, units, synchronization evidence | Choice of which ultrasonic shots merit inversion |
| ExperimentalData | Own references to both data collections and the timing relation. synchronize and between. Expose ultrasound, mechanics, acquisition times and synchronization diagnostics. | Duplicating full traces, creating bench-only empty mechanics, interpreting material properties |
| BlockMetadata | open, block lookup and mounted_sensor. Resolve material, installed plate, bond, contact and device references with provenance. | Choosing Tx/Rx roles or treating catalog assumptions as measurements |
| HomogeneousMedium | from_metadata, length_cm, core_length_cm, velocity, modulus, impedance, dynamic_viscosity, core_travel_time_us, transducers | Global placement, numerical grid or inversion mask |
| GougeLayer | thickness, scalar properties or sampled profiles, normalized positions, with_properties and constitutive quantities | Independent remeshing without an explicit transport rule |
| DDS | Components and ports, layer_thicknesses_cm, region_boundaries_cm, regions_cm, length_cm, core_travel_time_us, with_gouges, with_gouge_thicknesses | Rounding a physical thickness to the current node count |
| Calibration | Reference solid and installed ports, physical compatibility and construction of analytical inputs | Finding files, fitting parameters or persisting results |
| Source | connect, excitation, compute_response, analytical and corrected response, effective STF, injection, interpolate_time_function, transfer_to | Receiver loading solved in isolation or per-record scale fitting |
| Receiver | connect, compute_response, analytical and corrected response, observable, support, transfer_to | Choosing a source or inferring its excitation |
| Grid1D / SimulationTime | from_medium, adapt, region_indices, region_coordinates, normalized_position, maximum_dt and stability checks | Ownership of measured lengths or alteration of material limits |
| MaterialModel1D | from_medium, with_properties, transfer_to, fields on the grid | Writing grid coordinates through material setters |
| UltrasonicModeler | analytical_spectrum, forward_simulation, with_medium, material_gradient, numerical state and invalidation | Selecting records, fitting gain, objective policy, product persistence and plot ownership |
| CalibrationInversion | fit_instrument and correct_source, fitted parameters, uncertainty and diagnostics | Automatically declaring an analytical hypothesis correct |
| MaterialInversion | run_global, run_local, trial evaluation, bounds, active parameter maps, misfit and optimizer diagnostics | Iteration over experimental records, project naming and display |

Field names in descriptions are conceptual unless shown as target calls in
procedures. Keep public use small. No base class is implied by a shared method.

### Disentangling operations that currently overlap

- Keep the raw-preserving filtered operation. Replace in-place bandpass callers
  with explicit returned data. Do not remove the electrical response kernel
  solely because it also uses the word bandpass.
- Compare window with select_waveform_window, compute_spectrum with
  compute_amplitude_phase_spectrum, and difference_map with
  consecutive_differences. Check units, phase, indexing and return values
  before merging. Distinct supported operations can remain distinct.
- In processing retain reusable filters, windows, taper, spectra, correlation,
  SNR, comparison statistics and bounded storage. Move direct comparison window
  choices to scripts, settings extraction to configuration and objective
  evaluation to inversion. Reuse spectral and filtering primitives.
- Keep catalog resolution in data_io. Use configuration to resolve requested
  paths and options. Product writers receive explicit data and settings.
  No producer should need to read downstream options to finish its work.
- Preserve the verified optimizer and its coordinates where appropriate.
  Move prescribed gain provenance and excitation authority out of user-editable
  optimizer settings. A numerical invocation can receive those resolved values.
- Retire visualization/_plotter.py multiple inheritance. Review each remaining
  plotter independently. Keep a class only where shared state or invariants
  justify it. Reuse ultrasonic.py, mechanical.py and _style.py. Adapt picking,
  generalize pzt.py and replace inversion views tied to discarded file formats.

## 8. Browser and publication behavior

**02 is an offline development map. 11 connects scientific execution.** Keep
the three modes available throughout. The horizontal row has Inspection,
Calibration, Global inversion and Local inversion. Show named products above
their producing procedure, with unambiguous identifiers and selected ancestry.
Several products can coexist. A repeat creates a new selectable result without
destroying an earlier branch. Avoid unexplained secondary counters.

| Context | Enabled actions in scientific mode |
|---|---|
| Fresh file or project folder | Offer inspection first for bench and DDS. Allow opening, browsing and help. |
| Inspected reference observations | Allow calibration by condition and repeat. Keep analytical exploration accessible. |
| Inspected DDS data | Allow interval selection in inspection. Show a missing compatible response explicitly. |
| Selected DDS interval and compatible verified calibration | Enable global inversion. An analytical-only study without verified numerical response cannot unlock it. |
| Matching global product | Enable local inversion for the corresponding dataset, interval and calibration. Show the exact failed check for a mismatch. |
| Existing results | Reopen diagnostics and figures without recomputation. Allow a new analysis from selected inputs. Keep incomplete runs distinct from validated products. |

Development shows inputs and outputs below procedures, planned and available
objects and methods, approved pseudocode, responsible modules, commit dependencies,
progress and replacement targets. Support reverse lookup from object to procedure
and commit. Preserve offline readability and distinguish planned, partial,
available, replace and remove states. Theory exposes equations, assumptions,
signs, units, derivations, references and validation evidence for the selected
operation even before a project is loaded.

Plotly.js handles browser gestures and linked views. Matplotlib produces
publication figures. Both consume the same Python-prepared coordinates,
labels, selections, masks and units. Do not recompute scientific quantities
in browser callbacks. A preview must identify simulated contents as such.

| View | Interactions and linked diagnostics |
|---|---|
| Inspection | B-scan, mechanical curves, SNR and change statistic share experiment time. Browse all, in interval, eligible or selected. Move record A/B independently, follow previous selected, compare traces and spectra, edit boundaries and preview count before saving. |
| Calibration | Pick direct and echo windows, change physical parameters, compare analytical, numerical and measured traces, residuals, amplitudes and phase, examine regularization and repeated or different drives. |
| Global | Link c–ρ, c–ν and ρ–ν planes. Clicking a sampled candidate updates all slices, its properties, prediction, residual and spectrum. Label a re-evaluation explicitly. Distinguish a fixed slice from minimization over the hidden coordinate. |
| Local | Link time–position profiles, stress, slip, thickness, predecessor, misfit, synthetic and observed traces. Compare profiles at different times in physical or explicitly normalized coordinates. |

Keep zoom, axis ranges, curves, colors, filters, annotations, panel selection,
product IDs and record IDs in a serializable figure configuration. Provide
PNG, PDF and SVG export through visualization, with physical dimensions, fonts,
line widths and raster resolution. PlotStyle owns inspection, presentation and
publication presets. Reopen a figure without rerunning inversion. Reapply its
style to compatible data only after resolving new IDs. Provide numeric entry
and keyboard alternatives to dragging. Map work must not delay thesis data.

## 9. External studies and research boundary

Keep numerical convergence, independent analytical solutions, synthetic
recovery and experimental predictions distinct. Preserve reproducible
stopping-criteria studies in root validation/, their source revision, units,
inputs, tolerances, figures and checksums. Ordinary tests do not regenerate
reference archives. Move only shared kernels into the production path. Keep truth and independent
reference calculations outside inversion.

The future analysis suite must support the research question of reconstructing
macroscopic shear stress or slip from inferred small-perturbation properties.
Explore PCA as a candidate reduction to state variables, competing mappings
between tangent response and large deformation, and the added information
from other frequencies, amplitudes, section images, comminution or healing
measurements. Keep these hypotheses separate from the current inverse problem.
Finalize analysis placement after reviewing the author's thesis code.
